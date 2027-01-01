# SPDX-License-Identifier: Apache-2.0
"""Paged HCU attention shared by Step5 SWA, MTP and selected DSA regions.

The Core layer view is [block, kv_head, token, K | V]. Keep all three
strides: BLNHC packs multiple layers (including summaries) in a block.
"""
from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    MultipleOf,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


@dataclass
class Step5Metadata(AttentionMetadata):
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    num_actual_tokens: int
    num_actual_reqs: int
    max_query_len: int


class Step5MetadataBuilder(AttentionMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    supports_draft_decode_metadata_update = True

    def update_draft_decode_metadata(self, metadata):
        # The MTP runner has already refreshed the persistent input buffers.
        # token_rows() computes all derived state inside the captured forward.
        return None

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        # Keep references to Core's device buffers. In particular V2 can change
        # the number of accepted tokens without updating the CPU lengths.
        c = common_attn_metadata
        return Step5Metadata(
            c.query_start_loc, c.seq_lens, c.block_table_tensor, c.slot_mapping,
            c.num_actual_tokens, c.num_reqs, c.max_query_len,
        )


@triton.jit
def _write_kv(
    Key, Value, Cache, Slots, KS, VS,
    sk0, sk1, sv0, sv1, sb, sh, sn,
    SIZE: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, FP8: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    slot = tl.load(Slots + row).to(tl.int64)
    # Capture and dummy batches can point at the shared null page.
    if slot >= SIZE:
        dim = tl.arange(0, BLOCK_D)
        k = tl.load(Key + row * sk0 + head * sk1 + dim, dim < D, other=0)
        v = tl.load(Value + row * sv0 + head * sv1 + dim, dim < D, other=0)
        if FP8:
            k = tl.div_rn(k.to(tl.float32), tl.load(KS))
            v = tl.div_rn(v.to(tl.float32), tl.load(VS))
            k = tl.clamp(k, -448., 448.).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            v = tl.clamp(v, -448., 448.).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        dst = Cache + (slot // SIZE) * sb + head * sh + (slot % SIZE) * sn
        tl.store(dst + dim, k, dim < D)
        tl.store(dst + D + dim, v, dim < D)


@triton.jit
def _rows(Starts, Lengths, Slots, Rows, NREQ, REQS: tl.constexpr):
    row = tl.program_id(0)
    req = tl.arange(0, REQS)
    starts = tl.load(Starts + req, req < NREQ, other=2147483647)
    # Upper bound search also handles empty requests at the front of a batch.
    owner = tl.maximum(0, tl.sum((starts <= row).to(tl.int32), 0) - 1)
    end = tl.load(Starts + owner + 1)
    position = tl.load(Lengths + owner) - (end - row)
    valid = (row < end) & (tl.load(Slots + row) >= 0)
    tl.store(Rows + 2 * row, owner)
    tl.store(Rows + 2 * row + 1, tl.where(valid, position, -1))


def token_rows(metadata, n):
    """Device-only request/position pairs, including a sentinel for graph padding."""
    rows = torch.empty((n, 2), dtype=torch.int32, device=metadata.seq_lens.device)
    reqs = metadata.num_actual_reqs
    if n > metadata.slot_mapping.numel():
        raise ValueError("Step5 slot mapping is shorter than its token batch")
    if reqs:
        _rows[(n,)](
            metadata.query_start_loc, metadata.seq_lens, metadata.slot_mapping,
            rows, reqs, triton.next_power_of_2(reqs),
        )
    else:
        rows.fill_(-1)
    return rows


@triton.jit
def _paged_attention(
    Query, Cache, Output, Table, Rows, Selected, KS, VS, Gate,
    sq0, sq1, sb, sh, sn, so0, so1, st, sg0, sg1, scale,
    D: tl.constexpr, BLOCK_D: tl.constexpr, SIZE: tl.constexpr,
    GROUPS: tl.constexpr, HEADS: tl.constexpr, WINDOW: tl.constexpr,
    TOPK: tl.constexpr, FP8: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # A program serves all query heads for one token and one KV group.
    row, group = tl.program_id(0), tl.program_id(1)
    req = tl.load(Rows + 2 * row)
    pos = tl.load(Rows + 2 * row + 1)
    head = tl.arange(0, 16)
    dim = tl.arange(0, BLOCK_D)
    h = group * HEADS + head
    mask = (head[:, None] < HEADS) & (dim[None, :] < D)
    q = tl.load(Query + row * sq0 + h[:, None] * sq1 + dim[None, :], mask, 0)
    q = q.to(tl.bfloat16)
    if TOPK > 0:
        # Only closed regions compete for top-k. Always append the causal
        # prefix of the region containing this query, even at position 8n+7.
        history = tl.minimum(TOPK, pos // 8)
        size = history * 8 + pos % 8 + 1
    else:
        size = tl.minimum(WINDOW, pos + 1)
    size = tl.where(pos >= 0, size, 0)
    if FP8:
        k_scale = tl.load(KS)
        v_scale = tl.load(VS)
    acc = tl.zeros((16, BLOCK_D), dtype=tl.float32)
    z = tl.zeros((16,), dtype=tl.float32)
    m = tl.full((16,), -float('inf'), dtype=tl.float32)
    for begin in range(0, size, BLOCK_N):
        i = begin + tl.arange(0, BLOCK_N)
        if TOPK > 0:
            index = i // 8
            if Selected is not None:
                region = tl.load(
                    Selected + (row * GROUPS + group) * TOPK + index,
                    index < history, other=0,
                ).to(tl.int32)
                index = tl.where(pos // 8 > TOPK, region, index)
            index = tl.where(i // 8 < history, index, pos // 8)
            token = index * 8 + i % 8
        else:
            token = pos + 1 - size + i
        live = (i < size) & (token >= 0) & (token <= pos)
        page = tl.load(Table + req * st + token // SIZE, live, other=0)
        live = live & (page > 0)  # physical page 0 is Core's shared null block
        offset = page.to(tl.int64) * sb + group * sh + token % SIZE * sn
        ptr = Cache + offset[:, None] + dim[None, :]
        valid = live[:, None] & (dim[None, :] < D)
        k = tl.load(ptr, valid, 0)
        v = tl.load(ptr + D, valid, 0)
        if FP8:
            k = k.to(tl.float8e4nv, bitcast=True).to(tl.float32) * k_scale
            v = v.to(tl.float8e4nv, bitcast=True).to(tl.float32) * v_scale
        logits = tl.dot(q, tl.trans(k.to(tl.bfloat16))) * scale
        logits = tl.where(live[None, :], logits, -float('inf'))
        peak = tl.maximum(m, tl.max(logits, 1))
        safe_peak = tl.where(peak == -float('inf'), 0., peak)
        p = tl.exp(logits - safe_peak[:, None])
        alpha = tl.exp(m - safe_peak)
        z = z * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        m = peak
    result = acc / tl.maximum(z[:, None], 1e-20)
    if Gate is not None:
        gate = tl.load(Gate + row * sg0 + h * sg1, head < HEADS, 0)
        # Match Step5 prefill and decode: round both operands before gating.
        sigmoid = tl.div_rn(1.0, 1.0 + tl.exp(-gate.to(tl.float32)))
        sigmoid = sigmoid.to(Gate.dtype.element_ty).to(tl.float32)
        result = result.to(Output.dtype.element_ty).to(tl.float32) * sigmoid[:, None]
        result = tl.where(pos >= 0, result, 0.)
    tl.store(Output + row * so0 + h[:, None] * so1 + dim[None, :], result, mask)


def _storage(cache):
    if cache.dtype in (torch.float8_e4m3fn, torch.uint8):
        return cache.view(torch.uint8), True
    if cache.dtype != torch.bfloat16:
        raise ValueError(f"Unsupported Step5 KV dtype {cache.dtype}")
    return cache, False


def paged_attention(
    layer, query, kv_cache, output, table, rows, scale, *,
    window=0, topk=0, selected=None, gate=None,
):
    cache, fp8 = _storage(kv_cache)
    _, groups, size, width = cache.shape
    n, heads, dim = query.shape
    if width != 2 * dim or heads % groups or heads // groups > 16:
        raise ValueError("Step5 requires [B,H,N,K|V] KV and up to 16 queries per KV head")
    if query.stride(-1) != 1 or output.stride(-1) != 1 or table.stride(-1) != 1:
        raise ValueError("Step5 requires contiguous head dimensions and block IDs")
    if gate is not None:
        gate = gate.reshape(n, heads)
    _paged_attention[(n, groups)](
        query, cache, output, table, rows, selected, layer._k_scale, layer._v_scale,
        gate, *query.stride()[:2], *cache.stride()[:3], *output.stride()[:2],
        table.stride(0), *(gate.stride() if gate is not None else (0, 0)), scale,
        dim, triton.next_power_of_2(dim), size, groups, heads // groups, window,
        topk, fp8, BLOCK_N=16, num_warps=4, num_stages=1,
    )


class Step5SplitKVFlashAttentionImpl(AttentionImpl[Step5Metadata]):
    """Step5 split-cache ABI with causal sliding attention on HCU."""

    def __init__(
        self, num_heads, head_size, scale, num_kv_heads=None, alibi_slopes=None,
        sliding_window=None, kv_cache_dtype="auto", logits_soft_cap=None,
        attn_type=AttentionType.DECODER, kv_sharing_target_layer_name=None,
    ):
        if self.total_cp_world_size != 1 or attn_type != AttentionType.DECODER:
            raise NotImplementedError("Step5 supports decoder attention without CP")
        if alibi_slopes is not None or logits_soft_cap or kv_sharing_target_layer_name:
            raise NotImplementedError("Step5 does not support ALiBi, soft caps or KV sharing")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_size = head_size
        self.scale = scale
        self.kv_cache_dtype = kv_cache_dtype
        self.sliding_window = sliding_window
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

    def supports_fused_swa_decode(self):
        return False

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        n = slot_mapping.numel()
        if not n:
            return
        cache, fp8 = _storage(kv_cache)
        if (cache.shape[1] != self.num_kv_heads or cache.shape[3] != self.head_size * 2
                or key.shape[1:] != (self.num_kv_heads, self.head_size)
                or key.shape != value.shape or slot_mapping.stride(0) != 1
                or cache.stride(-1) != 1 or key.stride(-1) != 1 or value.stride(-1) != 1
                or n > min(key.shape[0], value.shape[0])):
            raise ValueError("Invalid Step5 KV cache or input geometry")
        _write_kv[(n, self.num_kv_heads)](
            key, value, cache, slot_mapping, layer._k_scale, layer._v_scale,
            *key.stride()[:2], *value.stride()[:2], *cache.stride()[:3],
            cache.shape[2], self.head_size, triton.next_power_of_2(self.head_size), fp8,
        )

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output=None,
        output_scale=None, output_block_scale=None,
    ):
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Step5 output quantization is unsupported")
        if output is None:
            output = torch.empty_like(query)
        n = attn_metadata.num_actual_tokens if attn_metadata is not None else 0
        output[n:].zero_()
        if n:
            if not self.sliding_window:
                raise ValueError("Missing Step5 sliding window size")
            paged_attention(
                layer, query[:n], kv_cache, output[:n], attn_metadata.block_table,
                token_rows(attn_metadata, n), self.scale, window=self.sliding_window,
            )
        return output


class Step5SplitKVFlashAttentionBackend(AttentionBackend):
    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "bfloat16", "fp8", "fp8_e4m3"]
    forward_includes_kv_cache_update = False

    @staticmethod
    def get_name():
        return "TRITON_ATTN"

    @staticmethod
    def get_impl_cls():
        return Step5SplitKVFlashAttentionImpl

    @staticmethod
    def get_builder_cls():
        return Step5MetadataBuilder

    @classmethod
    def supports_sliding_window(cls):
        return True

    @classmethod
    def get_supported_head_sizes(cls):
        return [192]

    @classmethod
    def supported_kv_cache_layouts(cls):
        return (KVCacheLayout.BLNHC,)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(8)]
