# SPDX-License-Identifier: Apache-2.0
"""Step5 sparse attention on Core's summary pages and per-request CSA ring."""
from dataclasses import replace

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import MultipleOf

from .step5_swa import (
    Step5SplitKVFlashAttentionBackend,
    Step5SplitKVFlashAttentionImpl,
    paged_attention,
    token_rows,
)


@triton.jit
def _summarize(
    K, Z, Starts, Slots, Rows, Bases, Ring, Mean,
    sk, sz, sm, CAPACITY: tl.constexpr, PAGE: tl.constexpr,
):
    # The final row alone owns a region. Read its first rows from the ring
    # if a previous chunk stopped partway through this region.
    row = tl.program_id(0)
    position = tl.load(Rows + row * 2 + 1)
    base = tl.load(Bases + row)
    if (position >= 0) & (position % 8 == 7) & (base >= 0):
        owner = tl.load(Rows + row * 2)
        start = tl.load(Starts + owner)
        dim = tl.arange(0, 256)
        numerator = tl.zeros((256,), tl.float32)
        denominator = tl.zeros((256,), tl.float32)
        # Softmax runs over the eight tokens independently for each channel.
        peak = tl.full((256,), -float("inf"), tl.float32)
        for i in range(8):
            src = row - 7 + i
            prev = base + (position - 7 + i) % CAPACITY
            k = tl.load(K + src * sk + dim, src >= start, other=0.)
            z = tl.load(Z + src * sz + dim, src >= start, other=0.)
            old_k = tl.load(Ring + prev * 512 + dim, src < start, other=0.)
            old_z = tl.load(Ring + prev * 512 + 256 + dim, src < start, other=0.)
            key = tl.where(src < start, old_k, k).to(tl.float32)
            logits = tl.where(src < start, old_z, z).to(tl.float32)
            new_peak = tl.maximum(peak, logits)
            alpha = tl.exp(peak - new_peak)
            prob = tl.exp(logits - new_peak)
            numerator = numerator * alpha + key * prob
            denominator = denominator * alpha + prob
            peak = new_peak
        mean = tl.div_rn(numerator, tl.maximum(denominator, 1e-20))
        encoded = mean.to(tl.bfloat16).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        slot = tl.load(Slots + row).to(tl.int64)
        dst = slot // PAGE * sm + slot % PAGE // 8 * 256
        tl.store(Mean + dst + dim, encoded, slot >= PAGE)


@triton.jit
def _write_ring(K, Z, RingSlots, Ring, sk, sz):
    row = tl.program_id(0)
    slot = tl.load(RingSlots + row)
    if slot >= 0:
        dim = tl.arange(0, 256)
        tl.store(Ring + slot * 512 + dim, tl.load(K + row * sk + dim))
        tl.store(Ring + slot * 512 + 256 + dim, tl.load(Z + row * sz + dim))


def update_csa(key, z, metadata, rows, mean, ring):
    """Summarize all newly closed regions before any ring row can be reused.

    Core retains at least 7 + num_speculative_tokens rows, including tentative
    drafts. The causal selector cannot see a rejected summary until the new
    eighth row has overwritten it. This order works for ordinary decode,
    multi-token verification, mixed batches and chunked prefill.
    """
    n = rows.shape[0]
    rm = ring.metadata()
    if (mean.shape[-1] != 256 or mean.dtype != torch.uint8
            or key.shape[0] < n or min(rm.base.numel(), rm.slot_mapping.numel()) < n
            or mean.stride()[1:] != (256, 1)
            or key.stride(-1) != 1 or z.stride(-1) != 1
            or key.shape[1:] != (1, 256) or key.shape != z.shape):
        raise ValueError("Invalid Step5 summary geometry")
    _summarize[(n,)](
        key, z, metadata.query_start_loc, metadata.slot_mapping, rows, rm.base,
        ring.rows, mean, key.stride(0), z.stride(0), mean.stride(0),
        ring.capacity, mean.shape[1] * 8, enable_fp_fusion=False,
    )
    _write_ring[(n,)](key, z, rm.slot_mapping, ring.rows, key.stride(0), z.stride(0))


@triton.jit
def _summary_scores(
    Q, Weights, Mean, Table, Rows, Scores, sq0, sq1, sq2,
    sw0, sw1, sw2, sm, st, width, prescale,
    REGIONS: tl.constexpr, HEADS: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    index = tl.program_id(2) * 16 + tl.arange(0, 16)
    req = tl.load(Rows + 2 * row)
    pos = tl.load(Rows + 2 * row + 1)
    valid = (index < width) & (index < pos // 8)
    page = tl.load(Table + req * st + index // REGIONS, valid, other=0).to(tl.int64)
    valid = valid & (page > 0)
    dim = tl.arange(0, 256)
    offset = page * sm + (index % REGIONS) * 256
    raw = tl.load(Mean + offset[:, None] + dim[None, :], valid[:, None], 0)
    k = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    score = tl.zeros((16,), tl.float32)
    for h in tl.static_range(HEADS):
        # The checkpoint stores a signed projection per indexer head. ReLU
        # must be applied to each head's dot before the weighted reduction.
        q = tl.load(Q + row * sq0 + group * sq1 + h * sq2 + dim)
        q = q.to(tl.float8e4nv).to(tl.float32)
        w = tl.load(Weights + row * sw0 + group * sw1 + h * sw2).to(tl.float32)
        score += tl.maximum(tl.sum(k * q[None, :], 1), 0.) * (w * prescale)
    target = (row * tl.num_programs(1) + group) * width
    tl.store(Scores + target + index, tl.where(valid, score, -float('inf')), index < width)


def select_regions(query, weights, mean, table, rows, width, topk):
    """Return logical history region IDs, breaking score ties by earliest ID."""
    n, groups, heads, dim = query.shape
    if (dim != 256 or query.stride(-1) != 1 or weights.shape != query.shape[:3]
            or table.stride(-1) != 1):
        raise ValueError("Invalid Step5 sparse query or weight shape")
    if width <= topk:
        return None
    scores = torch.empty((n, groups, width), device=query.device, dtype=torch.float32)
    _summary_scores[(n, groups, triton.cdiv(width, 16))](
        query, weights, mean, table, rows, scores, *query.stride()[:3],
        *weights.stride(), mean.stride(0), table.stride(0), width, heads ** -0.5,
        mean.shape[1], heads,
    )
    # Ties at zero are common. An unstable topk would change which history
    # the query can see. Restore chronological order after selecting the set.
    ids = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :topk]
    return ids.to(torch.int32).sort(dim=-1).values.contiguous()


class Step5DSAAttentionImpl(Step5SplitKVFlashAttentionImpl):
    is_sparse = True

    def __init__(
        self, *args, sparse_config, max_model_len, max_num_seqs=None,
        num_speculative_tokens=0, **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if (self.sliding_window or sparse_config.region_block_size != 8
                or sparse_config.proxy_dim != 256 or sparse_config.topk < 1
                or sparse_config.sparse_indexer_num_k_heads != 1):
            raise ValueError("Step5 DSA expects 8-token regions with one 256-wide proxy")
        self.sparse_topk = sparse_config.topk
        self.num_speculative_tokens = num_speculative_tokens
        self.indexer_heads = (
            sparse_config.sparse_indexer_num_heads // sparse_config.index_tp_size
        )
        self.max_num_regions = (max_model_len + 7) // 8
        # Bound sorting scratch even during long prefill. Capture uses the
        # maximum width so changing committed lengths never changes the graph.
        self.chunk_size = max(1, min(1024, (1 << 22) // (
            self.max_num_regions * self.num_kv_heads
        )))
        self.summary_cache = None
        self.csa_ring = None

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output=None,
        output_scale=None, output_block_scale=None, dsa_proxy_query=None,
        dsa_proxy_key=None, dsa_proxy_weights=None, dsa_proxy_z=None,
        dsa_summary_updated=False, defer_inactive_clear=False, dsa_gate=None,
    ):
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Step5 output quantization is unsupported")
        if output is None:
            output = torch.empty_like(query)
        n = attn_metadata.num_actual_tokens if attn_metadata is not None else 0
        output[n:].zero_()
        if not n:
            return output
        if (dsa_proxy_query.shape[1:] != (self.num_kv_heads, self.indexer_heads, 256)
                or dsa_proxy_query.shape[0] < n):
            raise ValueError("Step5 DSA indexer heads do not match KV partition")
        rows = token_rows(attn_metadata, n)
        mean = self.summary_cache.mean
        if not dsa_summary_updated:
            update_csa(
                dsa_proxy_key, dsa_proxy_z, attn_metadata, rows, mean, self.csa_ring
            )
        table = attn_metadata.block_table
        width = min(self.max_num_regions, table.shape[1] * mean.shape[1])
        for begin in range(0, n, self.chunk_size):
            span = slice(begin, min(n, begin + self.chunk_size))
            ids = select_regions(
                dsa_proxy_query[span], dsa_proxy_weights[span], mean, table,
                rows[span], width, self.sparse_topk,
            )
            paged_attention(
                layer, query[span], kv_cache, output[span], table, rows[span],
                self.scale, topk=self.sparse_topk, selected=ids,
                gate=dsa_gate[span] if dsa_gate is not None else None,
            )
        return output


class Step5DSAAttentionBackend(Step5SplitKVFlashAttentionBackend):
    @staticmethod
    def get_name():
        return "STEP5_DSA"

    @staticmethod
    def get_impl_cls():
        return Step5DSAAttentionImpl

    @classmethod
    def is_sparse(cls):
        return True

    @classmethod
    def supports_sliding_window(cls):
        return False

    @classmethod
    def customize_spec(cls, spec):
        return replace(spec, block_stride_alignment=MultipleOf(8))
