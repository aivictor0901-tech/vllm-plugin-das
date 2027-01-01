# SPDX-License-Identifier: Apache-2.0
"""Step5 BF16 transport with HCU DeepEP HT (prefill) and LL (decode).

Keep the wire type identical for the INT4 layers and the BF16 tail. LL
receives a fixed-capacity slab per expert. Device counts control every read
and write, including on graph replay with a different routing distribution.
"""
import torch
import triton
import triton.language as tl
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager

from .step5_w4a8 import routed_experts

logger = init_logger(__name__)


@triton.jit
def _rows(X, Counts, Y, Scales, CAP: tl.constexpr, H: tl.constexpr,
          GATE: tl.constexpr, INT8: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    count = tl.load(Counts + expert)
    for t in range(tl.program_id(1), count, tl.num_programs(1)):
        row = expert * CAP + t
        col = tl.arange(0, BLOCK)
        if GATE:
            offset = row * (H * 2) + col
            gate = tl.load(X + offset, col < H, 0.).to(tl.float32)
            up = tl.load(X + offset + H, col < H, 0.).to(tl.float32)
            z = tl.minimum(gate * tl.sigmoid(gate), 7.) * tl.maximum(-7., tl.minimum(up, 7.))
            val = z.to(tl.bfloat16).to(tl.float32)
        else:
            val = tl.load(X + row * H + col, col < H, 0.).to(tl.float32)
        if INT8:
            scale = tl.max(tl.abs(val), axis=0) / 127.
            scale = tl.where(scale > 0., scale, 1.)
            tl.store(Scales + row, scale)
            q = tl.maximum(-127., tl.minimum(127., val / scale))
            base = tl.floor(q)
            # Round to nearest even, matching torch.round for both signs.
            up_round = (q - base > 0.5) | ((q - base == 0.5) & ((base.to(tl.int32) & 1) != 0))
            result = (base + up_round.to(tl.float32)).to(tl.int8)
            tl.store(Y + row * H + col, result, col < H)
        else:
            tl.store(Y + row * H + col, val, col < H)


@triton.jit
def _ll_mm(X, W, Counts, XS, WS, Y, CAP: tl.constexpr, K: tl.constexpr,
           N: tl.constexpr, INT4: tl.constexpr, BM: tl.constexpr,
           BN: tl.constexpr, BK: tl.constexpr):
    expert = tl.program_id(0)
    count = tl.load(Counts + expert)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    for start in range(tl.program_id(2) * BM, count, tl.num_programs(2) * BM):
        t = start + tl.arange(0, BM)
        rows = expert * CAP + t
        if INT4:
            acc = tl.zeros((BM, BN), tl.int32)
        else:
            acc = tl.zeros((BM, BN), tl.float32)
        for b in range(0, K // BK):
            k = b * BK + tl.arange(0, BK)
            a = tl.load(X + rows[:, None] * K + k[None, :], t[:, None] < count, 0)
            if INT4:
                words = tl.load(W + (expert * N + n[:, None]) * (K // 8) + k[None, :] // 8)
                w = (((words >> (k[None, :] % 8 * 4)) & 15) - 8).to(tl.int8)
                acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
            else:
                w = tl.load(W + (expert * N + n[:, None]) * K + k[None, :])
                acc = tl.dot(a, tl.trans(w), acc)
        out = acc.to(tl.float32)
        if INT4:
            xs = tl.load(XS + rows, t < count, 0.)
            ws = tl.load(WS + expert * N + n)
            out = out * xs[:, None] * ws[None, :]
        tl.store(Y + rows[:, None] * N + n[None, :], out, t[:, None] < count)


def batched_project(x, counts, w, scale, gate, *, deepgemm_hint=None):
    e, cap, h = x.shape
    h = h // 2 if gate else h
    n = w.shape[1] if deepgemm_hint is None else scale.shape[1]
    packed = scale is not None
    xs = torch.empty((e, cap), device=x.device, dtype=torch.float32) if packed else None
    if packed or gate:
        a = torch.empty((e, cap, h), device=x.device, dtype=torch.int8 if packed else x.dtype)
        _rows[(e, 32)](x, counts, a, xs, cap, h, gate, packed, triton.next_power_of_2(h))
    else:
        a = x
    y = x.new_empty((e, cap, n))
    if deepgemm_hint is not None:
        from .step5_deepgemm import masked_project
        masked_project(a, xs, w, scale, y, counts, deepgemm_hint)
        return y
    _ll_mm[(e, n // 64, 4)](a, w, counts, xs, scale, y, cap, h, n, packed, 16, 64, 64)
    return y


class Step5DeepEP:
    """Own dispatch and combine so Core only reduces the separate shared MLP."""
    is_monolithic = False
    can_overlap_shared_experts = False
    consumes_expert_mask = False

    deepgemm_weights = None

    def __init__(self, moe, packed_layer=None):
        manager = get_ep_all2all_manager()
        self.ll = moe.use_deepep_ll_kernels
        self.capacity = moe.max_num_tokens
        self.num_experts = moe.num_experts
        if self.num_experts != manager.world_size * moe.num_local_experts:
            raise ValueError("Step5 DeepEP requires an even partition of experts")
        opts = dict(max_num_tokens_per_dp_rank=self.capacity,
                    token_hidden_size=moe.hidden_dim, num_ep_ranks=manager.world_size,
                    num_global_experts=self.num_experts,
                    num_local_experts=moe.num_local_experts) if self.ll else {}
        self.buffer = manager.get_handle(opts)
        if packed_layer is not None:
            from .step5_deepgemm import pack_weights
            self.deepgemm_weights = pack_weights(packed_layer, self.ll)
        logger.info_once("Step5 DeepEP %s EP=%d max_tokens=%d BF16 transport",
                         moe.moe_parallel_config.all2all_backend, manager.world_size, self.capacity)

    @property
    def fused_experts(self):
        # RoutedExperts.expert_map asks the kernel which map format it consumes.
        return self

    @property
    def prepare_finalize(self):
        return self

    def topk_indices_dtype(self):
        return torch.int64

    def output_is_reduced(self):
        return True

    def __call__(self, x, weights, ids, w13, w2, s13, s2):
        ids = ids.to(torch.int64).contiguous()
        weights = weights.float().contiguous()
        x = x.contiguous()
        buf = self.buffer
        if self.ll:
            if x.shape[0] > self.capacity:
                raise ValueError("Step5 DeepEP LL dispatch capacity exceeded")
            # No computation overlaps transport here. Issue the native combined
            # send/receive operation so replay cannot split those phases.
            rx, counts, handle, _, _ = buf.low_latency_dispatch(
                x, ids, weights, self.capacity, self.num_experts,
                quant_type=0, async_finish=False, return_recv_hook=False)
            hint = None
            if self.deepgemm_weights is not None:
                from ..moe.ct_w4a8_hints import expected_m
                w13, w2, s13, s2 = self.deepgemm_weights
                hint = expected_m(x.shape[0], self.num_experts // rx.shape[0],
                                  ids.shape[1], self.num_experts, rx.shape[1])
            gate_up = batched_project(rx, counts, w13, s13, False, deepgemm_hint=hint)
            down = batched_project(gate_up, counts, w2, s2, True, deepgemm_hint=hint)
            result, _, _ = buf.low_latency_combine(
                down, ids, weights, handle, async_finish=False, return_recv_hook=False)
            return result
        per_rank, per_rdma, per_expert, mask, _ = buf.get_dispatch_layout(
            topk_idx=ids, num_experts=self.num_experts, async_finish=False)
        rx, local_ids, local_weights, counts, handle, _ = buf.dispatch(
            x=x, num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_rdma,
            num_tokens_per_expert=per_expert, is_token_in_rank=mask,
            topk_idx=ids, topk_weights=weights, async_finish=False)
        # HT returns local expert indices. Weight once before the sum-only combine.
        if self.deepgemm_weights is not None:
            from .step5_deepgemm import contiguous_experts
            y = contiguous_experts(rx, local_ids, local_weights, counts, *self.deepgemm_weights)
        else:
            y = routed_experts(rx, local_weights, local_ids, None, w13, w2, s13, s2)
        return buf.combine(x=y, handle=handle, async_finish=False)[0]
