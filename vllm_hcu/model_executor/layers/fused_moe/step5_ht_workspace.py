# SPDX-License-Identifier: Apache-2.0
"""Bound Step5 EP8 scratch without splitting dispatch or combine."""
import os

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.hcu.step5_deepep")


def token_limit(cap: int) -> int:
    # A token can visit eight local experts. Each of the 44 physical
    # experts needs at most 255 padding rows, rounded up to a whole tile.
    if cap < 44 * 256 + 256 or cap % 256:
        raise ValueError("HCU_STEP5_EP8_WORKSPACE_ROWS must be a multiple of 256 >= 11520")
    return (cap - 44 * 256) // 8


def ep8_workspace_rows(max_tokens: int) -> int:
    override = os.getenv("HCU_STEP5_EP8_WORKSPACE_ROWS")
    if override:
        cap = int(override)
        if cap:
            token_limit(cap)  # Validate before the first dispatch.
        return cap
    if (os.getenv("VLLM_HCU_STEP5_W4A8_PROFILE") != "prefill"
            or os.getenv("HCU_STEP5_BOUNDED_EP_WORKSPACE") != "1"):
        return 0
    # Top8 with 50% headroom for skew in the larger DBO microbatch.
    # Reserve at least one tile beyond expert padding and at most 2.25 GiB.
    rows = ((max_tokens + 1) // 2) * 8 * 3 // 2
    return min(196608, max(45 * 256, ((rows + 255) // 256) * 256))


def run_bounded_ht(experts, manager, x, scales, w1, w2, weights, ids, activation,
                   expert_map, meta, cap):
    limit = token_limit(cap)
    m, k = x.shape
    # Both Step5 HT adapters use one-byte inputs and BF16 GEMM output.
    # Size these views for the same cap during profiling and after lock.
    ws13, ws2 = manager.get_simultaneous(
        ((cap // 2, k), torch.bfloat16), ((cap, k), torch.bfloat16))
    out = getattr(meta, "_step5_private_out", None)
    if out is None:
        # Keep the result independent across chunks and DBO handoffs.
        out = torch.empty((m, k), device=x.device, dtype=torch.bfloat16)
    elif out.shape != (m, k) or out.dtype != torch.bfloat16 or out.device != x.device:
        raise RuntimeError("Unexpected Step5 private HT output layout")

    def apply(y, a, s, w, i, metadata):
        experts.apply(
            output=y, hidden_states=a, w1=w1, w2=w2, topk_weights=w,
            topk_ids=i, activation=activation, global_num_experts=352,
            expert_map=expert_map, a1q_scale=s, a2_scale=experts.a2_scale,
            workspace13=ws13, workspace2=ws2, expert_tokens_meta=metadata,
            apply_router_weight_on_input=False,
        )

    if meta._step5_ht_rows <= cap:
        # Preserve the private output object and the full dispatch handle.
        # Deferred W4A8 weighting can still run on the communication stream.
        logger.info_once("Step5 bounded HT: full dispatch fits, cap=%d", cap, scope="all")
        apply(out, x, scales, weights, ids, meta)
        return out

    from vllm.model_executor.layers.fused_moe.utils import count_expert_num_tokens

    logger.info_once("Step5 bounded HT: split by token, cap=%d, chunk=%d, dtype=%s",
                     cap, limit, x.dtype, scope="all")
    # Never pass the parent counts, inverse or push slot to a slice. Host
    # counts are absent so aligned_M uses the safe per-chunk upper bound.
    # Each token's Top8 stays intact. The finalizer still runs exactly once.
    routes = getattr(meta, "_step5_local_routes", None)
    for start in range(0, m, limit):
        part = slice(start, min(start + limit, m))
        i = ids[part]
        counts = count_expert_num_tokens(i, 44, expert_map)
        child = type(meta)(expert_num_tokens=counts, expert_num_tokens_cpu=None)
        child._hcu_deepep_ht_local_counts = True
        if routes is not None and routes[0] is ids:
            child._step5_local_routes = (i, routes[1][part])
        apply(out[part], x[part], scales[part], weights[part], i, child)
    return out
