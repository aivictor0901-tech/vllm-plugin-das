# SPDX-License-Identifier: Apache-2.0
"""BF16 routed experts for the unquantized layers in the Step5 CT checkpoint."""

import torch

from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts


class Step5BF16Experts(TritonExperts):
    """Keep vLLM's AgRs prepare/finalize, weight layout and shared experts.

    This DTK build exposes _moe_C alignment and reduction ops that leave their
    output tensors untouched. Let BoltOps handle both along with the GEMMs.
    """

    def workspace_shapes(
        self, M, N, K, topk, global_num_experts, local_num_experts,
        expert_tokens_meta, activation,
    ):
        # BoltOps owns its intermediate storage. Only the output is needed here.
        return (0,), (0,), (M, K)

    def apply(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
        workspace2, expert_tokens_meta, apply_router_weight_on_input,
    ):
        from boltops.fused_moe import fused_experts

        if hidden_states.shape[0] == 0:
            return
        act = getattr(activation, "value", activation)
        if act not in ("silu", "swiglustep") or apply_router_weight_on_input:
            raise ValueError("Step5 BF16 requires gated SiLU and output routing weights")
        if w1.dtype != hidden_states.dtype or w2.dtype != hidden_states.dtype:
            raise ValueError("Step5 BF16 expert and activation dtypes must match")
        result = fused_experts(
            hidden_states.contiguous(), w1, w2,
            topk_weights.to(torch.float32).contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            inplace=False, activation=act, is_gated=True,
            expert_map=expert_map, global_num_experts=global_num_experts,
            output_dtype=hidden_states.dtype, routed_scaling_factor=1.0,
            gemm1_limit=7.0 if act == "swiglustep" else None,
        )
        output.copy_(result)


def select_step5_bf16_experts(method):
    # AITER, monolithic kernels and other backends have different layouts.
    if getattr(method, "experts_cls", None) is TritonExperts:
        method.experts_cls = Step5BF16Experts
    return method
