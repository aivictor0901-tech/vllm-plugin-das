# SPDX-License-Identifier: Apache-2.0
"""Step5 model-local compressed-tensors methods for vLLM 0.33."""

from __future__ import annotations

from copy import deepcopy

import torch
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    triton_scaled_mm,
)
from vllm.model_executor.parameter import ChannelQuantScaleParameter, ModelWeightParameter

from ..models.step5.weight_loader import finish_expert_load
from .ct_w4a8_schema import schema_matches
from .step5_w4a8 import quantize_token, routed_experts


class _ChannelInt8:
    """Use Core's linear loading and Triton scaled MM, including for the heads."""

    def create_weights(
        self, layer, output_partition_sizes, input_size_per_partition, weight_loader, **kwargs
    ):
        n = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes
        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.empty(n, input_size_per_partition, dtype=torch.int8),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )
        layer.register_parameter(
            "weight_scale",
            ChannelQuantScaleParameter(
                data=torch.empty(n, 1, dtype=torch.float32),
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )

    def process_weights_after_loading(self, layer):
        pass  # The checkpoint is already [out_features, in_features].

    def apply_weights(self, layer, x, bias=None):
        shape = (*x.shape[:-1], layer.weight.shape[0])
        if x.numel() == 0:
            return x.new_empty(shape)
        q, scales = quantize_token(x.reshape(-1, x.shape[-1]).contiguous())
        return triton_scaled_mm(
            q, layer.weight.t(), scales, layer.weight_scale, x.dtype,
            bias=bias, use_td=False,
        ).view(shape)


class _Step5Experts(FusedMoEMethodBase):
    def __init__(self, layer, packed):
        super().__init__(layer.moe_config)
        self.packed = packed
        self.use_deepep = self.moe.use_deepep_ht_kernels or self.moe.use_deepep_ll_kernels
        self.uses_deepgemm = packed and self.moe.moe_backend == "deep_gemm"
        if self.moe.tp_size != 1 or (
            self.moe.dp_size > 1 and not (self.use_deepep or self.moe.use_ag_rs_all2all_kernels)
        ):
            raise ValueError("Step5 experts require EP and AG/RS or DeepEP")
        if packed and self.moe.moe_backend not in ("auto", "triton", "deep_gemm"):
            raise ValueError(f"Unsupported Step5 W4A8 MoE backend: {self.moe.moe_backend}")
        if self.uses_deepgemm and not self.use_deepep:
            raise ValueError("Step5 W4A8 --moe-backend deep_gemm requires DeepEP HT or LL")
        if (layer.activation.value != "swiglustep"
                or layer.swiglu_limit not in (None, 7.0)
                or layer.apply_router_weight_on_input
                or self.moe.has_bias):
            raise ValueError("Step5 experts require bias-free SWIGLUSTEP with limit 7")

    def maybe_roundup_sizes(
        self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
    ):
        if hidden_size % 64 or intermediate_size_per_partition % 64:
            raise ValueError("Step5 expert dimensions must be divisible by 64")
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self, layer, num_experts, hidden_size, intermediate_size_per_partition,
        params_dtype, **extra_weight_attrs,
    ):
        # split_expert_weights streams individual experts into these tensors
        # according to the owning rank's Core expert_map.
        if params_dtype != torch.bfloat16:
            raise ValueError("Step5 experts require BF16 activations")
        h, i = hidden_size, intermediate_size_per_partition

        def register(name, n, k, dtype):
            data = torch.empty(num_experts, n, k, dtype=dtype)
            layer.register_parameter(name, torch.nn.Parameter(data, requires_grad=False))

        for projection, n, k in (("w13", 2 * i, h), ("w2", h, i)):
            if self.packed:
                register(projection + "_weight_packed", n, k // 8, torch.int32)
                register(projection + "_weight_scale", n, 1, torch.float32)
            else:
                register(projection + "_weight", n, k, params_dtype)

    def process_weights_after_loading(self, layer):
        finish_expert_load(layer)
        if self.use_deepep:
            if layer.expert_placement_strategy != "linear":
                raise ValueError("Step5 DeepEP requires linear expert placement")
            if self.moe_kernel is not None:
                if self.uses_deepgemm:
                    from .step5_deepgemm import check_packed_weights
                    check_packed_weights(layer)
                return
            from .step5_deepep import Step5DeepEP
            self.moe_kernel = Step5DeepEP(
                self.moe, packed_layer=layer if self.uses_deepgemm else None,
            )

    def get_fused_moe_quant_config(self, layer):
        # Core dispatches full-precision inputs before this method runs.
        return None

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if self.use_deepep:
            if self.moe_kernel is None:
                raise RuntimeError("Step5 DeepEP kernel is not ready")
            args = ((layer.w13_weight_packed, layer.w2_weight_packed,
                     layer.w13_weight_scale, layer.w2_weight_scale)
                    if self.packed else (layer.w13_weight, layer.w2_weight, None, None))
            return self.moe_kernel(x, topk_weights, topk_ids, *args)
        if self.packed:
            return routed_experts(
                x, topk_weights, topk_ids, layer.expert_map,
                layer.w13_weight_packed, layer.w2_weight_packed,
                layer.w13_weight_scale, layer.w2_weight_scale,
            )
        return routed_experts(
            x, topk_weights, topk_ids, layer.expert_map, layer.w13_weight, layer.w2_weight,
        )


def _checkpoint_name(prefix):
    return (
        prefix.removeprefix("language_model.")
        .replace(".mtp_block.", ".")
        .replace(".moe.share_expert.", ".share_expert.")
        .replace(".shared_head.head", ".transformer.shared_head.output")
    )


class _Step5CTConfig(CompressedTensorsConfig):
    def get_scheme_dict(self, layer, layer_name=None):
        name = _checkpoint_name(layer_name) if layer_name else None
        return super().get_scheme_dict(layer, name)

    def get_scheme(self, layer, layer_name=None):
        # Core's INT8 scheme selects a platform-specific kernel at create time.
        # Keep Core's CompressedTensorsLinearMethod and supply the HCU scheme.
        scheme = self.get_scheme_dict(layer, layer_name)
        if not scheme:
            return None
        w, a = scheme["weights"], scheme["input_activations"]
        if (a is None or not self._is_dynamic_token_w8a8(w, a)
                or w.type != "int" or a.type != "int" or not a.symmetric
                or w.strategy != "channel" or scheme.get("output_activations")):
            raise NotImplementedError(f"Unsupported Step5 dense quantization at {layer_name}")
        return _ChannelInt8()

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        base = prefix.removesuffix(".routed_experts")
        gate, up, down = (
            self.get_scheme_dict(layer, f"{base}.0.{proj}_proj")
            for proj in ("gate", "up", "down")
        )
        if gate != up or gate != down:
            raise ValueError(f"Inconsistent Step5 expert projections at {prefix}")
        if gate and not schema_matches(gate["weights"], gate["input_activations"]):
            raise ValueError(f"Unsupported Step5 expert quantization at {prefix}")
        return _Step5Experts(layer, packed=gate is not None)


def step5_quant_config(source):
    """Construct an isolated config using the original checkpoint targets."""
    if source is None or isinstance(source, _Step5CTConfig):
        return source
    if not isinstance(source, CompressedTensorsConfig) or not source.config:
        raise ValueError("Step5 requires a compressed-tensors checkpoint")
    if source.transform_config or source.kv_cache_scheme:
        raise ValueError("Unsupported Step5 transform or KV quantization")
    # The enclosing VL model may have remapped source.target_scheme_map.
    # Recreate the mapping from HF names without modifying the engine config.
    result = _Step5CTConfig.from_config(deepcopy(source.config))
    result.packed_modules_mapping = deepcopy(source.packed_modules_mapping)
    return result
