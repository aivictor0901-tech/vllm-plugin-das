# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU-owned INT8 linear implementation backed by W8A8 hipBLASLt."""

from __future__ import annotations

import os
import torch

# Register before Dynamo traces the first model forward.
from .small_m_attention_projection import projection_gemm_op
_SMALL_M_ATTN_PROJECTION_OP = projection_gemm_op()

_HUMMING_PACKED_CACHE = {}

def _humming_pack_weight(weight):
    key = (weight.data_ptr(), tuple(weight.shape), weight.dtype, weight.device)
    packed = _HUMMING_PACKED_CACHE.get(key)
    if packed is None:
        from humming.ops.hip_w8a8 import pack_w8a8_n32
        packed = pack_w8a8_n32(weight.contiguous())
        _HUMMING_PACKED_CACHE[key] = packed
    return packed


class HcuInt8LinearError(RuntimeError):
    """The explicitly enabled HCU INT8 kernel cannot execute safely."""


# Only the TP1 prefill projections with an audited Humming consumer.
_STEP5_DENSE_N32 = frozenset({
    (14080, 4096), (14336, 4096), (18688, 4096), (20480, 4096),
    (3072, 4096), (4096, 1536), (4096, 12288),
    (27648, 4096), (4096, 13824),
})


def _step5_pack_dense_owner(weight, scale):
    """Reorder a whole INT8 allocation once. The 5D INT32 view tags its layout."""
    from humming.ops.hip_w8a8 import pack_w8a8_n32

    if (weight.dtype != torch.int8 or tuple(weight.shape) not in _STEP5_DENSE_N32
            or not weight.is_cuda or not weight.is_contiguous()
            or weight.storage_offset() or weight.untyped_storage().nbytes() != weight.numel()
            or scale.dtype != torch.float32 or scale.device != weight.device
            or scale.numel() != weight.shape[0]):
        raise HcuInt8LinearError("Invalid Step5 dense N32 owner")
    n, k = weight.shape
    panel = weight.detach().view(torch.int32).view(k // 64, n // 32, 2, 64, 4)
    # The source and destination of the HIP pack must not alias.
    tmp = pack_w8a8_n32(weight.detach())
    if tmp.shape != panel.shape or tmp.dtype != panel.dtype:
        raise HcuInt8LinearError("Unexpected Humming dense N32 layout")
    panel.copy_(tmp)
    return panel



def _validate_quantized_input(input, x_q, x_scale):
    if x_q.shape != input.shape or x_scale.shape != (*input.shape[:-1], 1):
        raise HcuInt8LinearError(
            "HCU W8A8 quantized input/scale shapes do not match the activation"
        )
    if x_q.dtype is not torch.int8 or x_scale.dtype is not torch.float32:
        raise HcuInt8LinearError(
            "HCU W8A8 requires an int8 activation and float32 per-token scale"
        )
    if x_q.device != input.device or x_scale.device != input.device:
        raise HcuInt8LinearError("HCU W8A8 inputs, weights and scales must share a device")


def weight8bit_nt_kpack2_marlin2(
    weight: torch.Tensor,
    k_tile: int = 16,
    k_tile1: int = 4,
    n_tile: int = 16,
) -> torch.Tensor:
    """Convert rank-2/3 INT8 weights to the audited Marlin2 layout."""

    if weight.element_size() != 1:
        raise ValueError("weight8bit_nt_kpack2_marlin2 requires an 8-bit tensor")
    if any(
        not isinstance(value, int) or value <= 0
        for value in (k_tile, k_tile1, n_tile)
    ):
        raise ValueError("k_tile, k_tile1, and n_tile must be positive integers")
    if n_tile != k_tile:
        raise ValueError("the audited Marlin2 layout requires n_tile == k_tile")
    if weight.dim() not in (2, 3):
        raise ValueError("weight8bit_nt_kpack2_marlin2 supports rank 2 or 3")

    size_n, size_k = weight.shape[-2:]
    if size_n % n_tile != 0 or size_k % (k_tile * k_tile1) != 0:
        raise ValueError(
            "weight dimensions must be divisible by n_tile and k_tile * k_tile1"
        )
    if weight.dim() == 2:
        packed = weight.reshape(
            size_n // n_tile,
            n_tile,
            size_k // (k_tile * k_tile1),
            k_tile1,
            k_tile,
        )
        packed = packed.permute(2, 0, 3, 1, 4).contiguous()
        return packed.reshape(size_n // k_tile, size_k * k_tile)

    experts = weight.shape[0]
    packed = weight.reshape(
        experts,
        size_n // n_tile,
        n_tile,
        size_k // (k_tile * k_tile1),
        k_tile1,
        k_tile,
    )
    packed = packed.permute(0, 3, 1, 4, 2, 5).contiguous()
    return packed.reshape(experts, size_n // k_tile, size_k * k_tile)


def apply_int8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    params_dtype: torch.dtype,
    input_scale: torch.Tensor | None = None,
    input_zero_point: torch.Tensor | None = None,
    azp_adj: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    x_and_scale_quanted: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply symmetric W8A8 linear and preserve arbitrary token dimensions."""

    del input_scale  # Dynamic and fused paths supply their actual per-token scale.
    if input_zero_point is not None or azp_adj is not None:
        raise HcuInt8LinearError(
            "HCU hipBLASLt W8A8 linear supports symmetric activations only; "
            "input_zero_point/azp_adj must be None"
        )
    packed = weight.ndim == 5 and weight.dtype == torch.int32
    if input.ndim < 2 or (not packed and weight.ndim != 2):
        raise HcuInt8LinearError(
            f"HCU W8A8 linear expects input rank >=2 and weight rank 2, got "
            f"{input.ndim} and {weight.ndim}"
        )

    # Validate storage and geometry before any activation quantization. Empty
    # token owners in DeepEP must still reject malformed checkpoint metadata,
    # but must not launch a quantizer or a zero-M hipBLASLt GEMM.
    if packed:
        n, k = weight.shape[1] * 32, weight.shape[0] * 64
        if (weight.shape[2:] != (2, 64, 4) or (n, k) not in _STEP5_DENSE_N32
                or not weight.is_contiguous()):
            raise HcuInt8LinearError("Invalid packed Step5 dense N32 weight")
    else:
        n, k = weight.shape
    if k <= 0 or input.shape[-1] != k:
        raise HcuInt8LinearError(
            "HCU W8A8 quantized input/scale shapes: "
            f"K mismatch, activation K={input.shape[-1]}, weight K={k}"
        )
    if (not packed and weight.dtype is not torch.int8) or weight_scale.dtype is not torch.float32:
        raise HcuInt8LinearError(
            "HCU W8A8 requires int8 weights and float32 weight scales"
        )
    if weight_scale.numel() != n:
        raise HcuInt8LinearError("HCU W8A8 requires one weight scale per output channel")
    if weight.device != input.device or weight_scale.device != input.device:
        raise HcuInt8LinearError("HCU W8A8 inputs, weights and scales must share a device")
    m = input.numel() // k
    out_dtype = (
        params_dtype
        if params_dtype in (torch.bfloat16, torch.float16)
        else torch.bfloat16
    )
    if bias is not None and bias.dtype is not out_dtype:
        raise HcuInt8LinearError(
            f"HCU W8A8 bias dtype {bias.dtype} does not match output {out_dtype}"
        )

    # An explicit prequantized pair is a data contract, not a producer feature
    # flag. In particular QKV/gate may share it without RMS/SILU fusion being
    # enabled. Never silently discard it and quantize the same input again.
    if x_and_scale_quanted is not None:
        if (
            not isinstance(x_and_scale_quanted, tuple)
            or len(x_and_scale_quanted) != 2
            or not all(isinstance(item, torch.Tensor) for item in x_and_scale_quanted)
        ):
            raise HcuInt8LinearError(
                "fused HCU W8A8 input must be a (quantized_tensor, scale) tuple"
            )
        x_q, x_scale = x_and_scale_quanted
        _validate_quantized_input(input, x_q, x_scale)

    if m == 0:
        return input.new_empty((*input.shape[:-1], n), dtype=out_dtype)

    if x_and_scale_quanted is None:
        try:
            from lightop.quant import per_token_quant_int8
        except (ImportError, AttributeError) as exc:
            raise HcuInt8LinearError(
                "HCU W8A8 linear requires lightop.quant.per_token_quant_int8"
            ) from exc
        x_q, x_scale = per_token_quant_int8(input)
        _validate_quantized_input(input, x_q, x_scale)

    try:
        from humming.ops.hip_w8a8 import hip_w8a8_gemm
    except (ImportError, AttributeError) as exc:
        raise HcuInt8LinearError("Humming W8A8 GEMM is unavailable") from exc

    x_q_2d = x_q.reshape(m, k).contiguous()
    x_scale_2d = x_scale.reshape(m, 1).contiguous()
    weight = weight.contiguous()
    weight_scale = weight_scale.reshape(n, 1).contiguous()
    try:
        if packed:
            gemm_weight = weight
            gemm_format = "mmac_n32"
        elif (n, k) in ((14336, 4096), (14080, 4096), (3072, 4096), (4096, 1536)):
            gemm_weight = _humming_pack_weight(weight)
            gemm_format = "mmac_n32"
        else:
            gemm_weight = weight
            gemm_format = "raw"
        output = hip_w8a8_gemm(
            x_q_2d, gemm_weight, x_scale_2d, weight_scale,
            gemm_type="dense", output_dtype=out_dtype, weight_format=gemm_format)
    except Exception as exc:
        raise HcuInt8LinearError(
            f"Humming W8A8 GEMM failed for M={m}, N={n}, K={k}, weight_shape={tuple(weight.shape)}, weight_dtype={weight.dtype}"
        ) from exc
    if output.shape != (m, n):
        raise HcuInt8LinearError("Humming W8A8 GEMM returned an invalid shape")
    if bias is not None:
        output = output + bias
    return output.view(*input.shape[:-1], n)


__all__ = [
    "HcuInt8LinearError",
    "apply_int8_linear",
    "weight8bit_nt_kpack2_marlin2",
]
