# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 compiled attention gate and dynamic INT8 input quantization.

The production Inductor gate computes sigmoid and multiplication in FP32, then
writes BF16 before LightOp quantizes the row. Keep that BF16 rounding boundary
inside the fused kernel. Eager PyTorch additionally rounds sigmoid to BF16 and
is a different reference; the model must retain its original eager path.

The gate and normalization producers preserve their BF16 rounding boundaries.
Their owners retain the native hipBLASLt projections and TP reduction.
"""
from __future__ import annotations

import os

import torch
from triton.language.extra import libdevice

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


ATTN_INT8_MAX_M = 1024
_PREFILL_GATE_INT8_MAX_M = 32768
_PREFILL_GATE_INT8 = os.environ.get("VLLM_HCU_STEP5_PREFILL_GATE_INT8", "0") == "1"
# opt21: let the fused Add+RMSNorm+INT8-quant producer serve prefill-sized rows.
# The decode limit stays ATTN_INT8_MAX_M; this only widens the LightOp guard.
_PREFILL_NORM_INT8_MAX_M = 32768
_PREFILL_NORM_INT8 = os.environ.get("VLLM_HCU_STEP5_PREFILL_NORM_INT8", "0") == "1"
# The engine filters arbitrary VLLM_*/HCU_* vars from spawned workers, so the
# runtime flag is also accepted from a marker file (same convention as placement).
if not _PREFILL_NORM_INT8:
    try:
        with open("/public/home/public_user/xusi/Step5/step5_opt/prefill_norm_int8.on") as _norm8_f:
            _PREFILL_NORM_INT8 = _norm8_f.read().strip() == "1"
    except OSError:
        pass


@triton.jit
def _gate_quant_int8_kernel(
    x_ptr, gate_ptr, xq_ptr, xs_ptr,
    stride_gt,
    NH: tl.constexpr, D: tl.constexpr, B: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    width: tl.constexpr = NH * D
    # The 1536, 3072 and 12288 widths have three power-of-two segments. Match
    # LightOp's reduction and division order, including the 1e-10 amax floor.
    x0 = tl.load(x_ptr + row * width + col).to(tl.float32)
    x1 = tl.load(x_ptr + row * width + B + col).to(tl.float32)
    x2 = tl.load(x_ptr + row * width + 2 * B + col).to(tl.float32)
    g0 = tl.load(gate_ptr + row * stride_gt + col // D).to(tl.float32)
    g1 = tl.load(gate_ptr + row * stride_gt + (B + col) // D).to(tl.float32)
    g2 = tl.load(gate_ptr + row * stride_gt + (2 * B + col) // D).to(tl.float32)
    y0 = (x0 * tl.sigmoid(g0)).to(tl.bfloat16).to(tl.float32)
    y1 = (x1 * tl.sigmoid(g1)).to(tl.bfloat16).to(tl.float32)
    y2 = (x2 * tl.sigmoid(g2)).to(tl.bfloat16).to(tl.float32)
    am = tl.maximum(tl.maximum(tl.abs(y0), tl.abs(y1)), tl.abs(y2))
    amax = tl.maximum(tl.max(am, 0), 1e-10)
    inv = 127 / amax
    tl.store(xq_ptr + row * width + col, libdevice.nearbyint(y0 * inv).to(tl.int8))
    tl.store(xq_ptr + row * width + B + col, libdevice.nearbyint(y1 * inv).to(tl.int8))
    tl.store(xq_ptr + row * width + 2 * B + col, libdevice.nearbyint(y2 * inv).to(tl.int8))
    tl.store(xs_ptr + row, amax / 127)


def usable_gate_quant_int8(x: torch.Tensor, gate: torch.Tensor) -> bool:
    """Select the supported BF16 attention shards and token counts."""
    if not (
        x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and gate.ndim == 2 and gate.dtype == torch.bfloat16
        and gate.shape[0] == x.shape[0] and gate.shape[1] in (8, 16, 64)
        and x.shape[1] == gate.shape[1] * 192
        and gate.stride(1) == 1 and gate.stride(0) >= gate.shape[1]
        and gate.device == x.device
    ):
        return False
    if 0 <= x.shape[0] <= ATTN_INT8_MAX_M:
        return True
    return (
        _PREFILL_GATE_INT8 and gate.shape[1] == 64
        and ATTN_INT8_MAX_M < x.shape[0] <= _PREFILL_GATE_INT8_MAX_M
    )


def _gate_quant_int8(x: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xq = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    xs = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    if x.shape[0] != 0:
        _gate_quant_int8_kernel[(x.shape[0],)](
            x, gate, xq, xs, gate.stride(0),
            NH=gate.shape[1], D=192, B=x.shape[1] // 3,
            num_warps=4 if x.shape[0] > ATTN_INT8_MAX_M else 2, num_stages=1,
        )
    return xq, xs


def _gate_quant_int8_fake(x: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(x.shape, dtype=torch.int8, device=x.device),
        torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
    )


direct_register_custom_op(
    op_name="step5_attention_gate_quant_int8", op_func=_gate_quant_int8,
    mutates_args=[], fake_impl=_gate_quant_int8_fake,
)


def gate_quant_int8(x: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match the compiled BF16 gate followed by LightOp per-token INT8 quant.

    Unsupported owners must use their ordinary path rather than silently
    changing precision, shape or quantization scheme. The model additionally
    guards the symmetric dynamic INT8 o_proj provider and compiled execution.
    """
    if not usable_gate_quant_int8(x, gate):
        raise ValueError("unsupported Step5 attention INT8 gate dtype, layout or dimensions")
    return torch.ops.vllm.step5_attention_gate_quant_int8(x, gate)



def usable_norm_quant_int8(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Metadata guard for the FP32 Step5 residual and Gemma weight."""
    return (
        x.is_cuda and x.ndim == 2 and x.dtype == torch.float32
        and x.is_contiguous() and x.shape[1] == 4096
        and 0 <= x.shape[0] <= (
            _PREFILL_NORM_INT8_MAX_M if _PREFILL_NORM_INT8 else ATTN_INT8_MAX_M
        )
        and weight.is_cuda and weight.dtype == torch.float32
        and weight.ndim == 1 and weight.numel() == x.shape[1]
        and weight.is_contiguous() and weight.device == x.device
        # Dynamo cannot trace storage_offset() as a scalar graph output.
        # The native entry validates alignment during compiled execution.
        and (
            torch.compiler.is_compiling()
            or (x.storage_offset() % 8 == 0 and weight.storage_offset() % 8 == 0)
        )
    )


def _norm_quant_int8(
    x: torch.Tensor, weight: torch.Tensor, epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return _norm_quant_int8_fake(x, weight, epsilon)
    try:
        from lightop.norm import gemma_rms_norm_per_token_int8_quant
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "Step5 fused Norm+INT8 requires "
            "lightop.norm.gemma_rms_norm_per_token_int8_quant"
        ) from exc
    normalized, quantized, scale, _ = gemma_rms_norm_per_token_int8_quant(
        x, weight, epsilon,
    )
    return normalized, quantized, scale


def _norm_quant_int8_fake(
    x: torch.Tensor, weight: torch.Tensor, epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(x.shape, dtype=torch.bfloat16, device=x.device),
        torch.empty(x.shape, dtype=torch.int8, device=x.device),
        torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
    )


direct_register_custom_op(
    op_name="step5_attention_norm_quant_int8", op_func=_norm_quant_int8,
    mutates_args=[], fake_impl=_norm_quant_int8_fake,
)


def norm_quant_int8(
    x: torch.Tensor, weight: torch.Tensor, epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return BF16 norm and its single INT8 quantization for the BLAS consumer.

    The LightOp producer retains the Gemma FP32 computation and BF16 rounding
    before calculating INT8 bytes and FP32 per-token scales. The FP32 residual
    remains owned by the caller and is not modified.
    """
    if not usable_norm_quant_int8(x, weight):
        raise ValueError("unsupported Step5 fused Norm+INT8 dtype, layout or dimensions")
    return torch.ops.vllm.step5_attention_norm_quant_int8(x, weight, epsilon)


def usable_add_norm_quant_int8(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
) -> bool:
    return (
        usable_norm_quant_int8(residual, weight)
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.shape == residual.shape and x.device == residual.device
        and x.is_contiguous()
        and (torch.compiler.is_compiling() or x.storage_offset() % 8 == 0)
    )


def _add_norm_quant_int8(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from lightop.norm import gemma_rms_norm_per_token_int8_quant

    return gemma_rms_norm_per_token_int8_quant(x, weight, epsilon, residual)


def _add_norm_quant_int8_fake(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (*_norm_quant_int8_fake(x, weight, epsilon),
            torch.empty(x.shape, dtype=torch.float32, device=x.device))


direct_register_custom_op(
    op_name="step5_add_norm_quant_int8", op_func=_add_norm_quant_int8,
    mutates_args=[], fake_impl=_add_norm_quant_int8_fake,
)


def add_norm_quant_int8(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return BF16 norm, INT8/scale and a fresh, unrounded FP32 residual sum."""
    if not usable_add_norm_quant_int8(x, residual, weight):
        raise ValueError("unsupported Step5 residual Add+Norm+INT8 inputs")
    return torch.ops.vllm.step5_add_norm_quant_int8(x, residual, weight, epsilon)


__all__ = [
    "ATTN_INT8_MAX_M", "gate_quant_int8", "usable_gate_quant_int8",
    "norm_quant_int8", "usable_norm_quant_int8",
    "add_norm_quant_int8", "usable_add_norm_quant_int8",
]
