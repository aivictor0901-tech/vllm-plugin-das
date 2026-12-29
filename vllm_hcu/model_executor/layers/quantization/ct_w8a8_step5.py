# SPDX-License-Identifier: Apache-2.0
"""Graph-safe symmetric W8A8 projections for the Step5 PD producer and consumer."""

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.scaled_mm.triton import (
    TritonInt8ScaledMMLinearKernel,
)
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger("vllm.step5.ct_w8a8_step5")


def _outputs(x, smooth=None):
    return (
        torch.empty_like(x, dtype=torch.int8),
        x.new_empty((x.shape[0], 1), dtype=torch.float32),
    )


def _quant(x: torch.Tensor, smooth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from lightop import op

    q, scales = _outputs(x, smooth)
    if x.shape[0]:
        if x.data_ptr() % 16:
            x = x.clone()
        op.per_token_dynamic_quant_int8(q, x, scales, smooth, False, -1.0)
    return q, scales


# Keep LightOp opaque to Dynamo. The adapter's eager quantizer delegates to
# _C.dynamic_scaled_int8_quant during tracing, which segfaults in HIP capture.
direct_register_custom_op(
    op_name="step5_pd_quant_int8", op_func=_quant,
    mutates_args=[], fake_impl=_outputs,
)


class Step5Int8LinearKernel(TritonInt8ScaledMMLinearKernel):
    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        # Upstream has transposed the weight into [K, N]. Use identity smoothing
        # and allocate its constant outside graph capture and the checkpoint.
        w, *_ = self._get_layer_params(layer)
        layer.register_buffer(
            "_step5_smooth", w.new_ones(w.shape[0], dtype=torch.float32),
            persistent=False,
        )

    def apply_weights(self, layer, x, bias=None):
        if x.ndim != 2 or x.dtype != torch.bfloat16:
            return super().apply_weights(layer, x, bias)
        w, scale, *_ = self._get_layer_params(layer)
        q, xs = torch.ops.vllm.step5_pd_quant_int8(x.contiguous(), layer._step5_smooth)
        return torch.ops.vllm.int8_scaled_mm_func(q, w, xs, scale, x.dtype, bias)


# The TP1 producer has K=12288 (attention output) and K=13824 (dense MLP).
# The adapter's generic LightOp kernel stops at 8192. Above that it falls back
# to _C.dynamic_scaled_int8_quant, which leaves q and scales unwritten on DTK.
_PRODUCER_WIDTHS = (12288, 13824)


def _quant_wide(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from lightop.quant import per_token_quant_int8

    if not x.shape[0]:
        return _outputs(x)
    q, scales = per_token_quant_int8(x)
    return q, scales.view(-1, 1)


direct_register_custom_op(
    op_name="step5_pd_quant_int8_wide", op_func=_quant_wide,
    mutates_args=[], fake_impl=_outputs,
)


class Step5WideInt8LinearKernel(TritonInt8ScaledMMLinearKernel):
    """Preserve CT weight processing and the scaled GEMM on the producer."""

    def apply_weights(self, layer, x, bias=None):
        if x.ndim != 2 or x.dtype != torch.bfloat16:
            raise ValueError("Step5 wide INT8 projections expect [tokens, K] BF16 input")
        w, scale, *_ = self._get_layer_params(layer)
        q, xs = torch.ops.vllm.step5_pd_quant_int8_wide(x.contiguous())
        return torch.ops.vllm.int8_scaled_mm_func(q, w, xs, scale, x.dtype, bias)


def select_step5_int8_kernels(block, *, role):
    """Only replace the dynamic, symmetric Triton kernels in this decoder."""
    count = 0
    for layer in block.modules():
        scheme = getattr(layer, "scheme", None)
        kernel = getattr(scheme, "kernel", None)
        if type(kernel) is not TritonInt8ScaledMMLinearKernel:
            continue
        config = kernel.config
        if config.is_static_input_scheme or not config.input_symmetric:
            continue
        # CT has not transposed [N, K] yet.
        k = layer.weight.shape[1]
        if role == "kv_producer" and k in _PRODUCER_WIDTHS:
            kernel_type = Step5WideInt8LinearKernel
        elif role == "kv_consumer" and 0 < k <= 8192 and k % 16 == 0:
            kernel_type = Step5Int8LinearKernel
        else:
            continue
        scheme.kernel = kernel_type(config, kernel.layer_param_names)
        count += 1
    if count and role == "kv_producer":
        logger.info_once(
            "Step5 PD producer: using LightOp wide INT8 quantization for %d projections",
            count,
        )
    elif count:
        logger.info_once("Step5 PD consumer: using LightOp for dynamic INT8 input quantization")
    return count
