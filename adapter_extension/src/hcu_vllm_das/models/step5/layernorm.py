# SPDX-License-Identifier: Apache-2.0
"""Step5's FP32 residual and zero-centred gain without a CuTe dependency."""
from vllm.models.step5.nvidia.layernorm import Step5RMSNorm, _step5_rms_norm


class HcuRMSNorm(Step5RMSNorm):
    def forward(self, x, residual=None, output=None, fp16_out=False, *, out_dtype=None):
        if fp16_out or (residual is not None and output is not None):
            raise ValueError("Unsupported Step5 normalization output")
        if residual is not None:
            x = x + residual
        y = _step5_rms_norm(
            x, self.weight, self.variance_epsilon, self.zero_centered, out_dtype
        )
        if residual is not None:
            return y, x
        if output is not None:
            if output.shape != y.shape or output.dtype != y.dtype:
                raise ValueError("Step5 output has incompatible shape or dtype")
            return output.copy_(y)
        return y
