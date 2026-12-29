# SPDX-License-Identifier: Apache-2.0
"""Step5 PCP FP32 residuals must bypass worker-selected RMSNorm kernels."""

from unittest.mock import Mock

import pytest
import torch
from vllm import ir
from vllm.config import VllmConfig, set_current_vllm_config

from vllm_hcu.models.step5_text import _fp32_gemma_rms_norm


@pytest.fixture(autouse=True)
def _model_config():
    with set_current_vllm_config(VllmConfig()):
        yield


@pytest.mark.parametrize("rows", [16, 48, 64])
def test_pcp_residual_bypasses_ir_dispatch(monkeypatch, rows):
    # The worker can dispatch even GemmaRMSNorm.forward_native to vllm_c.
    norm = _fp32_gemma_rms_norm(4096, 1e-6, pcp_residual=True)
    dispatch = Mock(side_effect=AssertionError("unexpected RMSNorm dispatch"))
    dispatch.impls = ir.ops.rms_norm.impls
    monkeypatch.setattr(ir.ops, "rms_norm", dispatch)

    x = torch.randn(rows, 4096, dtype=torch.float32)
    norm.weight.copy_(torch.linspace(-0.2, 0.2, 4096))
    expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    expected = expected * (1 + norm.weight)
    torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)
    dispatch.assert_not_called()


def test_regular_step5_norm_retains_default_dispatch():
    norm = _fp32_gemma_rms_norm(192, 1e-6)
    assert norm._forward_method == norm.forward_native
