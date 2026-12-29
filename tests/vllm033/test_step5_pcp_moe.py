# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for Step5's PCP-only expert-parallel group."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.fused_moe.runner import moe_runner

from vllm_hcu.models.step5_text import Step5PcpMoERunner


def _runner():
    parallel = NS(
        tp_size=1, dp_size=1, pcp_size=8, ep_size=8, use_ep=True,
        all2all_backend="allgather_reducescatter", use_all2all_kernels=True,
    )
    runner = object.__new__(Step5PcpMoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = NS(
        dp_size=1, pcp_size=8, is_sequence_parallel=False,
        moe_parallel_config=parallel,
    )
    runner.routed_experts = NS(quant_method=NS(supports_internal_mk=False))
    runner._shared_experts = object()
    return runner


@pytest.mark.parametrize("rows", (32, 64, 128))
def test_pcp_agrs_exchanges_routed_rows_once(monkeypatch, rows):
    runner = _runner()
    group = Mock()
    monkeypatch.setattr(moe_runner, "get_ep_group", lambda: group)
    x = torch.randn(rows, 16)
    logits = torch.randn(rows, 352)
    shared = torch.randn_like(x)
    gathered = (x.repeat(8, 1), logits.repeat(8, 1))
    group.dispatch_router_logits.return_value = gathered
    full_x, full_logits = runner._maybe_dispatch(x, logits)
    group.dispatch_router_logits.assert_called_once_with(x, logits, False)
    assert full_x is gathered[0] and full_logits is gathered[1]
    partial = full_x / 8
    group.combine.return_value = partial.view(8, rows, 16).sum(0)
    kept, combined = runner._maybe_combine(shared, partial)
    group.combine.assert_called_once_with(partial, False)
    assert kept is shared
    torch.testing.assert_close(combined, x)


def test_internal_kernel_and_fallback_keep_ownership():
    runner = _runner()
    method = runner.routed_experts.quant_method
    method.supports_internal_mk = True
    assert not runner.do_naive_dispatch_combine
    method.supports_internal_mk = False
    parallel = runner.moe_config.moe_parallel_config
    parallel.use_all2all_kernels = False
    assert not runner.do_naive_dispatch_combine
    parallel.use_all2all_kernels = True
    parallel.all2all_backend = "deepep_high_throughput"
    assert not runner.do_naive_dispatch_combine

