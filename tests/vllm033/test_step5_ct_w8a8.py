# SPDX-License-Identifier: Apache-2.0
"""Step5 PD W8A8 activation quantization on HCU."""

from types import SimpleNamespace as NS

import pytest
import torch


def test_step5_int8_dispatch_by_pd_role(monkeypatch):
    from vllm_hcu.models import step5_text
    from vllm_hcu.model_executor.layers.quantization import ct_w8a8_step5

    seen = []

    def record(model, *, role):
        seen.append((model, role))

    monkeypatch.setattr(ct_w8a8_step5, "select_step5_int8_kernels", record)
    monkeypatch.setattr(step5_text, "MIXED_DENSE_INT8", True)
    monkeypatch.setattr(step5_text, "MIXED_DENSE_DEQUANT", False)
    monkeypatch.setattr(torch.version, "hip", "test")
    for role, enabled in (
        ("kv_producer", False), ("kv_producer", True),
        ("kv_consumer", False), ("kv_both", True), ("kv_consumer", True),
    ):
        transfer = NS(kv_role=role, kv_connector_extra_config={"step5_pd": enabled})
        config = NS(kv_transfer_config=transfer)
        step5_text._configure_pd_int8(role, config)
    monkeypatch.setattr(step5_text, "MIXED_DENSE_DEQUANT", True)
    step5_text._configure_pd_int8("dequant", config)
    assert seen == [("kv_producer", "kv_producer"), ("kv_consumer", "kv_consumer")]


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires HCU"
)
@pytest.mark.parametrize("width", [384, 3072, 3456, 4096, 12288, 13824])
def test_cuda_step5_int8_graph(width):
    role = "kv_producer" if width > 8192 else "kv_consumer"
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (
        Int8ScaledMMLinearLayerConfig,
    )
    from vllm_hcu.model_executor.layers.quantization.ct_w8a8_step5 import (
        TritonInt8ScaledMMLinearKernel,
        select_step5_int8_kernels,
    )

    class Projection(torch.nn.Module):
        def forward(self, x):
            return self.scheme.kernel.apply_weights(self, x)

    layer = Projection()
    layer.logical_widths = [256]
    layer.weight = torch.nn.Parameter(
        torch.ones(256, width, device="cuda", dtype=torch.int8), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.full((256, 1), 1 / width, device="cuda", dtype=torch.float32),
        requires_grad=False,
    )
    names = ["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"]
    for static, sym in ((True, True), (False, False), (False, True)):
        cfg = Int8ScaledMMLinearLayerConfig(
            is_static_input_scheme=static, is_channelwise=True, input_symmetric=sym
        )
        layer.scheme = NS(kernel=TritonInt8ScaledMMLinearKernel(cfg, names))
        other = "kv_consumer" if role == "kv_producer" else "kv_producer"
        assert select_step5_int8_kernels(layer, role=other) == 0
        assert select_step5_int8_kernels(layer, role=role) == int(sym and not static)
    assert select_step5_int8_kernels(layer, role=role) == 0
    layer.scheme.kernel.process_weights_after_loading(layer)
    assert "_step5_smooth" not in layer.state_dict()
    x = torch.ones((16, width), dtype=torch.bfloat16, device="cuda")
    fx = torch._dynamo.export(layer)(x).graph_module
    assert "step5_pd_quant_int8" in fx.code
    assert ("step5_pd_quant_int8_wide" in fx.code) == (role == "kv_producer")
    assert "dynamic_scaled_int8_quant" not in fx.code
    assert "int8_scaled_mm_func" in fx.code
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fx(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fx(x)
        x.fill_(-2)
        x[0].zero_()
        graph.replay()
        torch.testing.assert_close(result, x[:, :256], rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)
