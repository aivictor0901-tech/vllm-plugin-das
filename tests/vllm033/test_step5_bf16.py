# SPDX-License-Identifier: Apache-2.0
"""Step5 AgRs BF16 expert selection and local contributions."""

from types import SimpleNamespace

import pytest
import torch


def test_bf16_preserves_other_expert_backends():
    from vllm_hcu.model_executor.layers.quantization.ct_w4a8_step5_bf16 import (
        Step5BF16Experts,
        TritonExperts,
        select_step5_bf16_experts,
    )

    for original, selected in (
        (TritonExperts, Step5BF16Experts),
        (Step5BF16Experts, Step5BF16Experts),
        (object, object),
        (None, None),
    ):
        method = SimpleNamespace(experts_cls=original)
        assert select_step5_bf16_experts(method) is method
        assert method.experts_cls is selected


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires HCU"
)
@pytest.mark.parametrize("activation", ["silu", "swiglustep"])
def test_cuda_bf16_expert_map_and_reduction(activation):
    pytest.importorskip("boltops.fused_moe")
    from vllm_hcu.model_executor.layers.quantization.ct_w4a8_step5_bf16 import (
        Step5BF16Experts,
    )

    # Rank 1 owns global experts [44, 88). Include an entirely remote row
    # and the last local expert to detect out-of-range indexing.
    with torch.device("cuda"):
        mapping = torch.full((352,), -1, dtype=torch.int32)
        mapping[44:88] = torch.arange(44, dtype=torch.int32)
        ids = torch.tensor([
            [44, 87, 0, 1, 2, 3, 4, 5],
            [344, 345, 346, 347, 348, 349, 350, 351],
            [6, 7, 8, 9, 10, 11, 12, 87],
        ])
        weights = torch.full(ids.shape, 0.125, dtype=torch.float32)
        weights[0, 0] = 0.25
        weights[0, 2] = 0
        x = torch.ones((3, 256), dtype=torch.bfloat16)
        x[0, 0] = 12
        x[0, 1] = -10
        w13 = x.new_zeros((44, 512, 256))
        w13[:, :256, 0] = 1
        w13[:, 256:, 1] = 1
        w2 = x.new_zeros((44, 256, 256))
        w2[0, :, 0] = 1
        w2[-1, :, 0] = 2
        out = torch.full_like(x, float("nan"))
        Step5BF16Experts.apply(
            None, out, x, w13, w2, weights, ids, activation, 352, mapping,
            None, None, None, None, None, False,
        )
        gate = torch.nn.functional.silu(x[:, 0].float())
        up = x[:, 1].float()
        if activation == "swiglustep":
            gate = gate.clamp_max(7)
            up = up.clamp(-7, 7)
        expected = gate * up * torch.tensor([0.5, 0.0, 0.25], dtype=torch.float32)
        torch.testing.assert_close(
            out.float(), expected[:, None].expand_as(out), atol=0.002, rtol=0.01
        )
        assert out[1].count_nonzero().item() == 0
