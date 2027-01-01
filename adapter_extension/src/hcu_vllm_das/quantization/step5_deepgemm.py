# SPDX-License-Identifier: Apache-2.0
"""HCU DeepGEMM projections for Step5's channel-quantized DeepEP experts."""

from inspect import signature

import deepgemm
import torch
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import ep_gather, ep_scatter

from ..moe.ct_w4a8_hints import masked_gemm
from .ct_w4a8_weights import convert_ct_int4_to_hipc_bytes_, hipc_channel_scale
from .step5_w4a8 import quantize_token

logger = init_logger("vllm.step5.deepgemm")
_ALIGN_M = 128  # HIPC contiguous mode 1006


def _require_abi(provider, name, positional, **kwargs):
    try:
        signature(getattr(provider, name)).bind(*([None] * positional), **kwargs)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Step5 DeepGEMM requires a compatible {name}") from exc


def _weight_signature(layer):
    # Step5 keeps the checkpoint parameters in INT32 and holds HIPC views
    # separately. Inference tensors have no version counter.
    return tuple(
        (id(t), t.data_ptr(), None if t.is_inference() else t._version, t.shape, t.stride(), t.dtype)
        for t in (layer.w13_weight_packed, layer.w2_weight_packed,
                  layer.w13_weight_scale, layer.w2_weight_scale)
    )


def check_packed_weights(layer):
    if layer._step5_hipc_signature != _weight_signature(layer):
        raise RuntimeError("Step5 DeepGEMM weights changed after packing; restart the worker")


@torch.no_grad()
def pack_weights(layer, masked):
    """Pack once after the local expert shard is complete. Retain parameter storage."""
    if hasattr(layer, "_step5_hipc_signature"):
        raise RuntimeError("Step5 DeepGEMM packing cannot be repeated; restart the worker")
    # Check the selected path before changing the first byte of the checkpoint.
    _require_abi(deepgemm, "pack_w4a8_moe_hipc_weight", 1)
    if masked:
        from deepgemm.configs import w4a8_masked_hipc

        _require_abi(deepgemm, "view_w4a8_moe_hipc_weight_n32_layout", 1)
        _require_abi(w4a8_masked_hipc, "select_w4a8_hipc_masked_config", 4)
        _require_abi(deepgemm, "m_grouped_w4a8_gemm_nt_masked_hipc", 5, config=None)
    else:
        _require_abi(deepgemm, "m_grouped_w4a8_gemm_nt_contiguous_hipc", 4)
    scales = [hipc_channel_scale(s) for s in (layer.w13_weight_scale, layer.w2_weight_scale)]
    weights = []
    # Presence locks both loader paths. An interrupted pack stays locked.
    layer._step5_hipc_signature = None
    for raw in (layer.w13_weight_packed, layer.w2_weight_packed):
        converted = convert_ct_int4_to_hipc_bytes_(raw)
        packed = deepgemm.pack_w4a8_moe_hipc_weight(converted)
        if (packed.dtype != torch.int8 or packed.shape != converted.shape
                or packed.data_ptr() != raw.data_ptr() or not packed.is_contiguous()):
            raise RuntimeError("Step5 requires in-place DeepGEMM W4A8 packing")
        if masked:
            e, n, k = packed.shape
            packed = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(packed)
            if (packed.dtype != torch.int8 or packed.data_ptr() != raw.data_ptr()
                    or packed.shape != (e, k // 32, n // 32, 4, 32, 8)
                    or not packed.is_contiguous()):
                raise RuntimeError("Step5 requires an aliased DeepGEMM W4A8 N32 view")
        weights.append(packed)
    layer._step5_hipc_signature = _weight_signature(layer)
    return (*weights, *scales)


def masked_project(q, xs, w, ws, out, counts, hint):
    # counts stays on device and can change independently on every graph replay.
    masked_gemm(deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc,
                (q, xs.unsqueeze(-1)), (w, ws), out, counts, hint)
    logger.info_once("Step5 DeepGEMM W4A8 masked executed, K=%d N=%d",
                     q.shape[-1], out.shape[-1])


def contiguous_experts(x, ids, weights, counts, w13, w2, s13, s2):
    """Group HT's local routes, then weight each valid route exactly once."""
    # HT dispatch returns unpadded counts as a Python list with its receive buffer.
    rows = sum((c + _ALIGN_M - 1) // _ALIGN_M * _ALIGN_M for c in counts)
    if not rows:
        return torch.zeros_like(x)
    counts_gpu = torch.tensor(counts, dtype=torch.int32, pin_memory=True).to(
        device=x.device, non_blocking=True)
    q, xs = quantize_token(x)
    data = q.new_empty((rows, q.shape[1]))
    scale = xs.new_empty((rows, 1))
    indices = ids.new_full((rows,), -1, dtype=torch.int32)
    inverse = torch.empty_like(ids, dtype=torch.int32)
    ep_scatter(recv_x=q, recv_x_scale=xs, recv_topk=ids,
               num_recv_tokens_per_expert=counts_gpu, expert_map=None,
               expert_start_loc=torch.empty_like(counts_gpu),
               output_tensor=data, output_tensor_scale=scale, m_indices=indices,
               output_index=inverse, align_m=_ALIGN_M, block_size=q.shape[-1])

    gemm = deepgemm.m_grouped_w4a8_gemm_nt_contiguous_hipc
    gate_up = x.new_empty((rows, w13.shape[1]))
    gemm((data, scale), (w13, s13), gate_up, indices)
    gate, up = gate_up.float().chunk(2, dim=-1)
    hidden = (F.silu(gate).clamp_max_(7.0) * up.clamp(-7.0, 7.0)).to(x.dtype)
    down = x.new_empty((rows, w2.shape[1]))
    gemm(quantize_token(hidden), (w2, s2), down, indices)
    logger.info_once("Step5 DeepGEMM W4A8 contiguous executed, H=%d I=%d",
                     x.shape[1], hidden.shape[1])
    output = torch.empty_like(x)
    ep_gather(down, ids, weights, inverse, None, output)
    return output
