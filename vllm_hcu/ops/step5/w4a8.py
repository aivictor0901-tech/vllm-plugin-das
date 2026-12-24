# SPDX-License-Identifier: Apache-2.0
"""Graph-compatible Step5 W4A8 GEMMs using the validated DeepGEMM wheel."""
from functools import lru_cache
import importlib
import os
import weakref

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

_HUMMING_W4A8_CACHE = {}
_LOGGED_PREFILL_SHAPES = set()


def _hipc_to_humming_n32(weight: torch.Tensor) -> torch.Tensor:
    """Convert Step5 HIPC N32 K64 tiles to Humming K256 x N512 panels."""
    e, n, half_k = weight.shape
    if weight.dtype != torch.int8 or not weight.is_contiguous():
        raise ValueError("Expected contiguous Step5 HIPC weight")
    if (n, half_k) not in ((3072, 2048), (4096, 768)):
        raise ValueError("Unexpected Step5 W4A8 projection")
    tiles = weight.view(torch.int32).view(e, half_k // 128, 4, n // 512, 16, 64, 4)
    return tiles.transpose(2, 3).contiguous()


def _step5_humming_views(layer, *, convert: bool):
    """Keep the registered INT8 shapes for vLLM and alias them as N32 panels."""
    matrices = ((layer.w13_weight, layer.w13_weight_scale, 3072, 2048),
                (layer.w2_weight, layer.w2_weight_scale, 4096, 768))
    for weight, scale, n, half_k in matrices:
        if (tuple(weight.shape) != (44, n, half_k) or weight.dtype != torch.int8
                or scale.dtype != torch.float32 or scale.device != weight.device
                or tuple(scale.shape) not in ((44, n), (44, n, 1))
                or not weight.is_contiguous() or not scale.is_contiguous()
                or weight.storage_offset() != 0
                or weight.untyped_storage().nbytes() != weight.numel()):
            raise RuntimeError("Step5 Humming requires full contiguous EP8 W4A8 owners")
    views = []
    with torch.no_grad():
        for weight, scale, n, half_k in matrices:
            panel = weight.detach().view(torch.int32).view(
                44, half_k // 128, n // 512, 4, 16, 64, 4)
            if convert:
                # Stage one projection at a time. Never transpose overlapping views.
                panel.copy_(_hipc_to_humming_n32(weight.detach()))
                scale.mul_(16.0)
            views.append(panel)
    return tuple(views)


def _humming_gemm(
    input: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_counts: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    prefill_wasp: bool = False,
) -> None:
    from vllm_hcu.model_executor.layers.quantization.w4a8_adapter import (
        aligned_expert_offsets,
        aligned_expert_offsets_from_counts,
    )
    from humming.ops.hip_w4a8 import hip_w4a8_gemm
    if weight.dtype == torch.int32 and weight.ndim in (5, 7):
        packed = weight
    else:
        # Step5 HT receives the immutable, already shuffled HIPC owner.
        # Checkpoint scales were divided by 16 for HIPC high-nibble math.
        key = (weight.device, weight.data_ptr(), tuple(weight.shape))
        entry = _HUMMING_W4A8_CACHE.get(key)
        if entry is None or entry[0]() is not weight or entry[1]() is not weight_scale:
            entry = (weakref.ref(weight), weakref.ref(weight_scale),
                     _hipc_to_humming_n32(weight), weight_scale.float() * 16.0)
            _HUMMING_W4A8_CACHE[key] = entry
        packed, weight_scale = entry[2:]
    if input.dtype == torch.int8:
        q_input = input
        q_scale = input_scale.reshape(-1, 1).float().contiguous()
    else:
        from lightop.quant import per_token_quant_int8
        q_input, q_scale = per_token_quant_int8(input)
    if expert_offsets is not None:
        if (
            expert_offsets.dtype != torch.int32
            or expert_offsets.device != input.device
            or expert_offsets.ndim != 1
            or expert_offsets.numel() != weight.size(0) + 1
        ):
            raise ValueError("invalid precomputed Humming expert offsets")
        offsets = expert_offsets
    elif expert_counts is not None and expert_counts.dtype in (torch.int32, torch.int64):
        offsets = aligned_expert_offsets_from_counts(expert_counts, alignment=256)
    else:
        offsets = aligned_expert_offsets(expert_ids, weight.size(0), alignment=256)
    hip_w4a8_gemm(
        q_input, packed, q_scale, weight_scale,
        expert_layout=offsets, gemm_type="grouped_contiguous",
        outputs=output, output_dtype=output.dtype,
        weight_format="mmac_n32", schedule_id=0,
        expert_alignment=128 if prefill_wasp and expert_offsets is not None else 1,
        persistent_ctas=int(os.environ.get("VLLM_HCU_STEP5_W4A8_PERSISTENT_CTAS", "0")),
    )
    if len(_LOGGED_PREFILL_SHAPES) < 2 and input.shape[0] >= 50000 and output.shape[-1] not in _LOGGED_PREFILL_SHAPES:
        from humming.tune.hcu import Gfx938Heuristics
        schedule, ctas = Gfx938Heuristics.select_w4a8_n32_schedule(
            gemm_type="grouped_contiguous", experts=packed.shape[0],
            n=output.shape[-1], k=input.shape[-1], rows=input.shape[0],
            cu_count=torch.cuda.get_device_properties(input.device).multi_processor_count,
        )
        init_logger("vllm.hcu.step5_deepep").info("Step5 Humming W4A8 panels=%s | %s | E=%d M=%d N=%d K=%d auto_schedule=%d ctas=%d",
                    "owner" if packed is weight else "cache",
                    __file__, packed.shape[0], input.shape[0], output.shape[-1],
                    input.shape[-1], schedule, ctas)
        _LOGGED_PREFILL_SHAPES.add(output.shape[-1])


def gemm_backend():
    backend = os.environ.get("VLLM_HCU_STEP5_W4A8_GEMM_BACKEND", "deepgemm")
    if os.environ.get("VLLM_HCU_STEP5_W4A8_HUMMING", "0") == "1":
        return "humming"
    if backend != "deepgemm":
        raise ValueError("unsupported Step5 W4A8 GEMM backend")
    return backend


@lru_cache(maxsize=1)
def _require_deepgemm_kernel():
    try:
        module = importlib.import_module("deepgemm")
        version = importlib.import_module("deepgemm.version")
        kernel = module.m_grouped_w4a8_gemm_nt_contiguous_hipc
    except (ImportError, AttributeError) as error:
        raise RuntimeError("Step5 DeepGEMM requires the contiguous W4A8 HIPC API") from error
    if (getattr(version, "build_code_object_version", None) != 5
            or getattr(version, "build_target_arch", None) != "gfx938"):
        raise RuntimeError(
            "Step5 DeepGEMM requires the validated gfx938 CO5 wheel "
            "(deepgemm 2.1.0+das.dtk2610.4e0b87b.gfx938.co5). "
            "The default AICC build fails to launch HIPC kernels on this runtime."
        )
    return kernel


@lru_cache(maxsize=1)
def prefill_wasp_kernel():
    module_name = "deepgemm.step5_prefill_wasp"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name == module_name:
            return None
        raise
    return module.m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc


def _deepgemm_gemm(
    input: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_ids: torch.Tensor,
    mode: int = 1002,
    prefill_wasp: bool = False,
) -> None:
    # Weights already have their single-owner HIPC layout. Scales have already
    # been converted by the checkpoint loader; never repack or rescale here.
    if prefill_wasp:
        kernel = prefill_wasp_kernel()
        if mode != 1006 or kernel is None:
            raise RuntimeError("Step5 Prefill WASP requires MODE1006 and the WASP DeepGEMM wheel")
        logger.info_once("Step5 Prefill MODE1006 executing optimized WASP from the DeepGEMM wheel")
        kernel(input, weight, output, input_scale, weight_scale, expert_ids, mode)
        return
    _require_deepgemm_kernel()(
        (input, input_scale), (weight, weight_scale), output, expert_ids,
        config={"MODE": mode},
    )


def _humming_gemm_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_counts: torch.Tensor | None = None,
    expert_offsets: torch.Tensor | None = None,
    prefill_wasp: bool = False,
) -> None:
    return None


def _deepgemm_gemm_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    expert_ids: torch.Tensor,
    mode: int = 1002,
    prefill_wasp: bool = False,
) -> None:
    # The output is caller-owned. Keep this free of data-dependent shape guards
    # so FakeTensor and unbacked symbolic batch sizes can trace the operation.
    return None


@lru_cache(maxsize=1)
def register_deepgemm_op():
    try:
        return torch.ops.vllm.step5_deepgemm_w4a8_gemm.default
    except AttributeError:
        from vllm.utils.torch_utils import direct_register_custom_op

        direct_register_custom_op(
            op_name="step5_deepgemm_w4a8_gemm",
            op_func=_deepgemm_gemm,
            mutates_args=["output"],
            fake_impl=_deepgemm_gemm_fake,
        )
    return torch.ops.vllm.step5_deepgemm_w4a8_gemm.default


@lru_cache(maxsize=1)
def register_humming_op():
    try:
        return torch.ops.vllm.step5_humming_w4a8_gemm.default
    except AttributeError:
        from vllm.utils.torch_utils import direct_register_custom_op
        direct_register_custom_op(
            op_name="step5_humming_w4a8_gemm",
            op_func=_humming_gemm,
            mutates_args=["output"],
            fake_impl=_humming_gemm_fake,
        )
    return torch.ops.vllm.step5_humming_w4a8_gemm.default


def require_gemm_op(backend=None):
    if os.environ.get("VLLM_HCU_STEP5_W4A8_HUMMING", "0") == "1":
        backend = "humming"
    else:
        backend = gemm_backend() if backend is None else backend
    if backend == "humming":
        return register_humming_op()
    if backend != "deepgemm":
        raise ValueError("unsupported Step5 W4A8 GEMM backend")
    _require_deepgemm_kernel()
    return register_deepgemm_op()
