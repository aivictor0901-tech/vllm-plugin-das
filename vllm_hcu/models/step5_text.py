# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Step-5 model.

Step-5 shares Step-3.5's dense backbone (zero-centered RMSNorm, clamped SwiGLU,
sigmoid router with a selection-only bias, per-head attention gate, per-layer
rope_theta, sliding/full layer mix), so this file follows ``step3p5.py`` closely.
The three deltas that matter:

* **The residual stream is fp32.** At 92 layers the difference is visible, so the
  decoder accumulates in fp32 and narrows to the compute dtype only on the way
  into each GEMM. The final narrow happens before ``model.norm``, matching the
  reference implementation.
* **``partial_rotary_factors`` is 1/3 on full-attention layers**, so the rotary
  dim comes from ``get_rope`` rather than a ``head_dim // 2`` special case.
* **Only the MoE expert weights are fp8.** Every other weight in the fp8
  checkpoints is bf16, so ``quant_config`` is handed to ``FusedMoE`` alone.
  (``FP8_DENSE`` and ``FP8_BF16_MOE`` quantize more of them at load time, and
  ``MIXED_DENSE_INT8`` threads ``quant_config`` into attention, the dense MLPs
  and the shared MLP for the mixed INT4/INT8 checkpoint, whose routed experts
  are INT4 W4A8 and whose dense projections are INT8 W8A8.)

Two fp8 checkpoint layouts load through this file unchanged:

===============  ===========================  ==============================
                 block (the released weights) channel (converted for DCU)
===============  ===========================  ==============================
quant_method     ``fp8``                      ``compressed-tensors``
weight scale     ``weight_scale_inv`` (M/128, ``weight_scale`` (M, 1)
                 K/128) per expert            per expert
activations      dynamic per 128-block        dynamic per token
bf16 MoE layers  ``modules_to_not_convert``   ``ignore`` (regex entries)
===============  ===========================  ==============================

Nothing here branches on which one is in use: ``vllm_config.quant_config`` is
passed straight through, and ``expert_params_mapping`` routes both scale names
because it matches by substring and rewrites by *prefix* replacement -- the
``.moe.gate_proj.weight`` entry carries ``...weight_scale_inv`` and
``...weight_scale`` alike onto ``w13_weight_scale{_inv}``. The three explicit
``_scale_inv`` entries in that list are therefore unreachable; they are kept
only because removing them is a behaviour-neutral edit to a load path that is
expensive to retest.

DSA (top-k sparse attention on the 23 ``full_attention`` layers) is wired up:
those layers construct a ``Step4Indexer`` and route their ``Attention`` to
``Step4SparseAttentionBackend``; the 69 sliding layers are untouched and keep
whatever backend the platform picks. Setting ``VLLM_STEP5_DISABLE_DSA=1`` falls
back to the earlier dense-equivalent path, which skips the indexer weights at
load time and counts them. That fallback is exact only up to ``topk *
region_block_size == 4096`` tokens, where the selected region set still covers
the whole causal history; past that it is a different (denser) model.
"""

import os
import re
import functools
import typing
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.nn.parameter import Parameter

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul, SwigluStepAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearMethodBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm_hcu.platforms.step5_envs import is_dsa_disabled
from vllm_hcu.platforms import envs as henvs
from vllm_hcu.model_executor.layers.step4_dsa import (
    Step4DSAGeometry,
    Step4DSAState,
    Step4Indexer,
    Step4SparseAttentionBackend,
)
from vllm_hcu.models.step5.kernels import router_bias_func
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType

from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsPP
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
)

logger = init_logger("vllm.step5.step5_text")

FUSED_ATTN_QK_NORM_ROPE = henvs.optional_custom_op_enabled(
    os.getenv("VLLM_HCU_STEP5_FUSED_ATTN_QK_NORM_ROPE", "0") == "1"
)
# The engine filters arbitrary VLLM_*/HCU_* vars from spawned workers, so the
# opt-in is also accepted from a marker file (same convention as norm-int8).
if not FUSED_ATTN_QK_NORM_ROPE:
    try:
        with open("/public/home/public_user/xusi/Step5/step5_opt/fused_qk_norm_rope.on") as _qk_f:
            FUSED_ATTN_QK_NORM_ROPE = henvs.optional_custom_op_enabled(
                _qk_f.read().strip() == "1"
            )
    except OSError:
        pass
if FUSED_ATTN_QK_NORM_ROPE:
    from vllm_hcu.model_executor.layers.step5_attention_qk_norm_rope import (
        can_use as can_fuse_attention_qk_norm_rope,
    )

# Checkpoint tensors that belong to the DSA indexer. Only consulted when DSA is
# switched off: the dense-equivalent path does not allocate them, and they are
# counted at load time so a skip stays distinguishable from a successful load.
_DSA_INDEXER_SUBSTRINGS = (
    "sparse_indexer_q",
    "sparse_indexer_k",
    "sparse_indexer_w",
    "sparse_indexer_z",
    "sparse_indexer_q_norm",
    "sparse_indexer_k_norm",
    "ssmax_s",
)

# Escape hatch back to the pre-DSA dense path, for A/B against this backend.
DISABLE_DSA = is_dsa_disabled()

# A full input vocabulary on each TP rank avoids the embedding all-reduce.
# This changes storage only; the native embedding loader and dtype are kept.
REPLICATED_EMBEDDING = os.environ.get("HCU_STEP5_REPLICATED_EMBEDDING", "0") == "1"

# Apply placement while checkpoint tensors stream through the plugin loader.
EXPERT_PLACEMENT = (
    os.environ.get("VLLM_STEP5_EXPERT_PLACEMENT", "")
    if henvs.custom_ops_enabled()
    else ""
)
# The launcher blanks VLLM_STEP5_EXPERT_PLACEMENT, so experiments also accept a
# marker file (read in the worker) that holds the placement path.
if henvs.custom_ops_enabled() and not EXPERT_PLACEMENT:
    try:
        with open(
            "/public/home/public_user/xusi/Step5/step5_opt/expert_placement.on"
        ) as _placement_f:
            EXPERT_PLACEMENT = _placement_f.read().strip()
    except OSError:
        pass
_PLACED_TENSOR = re.compile(
    r"layers\.(\d+)\.moe\.(?:(?:gate|up|down)_proj\.weight(?:_scale(?:_inv)?)?"
    r"|gate\.weight|router_bias)$"
)

# Run qkv_proj and g_proj as one GEMM. Both weights become column views of one
# [hidden, qkv + heads] buffer, so the loaders fill it in place and no
# post-load step is needed (AutoWeightsLoader may call load_weights twice).
# Only valid for the HCU [in, out] weight layout (VLLM_USE_NN).
FUSE_QKVG = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_STEP5_FUSE_QKVG", "1") == "1"
)

# Keep the router weight in its checkpoint dtype (bf16) and compute fp32 logits
# with a bf16 MFMA GEMM instead of upcasting both operands to fp32. Exact up to
# accumulation order, since bf16 x bf16 products are exact in fp32.
BF16_ROUTER = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_STEP5_BF16_ROUTER", "1") == "1"
)

# With BF16_ROUTER and the shared expert folded into FusedMoE: at decode sizes run
# the router GEMM, the shared-expert gate_up GEMM and its SwigluStep as one Triton
# kernel (the router input is also the shared-expert input).
FUSED_ROUTER_SHARED = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_STEP5_FUSED_ROUTER_SHARED", "1") == "1"
)

# After loading, store the bf16 attention (qkv/g/o) and dense-MLP weights as fp8
# with one scale per output channel and run them as fp8 GEMMs with per-token
# activation scales (ops/fp8_dense.py), the scheme of the fp8 MoE experts. The
# shared expert (fused into the router kernel), router, indexer, eh_proj and
# lm_head stay bf16.
FP8_DENSE = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_STEP5_FP8_DENSE", "0") == "1"
)

# Append DSA q/k/z/w rows to the fused channel-FP8 QKV/gate projection.
QKV_INDEXER = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_STEP5_QKV_INDEXER", "0") == "1"
)

# Explicitly opt in to load-time INT8 quantization of the BF16 DSA indexer.
# This appends its q/k/z/w rows to QKVG and shares its dynamic input quantizer.
INT8_QKV_INDEXER = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_STEP5_INT8_QKV_INDEXER", "0") == "1"
)

# Quantize the bf16 routed experts (layers 88-90) to fp8 per output channel at
# load time, the scheme of the other layers' checkpoint experts, so they run the
# same fp8 MoE path instead of the bf16 Triton experts. Channel (compressed-
# tensors) checkpoint only.
FP8_BF16_MOE = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_STEP5_FP8_BF16_MOE", "0") == "1"
)

# Mixed mode passes the checkpoint's compressed-tensors config to attention
# and dense/shared MLPs; main-head storage is selected separately below.
# Modes: 0 keeps the legacy path, 1 uses W8A8, and dequant is a BF16 diagnostic
# reference with roughly twice the dense bytes.
_MIXED_DENSE_SETTING = (
    os.environ.get("VLLM_STEP5_MIXED_DENSE_INT8", "0").strip().lower()
)
if _MIXED_DENSE_SETTING not in ("0", "1", "dequant"):
    raise ValueError(
        "VLLM_STEP5_MIXED_DENSE_INT8 must be 0, 1 or dequant, got "
        f"{_MIXED_DENSE_SETTING!r}"
    )
MIXED_DENSE_INT8 = _MIXED_DENSE_SETTING in ("1", "dequant")
MIXED_DENSE_DEQUANT = _MIXED_DENSE_SETTING == "dequant"

# The measured TP4 QKVG shard (K=4096, logical N=3472) otherwise selects a
# large, slow hipBLASLt INT8 tile. Zero-pad N to 3584 at construction so the
# native heuristic selects its small-tile kernels; logical checkpoint rows,
# channel scales and the single input-quantization boundary stay unchanged.
# TP1 prefill keeps the original flag name. Humming uses 256-channel
# alignment for both the ordinary and the indexer-fused QKVG projections.
_PREFILL_PAD2048 = (
    os.getenv("HCU_STEP5_PREFILL_PAD2048") == "1"
    and os.getenv("VLLM_HCU_STEP5_W4A8_PROFILE") == "prefill"
)
INT8_QKVG_PAD256 = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_STEP5_INT8_QKVG_PAD256", "1") == "1"
)

# Retain the gate result's BF16 rounding before dynamic INT8 quantization,
# while avoiding the intermediate gated-output allocation and readback.
INT8_ATTN_GATE_QUANT = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_STEP5_INT8_ATTN_GATE_QUANT", "1") == "1"
)

# The LightOp producer emits BF16 norm and its single INT8 quantization.
# The same switch drives the compiled and eager paths; the usable_* guards
# validate dtype, shape and 8-aligned storage offsets at runtime, so
# unsupported tensors fall back to the unfused torch chain.
INT8_ATTN_NORM_QUANT = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_STEP5_INT8_ATTN_NORM_QUANT", "0") == "1"
)

# HT TP1 owns the complete FFN input on each DP rank. Reuse the existing
# Add+GemmaNorm+INT8 producer for the shared projection, while returning the
# BF16 normalized tensor to the router and routed experts.
HT_FFN_NORM_INT8 = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_STEP5_HT_FFN_NORM_INT8", "0") == "1"
)

# Keep the main head in INT8 storage, with skinny decode GEMM or native W8A8.
# Requires mixed mode and checkpoint INT8 head tensors; disabling it uses the
# load-time BF16 compatibility path.
LM_HEAD_INT8_SKINNY = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_STEP5_LM_HEAD_INT8_SKINNY", "0") == "1"
)

# Suffixes that exist only on a quantized layer. Silently dropping one would
# leave INT8 weights loaded without their scale, so MIXED_DENSE_INT8 treats an
# unmatched one as a load failure instead.
_QUANT_TENSOR_SUFFIXES = (
    ".weight_scale",
    ".weight_scale_inv",
    ".weight_zero_point",
    ".weight_packed",
    ".weight_shape",
    ".input_scale",
    ".input_zero_point",
)

SWA_FUSED_QK = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_STEP5_SWA_FUSED_QK", "0") == "1"
)
FUSED_GATE = henvs.optional_custom_op_enabled(
    os.environ.get("VLLM_HCU_STEP5_FUSED_GATE", "0") == "1"
)

step5_swa_fused = None
if SWA_FUSED_QK or FUSED_GATE:
    # Enabled custom ops must register during model-module initialization,
    # before torch.compile tracing or CUDA/HCU graph capture begins.
    from vllm_hcu.models import step5_swa_fused


def _get_step5_swa_fused():
    """Return the provider selected during startup feature resolution."""

    assert step5_swa_fused is not None
    return step5_swa_fused

_PACKED_EXPERT_WEIGHT = re.compile(r"\.moe\.(gate|up|down)_proj\.weight$")


def _unignore_bf16_experts(quant_config: QuantizationConfig | None) -> None:
    """FP8_BF16_MOE: drop the routed-expert entries from the compressed-tensors
    ignore list, so layers 88-90 build the fp8 MoE method like the others."""
    ignore = getattr(quant_config, "ignore", None)
    if quant_config is None or quant_config.get_name() != "compressed-tensors":
        raise ValueError(
            "VLLM_HCU_STEP5_FP8_BF16_MOE needs the compressed-tensors (channel) "
            "checkpoint"
        )
    kept = [t for t in ignore if "moe\\.experts" not in t]
    if len(kept) != len(ignore):
        logger.info_once("step5: quantizing the bf16 routed experts to fp8")
    quant_config.ignore = kept


def _dense_quant_config(vllm_config: VllmConfig) -> QuantizationConfig | None:
    """MIXED_DENSE_INT8: the checkpoint's config for the dense projections.

    Returns None for every other checkpoint, which leaves those projections
    bf16 as before. Which of them end up quantized is still decided by the
    checkpoint's own config_groups and ignore list.
    """
    if not MIXED_DENSE_INT8:
        return None
    quant_config = vllm_config.quant_config
    name = None if quant_config is None else quant_config.get_name()
    if name != "compressed-tensors":
        raise ValueError(
            "VLLM_STEP5_MIXED_DENSE_INT8 needs a compressed-tensors checkpoint; "
            f"this one reports {name}"
        )
    # BF16 expert-tail conversion is selected independently by its MoE adapter.
    if FP8_DENSE:
        raise ValueError(
            "VLLM_STEP5_MIXED_DENSE_INT8 takes the dense precision from the "
            "checkpoint, while VLLM_HCU_STEP5_FP8_DENSE "
            "quantizes dense bf16 weights at load time; enable only one of them"
        )
    logger.info_once(
        "step5: attention, dense MLP and shared MLP follow the checkpoint's "
        "INT8 scheme"
    )
    if MIXED_DENSE_DEQUANT:
        # Build them bf16; _fold_int8_dense turns the checkpoint's INT8 weights
        # into bf16 on the way in.
        logger.info_once(
            "step5: dense INT8 weights are dequantized to bf16 instead of "
            "running W8A8"
        )
        return None
    return quant_config


def _check_dense_int8_dtype(
    name: str, param: torch.nn.Parameter, loaded_weight: torch.Tensor
) -> None:
    """MIXED_DENSE_INT8: refuse a weight whose dtype contradicts its layer.

    ``Parameter.data.copy_`` casts silently, so loading a bf16 checkpoint
    tensor into an INT8 parameter (or the reverse) produces a model that serves
    happily and generates noise. Both directions mean the layer's quantization
    decision disagrees with the checkpoint.
    """
    if name.endswith(".weight_scale") and (
        param.dtype != torch.float32 or loaded_weight.dtype != torch.float32
    ):
        raise ValueError(f"step5: {name} requires FP32 channel scales")
    if param.dtype == torch.int8 and loaded_weight.dtype != torch.int8:
        raise ValueError(
            f"step5: {name} was built INT8 but the checkpoint tensor is "
            f"{loaded_weight.dtype}. This layer is not quantized in this "
            "checkpoint, so the quantization config has to list it under "
            "'ignore' (its vLLM-side prefix, which is what get_scheme matches)."
        )
    if (
        param.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and loaded_weight.dtype == torch.int8
    ):
        raise ValueError(
            f"step5: {name} was built {param.dtype} but the checkpoint tensor "
            "is INT8. This layer is quantized in this checkpoint, so either "
            "the quantization config must target it or it needs "
            "VLLM_STEP5_MIXED_DENSE_INT8=dequant."
        )


def _validate_int8_loaded_scales(module: nn.Module, loaded: set[str]) -> None:
    """An INT8 matrix and its channel scales must both come from the checkpoint."""
    params = dict(module.named_parameters())
    for name, weight in params.items():
        if not name.endswith(".weight") or weight.dtype != torch.int8:
            continue
        scale_name = name.removesuffix(".weight") + ".weight_scale"
        scale = params.get(scale_name)
        if name not in loaded or scale_name not in loaded or scale is None:
            raise ValueError(f"step5: incomplete INT8 weight/scale pair: {name}")
        if scale.dtype != torch.float32 or scale.numel() != weight.shape[0]:
            raise ValueError(f"step5: invalid channel scales for {name}")


def _fold_int8_dense(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """MIXED_DENSE_DEQUANT: emit every INT8 ``(weight, weight_scale)`` as bf16.

    Covers lm_head and the dense projections in one pass. The INT4 experts are
    untouched: their checkpoint tensors are ``weight_packed`` INT32, so neither
    half of the pair matches.

    safetensors keys arrive sorted and ``weight`` sorts before ``weight_scale``,
    so only a weight is ever buffered, and only until the next key. A scale
    whose weight was not INT8 -- every routed expert -- streams straight
    through to the expert mapping.
    """
    pending: dict[str, torch.Tensor] = {}
    for name, weight in weights:
        base, _, suffix = name.rpartition(".")
        if suffix == "weight" and weight.dtype == torch.int8:
            pending[base] = weight
            continue
        if suffix == "weight_scale" and base in pending:
            quantized = pending.pop(base)
            logger.info_once("step5: dense INT8 weights folded to bf16")
            yield f"{base}.weight", _dequantize_int8_channel(
                f"{base}.weight", quantized, weight
            )
            continue
        yield name, weight
    # INT8 weights whose scale never arrived; the loader reports them by name.
    for base, weight in pending.items():
        yield f"{base}.weight", weight


def _dequantize_int8_channel(
    name: str, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """INT8 ``[out, in]`` times a per-output-channel scale, as bf16.

    Row-chunked: the head spans the full vocabulary and every rank dequantizes
    its own copy of the checkpoint tensor, so materializing the fp32 product in
    one go would cost several GiB per worker.
    """
    if weight.dtype != torch.int8:
        raise ValueError(
            f"{name}: INT8 dequantization needs int8 weights, got {weight.dtype}"
        )
    if weight.dim() != 2:
        raise ValueError(f"{name}: expected a 2-D weight, got {tuple(weight.shape)}")
    if scale.numel() != weight.shape[0]:
        raise ValueError(
            f"{name}: weight_scale holds one value per output channel; got "
            f"{tuple(scale.shape)} for weight {tuple(weight.shape)}"
        )
    scale = scale.reshape(-1, 1).to(torch.float32)
    out = torch.empty(weight.shape, dtype=torch.bfloat16, device=weight.device)
    rows = max(1, (1 << 23) // weight.shape[1])
    for start in range(0, weight.shape[0], rows):
        stop = min(start + rows, weight.shape[0])
        out[start:stop] = (
            weight[start:stop].to(torch.float32) * scale[start:stop]
        ).to(torch.bfloat16)
    return out


def _fold_int8_lm_head(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Pair and dequantize main-head weights for the BF16 compatibility path.

    The enabled INT8 head instead passes both checkpoint tensors unchanged to
    its loader. Otherwise whichever tensor arrives first waits in ``pending``.
    """
    pending: dict[str, torch.Tensor] = {}
    for name, weight in weights:
        if name in ("lm_head.weight", "lm_head.weight_scale"):
            # LM_HEAD_INT8_SKINNY built INT8 storage for the head, so both
            # tensors have a parameter to land in and must reach the loader.
            if LM_HEAD_INT8_SKINNY and MIXED_DENSE_INT8 and not MIXED_DENSE_DEQUANT:
                yield name, weight
                continue
        if name == "lm_head.weight_scale" or (
            name == "lm_head.weight" and weight.dtype == torch.int8
        ):
            pending[name] = weight
        else:
            yield name, weight
            continue
        if len(pending) == 2:
            quantized = pending.pop("lm_head.weight")
            scale = pending.pop("lm_head.weight_scale")
            logger.info_once("step5: lm_head INT8 weights folded to bf16")
            yield (
                "lm_head.weight",
                _dequantize_int8_channel("lm_head.weight", quantized, scale),
            )
    # An INT8 weight with no scale, or a scale with no weight: pass it through
    # and let the loader report it against the parameters it actually has.
    for name, weight in pending.items():
        yield name, weight


def _place_experts(
    weights: Iterable[tuple[str, torch.Tensor]], moe_layer_ids: list[int],
    *, per_expert: bool = False,
) -> Iterable[tuple[str, torch.Tensor]]:
    """EXPERT_PLACEMENT: index dim 0 of each packed expert tensor and of the
    router weight/bias with the layer's physical-to-logical map. Done on the
    stream rather than on the loaded parameters because load_weights may run
    more than once over parts of the checkpoint."""
    physical_to_logical = torch.load(
        EXPERT_PLACEMENT, map_location="cpu", weights_only=True
    )["physical_to_logical_map"]
    if (
        physical_to_logical.ndim != 2
        or physical_to_logical.shape[0] != len(moe_layer_ids)
        or physical_to_logical.shape[1] == 0
        or physical_to_logical.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Step5 expert placement must be an integer [MoE layers, experts] map")
    physical_to_logical = physical_to_logical.to(torch.int64)
    identity = torch.arange(physical_to_logical.shape[1])
    for row in physical_to_logical:
        if not torch.equal(row.sort().values, identity):
            raise ValueError("Step5 expert placement row is not a permutation")
    rows = dict(zip(moe_layer_ids, physical_to_logical))
    logical_to_physical = {
        layer: torch.argsort(row).tolist() for layer, row in rows.items()
    } if per_expert else {}
    logger.info_once("step5: expert placement loaded from %s", EXPERT_PLACEMENT)
    for name, w in weights:
        if ".moe.experts." in name:
            match = re.search(r"layers\.(\d+)\.moe\.experts\.(\d+)\.", name)
            if not per_expert or match is None:
                raise ValueError("Step5 expert placement needs packed experts")
            layer, expert = int(match.group(1)), int(match.group(2))
            if layer not in logical_to_physical or expert >= len(logical_to_physical[layer]):
                raise ValueError(f"Step5 per-expert placement mismatch: {name}")
            # Rename payload, scale and shape metadata together. Their tensors
            # stay unchanged; the router below uses the same physical ordering.
            name = (name[:match.start(2)] + str(logical_to_physical[layer][expert])
                    + name[match.end(2):])
            yield name, w
            continue
        m = _PLACED_TENSOR.search(name)
        if m is not None and int(m.group(1)) in rows:
            row = rows[int(m.group(1))]
            if w.ndim == 0 or w.shape[0] != row.numel():
                raise ValueError(f"Step5 expert placement shape mismatch: {name} {w.shape}")
            w = w[row.to(w.device)]
        yield name, w


def _quantize_bf16_experts(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """FP8_BF16_MOE: packed bf16 expert weights ``[E, out, in]`` -> fp8 plus a
    ``weight_scale`` ``[E, out, 1]`` (absmax per output row), as in the
    checkpoint's fp8 layers. Quantized on the GPU in expert chunks."""
    dev = torch.device("cuda", torch.cuda.current_device())
    for name, w in weights:
        if not (
            w.dtype == torch.bfloat16
            and w.dim() == 3
            and _PACKED_EXPERT_WEIGHT.search(name)
        ):
            yield name, w
            continue
        q = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=dev)
        scale = torch.empty(*w.shape[:2], 1, dtype=torch.float32, device=dev)
        for e0 in range(0, w.shape[0], 16):
            x = w[e0 : e0 + 16].to(dev).float()
            sc = (x.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
            q[e0 : e0 + 16] = (x / sc).clamp(-448.0, 448.0).to(q.dtype)
            scale[e0 : e0 + 16] = sc
            del x
        yield name, q
        yield name + "_scale", scale


def dsa_layer_indices(config: Any) -> list[int]:
    """Loaded layer indices that run DSA, in order.

    Read from ``sparse_config.apply_to_layer_types`` rather than assumed, and
    bounded by ``num_hidden_layers`` -- ``layer_types`` is length 93 because it
    includes the MTP layer at index 92, which is never loaded.
    """
    if DISABLE_DSA:
        return []
    sparse_config = getattr(config, "sparse_config", None)
    if not sparse_config:
        return []
    if isinstance(sparse_config, dict):

        def get(name, default=None):
            return sparse_config.get(name, default)
    else:

        def get(name, default=None):
            return getattr(sparse_config, name, default)

    if not get("enabled", False):
        return []
    wanted = set(get("apply_to_layer_types", ["full_attention"]) or [])
    layer_types = getattr(config, "layer_types", None) or []
    return [
        idx
        for idx in range(min(config.num_hidden_layers, len(layer_types)))
        if layer_types[idx] in wanted
    ]


class FP32ReplicatedLinear(ReplicatedLinear):
    """
    Use FP32 for higher precision.
    """

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        assert self.params_dtype == torch.float32
        return super().forward(x.to(torch.float32))


def _can_fuse_int8_shared_expert(mlp: "Step5MLP") -> bool:
    """Only the native dynamic symmetric channel-W8A8 layout is eligible."""
    if not (
        MIXED_DENSE_INT8
        and not MIXED_DENSE_DEQUANT
        and henvs.custom_quantization_gemm_enabled()
    ):
        return False
    layer = mlp.gate_up_proj
    scheme = getattr(layer, "scheme", None)
    weight = layer.weight
    scale = getattr(layer, "weight_scale", None)
    return (
        weight.dtype == torch.int8
        and weight.ndim == 2
        and weight.shape[0] % 2 == 0
        and scale is not None
        and scale.dtype == torch.float32
        and scale.numel() == weight.shape[0]
        and scale.device == weight.device
        and getattr(layer, "params_dtype", None) == torch.bfloat16
        and getattr(scheme, "strategy", None) == "channel"
        and getattr(scheme, "is_static_input_scheme", None) is False
        and getattr(scheme, "input_symmetric", None) is True
        and getattr(layer, "input_zero_point", None) is None
        and getattr(layer, "azp_adj", None) is None
        and getattr(layer, "bias", None) is None
    )


def _can_consume_dynamic_int8(layer: RowParallelLinear) -> bool:
    """Reuse only the native symmetric dynamic channel-INT8 input contract."""
    if not (
        MIXED_DENSE_INT8
        and not MIXED_DENSE_DEQUANT
        and henvs.custom_quantization_gemm_enabled()
    ):
        return False
    weight = getattr(layer, "weight", None)
    scale = getattr(layer, "weight_scale", None)
    scheme = getattr(layer, "scheme", None)
    supports = getattr(getattr(layer, "quant_method", None), "supports_quanted_inputs", None)
    return (
        weight is not None
        and weight.ndim == 2
        and weight.dtype == torch.int8
        and scale is not None
        and scale.dtype == torch.float32
        and scale.numel() == weight.shape[0]
        and scale.device == weight.device
        and getattr(layer, "params_dtype", None) == torch.bfloat16
        and getattr(scheme, "strategy", None) == "channel"
        and getattr(scheme, "is_static_input_scheme", None) is False
        and getattr(scheme, "input_symmetric", None) is True
        and getattr(layer, "input_zero_point", None) is None
        and getattr(layer, "azp_adj", None) is None
        and getattr(layer, "input_is_parallel", False)
        and callable(getattr(layer, "_forward_with_hcu_quanted", None))
        and callable(supports)
        and supports()
    )


def _can_fuse_int8_attention_gate(layer: RowParallelLinear) -> bool:
    return INT8_ATTN_GATE_QUANT and _can_consume_dynamic_int8(layer)


class BF16FP32RouterLinear(ReplicatedLinear):
    """Router with a bf16 weight and fp32 logits (see ``BF16_ROUTER``)."""

    # The second result is an activation, unlike ReplicatedLinear's extra bias.
    returns_fused_shared_activation = True
    accepts_shared_quanted_input = True

    def __init__(self, input_size: int, output_size: int, prefix: str = ""):
        super().__init__(
            input_size,
            output_size,
            bias=False,
            quant_config=None,
            params_dtype=torch.bfloat16,
            prefix=prefix,
        )
        from vllm_hcu.ops.step5.router_gemm import (
            init_router_gemm_workspace,
            router_gemm_bf16_fp32,
        )

        self._gemm = router_gemm_bf16_fp32
        if self.weight.is_cuda:
            init_router_gemm_workspace(self.weight.device, output_size)
        self._fused_shared: list[Step5MLP] | None = None
        self._rsg_workspace: tuple[torch.Tensor, torch.Tensor] | None = None
        self._fused_shared_int8 = False
        self._rsg_int8_workspace: tuple[torch.Tensor, torch.Tensor] | None = None

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        if loaded_weight.dtype != torch.bfloat16:
            raise ValueError(
                f"{self.prefix}: router weight is {loaded_weight.dtype}, not "
                "bf16; set VLLM_HCU_STEP5_BF16_ROUTER=0"
            )
        super().weight_loader(param, loaded_weight)

    def fuse_shared_expert(self, mlp: "Step5MLP") -> None:
        """Compute ``mlp``'s gate_up + SwigluStep together with the logits for
        decode-sized inputs; ``mlp.forward`` on the same input picks it up."""
        if mlp.gate_up_proj.weight.dtype == torch.int8:
            if not _can_fuse_int8_shared_expert(mlp):
                return
            from vllm_hcu.ops.step5.router_shared_int8 import (
                RSG_INT8_MAX_M,
                make_router_shared_int8_workspace,
                router_shared_swiglustep_int8,
            )

            if RSG_INT8_MAX_M <= 0:
                return
            assert mlp.limit is not None
            self._fused_shared = [mlp]
            self._fused_shared_int8 = True
            mlp.enable_fused_router_shared(RSG_INT8_MAX_M)
            self._rsg_int8 = (
                functools.partial(router_shared_swiglustep_int8, quantized_output=True)
                if getattr(mlp, "_shared_output_int8", False)
                else router_shared_swiglustep_int8
            )
            if self.weight.is_cuda:
                self._rsg_int8_workspace = make_router_shared_int8_workspace(
                    self.weight.device,
                    self.weight.shape[1],
                    mlp.gate_up_proj.output_size_per_partition // 2,
                )
            return
        from vllm_hcu.ops.step5.router_gemm import (
            RSG_MAX_M,
            make_router_shared_workspace,
            router_shared_swiglustep,
        )

        assert mlp.limit is not None
        # A list, not an attribute: keep the MLP out of this module's children.
        self._fused_shared = [mlp]
        mlp.enable_fused_router_shared(RSG_MAX_M)
        self._rsg = router_shared_swiglustep
        if self.weight.is_cuda:
            self._rsg_workspace = make_router_shared_workspace(
                self.weight.device,
                self.weight.shape[1],
                mlp.gate_up_proj.output_size_per_partition // 2,
            )

    def _forward_fused_shared(
        self, x2: torch.Tensor,
        x_and_scale_quanted: tuple[torch.Tensor, torch.Tensor] | None = None,
        *, router_tp_size: int = 1, router_tp_rank: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self._fused_shared_int8:
            from vllm_hcu.ops.step5.router_shared_int8 import usable_router_shared_int8

            mlp = self._fused_shared[0]
            layer = mlp.gate_up_proj
            weight = layer.weight
            scale = getattr(layer, "weight_scale", None)
            if (
                not _can_fuse_int8_shared_expert(mlp)
                or not usable_router_shared_int8(
                    x2, self.weight, weight, scale, mlp.limit
                )
            ):
                return None
            return self._rsg_int8(
                x2,
                self.weight,
                weight,
                scale,
                mlp.limit,
                workspace=self._rsg_int8_workspace,
                x_and_scale_quanted=x_and_scale_quanted,
                router_tp_size=router_tp_size, router_tp_rank=router_tp_rank,
            )
        from vllm_hcu.ops.step5.router_gemm import RSG_MAX_M

        mlp = self._fused_shared[0]
        w_gu = mlp.gate_up_proj.weight
        if (
            x2.shape[0] > RSG_MAX_M
            or w_gu.dtype != torch.bfloat16
            or w_gu.shape[0] != x2.shape[1]
            or x2.stride(1) != 1
            or w_gu.stride(1) != 1
            or self.weight.stride(1) != 1
        ):
            return None
        logits, act = self._rsg(
            x2,
            self.weight,
            w_gu,
            mlp.limit,
            workspace=self._rsg_workspace,
        )
        return logits, act

    def forward(
        self, x: torch.Tensor,
        x_and_scale_quanted: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        w = self.weight
        if self._fused_shared is not None:
            # A prior eligible call may have left a cache that must never be
            # consumed by an ineligible dtype or weight layout.
            self._fused_shared[0].fused_act = None
        if x.dtype == torch.bfloat16 and w.shape[0] == x.shape[-1]:
            x2 = x.reshape(-1, x.shape[-1])
            if self._fused_shared is not None:
                # Return the activation explicitly so Dynamo records the
                # cross-module dataflow.
                fused = self._forward_fused_shared(x2, x_and_scale_quanted)
                if fused is not None:
                    out, shared_act = fused
                    return out.view(*x.shape[:-1], w.shape[1]), shared_act
            out = self._gemm(x2, w)
            return out.view(*x.shape[:-1], w.shape[1]), None
        # Weight in [out, in] layout (VLLM_USE_NN off) or non-bf16 activations.
        w = w.float() if w.shape[0] == x.shape[-1] else w.float().t()
        return x.float() @ w, None


def _fp32_gemma_rms_norm(hidden_size: int, eps: float) -> GemmaRMSNorm:
    """GemmaRMSNorm holding its weight in fp32, on the native forward path.

    Every norm weight in the Step-5 checkpoint is serialized as fp32, and the
    reference implementation keeps it that way. GemmaRMSNorm allocates with the
    default dtype instead, which rounds the weight to bf16; because the norm
    computes ``x * (1 + w)`` and these weights are centred on zero, rounding
    perturbs ``1 + w`` by up to ~8e-3 -- far above bf16 compute noise, on all
    four norms of all 92 layers.

    Device-specific GemmaRMSNorm kernels require the activation and the weight to
    share a dtype, so an fp32 weight also has to opt out of them. forward_native
    reduces in fp32 and returns the input dtype, which is the wanted semantics.
    """
    norm = GemmaRMSNorm(hidden_size, eps)
    norm.weight = nn.Parameter(
        torch.zeros(hidden_size, dtype=torch.float32), requires_grad=False
    )
    norm._forward_method = norm.forward_native
    return norm


class Step5FP8LinearMethod(LinearMethodBase):
    """``FP8_DENSE``: a bf16 linear run as an fp8 GEMM (ops/fp8_dense.py).

    Swapped in after the layer is built, so the layer is created and loaded as an
    unquantized bf16 linear; process_weights_after_loading then replaces the
    weight with fp8 + a per-output-channel scale and frees the bf16 copy. With
    ``post`` the owner quantizes instead (the fused qkvg weight).
    """

    def __init__(self, post: Callable[[], None] | None = None):
        self.post = post

    def create_weights(self, *args, **kwargs):
        raise NotImplementedError("swapped in after the layer is created")

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if self.post is not None:
            self.post()
            return
        from vllm_hcu.ops.step5.fp8_dense import quantize_weight_fp8

        w = layer.weight
        k, n = layer.input_size_per_partition, layer.output_size_per_partition
        if not _weight_is_kn(w, k, n):
            w = w.t()
        layer.fp8_wq, layer.fp8_ws = quantize_weight_fp8(w)
        layer.fp8_n = n
        _free_weight(layer.weight)

    def apply(
        self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        from vllm_hcu.ops.step5.fp8_dense import fp8_linear

        if isinstance(x, tuple):
            # Pre-quantized (xq, xs) from step5_swa_fused.
            xq, xs = x
            out = torch.ops.vllm.step5_fp8_gemm(xq, xs, layer.fp8_wq, layer.fp8_ws)
            if layer.fp8_n != out.shape[-1]:
                out = out[:, : layer.fp8_n]
            return out if bias is None else out + bias
        out = fp8_linear(x, layer.fp8_wq, layer.fp8_ws, layer.fp8_n)
        return out if bias is None else out + bias


def _weight_is_kn(w: torch.Tensor, k: int, n: int) -> bool:
    """Whether a bf16 linear weight is stored ``[in, out]`` (HCU VLLM_USE_NN)."""
    if k != n:
        return tuple(w.shape) == (k, n)
    from vllm_hcu.platforms import envs as henvs

    return bool(henvs.VLLM_USE_NN)


def _free_weight(p: Parameter) -> None:
    p.data = torch.empty(0, dtype=p.dtype, device=p.device)


def _use_fp8(*layers: nn.Module) -> None:
    for layer in layers:
        layer.quant_method = Step5FP8LinearMethod()


class Step5MLP(nn.Module):
    """Dense FFN, used both for the four non-MoE layers and the shared expert."""

    def __init__(
        self,
        config: ModelConfig,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        disable_tp: bool = False,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
            disable_tp=disable_tp,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
            disable_tp=disable_tp,
        )

        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()
        self.prefix = prefix
        self.hidden_size = hidden_size
        # (stream, input shape, SwigluStep output) left by the router
        # (BF16FP32RouterLinear.fuse_shared_expert) for the next forward. Not
        # keyed by data_ptr: the MoE op mutates its hidden_states, so after
        # functionalization the router and the shared expert see different
        # buffers holding the same values. The stream check rejects a stale
        # entry when the shared expert runs on the aux stream before the router.
        self.fused_act: tuple[
            int, torch.Size, torch.Tensor | tuple[torch.Tensor, torch.Tensor]
        ] | None = None
        self._fused_router_shared_max_m: int | None = None
        self.limit = None
        layer_idx = extract_layer_index(prefix)
        swiglu_limits_shared = getattr(config, "swiglu_limits_shared", None)
        if (
            swiglu_limits_shared
            and layer_idx < len(swiglu_limits_shared)
            and swiglu_limits_shared[layer_idx] is not None
            and swiglu_limits_shared[layer_idx] != 0
        ):
            self.limit = swiglu_limits_shared[layer_idx]
            self.act_fn = SwigluStepAndMul(limit=self.limit)

        supports = getattr(self.down_proj.quant_method, "supports_quanted_inputs", None)
        self._shared_output_int8 = (
            os.getenv("VLLM_HCU_STEP5_SHARED_INT8_EPILOGUE", "0") == "1"
            and MIXED_DENSE_INT8 and not MIXED_DENSE_DEQUANT
            and ".share_expert" in prefix and self.limit is not None
            and self.gate_up_proj.output_size_per_partition in (768, 3072)
            and getattr(self.down_proj, "input_is_parallel", False)
            and callable(supports) and supports()
        )
        self._shared_prefill_output_int8 = (
            os.getenv("VLLM_HCU_STEP5_PREFILL_SHARED_INT8", "0") == "1"
            and henvs.custom_ops_enabled()
            and ".share_expert" in prefix and self.limit is not None
            and self.gate_up_proj.output_size_per_partition == 3072
            and self.act_fn.enabled()
            and _can_consume_dynamic_int8(self.down_proj)
        )

    def enable_fused_router_shared(self, max_m: int) -> None:
        """Keep short fused-router batches on the stream that made the act."""
        self._fused_router_shared_max_m = max_m

    def requires_main_stream_for_fused_activation(
        self, hidden_states: torch.Tensor
    ) -> bool:
        max_m = getattr(self, "_fused_router_shared_max_m", None)
        return (
            max_m is not None
            and hidden_states.ndim == 2
            and hidden_states.shape[0] <= max_m
        )

    def cache_fused_router_activation(
        self, hidden_states: torch.Tensor, activation: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """Consume the explicit router result in the internal MoE path."""
        self.fused_act = (
            torch.cuda.current_stream().cuda_stream,
            hidden_states.shape,
            activation,
        )

    def pop_fused_router_activation(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        """Take a fresh activation on its producer stream, before any handoff."""
        fused, self.fused_act = self.fused_act, None
        if (
            fused is not None
            and fused[0] == torch.cuda.current_stream().cuda_stream
            and fused[1] == hidden_states.shape
        ):
            return fused[2]
        return None

    def forward_fused_router_activation(
        self, activation: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """The shared down projection reads only this independent activation."""
        if isinstance(activation, tuple):
            q, scale = activation
            # Native W8A8 consumes q/scale; this tensor carries only the logical
            # shape and output dtype. It does not dequantize or reread q.
            logical_input = q.new_empty(q.shape, dtype=torch.bfloat16)
            output, _ = self.down_proj._forward_with_hcu_quanted(
                logical_input, (q, scale),
            )
        else:
            output, _ = self.down_proj(activation)
        return output

    def forward(
        self, hidden_states: torch.Tensor,
        x_and_scale_quanted: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        intermediate_act = self.pop_fused_router_activation(hidden_states)
        if intermediate_act is None:
            if x_and_scale_quanted is None:
                gate_up, _ = self.gate_up_proj(hidden_states)
            else:
                gate_up, _ = self.gate_up_proj._forward_with_hcu_quanted(
                    hidden_states, x_and_scale_quanted,
                )
            prefill_epilogue = (
                getattr(self, "_shared_prefill_output_int8", False)
                and gate_up.is_cuda and gate_up.dtype == torch.bfloat16
                and gate_up.ndim == 2 and gate_up.is_contiguous()
                and 1024 < gate_up.shape[0] <= 32768
            )
            if getattr(self, "_shared_output_int8", False) or prefill_epilogue:
                from vllm_hcu.ops.step5 import router_shared_int8  # registers the custom op

                intermediate_act = torch.ops.vllm.step5_shared_int8_epilogue(
                    gate_up, None, None, 352, float(self.limit),
                    prefill_dense=prefill_epilogue,
                )
            else:
                intermediate_act = self.act_fn(gate_up)
        return self.forward_fused_router_activation(intermediate_act)


class Step5Attention(nn.Module):
    """GQA with qk-norm, a per-head sigmoid output gate, and partial rotary.

    ``quant_config`` reaches the three projections only for the mixed INT4/INT8
    checkpoint (MIXED_DENSE_INT8), where they are INT8 W8A8. Every weight here
    is bf16 in the fp8 checkpoints -- see the module docstring.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float | list[float] | None = 10000,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        rope_scaling: dict[str, Any] | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        sliding_window: int | None = None,
        use_head_wise_attn_gate: bool = False,
        layer_types: list = None,
        use_rope_layers: list = None,
        yarn_only_types: list = None,
        swa_num_attention_heads: int | None = None,
        partial_rotary_factor: float = 1.0,
        sparse_config: Any = None,
        dsa_state: Step4DSAState | None = None,
        dsa_slot: int | None = None,
        total_num_attention_heads: int | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        tp_size = get_tensor_model_parallel_world_size()
        self.layer_idx = extract_layer_index(prefix)
        if layer_types:
            enable_sliding_window = layer_types[self.layer_idx] == "sliding_attention"
        else:
            enable_sliding_window = self.layer_idx % 2 == 0
        if yarn_only_types and layer_types[self.layer_idx] not in yarn_only_types:
            rope_scaling = None

        if sliding_window is not None and enable_sliding_window:
            if swa_num_attention_heads is not None:
                num_heads = swa_num_attention_heads
                self.total_num_heads = swa_num_attention_heads
        else:
            sliding_window = None

        if isinstance(rope_theta, list):
            rope_theta = rope_theta[self.layer_idx]

        self.rank = get_tensor_model_parallel_rank()
        self.partial_rotary_factor = partial_rotary_factor
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Fewer KV heads than ranks: replicate. TP8 with 4 groups gives one
            # KV head per rank and two replicas per group.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        if rope_scaling is not None and not isinstance(rope_scaling, dict):
            raise ValueError("rope_scaling must be a dict for Step5Attention.")

        rope_parameters: dict[str, Any] = (
            dict(rope_scaling) if rope_scaling is not None else {}
        )
        rope_parameters.setdefault("rope_type", "default")
        rope_parameters["rope_theta"] = self.rope_theta
        rope_parameters["partial_rotary_factor"] = partial_rotary_factor

        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=max_position,
            rope_parameters=rope_parameters,
        )

        self.q_norm = _fp32_gemma_rms_norm(self.head_dim, rms_norm_eps)
        self.k_norm = _fp32_gemma_rms_norm(self.head_dim, rms_norm_eps)
        self.use_head_wise_attn_gate = use_head_wise_attn_gate
        self.register_buffer("qkvg_weight", None, persistent=False)
        self.register_buffer("qkvg_wq", None, persistent=False)
        self.register_buffer("qkvg_ws", None, persistent=False)
        self.register_buffer("qkvg_int8_weight", None, persistent=False)
        self.register_buffer("qkvg_int8_scale", None, persistent=False)
        if use_head_wise_attn_gate:
            self.g_proj = ColumnParallelLinear(
                hidden_size,
                self.total_num_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )
            self._maybe_fuse_qkvg()
            self._maybe_fuse_int8_qkvg()
        if FP8_DENSE:
            _use_fp8(self.o_proj)
            if self.qkvg_weight is not None:
                self.qkv_proj.quant_method = Step5FP8LinearMethod(
                    post=self._quantize_qkvg
                )
            else:
                _use_fp8(self.qkv_proj)
                if use_head_wise_attn_gate:
                    _use_fp8(self.g_proj)

        self.use_rope = True
        if use_rope_layers:
            self.use_rope = use_rope_layers[self.layer_idx]

        # 23 full_attention layers run DSA; the other 69 keep the platform's
        # default backend. attn_backend is a per-layer override that skips
        # get_attn_backend's automatic selection entirely.
        self.is_sparse_layer = dsa_state is not None and dsa_slot is not None
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=None,
            prefix=f"{prefix}.attn",
            per_layer_sliding_window=sliding_window,
            attn_type=attn_type,
            attn_backend=Step4SparseAttentionBackend if self.is_sparse_layer else None,
        )

        self.indexer: Step4Indexer | None = None
        if self.is_sparse_layer:
            if sliding_window is not None:
                raise ValueError(
                    f"layer {self.layer_idx} is both sliding and sparse; DSA "
                    f"applies to full_attention layers only"
                )
            # The indexer's parameters are attached to *this* module rather than
            # to a submodule, because that is where the checkpoint puts them.
            self.indexer = Step4Indexer(
                self,
                geometry=Step4DSAGeometry.from_config(sparse_config),
                state=dsa_state,
                dsa_slot=dsa_slot,
                num_kv_groups=self.num_kv_heads,
                hidden_size=hidden_size,
                tp_rank=self.rank,
                tp_size=tp_size,
                rms_norm_eps=rms_norm_eps,
                rope_theta=self.rope_theta,
                # The indexer rotates with the same theta and the same llama3
                # scaling as the layer it feeds, so it has to see the scaling
                # dict after the yarn_only_types filter above, not before.
                rope_scaling=rope_scaling,
                max_position=max_position,
                params_dtype=torch.get_default_dtype(),
                num_attention_heads=total_num_attention_heads or self.total_num_heads,
                use_lightop_spec_indexer=(
                    os.getenv("VLLM_STEP5_LIGHTOP_SPEC_INDEXER", "0") == "1"
                ),
            )

        self.max_position_embeddings = max_position
        # Sliding layers: q/k norm + RoPE + q quant + KV cache write in one op.
        self.swa_fused_qk = SWA_FUSED_QK and _get_step5_swa_fused().can_use(self)
        # Gate + fp8 quant of the o_proj input as one op (folded into the SWA
        # decode combine when swa_fused_qk); needs the fused qkvg fp8 GEMM.
        self.fused_gate = (
            FUSED_GATE
            and FP8_DENSE
            and use_head_wise_attn_gate
            and self.qkvg_weight is not None
            and isinstance(self.o_proj.quant_method, Step5FP8LinearMethod)
            and self.num_heads & (self.num_heads - 1) == 0
        )
        self.int8_gate_quant = (
            self.qkvg_int8_weight is not None
            and _can_fuse_int8_attention_gate(self.o_proj)
        )
        if self.int8_gate_quant:
            # AOT graph loading needs the operator/schema before any forward.
            from vllm_hcu.ops.step5 import attention_int8 as _attention_int8  # noqa: F401
        self.swa_int8_epilogue = (
            self.int8_gate_quant and self.swa_fused_qk
            and _get_step5_swa_fused().INT8_EPILOGUE
        )
        self.dsa_gate_quant_no_copy = False
        if henvs.optional_custom_op_enabled(
            os.getenv("VLLM_HCU_STEP5_DSA_GATE_QUANT_NO_COPY", "0") == "1"
        ):
            from vllm_hcu.models import step5_dsa_gate_quant

            self.dsa_gate_quant_no_copy = step5_dsa_gate_quant.configured_for(self)
            if self.dsa_gate_quant_no_copy:
                step5_dsa_gate_quant.require_graph_boundary()

        # Step-5 uses 1/3 on full-attention layers, so take the rotary width from
        # get_rope (int(head_size * factor)) instead of assuming 1 or 1/2.
        self.rotary_dim = getattr(
            self.rotary_emb,
            "rotary_dim",
            int(self.head_dim * self.partial_rotary_factor),
        )

    def _maybe_fuse_qkvg(self) -> None:
        if not FUSE_QKVG:
            return
        try:
            from vllm_hcu.platforms import envs as henvs
        except ImportError:
            return
        # The fused GEMM bypasses both linear methods and their bias handling.
        # Keep those methods for biased or incompatible projections.
        if self.qkv_proj.bias is not None or self.g_proj.bias is not None:
            return
        wq, wg = self.qkv_proj.weight, self.g_proj.weight
        if (
            not henvs.VLLM_USE_NN
            or wq.dim() != 2
            or wg.dim() != 2
            or wq.shape[0] != wg.shape[0]
            or wq.dtype != wg.dtype
            or wq.device != wg.device
            or wq.dtype not in (torch.bfloat16, torch.float16)
        ):
            return
        nq = wq.shape[1]
        fused = torch.empty(
            wq.shape[0], nq + wg.shape[1], dtype=wq.dtype, device=wq.device
        )
        wq.data = fused[:, :nq]
        wg.data = fused[:, nq:]
        self.register_buffer("qkvg_weight", fused, persistent=False)

    def _maybe_fuse_int8_qkvg(self) -> None:
        """Share checkpoint storage for one W8A8 QKV+gate GEMM, without requant."""
        if not MIXED_DENSE_INT8 or MIXED_DENSE_DEQUANT or not FUSE_QKVG:
            return
        from vllm_hcu.platforms import envs as henvs

        if not (henvs.VLLM_HCU_USE_CUSTOM_OPS
                and henvs.VLLM_HCU_USE_CUSTOM_QUANTIZATION_GEMM):
            return
        qkv, gate = self.qkv_proj, self.g_proj
        if qkv.bias is not None or gate.bias is not None:
            return
        wq, wg = qkv.weight, gate.weight
        sq, sg = getattr(qkv, "weight_scale", None), getattr(gate, "weight_scale", None)
        if (
            wq.dtype != torch.int8 or wg.dtype != torch.int8
            or sq is None or sg is None
            or sq.dtype != torch.float32 or sg.dtype != torch.float32
            or wq.ndim != 2 or wg.ndim != 2
            or wq.device != wg.device or sq.device != wq.device or sg.device != wq.device
            or sq.numel() != wq.shape[0] or sg.numel() != wg.shape[0]
            or wq.shape[1] != wg.shape[1]
            or wq.shape[0] != self.q_size + 2 * self.kv_size
            or wg.shape[0] != self.num_heads
        ):
            return
        # Existing TP loaders fill these views, including KV-head replication.
        # Pad only N; the original parameters/loaders still own the logical
        # rows. TP4 uses the measured native fast path, while e.g. TP8 keeps
        # its existing sixteen-channel alignment and replicated KV-head views.
        nq, ng = wq.shape[0], wg.shape[0]
        tuned = wq.shape[1] == 4096 and nq + ng == 3472 and INT8_QKVG_PAD256
        prefill_qkvg = _PREFILL_PAD2048 and wq.shape[1] == 4096 and nq + ng == 13888
        align = 256 if tuned or prefill_qkvg else 16
        if prefill_qkvg:
            logger.info_once("Step5 TP1 prefill INT8 QKVG: N=13888 padded to 14080")
        n = ((nq + ng + align - 1) // align) * align
        fused = torch.zeros((n, wq.shape[1]), dtype=torch.int8, device=wq.device)
        scales = (
            torch.ones((n, 1), dtype=torch.float32, device=wq.device)
            if tuned or prefill_qkvg else torch.zeros((n, 1), dtype=torch.float32, device=wq.device)
        )
        wq.data, wg.data = fused[:nq], fused[nq:nq + ng]
        sq.data = scales[:nq].view(sq.shape)
        sg.data = scales[nq:nq + ng].view(sg.shape)
        self.qkvg_int8_weight, self.qkvg_int8_scale = fused, scales

    def _quantize_int8_indexer(self) -> None:
        """Append load-time channel-INT8 indexer rows after linear finalization."""
        if not INT8_QKV_INDEXER or self.indexer is None:
            return
        if getattr(self, "_int8_indexer_fused", False):
            return
        if (
            not MIXED_DENSE_INT8 or MIXED_DENSE_DEQUANT
            or self.qkvg_int8_weight is None
        ):
            raise ValueError(
                "Step5 INT8 indexer fusion requires mixed INT8 QKVG and custom ops"
            )

        projections = (
            self.sparse_indexer_q, self.sparse_indexer_k,
            self.sparse_indexer_z, self.sparse_indexer_w,
        )
        k = self.qkvg_int8_weight.shape[1]
        if any(
            layer.weight.ndim != 2 or layer.weight.shape[1] != k
            or layer.weight.device != self.qkvg_int8_weight.device
            or not layer.weight.is_floating_point()
            for layer in projections
        ):
            raise ValueError("Step5 INT8 indexer has incompatible q/k/z/w weights")

        # Match the original merged projection: even checkpoint FP32 w is
        # rounded to activation BF16 before it participates in a GEMM.
        with torch.no_grad():
            indexer = torch.cat(
                [layer.weight.detach().to(torch.bfloat16) for layer in projections],
                dim=0,
            ).float()
            if not bool(torch.isfinite(indexer).all()):
                raise ValueError("Step5 INT8 indexer weights must be finite")
            indexer_scale = indexer.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            indexer_q = torch.round(indexer / indexer_scale).clamp_(-127, 127).to(torch.int8)

            # Discard any old QKVG padding; the indexer begins immediately
            # after the logical QKV+gate rows, never in a new gap.
            nq = self.q_size + 2 * self.kv_size
            logical_qkvg = nq + self.num_heads
            self.idx_off, self.idx_n = logical_qkvg, indexer_q.shape[0]
            logical_n = self.idx_off + self.idx_n
            if _PREFILL_PAD2048 and k == 4096 and logical_n == 18512:
                # Keep fused indexer columns contiguous and round N to 73 x 256.
                align = 256
            else:
                align = 256 if INT8_QKVG_PAD256 else 16
            n = ((logical_n + align - 1) // align) * align
            fused = torch.zeros((n, k), dtype=torch.int8, device=indexer_q.device)
            scales = torch.ones((n, 1), dtype=torch.float32, device=indexer_q.device)
            fused[:logical_qkvg].copy_(self.qkvg_int8_weight[:logical_qkvg])
            scales[:logical_qkvg].copy_(self.qkvg_int8_scale[:logical_qkvg])
            fused[self.idx_off:logical_n].copy_(indexer_q)
            scales[self.idx_off:logical_n].copy_(indexer_scale)

            # Rebind the original Parameter owners too, so the superseded
            # QKVG allocation does not remain alive through their views.
            for layer, start, end in (
                (self.qkv_proj, 0, nq),
                (self.g_proj, nq, logical_qkvg),
            ):
                layer.weight.data = fused[start:end]
                layer.weight_scale.data = scales[start:end].view(layer.weight_scale.shape)
            self.qkvg_int8_weight, self.qkvg_int8_scale = fused, scales
            self.indexer.pre_projected = True
            self.indexer._merged_w = None
            self.indexer._param_cache = None
            for layer in projections:
                _free_weight(layer.weight)
            self._int8_indexer_fused = True
        logger.info(
            "Step5 layer %s: QKVG/indexer fused INT8, logical N=%s, padded N=%s",
            self.layer_idx, logical_n, n,
        )

    def _quantize_qkvg(self) -> None:
        from vllm_hcu.ops.step5.fp8_dense import quantize_weight_fp8

        w = self.qkvg_weight
        if QKV_INDEXER and self.indexer is not None:
            # [q; k; z; w] as in Step4Indexer._merged_projection (w rounded to
            # bf16 first), stored [out, in]; qkvg_weight is [in, out].
            parts = (
                self.sparse_indexer_q.weight,
                self.sparse_indexer_k.weight,
                self.sparse_indexer_z.weight,
                self.sparse_indexer_w.weight.to(w.dtype),
            )
            idx = torch.cat([t.detach().to(w.dtype) for t in parts], 0)
            self.idx_off = w.shape[1]
            self.idx_n = idx.shape[0]
            w = torch.cat([w, idx.t()], 1)
            self.indexer.pre_projected = True
            for lin in (
                self.sparse_indexer_q, self.sparse_indexer_k, self.sparse_indexer_z
            ):
                _free_weight(lin.weight)
        self.qkvg_wq, self.qkvg_ws = quantize_weight_fp8(w)
        self.qkvg_weight = None
        _free_weight(self.qkv_proj.weight)
        _free_weight(self.g_proj.weight)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        x_and_scale_quanted: tuple[torch.Tensor, torch.Tensor] | None = None,
        rs_norm_inputs=None,
    ) -> torch.Tensor:
        if x_and_scale_quanted is not None and self.qkvg_int8_weight is None:
            raise ValueError("prequantized Step5 attention requires INT8 QKVG weights")
        if self.qkvg_int8_weight is not None:
            from vllm_hcu.model_executor.layers.quantization.int8_runtime import (
                apply_int8_linear,
            )

            qkvg = apply_int8_linear(
                hidden_states, self.qkvg_int8_weight, self.qkvg_int8_scale,
                torch.bfloat16,
                x_and_scale_quanted=x_and_scale_quanted,
            )
            nqkv = self.q_size + 2 * self.kv_size
            qkv = qkvg[..., :nqkv]
            extra_dims = qkvg[..., nqkv:nqkv + self.num_heads]
        elif self.qkvg_wq is not None:
            from vllm_hcu.ops.step5.fp8_dense import fp8_linear

            # N is padded; slice instead of split.
            qkvg = fp8_linear(hidden_states, self.qkvg_wq, self.qkvg_ws)
            nqkv = self.q_size + 2 * self.kv_size
            qkv = qkvg[..., :nqkv]
            extra_dims = qkvg[..., nqkv : nqkv + self.num_heads]
        elif self.qkvg_weight is not None:
            qkvg = torch.matmul(hidden_states, self.qkvg_weight)
            qkv, extra_dims = qkvg.split(
                [self.q_size + 2 * self.kv_size, self.num_heads], dim=-1
            )
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            extra_dims = None
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.swa_fused_qk:
            int8_epilogue = self.swa_int8_epilogue and torch.compiler.is_compiling()
            attn_output = _get_step5_swa_fused().forward(
                self,
                positions,
                qkv,
                v,
                k,
                gate=extra_dims if self.fused_gate or int8_epilogue else None,
                int8_output=int8_epilogue,
            )
            return self._gate_o_proj(attn_output, extra_dims, hidden_states, rs_norm_inputs)
        if FUSED_ATTN_QK_NORM_ROPE and can_fuse_attention_qk_norm_rope(
            self, q, k, positions
        ):
            q, k = torch.ops.vllm.step5_attention_qk_norm_rope(
                q, k, self.q_norm.weight, self.k_norm.weight,
                self.rotary_emb.cos_sin_cache, positions,
                self.head_dim, self.rotary_emb.rotary_dim,
                self.q_norm.variance_epsilon, self.k_norm.variance_epsilon,
                self.rotary_emb.is_neox_style, False,
            )
        else:
            q_by_head = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
            q_by_head = self.q_norm(q_by_head.contiguous())
            q = q_by_head.view(q.shape)

            k_by_head = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
            k_by_head = self.k_norm(k_by_head.contiguous())
            k = k_by_head.view(k.shape)
            if self.use_rope:
                q, k = self.rotary_emb(positions, q, k)
        if self.indexer is not None:
            # Publishes layer.attn.step4_sparse_plan, which the DSA backend
            # reads. It needs hidden_states, which Attention.forward never sees
            # (or, with QKV_INDEXER, its projection's columns of qkvg).
            if self.indexer.pre_projected:
                idx = qkvg[..., self.idx_off : self.idx_off + self.idx_n]
                self.indexer.forward(idx, positions)
            else:
                self.indexer.forward(hidden_states, positions)
        if self.dsa_gate_quant_no_copy:
            from vllm_hcu.models import step5_dsa_gate_quant

            if step5_dsa_gate_quant.can_use(self, q, extra_dims):
                quantized = step5_dsa_gate_quant.forward(self, q, k, v, extra_dims)
                return self._gate_o_proj(quantized, extra_dims, hidden_states, rs_norm_inputs)
        attn_output = self.attn(q, k, v)
        return self._gate_o_proj(attn_output, extra_dims, hidden_states, rs_norm_inputs)

    def _gate_o_proj(
        self,
        attn_output: torch.Tensor,
        extra_dims: torch.Tensor | None,
        hidden_states: torch.Tensor,
        rs_norm_inputs=None,
    ) -> torch.Tensor:
        if isinstance(attn_output, tuple):
            # Already gated and quantized (step5_swa_fused, fused_gate).
            if attn_output[0].dtype == torch.int8:
                # Only metadata is read from input; the explicit pair owns
                # the payload/scale and the provider retains BF16 output.
                if getattr(self, "_owner_projection_group", None) is not None:
                    if rs_norm_inputs is not None:
                        if getattr(self,'_step5_rs_slots_enabled',False):
                            return torch.ops.vllm.step5_projection_rs_norm_slots.default(*attn_output,self.o_proj.weight,
                                self.o_proj.weight_scale,*rs_norm_inputs,*self._owner_projection_group,self.layer_idx)
                        return torch.ops.vllm.step5_projection_rs_norm.default(*attn_output, self.o_proj.weight,
                            self.o_proj.weight_scale, *rs_norm_inputs, *self._owner_projection_group)
                    return torch.ops.vllm.step5_int8_projection_rs.default(*attn_output, self.o_proj.weight,
                                              self.o_proj.weight_scale, *self._owner_projection_group)
                output, _ = self.o_proj._forward_with_hcu_quanted(
                    attn_output[0], attn_output
                )
                return self._finish_projection(output, rs_norm_inputs)
            output, _ = self.o_proj(attn_output)
            return self._finish_projection(output, rs_norm_inputs)
        if self.fused_gate and extra_dims is not None:
            output, _ = self.o_proj(
                _get_step5_swa_fused().gate_quant(
                    attn_output.view(-1, attn_output.shape[-1]), extra_dims
                )
            )
            return self._finish_projection(output, rs_norm_inputs)
        # Inductor keeps sigmoid in FP32 through the multiply; eager PyTorch
        # rounds the sigmoid tensor to BF16 first. The fused gate+quant op
        # matches the compiled BF16 gate followed by the LightOp quant, and the
        # usable_* guard keeps unsupported layouts on the framework path, so
        # the same VLLM_STEP5_INT8_ATTN_GATE_QUANT switch drives both modes.
        if (
            self.int8_gate_quant
            and extra_dims is not None
        ):
            from vllm_hcu.ops.step5.attention_int8 import (
                gate_quant_int8,
                usable_gate_quant_int8,
            )

            if usable_gate_quant_int8(attn_output, extra_dims):
                quantized = gate_quant_int8(attn_output, extra_dims)
                # The prequantized contract skips another input quantizer.
                # Keep RowParallelLinear's bias, TP reduction and return ABI.
                if getattr(self, "_owner_projection_group", None) is not None:
                    if rs_norm_inputs is not None:
                        if getattr(self,'_step5_rs_slots_enabled',False):
                            return torch.ops.vllm.step5_projection_rs_norm_slots.default(*quantized,self.o_proj.weight,
                                self.o_proj.weight_scale,*rs_norm_inputs,*self._owner_projection_group,self.layer_idx)
                        return torch.ops.vllm.step5_projection_rs_norm.default(*quantized, self.o_proj.weight,
                            self.o_proj.weight_scale, *rs_norm_inputs, *self._owner_projection_group)
                    return torch.ops.vllm.step5_int8_projection_rs.default(*quantized, self.o_proj.weight,
                                              self.o_proj.weight_scale, *self._owner_projection_group)
                output, _ = self.o_proj._forward_with_hcu_quanted(
                    attn_output, quantized
                )
                return self._finish_projection(output, rs_norm_inputs)
        if self.use_head_wise_attn_gate:
            if extra_dims is None:
                extra_dims, _ = self.g_proj(hidden_states)
            output = (
                attn_output.view(*attn_output.shape[:-1], self.num_heads, self.head_dim)
                * extra_dims.unsqueeze(-1).sigmoid()
            )
            attn_output = output.view(*attn_output.shape)
        output, _ = self.o_proj(attn_output)
        return self._finish_projection(output, rs_norm_inputs)

    def _finish_projection(self, output, rs_norm_inputs=None):
        group = getattr(self, "_owner_projection_group", None)
        if group is None:
            return output
        from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import attention_rs_op
        reduced=attention_rs_op()(output, *group)
        if rs_norm_inputs is not None:
            return torch.ops.vllm.step5_add_norm_quant_int8.default(reduced,*rs_norm_inputs)
        return reduced



def _step5_moe_reduce_policy(tp_size: int, dp_size: int) -> tuple[bool, bool]:
    """Return combined-reduce and per-path-reduce settings for Step5 MoE."""
    fuse_all_reduce = tp_size > 1 and dp_size == 1
    return fuse_all_reduce, not fuse_all_reduce


class FusedMoEBlock(nn.Module):
    """Router + shared expert + 352 routed experts.

    ``quant_config`` reaches ``FusedMoE`` and nothing else: the expert weights are
    the only fp8 tensors in the checkpoint. Layers 88-90 keep bf16 experts; the
    block checkpoint lists them in ``modules_to_not_convert`` and the channel one
    in the compressed-tensors ``ignore`` list. Either way the layer resolves to an
    unquantized method for those three ``FusedMoE`` instances.

    Note the ``ignore`` list is matched against the *unfused* expert names vLLM
    synthesises (``...moe.experts.0.gate_proj``), not against this module's
    ``...moe.experts`` prefix.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ):
        super().__init__()

        self.tp_size = get_tensor_model_parallel_world_size()
        self.layer_idx = extract_layer_index(prefix)

        self.ep_size = get_ep_group().device_group.size()
        self.ep_rank = get_ep_group().device_group.rank()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        if os.environ.get("VLLM_HCU_STEP5_W4A8_PROFILE"):
            from vllm_hcu.model_executor.layers.quantization.step5_gptq_w4a8 import moe_quant_config

            quant_config = moe_quant_config(vllm_config)

        self.hidden_size = config.hidden_size
        self.enable_eplb = parallel_config.enable_eplb
        self.n_routed_experts = config.moe_num_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = (
            self.physical_expert_start + self.n_local_physical_experts
        )

        if self.tp_size > config.moe_num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.moe_num_experts}."
            )

        if BF16_ROUTER:
            self.gate = BF16FP32RouterLinear(
                config.hidden_size, config.moe_num_experts, prefix=f"{prefix}.gate"
            )
        else:
            self.gate = FP32ReplicatedLinear(
                config.hidden_size,
                config.moe_num_experts,
                bias=False,
                quant_config=None,
                params_dtype=torch.float32,  # Use FP32 for higher precision.
                prefix=f"{prefix}.gate",
            )
        self.use_moe_router_bias = config.use_moe_router_bias
        assert self.use_moe_router_bias, "Only support use_moe_router_bias is true."
        self.routed_scaling_factor = config.moe_router_scaling_factor
        self.router_bias = nn.Parameter(
            torch.zeros(config.moe_num_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.need_fp32_gate = config.need_fp32_gate
        assert self.need_fp32_gate, (
            "Router logits must use FP32 precision for numerical stability."
        )

        activation = "silu"
        swiglu_limits = config.swiglu_limits or []
        swiglu_limit = (
            swiglu_limits[self.layer_idx]
            if self.layer_idx < len(swiglu_limits)
            else None
        )
        if swiglu_limit not in (None, 0):
            swiglu_limit = float(swiglu_limit)
            assert swiglu_limit == 7.0, (
                "Swiglu limit in fused moe block only support 7.0 now."
            )
            activation = "swiglustep"

        self.fuse_all_reduce, reduce_results = _step5_moe_reduce_policy(
            self.tp_size, get_dp_group().world_size
        )
        from vllm_hcu.model_executor.layers.fused_moe.step5_w4a8_policy import uses_step5_deepep
        self._step5_deepep = (uses_step5_deepep(vllm_config)
                             and vllm_config.parallel_config.enable_expert_parallel
                             and get_ep_group().world_size > 1)
        self._step5_ht_norm_quant = (
            HT_FFN_NORM_INT8 and self._step5_deepep and self.tp_size == 1
            and vllm_config.parallel_config.all2all_backend == "deepep_high_throughput"
        )
        # LL routed tokens are uniquely owned across TP. For the ordinary
        # replicated residual path, sum shared TP partials and restore routed
        # owners together in one TP collective instead of ReduceScatter + AG.
        from vllm_hcu.model_executor.layers.fused_moe.step5_ll_topology import uses_step5_ll_fused_restore
        from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import uses_replicated_shared_ll_restore
        self._step5_ll_fused_restore = (
            self._step5_deepep
            and (uses_step5_ll_fused_restore(vllm_config)
                 or uses_replicated_shared_ll_restore(vllm_config))
            and get_ep_group().world_size == (
                self.tp_size * vllm_config.parallel_config.data_parallel_size
            )
        )
        from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import replicated_shared_enabled
        self._step5_replicated_shared = replicated_shared_enabled(vllm_config, prefix)
        if self._step5_replicated_shared and (
            not self._step5_deepep
            or get_ep_group().world_size != (
                self.tp_size * vllm_config.parallel_config.data_parallel_size)
            or not isinstance(self.gate, BF16FP32RouterLinear)
        ):
            raise ValueError("Replicated shared RS/AG requires Step5 LL experts and the BF16/FP32 router")
        self.effective_sequence_parallel = (
            (vllm_config.compilation_config.pass_config.enable_sp or self._step5_deepep)
            and self.tp_size > 1
        )
        # Outside SP, FusedMoE owns the shared expert (as 0.21's step4.py did): the
        # runner adds shared + routed before its single TP all-reduce -- under DP>1
        # one all-reduce per layer instead of two -- and can run the shared expert
        # on the aux stream alongside the gate, router and routed experts.
        self.fold_shared_expert = not self.effective_sequence_parallel and not self._step5_deepep
        if self.fold_shared_expert or self._step5_deepep:
            self.fuse_all_reduce = False
        self.share_expert = Step5MLP(
            config=config,
            hidden_size=self.hidden_size,
            intermediate_size=config.share_expert_dim,
            hidden_act="silu",
            reduce_results=False if self.fold_shared_expert or self._step5_deepep else reduce_results,
            # The shared expert is bf16 in both fp8 checkpoints and INT8 W8A8 in
            # the mixed one. Do not rely on the ignore list either way:
            # hf_to_vllm_mapper renames it to ".moe.share_expert.", which the
            # channel checkpoint's regex ("layers.N.share_expert.") does not
            # match, so it would be built as fp8 and the bf16 weights cast into
            # it with no scale. MIXED_DENSE_INT8 opts in explicitly instead.
            quant_config=_dense_quant_config(vllm_config),
            prefix=f"{prefix}.share_expert",
            disable_tp=self._step5_replicated_shared,
        )
        if self._step5_replicated_shared:
            from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import validate_replicated_shared_projection
            validate_replicated_shared_projection(self.share_expert, config.share_expert_dim)
        if (
            FUSED_ROUTER_SHARED
            and isinstance(self.gate, BF16FP32RouterLinear)
            and (self.fold_shared_expert or self._step5_ll_fused_restore
                 or self._step5_replicated_shared)
            and self.share_expert.limit is not None
            and (
                self.share_expert.gate_up_proj.weight.dtype == torch.bfloat16
                or _can_fuse_int8_shared_expert(self.share_expert)
            )
        ):
            self.gate.fuse_shared_expert(self.share_expert)
        custom_routing_function = functools.partial(
            router_bias_func,
            router_bias=self.router_bias,
            routed_scaling_factor=config.moe_router_scaling_factor,
            # Zero weights do not suppress native DeepEP dispatch. NaN dummy
            # rows must use its skip sentinel rather than eight copies of ID 0,
            # which can overflow the per-expert LL receive capacity.
            nan_row_i_out=-1 if self._step5_deepep else 0,
            indices_dtype=torch.int64 if self._step5_deepep else torch.int32,
        )
        self.experts = FusedMoEFactory(
            # LL owns only a TP token slice; compute fused shared/router on
            # the full shared input outside the routed-only runner.
            gate=None if (self._step5_ll_fused_restore or self._step5_replicated_shared) else self.gate,
            num_experts=config.moe_num_experts,
            top_k=config.moe_top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=True if self.fold_shared_expert else reduce_results,
            shared_experts=self.share_expert if self.fold_shared_expert else None,
            renormalize=config.norm_expert_weight,
            quant_config=quant_config,
            activation=activation,
            prefix=f"{prefix}.experts",
            scoring_func=getattr(config, "moe_router_activation", "sigmoid"),
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=config.moe_router_scaling_factor,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            is_sequence_parallel=self.effective_sequence_parallel,
            router_logits_dtype=torch.float32,
            custom_routing_function=custom_routing_function,
        )

        from vllm_hcu.model_executor.layers.fused_moe.step5_ll_eplb_policy import install_int64_eplb_mapping
        install_int64_eplb_mapping(self.experts.router, vllm_config)

        if self._step5_ll_fused_restore or self._step5_replicated_shared:
            from vllm_hcu.model_executor.layers.fused_moe.step5_ll_runtime import router_shared_op
            router_shared_op()
            self.experts._hcu_step5_ll_router_shared = self._ll_router_shared_eager

        self._joint_shared_routing = (
            self._step5_replicated_shared and getattr(self.gate, "_fused_shared_int8", False)
            and self.share_expert._shared_output_int8
            and self.share_expert.gate_up_proj.output_size_per_partition == 3072
        )
        if self._joint_shared_routing:
            from vllm_hcu.model_executor.layers.fused_moe.step5_ll_runtime import shared_topk_op
            shared_topk_op()
            self.experts._hcu_step5_ll_shared_topk = self._ll_shared_topk_eager

    def _ll_shared_topk_eager(self, x, xq, xs, topk, int64_ids):
        from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter
        from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import owner_execution
        from vllm_hcu.ops.step5.router_shared_int8 import (
            router_shared_int8_selected, usable_router_shared_int8,
        )
        router = self.experts.router
        layer = self.share_expert.gate_up_proj
        dtype = torch.int64 if int64_ids else torch.int32
        # Only a committed load-only EPLB permutation can use column zero.
        # Other EPLB modes need the router's replica selection or counters.
        static_map = getattr(router.eplb_state, "_hcu_static_single_expert_map", None)
        if (henvs.optional_custom_op_enabled() and type(router) is CustomRoutingRouter
                and getattr(router.custom_routing_function, "func", None) is router_bias_func
                and (router.eplb_state is None or (
                    static_map is not None and static_map.device == x.device
                    and static_map.shape == (self.gate.weight.shape[1],)
                ))
                and getattr(self.gate, "_rsg_int8_workspace", None) is not None
                and router.capture_fn is None and router._routing_replay_out is None
                and _can_fuse_int8_shared_expert(self.share_expert)
                and self.share_expert.requires_main_stream_for_fused_activation(x)
                and self.router_bias.is_contiguous() and self.router_bias.device == x.device
                and 0 < topk <= self.gate.weight.shape[1] <= 1024
                and usable_router_shared_int8(x, self.gate.weight, layer.weight,
                                              layer.weight_scale, self.share_expert.limit)):
            self.share_expert.fused_act = None
            with owner_execution():
                q, scale, weights, ids = router_shared_int8_selected(
                    x, self.gate.weight, layer.weight, layer.weight_scale,
                    *self.gate._rsg_int8_workspace, self.share_expert.limit,
                    xq, xs, self.router_bias, topk, router.renormalize,
                    self.routed_scaling_factor, dtype, static_map,
                )
                shared = self.share_expert.forward_fused_router_activation((q, scale))
            return shared, weights, ids

        shared, logits = self._ll_router_shared_eager(x, xq, xs)
        weights, ids = router.select_experts(
            x, logits, topk_indices_dtype=dtype,
        )
        return shared, weights, ids

    def _ll_router_shared_eager(self, full_input, xq=None, xs=None):
        """Keep shape-dependent dispatch inside the opaque runtime boundary."""
        quanted = None if xq is None else (xq, xs)
        if getattr(self, "_step5_replicated_shared", False):
            # full_input is already this rank's owner slice. The replicated
            # shared weights use all 1536 channels; router rows must NOT be
            # divided by TP a second time, including after large-shape warmup.
            from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import owner_execution
            with owner_execution():
                if self.share_expert.requires_main_stream_for_fused_activation(full_input):
                    logits, activation = self.gate(full_input, x_and_scale_quanted=quanted)
                    shared = (self.share_expert.forward_fused_router_activation(activation)
                              if activation is not None else self.share_expert(
                                  full_input, x_and_scale_quanted=quanted))
                else:
                    shared = self.share_expert(full_input, x_and_scale_quanted=quanted)
                    logits = self.gate._gemm(full_input, self.gate.weight)
                return shared, logits
        if self.share_expert.requires_main_stream_for_fused_activation(full_input):
            if (self.tp_size == 4 and getattr(self.gate, "_fused_shared_int8", False)
                    and self.share_expert._shared_output_int8):
                # All rows need the TP-sharded shared projection. Only the
                # local rows need router logits before the LL dispatch.
                self.share_expert.fused_act = None
                fused = self.gate._forward_fused_shared(
                    full_input, quanted, router_tp_size=self.tp_size,
                    router_tp_rank=get_tp_group().rank_in_group,
                )
                if fused is not None:
                    logits, activation = fused
                    return self.share_expert.forward_fused_router_activation(activation), logits
            logits, activation = self.gate(full_input, x_and_scale_quanted=quanted)
            shared = (self.share_expert.forward_fused_router_activation(activation)
                      if activation is not None else self.share_expert(
                          full_input, x_and_scale_quanted=quanted))
            # logits is newly allocated inside this opaque op. Its owner view
            # does not alias any op input, so the generic chunk op's mandatory
            # no-pad clone is unnecessary here.
            rows = (logits.shape[0] + self.tp_size - 1) // self.tp_size
            if logits.shape[0] % self.tp_size:
                logits = torch.nn.functional.pad(
                    logits, (0, 0, 0, rows * self.tp_size - logits.shape[0]))
            return shared, logits.narrow(0, get_tp_group().rank_in_group * rows, rows)
        shared = self.share_expert(full_input, x_and_scale_quanted=quanted)
        owner = sequence_parallel_chunk(full_input)
        return shared, self.gate._gemm(owner, self.gate.weight)

    @property
    def routed_experts(self):
        """Expose the normal RoutedExperts owner to static EPLB loading."""
        return self.experts.routed_experts

    @property
    def eplb_state(self):
        """Use the same layer state as the normal MoERunner router."""
        return self.experts.eplb_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_is_sequence_parallel: bool = False,
        shared_x_and_scale_quanted: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return (shared, routed); shared is None when FusedMoE already added it."""
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)
        if getattr(self, "_step5_replicated_shared", False):
            if not input_is_sequence_parallel:
                raise ValueError("Replicated shared MoE requires attention RS token owners")
            xq, xs = ((None, None) if shared_x_and_scale_quanted is None
                      else shared_x_and_scale_quanted)
            if (self._joint_shared_routing and not self.experts._quant_method.is_monolithic
                    and not self.experts.do_naive_dispatch_combine and self.experts.moe_config.pcp_size == 1):
                dtype = self.experts._quant_method.topk_indices_dtype or torch.int32
                if dtype in (torch.int32, torch.int64):
                    shared, weights, indices = torch.ops.vllm.step5_ll_shared_topk.default(
                        hidden_states, xq, xs, self.experts.layer_name,
                        self.experts.router.top_k, dtype == torch.int64,
                    )
                    routed = self.experts(
                        hidden_states=hidden_states, router_logits=None,
                        topk_weights=weights, topk_ids=indices,
                    )
                    return shared, routed
            # tp_size=1 describes router output rows in this opaque op, not
            # the distributed group: all local rows need their own logits.
            shared, logits = torch.ops.vllm.step5_ll_router_shared.default(
                hidden_states, xq, xs, self.experts.layer_name,
                1, self.gate.weight.shape[1])
            routed = self.experts(hidden_states=hidden_states, router_logits=logits)
            return shared, routed
        shared_kwargs = {}
        if shared_x_and_scale_quanted is not None:
            if (not (self.fold_shared_expert or self._step5_ll_fused_restore
                     or self._step5_ht_norm_quant)
                    or input_is_sequence_parallel):
                raise ValueError("shared Norm+INT8 requires an unsharded shared input")
            shared_kwargs = dict(
                shared_input_quanted=shared_x_and_scale_quanted[0],
                shared_input_scale=shared_x_and_scale_quanted[1],
            )
        if self._step5_deepep:
            # Shared weights are TP-sharded, whereas routed experts are EP-
            # sharded. Compute shared partials over the same full token order
            # on every TP rank; reduce-scatter them to the routed token owners.
            # This is independent of compiler SP: each unique token enters
            # DeepEP once even when enable_sp=False.
            from vllm_hcu.model_executor.layers.fused_moe.step5_deepep import shared_expert_token_slice
            full_input = (tensor_model_parallel_all_gather(hidden_states, dim=0)
                          if input_is_sequence_parallel and self.tp_size > 1
                          else hidden_states)
            routed_input = (hidden_states if input_is_sequence_parallel or self.tp_size == 1
                            else sequence_parallel_chunk(hidden_states))
            if self._step5_ll_fused_restore and not input_is_sequence_parallel:
                xq, xs = (None, None) if shared_x_and_scale_quanted is None else shared_x_and_scale_quanted
                shared, logits = torch.ops.vllm.step5_ll_router_shared.default(
                    full_input, xq, xs, self.experts.layer_name,
                    self.tp_size, self.gate.weight.shape[1])
                routed = self.experts(hidden_states=routed_input, router_logits=logits)
                return shared, routed
            shared = self.share_expert(
                full_input, x_and_scale_quanted=shared_x_and_scale_quanted)
            if not self._step5_ll_fused_restore or input_is_sequence_parallel:
                shared = shared_expert_token_slice(shared, get_tp_group())
            if self.experts.is_internal_router:
                routed = self.experts(hidden_states=routed_input, router_logits=routed_input)
            else:
                if (self._step5_ll_fused_restore
                        and isinstance(self.gate, BF16FP32RouterLinear)
                        and routed_input.dtype == torch.bfloat16
                        and self.gate.weight.shape[0] == routed_input.shape[-1]):
                    # A full batch outside the fusion range must not compute
                    # an unused shared activation on its smaller owner slice.
                    logits = self.gate._gemm(routed_input, self.gate.weight)
                else:
                    logits, _ = self.gate(routed_input)
                routed = self.experts(hidden_states=routed_input, router_logits=logits)
            return shared, routed
        if (
            self.experts.moe_config.is_sequence_parallel
            and not input_is_sequence_parallel
        ):
            hidden_states = sequence_parallel_chunk(hidden_states)
        shared_output = (
            None if self.fold_shared_expert else self.share_expert(hidden_states)
        )
        if self.experts.is_internal_router:
            routed_output = self.experts(
                hidden_states=hidden_states, router_logits=hidden_states,
                **shared_kwargs,
            )
        else:
            if isinstance(self.gate, BF16FP32RouterLinear):
                router_logits, fused_shared_act = self.gate(
                    hidden_states, x_and_scale_quanted=shared_x_and_scale_quanted,
                )
            else:
                router_logits, fused_shared_act = self.gate(hidden_states)
            if fused_shared_act is not None:
                self.share_expert.fused_act = (
                    torch.cuda.current_stream().cuda_stream,
                    hidden_states.shape,
                    fused_shared_act,
                )
            routed_output = self.experts(
                hidden_states=hidden_states, router_logits=router_logits,
                **shared_kwargs,
            )
        return shared_output, routed_output


class Step5DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        dsa_state: Step4DSAState | None = None,
        dsa_slots: dict[int, int] | None = None,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        layer_idx = extract_layer_index(prefix)
        self.layer_idx = layer_idx
        cache_config = vllm_config.cache_config
        # INT8 W8A8 for attention and the dense MLP in the mixed checkpoint;
        # None (bf16) everywhere else.
        dense_quant_config = _dense_quant_config(vllm_config)
        self.fp32_residual_connection = getattr(
            config, "fp32_residual_connection", False
        )
        self.compute_dtype = vllm_config.model_config.dtype
        if cache_config is not None:
            cache_config.sliding_window = None
        if config.att_impl_type != "GQA":
            raise ValueError(
                f"Unsupported attention implementation: {config.att_impl_type}"
            )

        # HF exposes main-model layer_types separately; MTP uses the tail.
        layer_types = (
            getattr(config, "layer_types_with_mtp", None)
            or getattr(config, "layer_types", [])
        )
        num_attention_heads = None
        num_attention_groups = None
        head_dim = None
        if (
            getattr(config, "attention_other_setting", None)
            and layer_types
            and layer_types[layer_idx]
            == config.attention_other_setting["attention_type"]
        ):
            num_attention_heads = config.attention_other_setting["num_attention_heads"]
            num_attention_groups = config.attention_other_setting[
                "num_attention_groups"
            ]
            head_dim = config.attention_other_setting["head_dim"]
        partial_rotary_factors = getattr(config, "partial_rotary_factors", [])
        self.self_attn = Step5Attention(
            hidden_size=self.hidden_size,
            num_heads=num_attention_heads
            if num_attention_heads
            else config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=num_attention_groups
            if num_attention_groups
            else config.num_attention_groups,
            rope_theta=config.rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, "attention_bias", False),
            head_dim=head_dim if head_dim else getattr(config, "head_dim", None),
            cache_config=cache_config,
            quant_config=dense_quant_config,
            rope_scaling=getattr(config, "rope_scaling", None),
            sliding_window=getattr(config, "sliding_window", None),
            use_head_wise_attn_gate=getattr(config, "use_head_wise_attn_gate", False),
            layer_types=layer_types,
            use_rope_layers=getattr(config, "use_rope_layers", []),
            yarn_only_types=getattr(config, "yarn_only_types", []),
            partial_rotary_factor=partial_rotary_factors[layer_idx]
            if partial_rotary_factors
            else 1.0,
            prefix=f"{prefix}.self_attn",
            sparse_config=getattr(config, "sparse_config", None),
            dsa_state=dsa_state if dsa_slots and layer_idx in dsa_slots else None,
            dsa_slot=(dsa_slots or {}).get(layer_idx),
            total_num_attention_heads=config.num_attention_heads,
        )

        self.use_moe = False
        self.tp_group = get_tp_group()
        self.use_fused_all_reduce = (
            get_tensor_model_parallel_world_size() > 1
            and get_dp_group().world_size == 1
        )

        moe_layers_enum = getattr(config, "moe_layers_enum", None)
        if moe_layers_enum is not None:
            moe_layers_idx = [int(i) for i in moe_layers_enum.strip().split(",")]
        else:
            moe_layers_idx = [i for i in range(1, config.num_hidden_layers)]
        if layer_idx in moe_layers_idx:
            self.moe = FusedMoEBlock(
                vllm_config,
                prefix=f"{prefix}.moe",
            )
            self.use_moe = True
        else:
            self.mlp = Step5MLP(
                config=config,
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act="silu",
                quant_config=dense_quant_config,
                reduce_results=True,
                prefix=f"{prefix}.mlp",
            )
            if FP8_DENSE:
                _use_fp8(self.mlp.gate_up_proj, self.mlp.down_proj)
        self._step5_replicated_shared = (
            self.use_moe and getattr(self.moe, "_step5_replicated_shared", False)
        )
        if getattr(self, "_step5_replicated_shared", False):
            # Preserve the native o_proj GEMM/quantization. Its output is a TP
            # partial, reduced by the owner RS below instead of RowParallel AR.
            self.self_attn.o_proj.reduce_results = False
            from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import (
                attention_rs_op, finish_owner_op,
            )
            attention_rs_op()
            finish_owner_op()
            from vllm_hcu.model_executor.layers.fused_moe import step5_owner_quant_gather
            step5_owner_quant_gather.initialize_owner_collective(self.tp_group.world_size)
            if os.environ.get("HCU_STEP5_OWNER_ADD_NORM", "0") == "1":
                from vllm_hcu.model_executor.layers.fused_moe import step5_owner_add_norm
            from vllm_hcu.model_executor.layers.fused_moe.step5_shared_fabric import initialize_shared_fabric
            initialize_shared_fabric(self.tp_group)
            if (self.tp_group._step5_shared_fabric is not None
                    and self.self_attn.int8_gate_quant
                    and self.self_attn.o_proj.bias is None):
                from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import projection_rs_op
                projection_rs_op()
                self.self_attn._owner_projection_group = (
                    self.tp_group.world_size, self.tp_group.unique_name)

        # TP1 HT already owns all rows. Reuse the local branch of the
        # owner kernel without a gather or a separate FP32 FFN sum.
        self._step5_ht_add_norm = (
            self.use_moe and self.moe._step5_ht_norm_quant
            and vllm_config.model_config.enforce_eager and config.hidden_size == 4096
            and not self.moe.experts.moe_config.is_sequence_parallel
            and not self.moe.fold_shared_expert
            and os.getenv("HCU_STEP5_OWNER_ADD_NORM") == "1"
            and os.getenv("VLLM_HCU_STEP5_PREFILL_NORM_INT8") == "1"
        )
        self._step5_ht_add = (
            self.use_moe and self.moe._step5_ht_norm_quant
            and self.fp32_residual_connection and vllm_config.model_config.enforce_eager
            and os.getenv("HCU_STEP5_EP8_IPC_DISPATCH") == "1"
            and os.getenv("HCU_STEP5_EP8_FP32_ADD") == "1"
        )
        if self._step5_ht_add_norm:
            from vllm_hcu.model_executor.layers.fused_moe import step5_owner_add_norm

        self.input_layernorm = _fp32_gemma_rms_norm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_layernorm = _fp32_gemma_rms_norm(
            config.hidden_size, config.rms_norm_eps
        )
        self._step5_rs_norm_enabled = (os.getenv('HCU_STEP5_RS_NORM_FUSION','0')=='1'
            and self._step5_replicated_shared and getattr(self.self_attn,'_owner_projection_group',None) is not None)
        if self._step5_rs_norm_enabled:
            parallel=vllm_config.parallel_config
            if (parallel.tensor_parallel_size,parallel.data_parallel_size,parallel.pipeline_parallel_size) not in ((4,2,1),(4,4,1),(4,8,1)):
                raise ValueError('RSNorm requires TP4, DP2/DP4/DP8, PP1')
            from vllm_hcu.model_executor.layers.fused_moe import step5_rs_norm
            step5_rs_norm.native()
            if os.getenv('HCU_STEP5_RS_SLOTS','0')=='1':
                sched=vllm_config.scheduler_config
                if (not parallel.enable_expert_parallel or getattr(parallel,'enable_dbo',False)
                        or config.num_hidden_layers!=92 or config.hidden_size!=4096
                        or sched.max_num_batched_tokens>1024 or sched.max_num_seqs>64
                        or getattr(vllm_config.speculative_config,'num_speculative_tokens',0)>3
                        or os.getenv('HCU_STEP5_LL_SERIAL')!='1'):
                    raise ValueError('RS slots require frozen92layer TP4,DP2or4or8,PP1,EP,serial,noDBO,batch<=1024,seqs<=64')
                from vllm_hcu.model_executor.layers.fused_moe import step5_rs_slots
                step5_rs_slots.native()
                self.self_attn._step5_rs_slots_enabled=True
        self._quant_slots_enabled=(os.getenv('HCU_STEP5_QUANT_SLOTS','0')=='1' and 4<=self.layer_idx<=90)
        if self._quant_slots_enabled:
            parallel=vllm_config.parallel_config
            sched=vllm_config.scheduler_config
            if ((parallel.tensor_parallel_size,parallel.data_parallel_size,parallel.pipeline_parallel_size) not in ((4,2,1),(4,4,1),(4,8,1))
                    or not parallel.enable_expert_parallel or getattr(parallel,'enable_dbo',False)
                    or config.num_hidden_layers!=92 or config.hidden_size!=4096
                    or sched.max_num_batched_tokens>1024 or sched.max_num_seqs>64
                    or getattr(vllm_config.speculative_config,'num_speculative_tokens',0)>3
                    or os.getenv('HCU_STEP5_OWNER_QUANT_GATHER')!='1'
                    or os.getenv('HCU_STEP5_OWNER_ADD_NORM')!='1'
                    or os.getenv('HCU_STEP5_LL_SERIAL')!='1'):
                raise ValueError('Quant slots require frozen92layer TP4,DP2or4or8,PP1,EP,owner path,serial,noDBO,batch<=1024,seqs<=64')
            from vllm_hcu.model_executor.layers.fused_moe import step5_owner_quant_slots
            step5_owner_quant_slots.native()
        self.prefix = prefix

    def _rs_norm_arguments(self,residual,owner_input):
        if not (self._step5_rs_norm_enabled and torch.compiler.is_compiling()
                and INT8_ATTN_NORM_QUANT and self.compute_dtype==torch.bfloat16
                and _can_fuse_int8_shared_expert(self.moe.share_expert)):
            return None
        if not owner_input:
            from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import owner_residual
            group=get_tp_group();residual=owner_residual(residual,group.world_size,group.rank_in_group)
        return residual,self.post_attention_layernorm.weight,self.post_attention_layernorm.variance_epsilon

    def _cast_for_residual(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.fp32_residual_connection:
            return hidden_states
        return hidden_states.to(torch.float32)

    def _can_consume_owner_quant(self) -> bool:
        attention = self.self_attn
        return (
            getattr(self, "_step5_replicated_shared", False)
            and attention.qkvg_int8_weight is not None
            and (attention.indexer is None or attention.indexer.pre_projected)
        )

    def _forward_ffn(
        self,
        hidden_states: torch.Tensor,
        input_is_sequence_parallel: bool = False,
        residual: torch.Tensor | None = None,
        orig_num_tokens: int | None = None,
        shared_x_and_scale_quanted: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_owner_gather: bool = False,
    ) -> torch.Tensor:
        if not self.use_moe:
            return self.mlp(hidden_states)
        shared_output, routed_output = self.moe(
            hidden_states, input_is_sequence_parallel=input_is_sequence_parallel,
            shared_x_and_scale_quanted=shared_x_and_scale_quanted,
        )
        if defer_owner_gather and self._step5_ht_add_norm:
            assert shared_output is not None and residual is not None
            logger.info_once("Step5 HT: fuse local FFN outputs into next INT8 norm")
            return shared_output, routed_output, residual
        if getattr(self, "_step5_replicated_shared", False):
            assert residual is not None and orig_num_tokens is not None
            if defer_owner_gather and os.environ.get("HCU_STEP5_OWNER_ADD_NORM", "0") == "1":
                # Keep the three owner contributions until the immediately following norm.
                return shared_output, routed_output, residual
            from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import finish_owner_op
            group = get_tp_group()
            return finish_owner_op()(
                shared_output, routed_output, residual, orig_num_tokens,
                group.world_size, group.unique_name, not defer_owner_gather,
            )
        if getattr(self.moe, "_step5_ll_fused_restore", False) and not input_is_sequence_parallel:
            from vllm_hcu.model_executor.layers.fused_moe.step5_deepep import restore_ll_shared_and_routed
            return restore_ll_shared_and_routed(
                shared_output, routed_output, get_tp_group()
            )[:hidden_states.shape[0]]
        if self.moe.experts.moe_config.is_sequence_parallel:
            combined = self._cast_for_residual(shared_output) + self._cast_for_residual(
                routed_output
            )
            if input_is_sequence_parallel:
                assert residual is not None and orig_num_tokens is not None
                return tensor_model_parallel_all_gather(
                    combined + self._cast_for_residual(residual), dim=0
                )[:orig_num_tokens]
            return tensor_model_parallel_all_gather(combined, dim=0)[
                : hidden_states.shape[0]
            ]
        if shared_output is None:
            return routed_output
        if (self._step5_ht_add and shared_output.ndim == 2
                and shared_output.shape == routed_output.shape
                and shared_output.shape[1] == 4096 and shared_output.shape[0] >= 4096
                and shared_output.dtype == routed_output.dtype == torch.bfloat16
                and shared_output.is_contiguous() and routed_output.is_contiguous()):
            from vllm_hcu.model_executor.layers.fused_moe.step5_qcombine import add_experts

            logger.info_once("Step5 DBO: fused FP32 expert add", scope="all")
            combined = add_experts(shared_output, routed_output)
        else:
            combined = self._cast_for_residual(shared_output) + self._cast_for_residual(
                routed_output
            )
        if self.moe.fuse_all_reduce:
            combined = tensor_model_parallel_all_reduce(combined)
        return combined

    def _norm_attention_input(
        self, x: torch.Tensor, residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if not (
            INT8_ATTN_NORM_QUANT and MIXED_DENSE_INT8
            and not MIXED_DENSE_DEQUANT
            and self.compute_dtype == torch.bfloat16
            and self.self_attn.qkvg_int8_weight is not None
        ):
            return None
        from vllm_hcu.ops.step5.attention_int8 import (
            add_norm_quant_int8, norm_quant_int8,
            usable_add_norm_quant_int8, usable_norm_quant_int8,
        )

        weight = self.input_layernorm.weight
        epsilon = self.input_layernorm.variance_epsilon
        if residual is not None:
            if not usable_add_norm_quant_int8(x, residual, weight):
                return None
            return add_norm_quant_int8(x, residual, weight, epsilon)
        if not usable_norm_quant_int8(x, weight):
            return None
        return (*norm_quant_int8(x, weight, epsilon), x)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        residual = hidden_states
        if not self.fp32_residual_connection:
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states = self.self_attn(
                positions=positions, hidden_states=hidden_states
            )
            hidden_states += residual
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            return self._forward_ffn(hidden_states) + residual

        ffn_output, residual = self.forward_residual(positions, hidden_states)
        return (self._cast_for_residual(ffn_output) if residual is None
                else self._cast_for_residual(ffn_output) + residual)

    def forward_residual(
        self, positions: torch.Tensor, hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        owner_input: bool = False, defer_owner_gather: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Keep the FFN contribution separate until the next input norm.

        Public layer.forward and pipeline boundaries still materialize their
        original FP32 sum. Only the internal FP32 decode loop carries the pair.
        """
        orig_num_tokens = positions.shape[0] if owner_input else hidden_states.shape[0]
        if owner_input:
            if residual is not None:
                raise RuntimeError("owner input already contains its FP32 residual")
            group = get_tp_group()
            if isinstance(hidden_states, tuple):
                if self._quant_slots_enabled and 4<=self.layer_idx<=90:
                    hidden_states,x_q,x_scale=torch.ops.vllm.step5_owner_add_norm_quant_gather_slots(
                        *hidden_states,self.input_layernorm.weight,self.input_layernorm.variance_epsilon,
                        orig_num_tokens,group.world_size,group.unique_name,self.layer_idx)
                else:
                    hidden_states, x_q, x_scale = torch.ops.vllm.step5_owner_add_norm_quant_gather(
                        *hidden_states, self.input_layernorm.weight,
                        self.input_layernorm.variance_epsilon, orig_num_tokens,
                        group.world_size, group.unique_name,
                    )
            else:
                x_q, x_scale = torch.ops.vllm.step5_owner_norm_quant_gather(
                    hidden_states, self.input_layernorm.weight,
                    self.input_layernorm.variance_epsilon, orig_num_tokens,
                    group.world_size, group.unique_name,
                )
            norm_quanted = (
                x_q.new_empty(x_q.shape, dtype=self.compute_dtype),
                x_q, x_scale, hidden_states,
            )
        else:
            norm_quanted = self._norm_attention_input(hidden_states, residual)
        rs_norm_inputs = None
        if norm_quanted is None:
            residual = (hidden_states if residual is None else
                        self._cast_for_residual(hidden_states) + residual)
            hidden_states = self.input_layernorm(residual).to(self.compute_dtype)
            rs_norm_inputs = self._rs_norm_arguments(residual,owner_input)
            hidden_states = self.self_attn(
                positions=positions, hidden_states=hidden_states, rs_norm_inputs=rs_norm_inputs,
            )
        else:
            hidden_states, x_q, x_scale, residual = norm_quanted
            rs_norm_inputs = self._rs_norm_arguments(residual,owner_input)
            hidden_states = self.self_attn(
                positions=positions, hidden_states=hidden_states, rs_norm_inputs=rs_norm_inputs,
                x_and_scale_quanted=(x_q, x_scale),
            )

        if rs_norm_inputs is None and getattr(self, "_step5_replicated_shared", False):
            from vllm_hcu.model_executor.layers.fused_moe.step5_replicated_shared import (
                attention_rs_op, owner_residual,
            )
            group = get_tp_group()
            if (group.world_size > 1
                    and getattr(self.self_attn, "_owner_projection_group", None) is None):
                hidden_states = attention_rs_op()(
                    hidden_states, group.world_size, group.unique_name,
                )
            if not owner_input and group.world_size > 1:
                residual = owner_residual(residual, group.world_size, group.rank_in_group)

        shared_quanted = None
        if rs_norm_inputs is not None:
            hidden_states,x_q,x_scale,residual=hidden_states
            shared_quanted=(x_q,x_scale)
        if (
            shared_quanted is None and INT8_ATTN_NORM_QUANT
            and self.compute_dtype == torch.bfloat16 and self.use_moe
            and (self.moe.fold_shared_expert or self.moe._step5_ll_fused_restore
                 or self.moe._step5_ht_norm_quant
                 or getattr(self, "_step5_replicated_shared", False))
            and (getattr(self.moe.share_expert, "_step5_n32_norm_input", False)
                 or _can_fuse_int8_shared_expert(self.moe.share_expert))
        ):
            from vllm_hcu.ops.step5.attention_int8 import (
                add_norm_quant_int8, usable_add_norm_quant_int8,
            )
            weight = self.post_attention_layernorm.weight
            if usable_add_norm_quant_int8(hidden_states, residual, weight):
                hidden_states, x_q, x_scale, residual = add_norm_quant_int8(
                    hidden_states, residual, weight,
                    self.post_attention_layernorm.variance_epsilon,
                )
                shared_quanted = (x_q, x_scale)
        if shared_quanted is None:
            residual = self._cast_for_residual(hidden_states) + residual
            hidden_states = self.post_attention_layernorm(residual).to(self.compute_dtype)
        ffn_output = self._forward_ffn(
            hidden_states,
            input_is_sequence_parallel=getattr(self, "_step5_replicated_shared", False),
            residual=residual,
            orig_num_tokens=orig_num_tokens,
            shared_x_and_scale_quanted=shared_quanted,
            defer_owner_gather=defer_owner_gather,
        )
        # The owner path has consumed the residual or carries it in the tuple.
        if defer_owner_gather or getattr(self, "_step5_replicated_shared", False):
            return ffn_output, None
        return ffn_output, residual


@support_torch_compile
class Step5Model(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()

        self.vllm_config = vllm_config
        config = vllm_config.model_config.hf_config
        self.vocab_size = config.vocab_size
        self.config = config
        self.compute_dtype = vllm_config.model_config.dtype
        self.fp32_residual_connection = getattr(
            config, "fp32_residual_connection", False
        )

        self.moe_num_experts = config.moe_num_experts
        self.skipped_dsa_weights = 0
        self.gptq_w4a8 = False
        if os.environ.get("VLLM_HCU_STEP5_W4A8_PROFILE"):
            from vllm_hcu.model_executor.layers.fused_moe.step5_w4a8_policy import compressed_w4a8_config

            self.gptq_w4a8 = compressed_w4a8_config(vllm_config)
        if FP8_BF16_MOE and not self.gptq_w4a8:
            _unignore_bf16_experts(vllm_config.quant_config)

        # One Step4DSAState is shared by every DSA layer on this rank: the
        # region bookkeeping it does is layer-independent, so the first layer of
        # a step pays for it and the other 22 reuse the result.
        sparse_layers = dsa_layer_indices(config)
        self.dsa_slots = {idx: slot for slot, idx in enumerate(sparse_layers)}
        self.dsa_state: Step4DSAState | None = None
        if sparse_layers:
            self.dsa_state = Step4DSAState(
                num_layers=len(sparse_layers),
                geometry=Step4DSAGeometry.from_config(config.sparse_config),
                # A running request holds at most one half-filled region, so
                # max_num_seqs would do; the slack absorbs rows left behind by
                # requests that finished mid-region, which are only reclaimed
                # least-recently-touched.
                # Step5 P/D retains the final region of every finished
                # prefill until the connector's capture() runs on a later
                # engine step. At bs32 the old 2x+16 sizing (80 rows) filled
                # exactly and capture recycled the row it still needed; 4x+32
                # leaves room.
                max_pending=4 * vllm_config.scheduler_config.max_num_seqs + 32,
                dtype=self.compute_dtype,
                # Capture bounds: the decode schedule lives in [max_num_reqs]
                # buffers at a score width covering max_model_len, so that both
                # its addresses and its shapes survive a CUDA graph replay.
                max_num_reqs=vllm_config.scheduler_config.max_num_seqs,
                max_model_len=vllm_config.model_config.max_model_len,
                # MTP verify steps can be rolled back by rejection; DSA keeps
                # the regions they close recoverable (see Step4PendingTable.retire).
                spec_query_len=1
                + (
                    vllm_config.speculative_config.num_speculative_tokens
                    if vllm_config.speculative_config is not None
                    else 0
                ),
            )
            logger.info(
                "step5: DSA enabled on %d of %d layers (%d...%d)",
                len(sparse_layers),
                config.num_hidden_layers,
                sparse_layers[0],
                sparse_layers[-1],
            )

        if get_pp_group().is_first_rank or (
            config.tie_word_embeddings and get_pp_group().is_last_rank
        ):
            if (REPLICATED_EMBEDDING and config.tie_word_embeddings
                    and get_tensor_model_parallel_world_size() > 1):
                raise ValueError(
                    "Replicated Step5 input embeddings cannot tie a TP-sharded lm_head"
                )
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
                disable_tp=REPLICATED_EMBEDDING,
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Step5DecoderLayer(
                vllm_config,
                prefix=prefix,
                dsa_state=self.dsa_state,
                dsa_slots=self.dsa_slots,
            ),
            prefix=f"{prefix}.layers",
        )
        if get_pp_group().is_last_rank:
            self.norm = _fp32_gemma_rms_norm(config.hidden_size, config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        if self.fp32_residual_connection:
            hidden_states = hidden_states.float()

        if (
            self.fp32_residual_connection and INT8_ATTN_NORM_QUANT
            and MIXED_DENSE_INT8 and not MIXED_DENSE_DEQUANT
            and self.compute_dtype == torch.bfloat16
            and get_pp_group().world_size == 1
        ):
            residual = None
            from vllm_hcu.ops.step5.attention_int8 import ATTN_INT8_MAX_M
            owner_input = False
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                defer_owner_gather = (
                    os.environ.get("HCU_STEP5_OWNER_QUANT_GATHER", "0") == "1"
                    and positions.ndim == 1
                    and positions.shape[0] <= ATTN_INT8_MAX_M
                    # TP1 also benefits from local shared+routed+residual,
                    # counter reset, RMSNorm and INT8 quantization fusion.
                    and (get_tp_group().world_size > 1
                         or os.environ.get("HCU_STEP5_OWNER_ADD_NORM", "0") == "1")
                    and (hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states).shape[-1] == 4096
                    and i + 1 < self.end_layer
                    and getattr(layer, "_step5_replicated_shared", False)
                    and self.layers[i + 1]._can_consume_owner_quant()
                )
                if (
                    layer._step5_ht_add_norm and positions.ndim == 1
                    and 4096 <= positions.shape[0] <= 16384
                    and i + 1 < self.end_layer
                ):
                    # No BF16 norm payload is materialized. The next layer
                    # must consume INT8 for both QKVG and the indexer.
                    attn = self.layers[i + 1].self_attn
                    defer_owner_gather = (
                        attn.qkvg_int8_weight is not None
                        and (attn.indexer is None or attn.indexer.pre_projected)
                    )
                hidden_states, residual = layer.forward_residual(
                    positions, hidden_states, residual,
                    owner_input=owner_input, defer_owner_gather=defer_owner_gather,
                )
                owner_input = defer_owner_gather
            if residual is not None:
                hidden_states = hidden_states.to(torch.float32) + residual
        else:
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                hidden_states = layer(positions, hidden_states)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                }
            )

        # Narrow before the final RMSNorm, not after: normalising in fp32 and
        # casting only at lm_head is measurably different.
        if self.fp32_residual_connection:
            hidden_states = hidden_states.to(self.compute_dtype)

        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        config = self.config
        assert config.num_attention_groups > 1, "Only support GQA"
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        int8_scale_sources: set[str] = set()
        required_int8_scales: set[str] = set()
        base_layer = (
            "base_layer." if any(".base_layer." in name for name in params_dict) else ""
        )
        skipped_dsa = 0

        # Packed 3D expert format: .moe.gate_proj.weight [num_experts, out, in].
        # vLLM 0.28's FusedMoEFactory nests the expert parameters under
        # ``.moe.experts.routed_experts.``; the 0.21-era names this file was
        # written against had no such level, so each prefix below carries it.
        _routed = ".moe.experts.routed_experts."
        expert_params_mapping = [
            (f"{_routed}{base_layer}w13_weight", ".moe.gate_proj.weight", "w1"),
            (f"{_routed}{base_layer}w13_weight", ".moe.up_proj.weight", "w3"),
            (f"{_routed}{base_layer}w2_weight", ".moe.down_proj.weight", "w2"),
            (
                f"{_routed}{base_layer}w13_weight_scale_inv",
                ".moe.gate_proj.weight_scale_inv",
                "w1",
            ),
            (
                f"{_routed}{base_layer}w13_weight_scale_inv",
                ".moe.up_proj.weight_scale_inv",
                "w3",
            ),
            (
                f"{_routed}{base_layer}w2_weight_scale_inv",
                ".moe.down_proj.weight_scale_inv",
                "w2",
            ),
        ]

        # Per-expert format: .moe.experts.E.{gate,up,down}_proj.*
        per_expert_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.moe_num_experts,
        )

        disable_moe_stacked_params = [data[1] for data in expert_params_mapping]
        if EXPERT_PLACEMENT:
            if get_pp_group().world_size != 1:
                raise ValueError("Step5 expert placement requires PP=1")
            weights = _place_experts(
                weights,
                [i for i, layer in enumerate(self.layers) if layer.use_moe],
                per_expert=self.gptq_w4a8,
            )
        if FP8_BF16_MOE and not self.gptq_w4a8:
            weights = _quantize_bf16_experts(weights)

        gptq_layers = {
            i for i, layer in enumerate(self.layers)
            if layer.use_moe and getattr(layer.moe.routed_experts, "_hcu_step5_gptq_kind", None) == "w4a8"
        }
        if gptq_layers:
            from vllm_hcu.model_executor.layers.quantization.step5_gptq_w4a8 import checkpoint_names

            weights = checkpoint_names(weights, gptq_layers)

        for name, loaded_weight in weights:
            if name.startswith("model."):
                local_name = name[len("model.") :]
                full_name = name
            else:
                local_name = name
                full_name = f"model.{name}" if name else "model"

            spec_layer = get_spec_layer_idx_from_weight_name(config, full_name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model

            # Skip any layers beyond the main model's depth (e.g., MTP layers)
            if full_name.startswith("model.layers."):
                parts = full_name.split(".")
                if len(parts) > 2 and parts[2].isdigit():
                    layer_idx = int(parts[2])
                    if layer_idx >= config.num_hidden_layers:
                        continue

            # With DSA switched off there is nothing to load the indexer
            # tensors into. Count instead of silently dropping so that a load
            # problem stays visible.
            if DISABLE_DSA and any(
                sub in local_name for sub in _DSA_INDEXER_SUBSTRINGS
            ):
                skipped_dsa += 1
                continue

            if ".moe.experts." in local_name:
                is_expert_weight = False
                for mapping in per_expert_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in local_name:
                        continue
                    is_expert_weight = True
                    name_mapped = local_name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(name_mapped, self):
                        continue
                    if name_mapped not in params_dict:
                        continue
                    param = params_dict[name_mapped]
                    weight_loader = typing.cast(
                        Callable[..., bool], param.weight_loader
                    )
                    success = weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                        break
                else:
                    if (
                        not is_expert_weight
                        and not is_pp_missing_parameter(local_name, self)
                        and local_name in params_dict
                    ):
                        param = params_dict[local_name]
                        weight_loader = getattr(
                            param,
                            "weight_loader",
                            default_weight_loader,
                        )
                        weight_loader(param, loaded_weight)
                        loaded_params.add(local_name)
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in local_name:
                    continue
                if any(
                    disable_moe_stacked_param in local_name
                    for disable_moe_stacked_param in disable_moe_stacked_params
                ):
                    continue
                replaced_name = local_name.replace(weight_name, param_name)
                if is_pp_missing_parameter(replaced_name, self):
                    continue
                if replaced_name not in params_dict:
                    continue
                param = params_dict[replaced_name]
                weight_loader = param.weight_loader
                if MIXED_DENSE_INT8:
                    _check_dense_int8_dtype(replaced_name, param, loaded_weight)
                    if local_name.endswith(".weight") and loaded_weight.dtype == torch.int8:
                        required_int8_scales.add(local_name + "_scale")
                    elif local_name.endswith(".weight_scale"):
                        int8_scale_sources.add(local_name)
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(replaced_name)
                break
            else:
                for param_name, weight_name, shard_id in expert_params_mapping:
                    if weight_name not in local_name:
                        continue
                    replaced_name = local_name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(replaced_name, self):
                        continue
                    if (
                        replaced_name.endswith(".bias")
                        or replaced_name.endswith("_bias")
                    ) and replaced_name not in params_dict:
                        continue
                    if replaced_name not in params_dict:
                        continue
                    param = params_dict[replaced_name]
                    weight_loader = param.weight_loader
                    moe_expert_num = self.moe_num_experts
                    assert loaded_weight.shape[0] == moe_expert_num
                    for expert_id in range(moe_expert_num):
                        loaded_weight_expert = loaded_weight[expert_id]
                        weight_loader(
                            param,
                            loaded_weight_expert,
                            replaced_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    loaded_params.add(replaced_name)
                    break
                else:
                    if is_pp_missing_parameter(local_name, self):
                        continue
                    if "expert_bias" in local_name:
                        logger.warning_once("ignore expert_bias")
                        continue
                    if local_name not in params_dict:
                        if (
                            MIXED_DENSE_INT8
                            and not MIXED_DENSE_DEQUANT
                            and local_name.endswith(_QUANT_TENSOR_SUFFIXES)
                        ):
                            raise ValueError(
                                "step5: no parameter for quantization tensor "
                                f"{local_name}; that layer was built "
                                "unquantized, so its INT8 weights would load "
                                "with no scale. Check that the checkpoint's "
                                "config_groups target this module (note that "
                                "hf_to_vllm_mapper renames '.share_expert.' to "
                                "'.moe.share_expert.')."
                            )
                        logger.warning_once(
                            "step5: no parameter for checkpoint tensor %s", local_name
                        )
                        continue
                    param = params_dict[local_name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    if MIXED_DENSE_INT8:
                        _check_dense_int8_dtype(local_name, param, loaded_weight)
                        if local_name.endswith(".weight") and loaded_weight.dtype == torch.int8:
                            required_int8_scales.add(local_name + "_scale")
                        elif local_name.endswith(".weight_scale"):
                            int8_scale_sources.add(local_name)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(local_name)

        self.skipped_dsa_weights = skipped_dsa
        missing_scales = required_int8_scales - int8_scale_sources
        if missing_scales:
            raise ValueError(f"step5: missing INT8 channel scales: {sorted(missing_scales)}")
        if skipped_dsa:
            logger.info(
                "step5: VLLM_STEP5_DISABLE_DSA is set, so %d DSA indexer "
                "tensor(s) were skipped; dense attention is exact only for "
                "sequences up to topk * region_block_size tokens.",
                skipped_dsa,
            )
        return loaded_params


def _finalize_dense_n32(model, vllm_config):
    """Pack once after all checkpoint loaders, QKVG and indexer fusion."""
    if os.getenv("HCU_STEP5_DENSE_N32_OWNER", "0") != "1":
        return
    pc = vllm_config.parallel_config
    if not (
        _PREFILL_PAD2048 and MIXED_DENSE_INT8 and not MIXED_DENSE_DEQUANT
        and henvs.custom_quantization_gemm_enabled()
        and vllm_config.model_config.enforce_eager
        and pc.tensor_parallel_size == 1 and pc.pipeline_parallel_size == 1
        and pc.data_parallel_size == 8 and pc.enable_expert_parallel
        and pc.all2all_backend == "deepep_high_throughput"
    ):
        return

    from vllm_hcu.model_executor.layers.quantization.int8_runtime import (
        _STEP5_DENSE_N32, _step5_pack_dense_owner,
    )

    def pack_linear(layer):
        w = layer.weight
        if (w.dtype != torch.int8 or tuple(w.shape) not in _STEP5_DENSE_N32
                or not getattr(getattr(layer, "scheme", None),
                               "_vllm_hcu_w8a8_int8_applied", False)
                or getattr(layer, "input_zero_point", None) is not None
                or getattr(layer, "azp_adj", None) is not None):
            return
        w.data = _step5_pack_dense_owner(w, layer.weight_scale)

    for block in model.modules():
        if not isinstance(block, Step5DecoderLayer):
            continue
        attn = block.self_attn
        w = attn.qkvg_int8_weight
        if (w is not None and w.dtype == torch.int8
                and tuple(w.shape) in _STEP5_DENSE_N32
                and (attn.indexer is None or getattr(attn, "_int8_indexer_fused", False))):
            attn.qkvg_int8_weight = _step5_pack_dense_owner(w, attn.qkvg_int8_scale)
            # The logical slices are no longer valid linear weights.
            _free_weight(attn.qkv_proj.weight)
            _free_weight(attn.g_proj.weight)
        if getattr(attn, "_owner_projection_group", None) is None:
            pack_linear(attn.o_proj)
        if block.use_moe:
            moe = block.moe
            if (not moe._step5_deepep or moe._step5_ll_fused_restore
                    or moe._step5_replicated_shared or moe.fold_shared_expert
                    or getattr(moe.gate, "_fused_shared", None) is not None):
                continue
            mlp = moe.share_expert
            # Keep the pre-quantized FFN input contract. Raw Triton router
            # fusion is excluded above and must never read an N32 panel.
            mlp._step5_n32_norm_input = (
                getattr(mlp, "_step5_n32_norm_input", False)
                or _can_fuse_int8_shared_expert(mlp)
            )
        else:
            mlp = block.mlp
        pack_linear(mlp.gate_up_proj)
        pack_linear(mlp.down_proj)



class Step5ForCausalLM(nn.Module, SupportsPP, MixtureOfExperts):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={".share_expert.": ".moe.share_expert."}
    )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model = Step5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                # bf16 in the fp8 checkpoints, and INT8 weights from the mixed
                # one are folded to bf16 at load time (_fold_int8_lm_head), so
                # the head never needs a quantized storage class -- unless
                # LM_HEAD_INT8_SKINNY asks for one, which swaps the parameters
                # here and leaves the INT8 tensors to the loader unmodified.
                quant_config=None,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if LM_HEAD_INT8_SKINNY and MIXED_DENSE_INT8 and not MIXED_DENSE_DEQUANT:
                from vllm_hcu.model_executor.layers import skinny_lm_head_int8

                if skinny_lm_head_int8.install_int8_storage(self.lm_head):
                    logger.info_once(
                        "step5: lm_head keeps its INT8 weights, running the "
                        "INT8 skinny GEMM for M <= %d",
                        skinny_lm_head_int8.MAX_M,
                    )
                else:
                    raise ValueError(
                        "step5: INT8 lm_head storage could not be installed; "
                        "refusing to cast checkpoint INT8 weights to BF16"
                    )
            self.logits_processor = LogitsProcessor(config.vocab_size)
            self.logits_processor._step5_skinny_lm_head = True
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # Set MoE hyperparameters
        self.moe_layers: list[FusedMoEBlock] = []
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            assert isinstance(layer, Step5DecoderLayer)
            if hasattr(layer, "moe") and isinstance(layer.moe, FusedMoEBlock):
                self.moe_layers.append(layer.moe)

        self.expert_weights = []
        assert len(self.moe_layers) > 0, "No MoE layers found in the model."
        example_layer = self.moe_layers[0]
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = example_layer.n_logical_experts
        self.num_physical_experts = example_layer.n_physical_experts
        self.num_local_physical_experts = example_layer.n_local_physical_experts
        self.num_routed_experts = example_layer.n_routed_experts
        self.num_redundant_experts = example_layer.n_redundant_experts

    def process_weights_after_loading(self) -> None:
        """Finalize opt-in fused indexer weights after every linear is loaded."""
        if INT8_QKV_INDEXER:
            for module in self.model.modules():
                if isinstance(module, Step5Attention):
                    module._quantize_int8_indexer()
        _finalize_dense_n32(self.model, self.model.vllm_config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ):
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.model.norm(hidden_states)
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        for layer_idx, layer in enumerate(self.moe_layers):
            experts = layer.experts
            self.expert_weights.append(experts.get_expert_weights())
            experts.set_eplb_state(
                moe_layer_idx=layer_idx,
                expert_load_view=expert_load_view,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
            )

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.moe_layers:
            assert isinstance(layer, FusedMoEBlock)
            layer.n_local_physical_experts = num_local_physical_experts
            layer.n_physical_experts = num_physical_experts
            layer.n_redundant_experts = self.num_redundant_experts
            layer.experts.update_expert_map()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if MIXED_DENSE_DEQUANT:
            # Covers lm_head and every dense projection in one pass.
            weights = _fold_int8_dense(weights)
        elif MIXED_DENSE_INT8:
            weights = _fold_int8_lm_head(weights)
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if MIXED_DENSE_INT8 and not MIXED_DENSE_DEQUANT:
            _validate_int8_loaded_scales(self, loaded)
        return loaded


def get_spec_layer_idx_from_weight_name(
    config: ModelConfig, weight_name: str
) -> int | None:
    if hasattr(config, "num_nextn_predict_layers") and (
        config.num_nextn_predict_layers > 0
    ):
        layer_idx = config.num_hidden_layers
        for i in range(config.num_nextn_predict_layers):
            if weight_name.startswith(
                f"layers.{layer_idx + i}."
            ) or weight_name.startswith(f"model.layers.{layer_idx + i}."):
                return layer_idx + i
    return None
