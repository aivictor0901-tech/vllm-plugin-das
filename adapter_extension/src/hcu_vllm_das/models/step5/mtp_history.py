# SPDX-License-Identifier: Apache-2.0
"""Bound Step5 MTP3 rejection replay to the current request's cached inputs."""

import os
from dataclasses import dataclass
from inspect import signature
from types import MethodType


def enabled(cfg):
    spec = cfg.speculative_config
    model = getattr(cfg.model_config, "hf_config", None)
    return (
        getattr(model, "model_type", None) in ("step5", "step5_vl")
        and cfg.use_v2_model_runner
        and spec is not None
        and spec.method == "mtp"
        and spec.num_speculative_tokens == 3
        and spec.use_multi_module_mtp()
    )


def applies_to(context):
    if not enabled(context.vllm_config):
        return False
    runner = getattr(getattr(context, "worker", None), "model_runner", None)
    return getattr(runner, "is_last_pp_rank", True)


@dataclass
class _Binding:
    original: object
    rows: object
    pid: int
    failed: bool = False


def _binding(instance):
    state = instance._step5_mtp_binding
    hook = instance._prepare_inputs
    if (state.failed or state.pid != os.getpid()
            or getattr(hook, "__self__", None) is not instance
            or getattr(hook, "__func__", None) is not _prepare_inputs
            or type(instance)._prepare_inputs is not state.original):
        state.failed = True
        raise RuntimeError("Step5 MTP input hook changed owner or process; restart the worker")
    return state


def _prepare_inputs(
    self, target_hidden_states, input_batch, num_tokens, max_query_len,
    num_sampled, num_rejected, last_sampled, next_prefill_tokens, mm_inputs=None,
):
    """Adjust only the V2 drafter's local view of rejection, before graph dispatch.

    Core snapshots the last two rows right-aligned. A single-token first pass
    leaves slot 0 untouched, possibly holding a previous request's data. Three
    rejections normally replay both slots. Tell both native preparation kernels
    to read only the available suffix, without changing the sampler's result.
    """
    state = _binding(self)
    n = input_batch.num_reqs
    indices = input_batch.idx_mapping[:n].long()
    available = state.rows.index_select(0, indices)
    if input_batch.has_prefill:
        import torch

        # A single-token prefill can use a decode graph with all three
        # placeholder drafts rejected. Its slot may belong to an old request.
        prefill = torch.as_tensor(input_batch.is_prefilling_np, device=indices.device)
        available.masked_fill_(prefill[:n], 0)
    rejected = num_rejected[:n]
    # Core's gap is max(rejected - 1, 0). Reducing its private rejection
    # count shrinks this gap and temporarily retains the same number of extra
    # target rows at the end. Real target states and positions stay aligned.
    missing = (rejected - available - 1).clamp_min_(0)
    local_rejected = rejected - missing.to(rejected.dtype)
    state.original(
        self, target_hidden_states, input_batch, num_tokens, max_query_len,
        num_sampled, local_rejected, last_sampled, next_prefill_tokens, mm_inputs,
    )

    # The next sampled token belongs on the last accepted target hidden state.
    # Move it (and its embedding, when present) before Core pads trailing KV
    # slots, captures the next history window and samples from the final row.
    last = self.last_token_indices[:n]
    end = last - missing
    for buffer in (self.input_buffers.input_ids, self.inputs_embeds):
        if buffer is not None:
            buffer.index_copy_(0, end, buffer.index_select(0, last))
    last.copy_(end)

    # Count only the live rows in this request's next history snapshot.
    lengths = end + 1 - self.input_buffers.query_start_loc[:n]
    state.rows.index_copy_(0, indices, lengths.clamp_(0, 2))


def bind_speculator(instance):
    """Install a per-instance input hook without replacing any vLLM class."""
    if hasattr(instance, "_step5_mtp_binding"):
        _binding(instance)
        return
    cls = type(instance)
    original = cls._prepare_inputs
    if ("_prepare_inputs" in vars(instance)
            or original.__module__ != cls.__module__
            or original.__qualname__ != f"{cls.__qualname__}._prepare_inputs"
            or hasattr(original, "__wrapped__")):
        raise RuntimeError("Another extension owns the Step5 MTP input hook")

    def parameters(fn):
        return [(p.name, p.kind, p.default) for p in signature(fn).parameters.values()]

    if parameters(original) != parameters(_prepare_inputs):
        raise RuntimeError("Incompatible Step5 MTP _prepare_inputs signature")
    instance._step5_mtp_binding = _Binding(
        original, instance.last_token_indices.new_zeros(instance.max_num_reqs), os.getpid()
    )
    instance._prepare_inputs = MethodType(_prepare_inputs, instance)


def on_model_loaded(context):
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
        MultiModuleMTPSpeculator,
    )

    speculator = context.worker.model_runner.speculator
    if type(speculator) is not MultiModuleMTPSpeculator:
        raise RuntimeError("Step5 MTP3 requires the vLLM V2 multi-module drafter")
    bind_speculator(speculator)


def on_load_if_selected(context):
    if applies_to(context):
        on_model_loaded(context)
