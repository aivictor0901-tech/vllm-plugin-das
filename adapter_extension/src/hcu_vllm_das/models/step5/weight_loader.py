# SPDX-License-Identifier: Apache-2.0
"""Stream the Step5 per-expert CT checkpoint into the local EP partition."""

from __future__ import annotations

import re

_EXPERT = re.compile(
    r"^(?:language_model\.)?(?:model\.)?layers\.(\d+)\.moe\.experts\.(\d+)\."
    r"(gate|up|down)_proj\.(weight|weight_packed|weight_scale|weight_shape)$"
)
_ROUTED = re.compile(r"^(?:model\.)?layers\.(\d+)\.moe\.experts\.routed_experts$")


def _require_writable(layer):
    if hasattr(layer, "_step5_hipc_signature"):
        raise RuntimeError("Restart the worker to reload in-place packed Step5 DeepGEMM weights")


def guard_packed_experts(context):
    """Reject target mutations before the worker writes even the first tensor."""
    if context.role != "target":
        return
    worker = context.worker
    runner = getattr(worker, "model_runner", worker)
    get_model = getattr(runner, "get_model", None)
    target = get_model() if get_model else getattr(runner, "model", None)
    if context.operation == "start_weight_update":
        engine = getattr(worker, "weight_transfer_engine", None)
        if getattr(engine, "model", None) is not None:
            target = engine.model
    if target is not None:
        for layer in target.modules() if hasattr(target, "modules") else (target,):
            _require_writable(layer)


class _ExpertShard:
    def __init__(self, prefix, layer):
        self.prefix = prefix
        self.num_experts = layer.local_num_experts
        self.packed = hasattr(layer, "w13_weight_packed")
        self.parts = (
            ("weight_packed", "weight_scale", "weight_shape")
            if self.packed else ("weight",)
        )
        self.hidden = layer.hidden_size
        self.intermediate = layer.intermediate_size_per_partition
        # One snapshot at load time. The runtime uses the same Core EP map on
        # device. Do not synchronize the accelerator for every checkpoint key.
        mapping = layer.expert_map
        self.local_ids = (
            mapping[:layer.global_num_experts].tolist()
            if mapping is not None else list(range(layer.global_num_experts))
        )
        if sorted(i for i in self.local_ids if i >= 0) != list(range(layer.local_num_experts)):
            raise ValueError(f"{prefix}: expected a one-to-one local expert map")
        self.seen = set()

    def load(self, layer, name, tensor, expert_id, proj, part, loaded_params):
        if expert_id >= len(self.local_ids) or part not in self.parts:
            raise ValueError(f"Unexpected Step5 expert weight {name}")
        local_id = self.local_ids[expert_id]
        if local_id < 0:
            return
        key = (local_id, proj, part)
        if key in self.seen:
            raise ValueError(f"Duplicate Step5 expert weight {name}")
        self.seen.add(key)
        down = proj == "down"
        out_size, in_size = self.hidden, self.intermediate
        if not down:
            out_size, in_size = in_size, out_size
        if part == "weight_shape":
            import torch

            if (tensor.dtype != torch.int64 or tensor.shape != (2,)
                    or tensor.tolist() != [out_size, in_size]):
                raise ValueError(f"Incorrect Step5 expert weight_shape for {name}")
            return

        param_name = ("w2_" if down else "w13_") + part
        target = getattr(layer, param_name)[local_id]
        if not down:
            target = target.narrow(0, self.intermediate if proj == "up" else 0, self.intermediate)
        if target.shape != tensor.shape or target.dtype != tensor.dtype:
            raise ValueError(
                f"{name}: expected {target.shape} {target.dtype}, "
                f"got {tensor.shape} {tensor.dtype}"
            )
        target.copy_(tensor)
        loaded_params.add(f"{self.prefix}.{param_name}")

    def check_complete(self):
        expected = self.num_experts * 3 * len(self.parts)
        if len(self.seen) != expected:
            missing = next(
                (expert, proj, part)
                for expert, local in enumerate(self.local_ids) if local >= 0
                for proj in ("gate", "up", "down")
                for part in self.parts if (local, proj, part) not in self.seen
            )
            raise ValueError(f"{self.prefix}: incomplete Step5 expert weights, missing {missing}")


def split_expert_weights(model, weights, loaded_params):
    """Consume routed tensors and yield other weights in their original order.

    Call at the Step5Model boundary. Names added to loaded_params are local
    to that module so the outer AutoWeightsLoader can add its own prefix.
    """
    shards = {}
    for prefix, layer in model.named_modules():
        if match := _ROUTED.fullmatch(prefix):
            _require_writable(layer)
            # AutoWeightsLoader calls load_weights again when a different
            # prefix (e.g. lm_head) interrupts the sharded stream.
            if not hasattr(layer, "_step5_shard"):
                layer._step5_shard = _ExpertShard(prefix, layer)
            shards[int(match[1])] = layer
    for name, tensor in weights:
        if ".moe.experts." not in name:
            yield name, tensor
            continue
        match = _EXPERT.fullmatch(name)
        if not match or int(match[1]) not in shards:
            raise ValueError(f"Unrecognized Step5 expert parameter {name}")
        layer = shards[int(match[1])]
        layer._step5_shard.load(
            layer, name, tensor, int(match[2]), match[3], match[4], loaded_params,
        )


def finish_expert_load(layer):
    """Validate once all checkpoint prefixes have been consumed."""
    shard = getattr(layer, "_step5_shard", None)
    if shard is not None:
        shard.check_complete()
        del layer._step5_shard
