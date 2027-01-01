# SPDX-License-Identifier: Apache-2.0
"""Three independent SWA draft modules driven by Core's MultiModuleMTPSpeculator."""
import torch
from torch import nn
from hcu_adapter.infra.native_namespace import bind_native
from vllm.models.step5.nvidia import mtp as core

from .layernorm import HcuRMSNorm
from .model import Step5DecoderLayer, Step5ForCausalLM, with_step5_quant


def _norm(config):
    return HcuRMSNorm(
        config.hidden_size, config.rms_norm_eps, config.zero_centered,
        dtype=core.get_step5_norm_dtype(config),
    )


class _Head(core.Step5MTPSharedHead):
    __init__ = bind_native(core.Step5MTPSharedHead.__init__, {"_build_mtp_norm": _norm})


class _DraftLayer(core.Step5MultiTokenPredictorLayer):
    __init__ = bind_native(core.Step5MultiTokenPredictorLayer.__init__, {
        "_build_mtp_norm": _norm, "Step5MTPSharedHead": _Head,
        "Step5DecoderLayer": Step5DecoderLayer,
    })

    def forward(self, input_ids, positions, previous_hidden_states, inputs_embeds=None,
                spec_step_index=0):
        if inputs_embeds is None:
            raise ValueError("Step5 MTP requires token embeddings")
        if self.fp32_residual_connection:
            inputs_embeds = inputs_embeds.bfloat16()
            previous_hidden_states = previous_hidden_states.bfloat16()
        states = self.eh_proj(torch.cat(
            (self.enorm(inputs_embeds), self.hnorm(previous_hidden_states)), dim=-1
        ))
        if self.fp32_residual_connection:
            states = states.float()
        states, residual = self.mtp_block(positions=positions, hidden_states=states)
        return self.mtp_block._add_for_residual(states, residual)


class _Predictor(core.Step5MultiTokenPredictor):
    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        cfg = core._get_mtp_config(vllm_config)
        self.mtp_start_layer_idx = cfg.num_hidden_layers
        self.num_mtp_layers = cfg.num_nextn_predict_layers
        if self.num_mtp_layers < 1:
            raise ValueError("No Step5 MTP layers in the checkpoint")
        self.embed_tokens = core.VocabParallelEmbedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleDict({
            str(i): _DraftLayer(vllm_config=vllm_config, prefix=f"{prefix}.layers.{i}")
            for i in range(cfg.num_hidden_layers, cfg.num_hidden_layers + self.num_mtp_layers)
        })
        self.logits_processor = core.LogitsProcessor(cfg.vocab_size)


class Step5MTP(core.Step5MTP):
    packed_modules_mapping = Step5ForCausalLM.packed_modules_mapping
    _initialize = bind_native(core.Step5MTP.__init__, {"Step5MultiTokenPredictor": _Predictor})

    def __init__(self, *, vllm_config, prefix=""):
        self._initialize(vllm_config=with_step5_quant(vllm_config), prefix=prefix)
        if any(layer.mtp_block.use_sequence_parallel for layer in self.model.layers.values()):
            raise ValueError("Step5 MTP requires standard tensor parallelism")

    def _check_projection_shards(self, weights, parameters):
        # Core records the fused parameter after the first shard. Check each
        # checkpoint part independently, including the per-channel scales.
        aliases = {}
        missing = set()
        for name in parameters:
            if ".mtp_block." not in name:
                continue
            checkpoint = name.replace(".mtp_block.", ".")
            prefix, packed, leaf = checkpoint.rsplit(".", 2)
            parts = self.packed_modules_mapping.get(packed)
            if not parts:
                continue
            shards = {f"{prefix}.{part}.{leaf}" for part in parts}
            # Core accepts either spelling for a pre-merged parameter.
            aliases[checkpoint] = shards
            aliases[name.replace(".mtp_block.", ".transformer.")] = shards
            for shard in shards:
                aliases[shard] = {shard}
            missing.update(shards)

        for name, tensor in weights:
            key = f"model.{name}" if name.startswith("layers.") else name
            shards = aliases.get(key)
            if shards:
                if not shards <= missing:
                    raise ValueError(f"Duplicate Step5 MTP projection or shard: {name}")
                missing.difference_update(shards)
            yield name, tensor
        if missing:
            raise ValueError(f"Missing Step5 MTP projection shards: {sorted(missing)[:5]}")

    def load_weights(self, weights):
        from vllm.model_executor.model_loader.mtp_validation import (
            is_mtp_completeness_check_enabled,
        )

        # Core's incremental weight transfer deliberately submits partial streams.
        if not is_mtp_completeness_check_enabled():
            return super().load_weights(weights)

        parameters = {n for n, _ in self.named_parameters() if n.startswith("model.layers.")}
        loaded = super().load_weights(self._check_projection_shards(weights, parameters))
        # The MTP logits path uses each layer's own head. Detect a lost scale
        # or projection before a graph can capture an uninitialized parameter.
        missing = parameters - loaded
        if missing:
            raise ValueError(f"Missing Step5 MTP weights: {sorted(missing)[:5]}")
        return loaded
