# SPDX-License-Identifier: Apache-2.0
"""Step5 classes local to the Adapter. Keep Core's model and runner protocols."""
from copy import copy

from hcu_adapter.infra.native_namespace import bind_native
from vllm.models.step5.nvidia import model as core

from ...quantization.step5_ct import step5_quant_config
from . import mtp_history
from .attention import Step5Attention
from .layernorm import HcuRMSNorm
from .weight_loader import split_expert_weights


def with_step5_quant(vllm_config):
    local = copy(vllm_config)
    local.quant_config = step5_quant_config(vllm_config.quant_config)
    return local


class Step5DecoderLayer(core.Step5DecoderLayer):
    # Bind only the two changed constructors. Core retains its FP32 residual
    # path, router, shared expert, TP reductions and layer-type selection.
    __init__ = bind_native(core.Step5DecoderLayer.__init__, {
        "Step5Attention": Step5Attention,
        "make_step5_rms_norm": HcuRMSNorm,
    })


class Step5Model(core.Step5Model):
    def __init__(self, vllm_config, prefix=""):
        if mtp_history.enabled(vllm_config):
            from hcu_adapter.bridges.vllm_model_load import require_post_model_load

            require_post_model_load(vllm_config)

        # Core constructs decoder layers in a nested lambda. Supply our own
        # layer factory to make_layers without changing the Core module.
        def make_layers(count, _factory, prefix):
            return core.make_layers(
                count, lambda prefix: Step5DecoderLayer(vllm_config, prefix),
                prefix=prefix,
            )

        initialize = bind_native(core.Step5Model.__init__, {
            "make_layers": make_layers,
            "make_step5_rms_norm": HcuRMSNorm,
        })
        initialize(self, vllm_config, prefix)
        # Only in-place HIPC packing needs the worker's pre-mutation boundary.
        if any(getattr(getattr(layer, "quant_method", None), "uses_deepgemm", False)
               for layer in self.modules()):
            from hcu_adapter.bridges.vllm_model_load import require_model_mutation_guard

            require_model_mutation_guard(vllm_config)

    def load_weights(self, weights):
        loaded = set()
        remaining = split_expert_weights(self, weights, loaded)
        loaded.update(super().load_weights(remaining))
        return loaded


class Step5ForCausalLM(core.Step5ForCausalLM):
    # Exclude the NV-only qkv_indexer_proj. Its projections have different
    # dtypes in Step-5-Preview and must never share an INT8 scale.
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    _initialize = bind_native(core.Step5ForCausalLM.__init__, {"Step5Model": Step5Model})

    def __init__(self, *, vllm_config, prefix=""):
        self._initialize(vllm_config=with_step5_quant(vllm_config), prefix=prefix)
