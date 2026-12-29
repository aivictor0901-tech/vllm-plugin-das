# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Step5 vision-language model."""

from vllm.model_executor.models.step3p7 import Step3p7ForConditionalGeneration


class Step5ForConditionalGeneration(Step3p7ForConditionalGeneration):
    """Step5 VLM using the Step3p7 multimodal frontend and Step5 text model."""

    _enable_weights_track_by_default = True

    @classmethod
    def get_kv_cache_groups(cls, vllm_config, kv_cache_spec):
        """Keep target grouping identical on P and D even with D-only MTP."""
        from vllm.model_executor.models.utils import extract_layer_index
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        if vllm_config.speculative_config is None:
            return get_kv_cache_groups(vllm_config, kv_cache_spec)
        limit = vllm_config.model_config.hf_text_config.num_hidden_layers
        target, draft = {}, {}
        for name, spec in kv_cache_spec.items():
            layers = draft if extract_layer_index(name) >= limit else target
            layers[name] = spec
        groups = get_kv_cache_groups(vllm_config, target)
        if draft:
            local = get_kv_cache_groups(vllm_config, draft)
            for group in local:
                group.enable_kv_transfer = False
            groups.extend(local)
        return groups
