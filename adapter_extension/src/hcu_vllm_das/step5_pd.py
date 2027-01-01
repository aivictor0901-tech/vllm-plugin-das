# SPDX-License-Identifier: Apache-2.0
"""Opt-in Step5 PD runtime for the mixed W4A8 / W8A8 checkpoint."""
from functools import lru_cache
import os


def _matches_producer(config):
    from vllm_hcu.v1.step5_pcp_config import is_step5_pcp

    transfer = getattr(config, "kv_transfer_config", None)
    return (
        is_step5_pcp(config)
        and getattr(transfer, "kv_role", None) == "kv_producer"
        and bool(transfer.kv_connector_extra_config.get("step5_pd"))
    )


def _create_runner(config, device):
    from .step5_runner import Step5Runner

    return Step5Runner(config, device)


def _register_models(targets):
    from vllm.model_executor.models.registry import ModelRegistry

    for arch, module in targets.items():
        ModelRegistry.register_model(arch, f"{module}:{arch}")


def _register_adapter_models():
    from hcu_adapter.bridges.vllm_model_load import register_model_lifecycle_hooks
    from vllm.model_executor.models.registry import ModelRegistry

    from .models.step5.mtp_history import on_load_if_selected
    from .models.step5.weight_loader import guard_packed_experts

    # Keep the native VL frontend. It resolves the text model via ModelRegistry.
    targets = {
        "Step5ForCausalLM": "hcu_vllm_das.models.step5.model",
        "Step5MTP": "hcu_vllm_das.models.step5.mtp",
    }
    for arch in targets:
        entry = ModelRegistry.models.get(arch)
        if (getattr(entry, "module_name", None) != "vllm.models.step5"
                or getattr(entry, "class_name", None) != arch):
            raise RuntimeError(f"Unexpected vLLM 0.33 owner for {arch}: {entry!r}")

    register_model_lifecycle_hooks(
        post_model_load_owner="step5.mtp-history",
        post_model_load_callback=on_load_if_selected,
        model_mutation_owner="step5.packed-experts",
        model_mutation_guard=guard_packed_experts,
    )
    _register_models(targets)
    entries = {arch: ModelRegistry.models[arch] for arch in targets}

    def owns_models():
        from vllm.model_executor.models.registry import ModelRegistry as current

        return current is ModelRegistry and all(
            current.models.get(arch) is entry
            and entry.module_name == targets[arch] and entry.class_name == arch
            for arch, entry in entries.items()
        )

    return owns_models


@lru_cache(maxsize=1)
def register(*, use_adapter=False):
    if use_adapter:
        return _register_adapter_models()

    from vllm.config import CompilationConfig
    from vllm_hcu.patch.worker.core_fix import patch_step5_ct_w4a8

    # HCU post-load hooks require the exact Adapter Worker. Customize only
    # its runner, leaving the Worker and its load/mutation lifecycle intact.
    if os.environ.get("VLLM_STEP5_PCP") == "1":
        from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory

        register_model_runner_factory(
            "das-hcu-step5-pd-pcp", matches=_matches_producer, create=_create_runner
        )

    _register_models({
        "Step5ForConditionalGeneration": "vllm_hcu.models.step5_vl",
        "Step5ForCausalLM": "vllm_hcu.models.step5_text",
        "Step5MTP": "vllm_hcu.models.step5_mtp",
    })
    for op in ("step4_dsa_index", "step5_swa_attention_gate_quant",
               "step5_swa_qk_norm_rope_cache"):
        name = "vllm::" + op
        if name not in CompilationConfig._attention_ops:
            CompilationConfig._attention_ops.append(name)
    patch_step5_ct_w4a8.apply()
    # Reject invalid producer requests before a scheduler exception can
    # terminate the engine. The guard is scoped to do_remote_decode.
    from importlib import import_module
    from vllm_hcu.patch.platform.framework_opt import patch_step5_pd_api_guard

    patch_step5_pd_api_guard.apply_to_module(
        import_module(patch_step5_pd_api_guard.TARGET_MODULE)
    )
