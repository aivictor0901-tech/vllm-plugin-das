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


@lru_cache(maxsize=1)
def register():
    from vllm.config import CompilationConfig
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm_hcu.patch.worker.core_fix import patch_step5_ct_w4a8

    # HCU post-load hooks require the exact Adapter Worker. Customize only
    # its runner, leaving the Worker and its load/mutation lifecycle intact.
    if os.environ.get("VLLM_STEP5_PCP") == "1":
        from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory

        register_model_runner_factory(
            "das-hcu-step5-pd-pcp", matches=_matches_producer, create=_create_runner
        )

    for arch, module in (
        ("Step5ForConditionalGeneration", "step5_vl"),
        ("Step5ForCausalLM", "step5_text"),
        ("Step5MTP", "step5_mtp"),
    ):
        ModelRegistry.register_model(arch, f"vllm_hcu.models.{module}:{arch}")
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
