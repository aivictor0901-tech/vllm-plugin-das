"""Manual entry point; serving builds and caches this module automatically."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parents[1] /
    "vllm_hcu/model_executor/layers/fused_moe/_native_build/build_step5_owner_gather_release.py"),
    run_name="__main__")
