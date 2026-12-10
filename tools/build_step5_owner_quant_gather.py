"""Manual build entry point; normal service startup builds automatically."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1] /
    "vllm_hcu/model_executor/layers/fused_moe/_step5_quant_collective_build.py"),
    run_name="__main__")
