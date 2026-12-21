#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the Step5 gfx938 prefill extensions from FlashAttention ebe506 source."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[1] / "vllm_hcu"
DEVICE_FLAGS = [
    "-O3", "-std=c++20", "-ffast-math", "-fno-finite-math-only", "-mcode-object-version=5",
    "-mllvm=-disable-machine-sink", "-mllvm=-disable-code-sink",
    "-mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false",
    "-mllvm=-allow-gvn-convergent-call=true", "-mllvm=-disallow-uniform-vmed3-combine=true",
    "-mllvm=-hcu-pre-emit-load-store-opt=false", "-mllvm=-amdgpu-early-inline-all=true",
    "-mllvm=-amdgpu-function-calls=false",
]


def _build_dsa(sparse: Path, work: Path, aicc: str, *, paged_mmac: bool) -> Path:
    if paged_mmac:
        name = "step5_dsa_paged_mmac"
        entry = "step5_dsa_prefill_paged_mmac"
        metadata = ",\n    const at::Tensor &, const at::Tensor &, int64_t"
    else:
        name = "step5_dsa_direct"
        entry = "step5_dsa_prefill_direct"
        metadata = ""
    source = f"{name}.cu"
    shutil.copy(ROOT / "csrc" / source, sparse)
    bind = work / f"{name}_bind.cpp"
    bind.write_text("""
#include <torch/extension.h>

std::vector<at::Tensor> step5_dsa_prefill_direct(
const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
const at::Tensor &, int64_t, int64_t, c10::optional<double>, double, doublePAGE_METADATA);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("direct", &step5_dsa_prefill_direct);
}
""".replace("PAGE_METADATA", metadata).replace("step5_dsa_prefill_direct", entry))
    os.environ["PYTORCH_NVCC"] = aicc
    os.environ["PYTORCH_ROCM_ARCH"] = "gfx938"
    os.environ.setdefault("MAX_JOBS", "3")
    jit = work / name
    jit.mkdir()
    load(
        name=name,
        sources=[str(bind), str(sparse / "sparse_region_attention.cu"),
                 str(sparse / source)],
        extra_cflags=["-O3", "-std=c++20", "-DHCU_ASM", "-DFLASH_ATTENTION_BF16_TYPE=0"],
        extra_cuda_cflags=[
            *DEVICE_FLAGS, "-DDTK_ENV", "-DUSE_ROCM=1", "-mno-fma", "-DHCU_ASM",
            "-DFLASH_ATTENTION_BF16_TYPE=0", "-DBWDSEPARATE", "-DBF162FLOAT_USE_ASM",
            "-mllvm=-enable-num-vgprs-512=true", "--gpu-max-threads-per-block=256",
            "-mllvm=-unroll-threshold=10000",
        ],
        build_directory=str(jit),
        with_cuda=True,
        verbose=True,
    )
    return jit / f"{name}.so"


def build(source: Path, output: Path, aicc: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        # Build from copies so torch's hipify cannot edit the FlashAttention worktree.
        source_tree = work / "csrc"
        shutil.copytree(source / "csrc/flash_attn_cutlass", source_tree / "flash_attn_cutlass")
        sparse = source_tree / "flash_attn_cutlass/src/sparse"
        dsa = _build_dsa(sparse, work, aicc, paged_mmac=False)
        dsa_paged = _build_dsa(sparse, work, aicc, paged_mmac=True)
        for binary in (dsa, dsa_paged):
            binary.replace(output / binary.name)
            print(output / binary.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flash_attn_source", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "so")
    parser.add_argument("--aicc", default=shutil.which("aicc") or "/opt/dtk/bin/aicc")
    args = parser.parse_args()
    build(args.flash_attn_source.resolve(), args.output_dir.resolve(), args.aicc)
