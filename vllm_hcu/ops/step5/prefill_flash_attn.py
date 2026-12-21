# SPDX-License-Identifier: Apache-2.0
"""Optional gfx938 kernels for Step5 FP8 prefill."""

from functools import lru_cache
import importlib.util
import os
from pathlib import Path

import torch
from vllm.logger import init_logger

from vllm_hcu.platforms.envs import optional_custom_op_enabled

logger = init_logger(__name__)
_NATIVE_DIR = Path(__file__).resolve().parents[2] / "so"
_DSA_ENV = "VLLM_HCU_STEP5_DSA_DIRECT16"
_DSA_PAGED_ENV = "VLLM_HCU_STEP5_DSA_PAGED_MMAC"


def _native_path(name: str, flag: str) -> Path:
    path = _NATIVE_DIR / (name + ".so")
    if not path.is_file():
        raise RuntimeError(
            f"{flag}=1 requires {path}. Build it with "
            "tools/build_step5_prefill_flash_attn.py FLASH_ATTN_SOURCE."
        )
    return path


def _load_dsa(name: str, flag: str):
    path = _native_path(name, flag)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.direct


# Loading DSA extensions at import keeps optional providers outside graph capture.
DSA_PAGED_MMAC_ENABLED = optional_custom_op_enabled(os.getenv(_DSA_PAGED_ENV) == "1")
_dsa_paged_launch = (
    _load_dsa("step5_dsa_paged_mmac", _DSA_PAGED_ENV) if DSA_PAGED_MMAC_ENABLED else None
)
_dsa_launch = (
    _load_dsa("step5_dsa_direct", _DSA_ENV)
    if optional_custom_op_enabled(os.getenv(_DSA_ENV) == "1")
    else None
)


@lru_cache(maxsize=None)
def _is_gfx938(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx938"
    )


def try_dsa(
    q, k, v, packed, counts, num_kv_groups, region_size, scale, k_scale, v_scale,
    *, page_table=None, seq_lens=None, page_bound=0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if _dsa_launch is None and _dsa_paged_launch is None:
        return None
    if not (
        q.ndim == 3 and q.shape[0] >= 4096 and q.shape[1:] == (64, 192)
        and q.dtype == torch.bfloat16
        and num_kv_groups == 4 and region_size == 8
        and packed.ndim == 2 and packed.shape[1] >= 256
        and k.ndim == 3 and k.shape[1:] == (4, 192) and k.shape == v.shape
        and k.dtype == v.dtype == torch.float8_e4m3fn
        and k.stride() == v.stride() == (1536, 384, 1)
        and k.shape[0] * 1536 + 256 <= 0xFFFFFFFF
        and _is_gfx938(q.device)
    ):
        return None

    if (
        # 262,140-token requests need 4,096 pages. With DP8/batch32,
        # one rank may carry four requests, so allow the full 16,384-page call.
        _dsa_paged_launch is not None and 0 < page_bound <= 16384
        and page_table is not None and seq_lens is not None
        and page_table.ndim == 2 and page_table.stride(1) == 1
        and seq_lens.is_contiguous() and seq_lens.numel() == page_table.shape[0]
        and page_table.dtype == seq_lens.dtype == torch.int32
        and page_table.device == seq_lens.device == q.device
    ):
        # Metadata can arrive as a sliced scheduler view. Normalize it before
        # crossing the C++ extension boundary so data_ptr<int>() never sees an
        # undefined scalar type or a non-contiguous stride.
        page_table = page_table.to(device=q.device, dtype=torch.int32).contiguous()
        seq_lens = seq_lens.to(device=q.device, dtype=torch.int32).contiguous()
        logger.info_once(
            "Step5 DSA prefill: staged-page FP8 MMAC enabled "
            "(pages=%d, table=%s, lengths=%s)",
            page_bound, tuple(page_table.shape), tuple(seq_lens.shape),
            scope="local",
        )
        return _dsa_paged_launch(
            q, k, v, packed, counts, 4, 8, scale, k_scale, v_scale,
            page_table, seq_lens, page_bound,
        )
    if _dsa_launch is None:
        return None
    out, lse = _dsa_launch(q, k, v, packed, counts, 4, 8, scale, k_scale, v_scale)
    logger.info_once("Step5 DSA prefill: using 16-token direct FP8 KV", scope="local")
    return out, lse
