# SPDX-License-Identifier: Apache-2.0
"""Exact Top-512 and physical region packing for tiled Step5 DSA prefill.

Rebuild the precompiled gfx938 kernel from the plugin root with
hipcc -O3 -std=c++17 --offload-arch=gfx938 -fPIC -shared \
    vllm_hcu/csrc/step5_dsa_top512.hip -o vllm_hcu/so/step5_dsa_top512.so
"""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)
LIBRARY = Path(__file__).resolve().parents[2] / "so" / "step5_dsa_top512.so"


@lru_cache(maxsize=1)
def load_kernel():
    """Bind the HIP entry point once per process, with no device allocations."""
    try:
        run = ctypes.CDLL(str(LIBRARY)).run
    except (OSError, AttributeError) as exc:
        raise RuntimeError(
            f"Cannot load Step5 DSA Top-512 from {LIBRARY}. Rebuild for gfx938 "
            "or set HCU_STEP5_DSA_PREFILL_BUCKET_TOP512=0."
        ) from exc
    ptr, i32 = ctypes.c_void_p, ctypes.c_int
    run.argtypes = [
        ptr, i32, i32, i32,  # logits, rows, row stride, width
        ptr, ptr, ptr, i32,  # positions, owners, page table, table stride
        ptr, ptr, i32, i32,  # packed, counts, tile rows, group stride
        ptr, i32, ptr,       # optional stats, register cache, HIP stream
    ]
    run.restype = i32
    return run


@lru_cache(maxsize=None)
def _is_gfx938(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is None:
        return False
    props = torch.cuda.get_device_properties(device)
    return props.gcnArchName.split(":")[0] == "gfx938"


def try_bucket_top512(
    logits: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    owners: torch.Tensor,
    packed: torch.Tensor,
    counts: torch.Tensor,
    *,
    tile_rows: int,
    group_stride: int,
) -> bool:
    """Write the tile's physical plan on the producer stream, or use the old path.

    The caller provides FP8 indexer scores for complete R8 history, 8 regions
    per page, and outputs already sliced to the first token of this tile.
    """
    rows, width = logits.shape
    if not (
        8191 <= width <= 32768
        and 0 < tile_rows <= group_stride
        and rows > 0 and rows % tile_rows == 0
        and logits.dtype == torch.float32
        and logits.stride(1) == 1 and logits.stride(0) >= width
        and positions.shape == owners.shape == (rows,)
        and block_table.ndim == 2 and block_table.shape[0] > 0
        and block_table.shape[1] > width // 8 and block_table.stride(1) == 1
        and packed.ndim == 2 and packed.shape[1] == 513 and counts.ndim == 1
        and _is_gfx938(logits.device)
    ):
        return False
    needed = (rows // tile_rows - 1) * group_stride + tile_rows
    if min(packed.shape[0], counts.shape[0]) < needed:
        raise ValueError("Step5 Top-512 tile exceeds destination")
    for t in (positions, owners, block_table, packed, counts):
        if t.dtype != torch.int32 or t.device != logits.device:
            return False
    if not all(t.is_contiguous() for t in (positions, owners, packed, counts)):
        return False

    table_stride = 0 if block_table.shape[0] == 1 else block_table.stride(0)
    status = load_kernel()(
        logits.data_ptr(), rows, logits.stride(0), width,
        positions.data_ptr(), owners.data_ptr(), block_table.data_ptr(), table_stride,
        packed.data_ptr(), counts.data_ptr(), tile_rows, group_stride,
        None, 1, torch.cuda.current_stream(logits.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"Step5 Top-512 HIP launch failed (status={status}, shape={logits.shape})")
    logger.info_once("Step5 DSA prefill: exact bucket Top-512 active", scope="all")
    return True
