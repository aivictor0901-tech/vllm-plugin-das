# SPDX-License-Identifier: Apache-2.0
"""Local routing counts for the Step5 EP8 high-throughput dispatch."""
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _bit_or(a, b):
    return a | b


@triton.jit(do_not_specialize=["rows"])
def _ep8_layout(Ids, Rank, Expert, Mask, rows, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.arange(0, 8)
    offsets = row[:, None] * 8 + slot[None, :]
    e = tl.load(Ids + offsets, mask=row[:, None] < rows, other=-1).to(tl.int32)
    valid = (e >= 0) & (e < 352)
    # One payload per destination rank, even when several experts are local.
    bits = tl.reduce(tl.where(valid, 1 << (tl.maximum(e, 0) // 44), 0), 1, _bit_or)
    hits = (bits[:, None] & (1 << slot[None, :])) != 0
    tl.store(Mask + offsets, hits, mask=row[:, None] < rows)
    tl.atomic_add(Rank + slot, tl.sum(hits.to(tl.int32), 0), sem="relaxed")

    # Count every selected expert. Bin 511 absorbs padding and invalid slots.
    i = tl.arange(0, 512)
    hist = tl.histogram(tl.reshape(tl.where(valid, e, 511), (BLOCK * 8,)), 512)
    tl.atomic_add(Expert + i, hist, mask=(i < 352) & (hist > 0), sem="relaxed")


def ep8_layout(ids):
    rows = ids.shape[0]
    counts = torch.zeros(8 + 352, device=ids.device, dtype=torch.int32)
    mask = torch.empty((rows, 8), device=ids.device, dtype=torch.bool)
    _ep8_layout[(triton.cdiv(rows, 128),)](
        ids, counts, counts[8:], mask, rows, 128, num_warps=4,
    )
    return counts[:8], None, counts[8:], mask, None
