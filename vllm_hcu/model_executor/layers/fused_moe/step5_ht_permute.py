# SPDX-License-Identifier: Apache-2.0
"""Expert-major input for Step5 EP8 HT using the local dispatch layout."""
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _starts(Counts, Cursors, E: tl.constexpr, ALIGN: tl.constexpr):
    i = tl.arange(0, 64)
    n = tl.load(Counts + i, mask=i < E, other=0)
    n = ((n + ALIGN - 1) // ALIGN) * ALIGN
    tl.store(Cursors + i, tl.cumsum(n, 0) - n, mask=i < E)


@triton.jit(do_not_specialize=["slots"])
def _routes(Ids, Cursors, Experts, Inverse, slots,
            E: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    e = tl.load(Ids + i, mask=i < slots, other=-1).to(tl.int32)
    valid = (e >= 0) & (e < E)
    pos = tl.atomic_add(Cursors + e, 1, mask=valid, sem="relaxed")
    tl.store(Experts + pos, e, mask=valid)
    tl.store(Inverse + i, tl.where(valid, pos, -1), mask=i < slots)


@triton.jit
def _scatter(X, Scale, Inverse, Out, OutScale, K: tl.constexpr):
    # A dispatch row may be routed to several experts on this rank.
    # Read its bytes and scale once, then write all local destinations.
    row = tl.program_id(0)
    cols = tl.arange(0, K)
    value = tl.load(X + row.to(tl.int64) * K + cols)
    factor = tl.load(Scale + row)
    for slot in tl.static_range(8):
        dest = tl.load(Inverse + row * 8 + slot)
        if dest >= 0:
            tl.store(Out + dest.to(tl.int64) * K + cols, value)
            tl.store(OutScale + dest, factor)


def permute(x, scale, ids, counts, out, alignment=256):
    # Dispatch counts are per physical expert. Each valid slot gets one
    # destination. Only the transient within-expert order is unspecified.
    rows, k = out.shape
    options = dict(device=x.device, dtype=torch.int32)
    cursors = torch.empty_like(counts)
    inverse = torch.empty(ids.shape, **options)
    experts = torch.full((rows,), -1, **options)
    factors = torch.empty((rows, 1), dtype=scale.dtype, device=x.device)
    _starts[(1,)](counts, cursors, counts.numel(), alignment, num_warps=1)
    _routes[(triton.cdiv(ids.numel(), 256),)](
        ids, cursors, experts, inverse, ids.numel(), counts.numel(), 256,
        num_warps=4,
    )
    # Copy the bytes verbatim, including FP8 NaNs and signed zero.
    if x.shape[0]:
        _scatter[(x.shape[0],)](
            x.view(torch.uint8), scale, inverse, out.view(torch.uint8),
            factors, k, num_warps=2,
        )
    return out, factors, experts, inverse, alignment
