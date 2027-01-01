# SPDX-License-Identifier: Apache-2.0
"""Step5 local experts for Core's all-gather / reduce-scatter MoE runner.

Keep packed CT weights in checkpoint order and decode each 4-bit value as
offset binary inside the dot product. The BF16 tail layers use the same
routing and Step5 activation. No host reads of routing decisions are needed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_BLOCK_M = 16
_BLOCK_N = 32
_BLOCK_K = 64


def quantize_token(x: torch.Tensor):
    x = x.float()
    scales = x.abs().amax(dim=-1, keepdim=True) / 127
    scales = torch.where(scales == 0, 1.0, scales)
    return (x / scales).round().clamp_(-127, 127).to(torch.int8), scales


def _route_tiles(ids, expert_map, num_experts):
    # A sentinel expert sorts remote and padded routes to the end. Tile
    # allocation is a function of input shapes, including on graph replay.
    ids = ids.reshape(-1)
    if expert_map is not None:
        valid = (ids >= 0) & (ids < expert_map.numel())
        local = expert_map[ids.clamp(0, expert_map.numel() - 1).long()]
        ids = torch.where(valid, local, -1)
    ids = torch.where((ids >= 0) & (ids < num_experts), ids, num_experts)
    sorted_ids, order = torch.sort(ids)
    experts = torch.arange(num_experts + 1, device=ids.device, dtype=ids.dtype)
    starts = torch.searchsorted(sorted_ids, experts)
    sizes = (starts.diff() + _BLOCK_M - 1) // _BLOCK_M
    ends = sizes.cumsum(0)
    # At most one partially filled tile per nonempty expert.
    nt = triton.cdiv(ids.numel(), _BLOCK_M) + min(ids.numel(), num_experts) - 1
    tiles = torch.arange(nt, device=ids.device)
    tile_experts = torch.searchsorted(ends, tiles, right=True)
    offsets = starts[:-1] - (ends - sizes) * _BLOCK_M
    return (order, tile_experts, offsets, starts[1:]), ids != num_experts


@triton.jit
def _expert_mm(
    X, W, XScale, WScale, Y, Order, Experts, Offsets, Stops,
    E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    ROW_DIVISOR: tl.constexpr, PACKED: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    tile = tl.program_id(0)
    expert = tl.load(Experts + tile).to(tl.int32)
    if expert >= E:
        return
    rows = tile * BM + tl.load(Offsets + expert) + tl.arange(0, BM)
    valid = rows < tl.load(Stops + expert)
    routes = tl.load(Order + rows, mask=valid, other=0).to(tl.int32)
    inputs = routes // ROW_DIVISOR
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    if PACKED:
        acc = tl.zeros((BM, BN), tl.int32)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
    for block in range(0, K // BK):
        k = block * BK + tl.arange(0, BK)
        a = tl.load(X + inputs[:, None] * K + k[None, :])
        if PACKED:
            words = tl.load(W + (expert * N + n[:, None]) * (K // 8) + k[None, :] // 8)
            b = (((words >> ((k[None, :] % 8) * 4)) & 15) - 8).to(tl.int8)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
        else:
            b = tl.load(W + (expert * N + n[:, None]) * K + k[None, :])
            acc = tl.dot(a, tl.trans(b), acc)
    result = acc.to(tl.float32)
    if PACKED:
        xs = tl.load(XScale + inputs)
        ws = tl.load(WScale + expert * N + n)
        result = result * xs[:, None] * ws[None, :]
    tl.store(Y + routes[:, None] * N + n[None, :], result, mask=valid[:, None])


def _project(x, weight, scale, tiles, row_divisor):
    order, tile_experts, offsets, stops = tiles
    e, n, _ = weight.shape
    k = x.shape[-1]
    y = x.new_zeros((order.numel(), n))
    if scale is None:
        a, xscale = x.contiguous(), None
    else:
        a, xscale = quantize_token(x.contiguous())
    _expert_mm[(tile_experts.numel(), n // _BLOCK_N)](
        a, weight, xscale, scale, y, order, tile_experts, offsets, stops,
        e, n, k, row_divisor, scale is not None, _BLOCK_M, _BLOCK_N, _BLOCK_K,
    )
    return y


def routed_experts(x, topk_weights, topk_ids, expert_map, w13, w2, s13=None, s2=None):
    """Compute only this rank's contribution. Core performs the EP reduction."""
    output = torch.empty_like(x)
    topk = topk_ids.shape[1]
    # Bound scratch space when prefill batches are much larger than decode.
    for start in range(0, x.shape[0], 256):
        sl = slice(start, start + 256)
        ids = topk_ids[sl]
        tiles, local = _route_tiles(ids, expert_map, w13.shape[0])
        gate_up = _project(x[sl], w13, s13, tiles, topk)
        gate, up = gate_up.float().chunk(2, dim=-1)
        # SWIGLUSTEP clips the gate *after* SiLU.
        hidden = (F.silu(gate).clamp_max_(7.0) * up.clamp(-7.0, 7.0)).to(x.dtype)
        down = _project(hidden, w2, s2, tiles, 1)
        # A pad slot may contain an arbitrary router weight, including NaN.
        weights = torch.where(local.view_as(ids), topk_weights[sl], 0.0)
        weighted = down.view(ids.shape[0], topk, -1).float() * weights[..., None]
        output[sl] = weighted.sum(dim=1).to(x.dtype)
    return output
