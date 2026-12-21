# SPDX-License-Identifier: Apache-2.0
"""Step5 intranode HT dispatch for two DBO microbatches, paired with QCombine.

Each source sends a single byte-preserving copy of a token to each selected
rank. A destination receives compact source-major rows in its own IPC arena.
Only the source prefixes, source token indices and mask are needed for the
reverse direction. This handle must never be passed to DeepEP.combine.
"""
import os

import torch
import triton
import triton.language as tl

from vllm_hcu.distributed.device_communicators.ipc_all_gather import IpcAllGather
from .step5_ht_layout import ep8_layout


@triton.jit
def _positions(Mask, Position, Blocks, N):
    # The second pass scans the block totals in _prefix.
    b = tl.program_id(0)
    row = b * 128 + tl.arange(0, 128)
    dst = tl.arange(0, 8)
    offsets = row[:, None] * 8 + dst[None, :]
    hits = tl.load(Mask + offsets, mask=row[:, None] < N, other=False).to(tl.int32)
    tl.store(Position + offsets, tl.cumsum(hits, 0), mask=row[:, None] < N)
    tl.store(Blocks + b * 8 + dst, tl.sum(hits, 0))


@triton.jit
def _prefix(Counts, Ends, Starts, Sizes, Rank, Blocks, NBlocks, SCANS: tl.constexpr,
            RAW_EXPERT_COUNTS: tl.constexpr):
    src = tl.arange(0, 8)
    dst = tl.arange(0, 8)
    off = src[:, None] * 8 + dst[None, :]
    counts = tl.load(Counts + src[:, None] * 360 + dst[None, :])
    ends = tl.cumsum(counts, 0)
    tl.store(Ends + off, ends)
    start = tl.sum(tl.where(src[:, None] < Rank, counts, 0), 0)
    # Carry the per-destination prefix across tiles. The common single-tile
    # case compiles to the original scan. Short batches mask unused blocks.
    for tile in tl.static_range(SCANS):
        block = tile * 128 + tl.arange(0, 128)
        offsets = block[:, None] * 8 + dst[None, :]
        hist = tl.load(Blocks + offsets, mask=block[:, None] < NBlocks, other=0)
        base = start[None, :] + tl.cumsum(hist, 0) - hist
        tl.store(Starts + offsets, base, mask=block[:, None] < NBlocks)
        start += tl.sum(hist, 0)
    tl.store(Sizes + 44, tl.sum(tl.where(dst == Rank, tl.sum(counts, 0), 0)))
    e = tl.arange(0, 64)
    expert = tl.load(Counts + src[:, None] * 360 + 8 + Rank * 44 + e[None, :],
                     mask=e[None, :] < 44, other=0)
    expert_counts = tl.sum(expert, 0)
    if not RAW_EXPERT_COUNTS:
        expert_counts = ((expert_counts + 255) // 256) * 256
    tl.store(Sizes + e, expert_counts, mask=e < 44)


@triton.jit
def _send(X, Scale, Ids, Weights, Mask, Position, Starts, Ptrs, Slot,
          ROWS: tl.constexpr, STRIDE: tl.constexpr):
    # Map adjacent programs to different links. Position is a one-based
    # inclusive prefix within each 128-token block, separately for each destination.
    p = tl.program_id(0)
    if not tl.load(Mask + p):
        return
    dst = p % 8
    tok = p // 8
    row = tl.load(Starts + (tok // 128) * 8 + dst) + tl.load(Position + p) - 1
    addr = tl.load(Ptrs + dst) + tl.cast(Slot, tl.int64) * ROWS * STRIDE
    data = tl.multiple_of(addr.to(tl.pointer_type(tl.uint8)), 16)
    cols = tl.arange(0, 4096)
    value = tl.load(X + tok.to(tl.int64) * 4096 + cols)
    tl.store(data + row.to(tl.int64) * 4096 + cols, value)
    # Keep activation, scales, indices and routing data in separate dense
    # planes, so the receiver hands these views directly to the HT experts.
    meta = addr + ROWS * 4096
    scales = meta.to(tl.pointer_type(tl.float32))
    tokens = (meta + ROWS * 4).to(tl.pointer_type(tl.int32))
    local_ids = (meta + ROWS * 8).to(tl.pointer_type(tl.int64))
    weights = (meta + ROWS * 72).to(tl.pointer_type(tl.float32))
    tl.store(scales + row, tl.load(Scale + tok))
    tl.store(tokens + row, tok)
    k = tl.arange(0, 8)
    expert = tl.load(Ids + tok * 8 + k).to(tl.int32) - 44 * dst
    valid = (expert >= 0) & (expert < 44)
    w = tl.load(Weights + tok * 8 + k)
    tl.store(local_ids + row * 8 + k, tl.where(valid, expert, -1))
    tl.store(weights + row * 8 + k, tl.where(valid, w, 0.0))


class QDispatch:
    STRIDE = 4096 + 4 + 4 + 8 * 8 + 8 * 4

    def __init__(self, ep, device, capacity):
        self.capacity = capacity
        self._raw_expert_counts = os.getenv("HCU_STEP5_EP8_HT_W4A8_ALIGN128") == "1"
        self.rows = 8 * capacity
        self.scans = triton.cdiv(triton.cdiv(capacity, 128), 128)
        self.rank = ep.rank_in_group
        self.device = device
        self.control = IpcAllGather(ep.cpu_group, device, 360 * 4)
        self.ipc = IpcAllGather(ep.cpu_group, device, capacity * self.STRIDE)
        if self.rank != self.ipc.rank or self.ipc.world_size != 8:
            raise RuntimeError("IPC requires the EP8 rank order")
        self.empty = torch.empty(0, dtype=torch.int32, device=device)
        self.routing = torch.cuda.Stream(device=device)
        # The non-owning tensor is valid only until collective close(). The
        # exported IPC allocation, never the caching allocator, owns storage.
        size = 2 * self.rows * self.STRIDE
        storage = torch._C._construct_storage_from_data_pointer(
            self.ipc._data_ptrs[self.rank], device, size)
        arena = torch.empty(0, device=device, dtype=torch.uint8).set_(
            storage, 0, (size,), (1,))
        self.views = []
        for slot in arena.view(2, -1):
            planes = slot.split([self.rows * w for w in (4096, 4, 4, 64, 32)])
            self.views.append((
                planes[0].view(-1, 4096), planes[1].view(torch.float32).view(-1, 1),
                planes[2].view(torch.int32), planes[3].view(torch.int64).view(-1, 8),
                planes[4].view(torch.float32).view(-1, 8)))
        self.sizes = [torch.empty(45, dtype=torch.int32, pin_memory=True) for _ in range(2)]

    def prepare(self, ids, slot):
        """Produce the local layout before handoff and overlap peer counts."""
        if (slot not in (0, 1) or ids.ndim != 2 or ids.shape[1] != 8
                or ids.shape[0] > self.capacity or ids.device != self.device
                or ids.dtype not in (torch.int32, torch.int64) or not ids.is_contiguous()):
            raise ValueError(f"Expected contiguous [0..{self.capacity},8] physical EP8 IDs")
        if ids.shape[0]:
            ranks, _, experts, mask, _ = ep8_layout(ids)
        else:
            ranks = torch.zeros(8, device=self.device, dtype=torch.int32)
            experts = ranks.new_zeros(352)
            mask = torch.empty((0, 8), device=self.device, dtype=torch.bool)
        counts = torch.cat((ranks, experts))
        nblocks = triton.cdiv(ids.shape[0], 128)
        position = counts.new_empty(mask.shape)
        blocks = counts.new_empty((max(nblocks, 1), 8))
        if nblocks:
            _positions[(nblocks,)](mask, position, blocks, ids.shape[0], num_warps=4)
        self.routing.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.routing):
            counts.record_stream(self.routing)
            blocks.record_stream(self.routing)
            peers, = self.control.gather([counts.view(1, 360)], [1] * 8)
            ends = counts.new_empty((8, 8))
            starts = torch.empty_like(blocks)
            sizes = counts.new_empty(45)
            _prefix[(1,)](peers, ends, starts, sizes, self.rank, blocks, nblocks,
                          self.scans, self._raw_expert_counts, num_warps=4)
            self.sizes[slot].copy_(sizes, non_blocking=True)
            ready = self.routing.record_event()
        return mask, position, ends, starts, ready

    def send(self, plan, x, scale, ids, weights, slot):
        self.enqueue(plan, x, scale, ids, weights, slot)
        return self.receive(plan, x, slot)

    def enqueue(self, plan, x, scale, ids, weights, slot):
        """Submit on the DBO communication stream. The routing event also
        orders the producing compute stream. Never wait on the CPU here."""

        mask, position, ends, starts, ready = plan
        n = mask.shape[0]
        if not (x.shape == (n, 4096) and x.dtype in (torch.int8, torch.float8_e4m3fn)
                and scale is not None and scale.numel() == n and scale.dtype == torch.float32
                and ids.shape == weights.shape == (n, 8) and weights.dtype == torch.float32
                and all(t.device == self.device and t.is_contiguous()
                        for t in (x, scale, ids, weights))):
            raise ValueError("IPC requires contiguous Step5 channel-quantized inputs")
        stream = torch.cuda.current_stream()
        # Each microbatch has its own slot. On all ranks the next prepare of
        # that slot follows its preceding combine on the compute stream.
        # Peer counts form the rendezvous before overwriting the same slot.
        stream.wait_event(ready)
        for t in (x, scale, ids, weights, mask, position, ends, starts):
            t.record_stream(stream)
        if n:
            _send[(n * 8,)](x.view(torch.uint8), scale, ids, weights, mask, position,
                            starts, self.ipc._bufs, slot, self.rows, self.STRIDE,
                            num_warps=8)
        # Empty sources participate too. Only the system-scope flags are used.
        self.ipc.gather([self.empty], [0] * 8)

    def receive(self, plan, x, slot):
        mask, _, ends, _, ready = plan
        # The Python expert API needs exact counts. Wait only on the small
        # control transfer, not the queued remote payload or its barrier.
        ready.synchronize()
        counts = self.sizes[slot].tolist()
        rows = counts.pop()
        # FP8 experts still consume the 256-row layout.
        if self._raw_expert_counts and x.dtype != torch.int8:
            counts = [((count + 255) // 256) * 256 for count in counts]
        if not 0 <= rows <= self.rows:
            raise RuntimeError("Invalid IPC receive count")
        data, factors, source, local, w = self.views[slot]
        handle = (ends, None, None, source[:rows], mask, None)
        return (data[:rows].view(x.dtype), factors[:rows]), local[:rows], w[:rows], counts, handle

    def close(self):
        self.views.clear()
        self.ipc.close()
        self.control.close()
