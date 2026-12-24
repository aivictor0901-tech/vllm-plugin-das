# SPDX-License-Identifier: Apache-2.0
"""Step5 HT EP8 intranode combine, 4096 channels, 128-channel INT8 groups."""
# Use the original dispatch handle for routing. No writes to DeepEP scratch.
import torch
import triton
import triton.language as tl

from vllm_hcu.distributed.device_communicators.ipc_all_gather import IpcAllGather


@triton.jit
def _push(X, Prefix, Ids, Ptr, Rank, N, Slot, CAP: tl.constexpr, G: tl.constexpr,
          Inverse=None, Weights=None):
    # Spread adjacent programs across all destinations instead of filling
    # one link before starting the next. Each received row is already the
    # weighted sum for a unique (origin rank, origin token, expert rank).
    p = tl.program_id(0)
    row = (p % 8) * tl.cdiv(N, 8) + p // 8
    if row >= N:
        return
    _push_row(X, Prefix, Ids, Ptr, Rank, row, Slot, CAP, G, Inverse, Weights)


@triton.jit
def _push_persistent(X, Prefix, Ids, Ptr, Rank, N, Slot, CAP: tl.constexpr,
                     G: tl.constexpr, Inverse, Weights):
    # Limit resident work while the other DBO stream runs permute and Gate/Up.
    span = tl.cdiv(N, 8)
    for p in range(tl.program_id(0), span * 8, tl.num_programs(0)):
        row = (p % 8) * span + p // 8
        if row < N:
            _push_row(X, Prefix, Ids, Ptr, Rank, row, Slot, CAP, G, Inverse, Weights)


@triton.jit
def _push_row(X, Prefix, Ids, Ptr, Rank, row, Slot, CAP: tl.constexpr,
              G: tl.constexpr, Inverse, Weights):
    r = tl.arange(0, 8)
    ends = tl.load(Prefix + r * 8 + Rank)
    dst = tl.sum((row >= ends).to(tl.int32), 0)
    token = tl.load(Ids + row)
    peer = tl.load(Ptr + dst)
    offset = (Slot * 8 + Rank) * CAP + token
    base = peer + offset.to(tl.int64) * (4096 + 4096 // G * 4)
    qptr = tl.multiple_of(base.to(tl.pointer_type(tl.int8)), 16)
    sptr = (base + 4096).to(tl.pointer_type(tl.float32))
    col = tl.arange(0, 4096)
    if Inverse is None:
        x = tl.load(X + row.to(tl.int64) * 4096 + col).to(tl.float32)
    else:
        # Same Top8 order and BF16 rounding as W4A8 _weighted_output.
        # Invalid slots are never read, including their routing weights.
        acc = tl.full((4096,), 0., tl.float32)
        for slot in tl.static_range(8):
            pos = tl.load(Inverse + row * 8 + slot)
            if pos >= 0:
                value = tl.load(X + pos.to(tl.int64) * 4096 + col).to(tl.float32)
                weight = tl.load(Weights + row * 8 + slot)
                acc += value * weight
        x = acc.to(tl.bfloat16).to(tl.float32)
    v = tl.reshape(x, (4096 // G, G))
    scale = tl.maximum(tl.max(tl.abs(v), 1), 1.e-20) * (1.0 / 127.)
    y = v * (1. / scale)[:, None]
    q = (y + tl.where(y < 0., -0.5, 0.5)).to(tl.int8)
    tl.store(qptr + col, tl.reshape(q, (4096,)))
    tl.store(sptr + tl.arange(0, 4096 // G), scale)


def _launch_fused_push(down, prefix, ids, ptrs, rank, slot, capacity, group,
                       inverse, weights, *, overlap_gate):
    n = ids.numel()
    # Step5 EP8 large prefill on gfx938. Leave short batches on the existing grid.
    args = (down, prefix, ids, ptrs, rank, n, slot, capacity, group, inverse, weights)
    if overlap_gate and 36_000 <= n <= 65_536:
        _push_persistent[(112,)](*args, num_warps=4, enable_fp_fusion=False)
    else:
        _push[(triton.cdiv(n, 8) * 8,)](*args, num_warps=8, enable_fp_fusion=False)


@triton.jit
def _pull(Out, Mask, Ptr, Rank, Slot, CAP: tl.constexpr, G: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) // (4096 // B)
    k = tl.program_id(0) % (4096 // B)
    local = tl.load(Ptr + Rank)
    cols = k * B + tl.arange(0, B)
    acc = tl.full((B,), 0., tl.float32)
    for r in tl.static_range(8):
        active = tl.load(Mask + row * 8 + r)
        offset = (Slot * 8 + r) * CAP + row
        base = local + offset.to(tl.int64) * (4096 + 4096 // G * 4)
        qp = tl.multiple_of(base.to(tl.pointer_type(tl.int8)), 16)
        sp = (base + 4096).to(tl.pointer_type(tl.float32))
        q = tl.load(qp + cols, mask=active, other=0).to(tl.float32)
        s = tl.load(sp + cols // G, mask=active, other=0.)
        acc += q * s
    tl.store(Out + row.to(tl.int64) * 4096 + cols, acc)


@triton.jit
def _add_experts(Shared, Routed, Out, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(Shared + i).to(tl.float32)
    b = tl.load(Routed + i).to(tl.float32)
    tl.store(Out + i, a + b)


def add_experts(shared, routed):
    # Caller checked contiguous [M, 4096]. No FP32 temporaries or BF16 sum.
    out = torch.empty_like(shared, dtype=torch.float32)
    _add_experts[(shared.numel() // 4096,)](shared, routed, out, 4096, num_warps=4)
    return out


class QCombine:
    """Two slots, each holding one microbatch per source rank."""

    GROUP = 128

    def __init__(self, ep, device, capacity):
        self.capacity = capacity
        self.rank = ep.rank_in_group
        self.slot = 0
        self.empty = torch.empty(0, dtype=torch.int32, device=device)
        self.ipc = IpcAllGather(ep.cpu_group, device, capacity * (4096 + 32 * 4))

    def run(self, x, handle, out=None, pending=None, *, overlap_gate=False):
        prefix, _, _, ids, mask, _ = handle
        n = mask.shape[0]
        if not (
            n <= self.capacity and mask.shape == (n, 8) and mask.dtype == torch.bool
            and prefix.shape == (8, 8) and prefix.dtype == torch.int32
            and ids.ndim == 1 and ids.dtype == torch.int32
            and x.shape == (ids.numel(), 4096) and x.dtype == torch.bfloat16
            and all(t.is_contiguous() and t.device == x.device
                    for t in (x, mask, prefix, ids))
        ):
            raise RuntimeError("Unexpected Step5 EP8 HT combine layout")
        if not (
            out is not None and out.shape == (n, 4096) and out.dtype == x.dtype
            and out.device == x.device and out.is_contiguous()
        ):
            out = x.new_empty((n, 4096))
        self.slot ^= 1
        args = self.ipc._bufs, self.rank
        if pending is not None:
            # Producer event was waited on by ht_finalize. Keep the
            # compute-stream allocations alive until this stream is done.
            down, inverse, weights = pending
            for tensor in pending:
                tensor.record_stream(torch.cuda.current_stream())
            _launch_fused_push(down, prefix, ids, *args, self.slot,
                               self.capacity, self.GROUP, inverse, weights,
                               overlap_gate=overlap_gate and n == 8192)
            if not getattr(self, "_fused_reported", False):
                from vllm.logger import init_logger

                init_logger("vllm.hcu.step5_deepep").info(
                    "Step5 DBO: fused W4A8 IPC push, rank=%d", self.rank)
                self._fused_reported = True
        elif x.shape[0]:
            _push[(triton.cdiv(x.shape[0], 8) * 8,)](
                x, prefix, ids, *args, x.shape[0], self.slot,
                self.capacity, self.GROUP, num_warps=4,
            )
        # Every rank, including an empty destination, orders its remote
        # writes before the readers. Alternating slots mean the next write
        # to this slot follows an intervening rendezvous on every rank.
        # Zero rows use only the IPC kernel's system-scope flags. No
        # collective payload may overwrite the quantized rows in _bufs.
        self.ipc.gather([self.empty], [0] * 8)
        if n:
            block = 4096 if pending is not None else 1024
            _pull[(n * (4096 // block),)](
                out, mask, *args, self.slot, self.capacity, self.GROUP, block, num_warps=4,
            )
        if not getattr(self, "_reported", False):
            from vllm.logger import init_logger

            init_logger("vllm.hcu.step5_deepep").info(
                "Step5 EP8 HT: INT8 combine active, rank=%d, group=%d", self.rank, self.GROUP)
            self._reported = True
        return out
