# SPDX-License-Identifier: Apache-2.0
"""Small-row Step5 attention projection, preserving native INT8 scale order.

Runtime dispatch stays opaque to torch.compile: a large initial compilation
must not fix later decode shapes to the native branch. All graph outputs own
storage, with no global scratch or TP/DP restrictions.
"""
import functools
import torch
import triton
from vllm.triton_utils import tl

@triton.jit
def _projection_w8a8_kernel(
    x_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    o_ptr,
    M,
    N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    pm = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pid * BN + tl.arange(0, BN)
    mmask = rm < M
    nmask = rn < N
    acc = tl.zeros((BM, BN), tl.int32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        x = tl.load(
            x_ptr + rm[:, None] * K + rk[None, :], mask=mmask[:, None], other=0
        )
        wt = tl.load(
            w_ptr + rn[None, :] * K + rk[:, None], mask=nmask[None, :], other=0
        )
        acc += tl.dot(x, wt)
    x_scale = tl.load(xs_ptr + rm, mask=mmask, other=0.0)
    w_scale = tl.load(ws_ptr + rn, mask=nmask, other=0.0)
    out = acc.to(tl.float32) * (x_scale[:, None] * w_scale[None, :])
    tl.store(
        o_ptr + rm[:, None] * N + rn[None, :],
        out.to(tl.bfloat16),
        mask=mmask[:, None] & nmask[None, :],
    )



def _run(xq: torch.Tensor, weight: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    m, k = xq.shape
    n = weight.shape[0]
    # This shape/config is qualified on gfx938; other hardware/shapes retain BLAS.
    arch = getattr(torch.cuda.get_device_properties(xq.device), "gcnArchName", "").split(":")[0]
    eligible = (
        arch == "gfx938" and 0 < m <= 16 and (n, k) == (13888, 4096)
        and xq.dtype == weight.dtype == torch.int8
        and xs.dtype == ws.dtype == torch.float32
        and all(t.is_contiguous() for t in (xq, weight, xs, ws))
        and xs.numel() == m and ws.numel() == n
    )
    if m == 0:
        return xq.new_empty((0, n), dtype=torch.bfloat16)
    if eligible:
        out = xq.new_empty((m, n), dtype=torch.bfloat16)
        _projection_w8a8_kernel[(triton.cdiv(n, 64), 1)](
            xq, xs, weight, ws, out, m, n, k,
            BM=16, BN=64, BK=256, num_warps=2, num_stages=1)
        return out
    from lightop.gemm_ops import hipblaslt_w8a8_gemm
    ok, out = hipblaslt_w8a8_gemm(xq, weight, xs, ws, m, n, k, "NT", torch.bfloat16)
    if not ok:
        raise RuntimeError("Step5 attention projection native fallback failed")
    return out


def _fake(xq, weight, xs, ws):
    return xq.new_empty((xq.shape[0], weight.shape[0]), dtype=torch.bfloat16)


@functools.lru_cache(maxsize=1)
def projection_gemm_op():
    from vllm.utils.torch_utils import direct_register_custom_op
    try:
        return torch.ops.vllm.step5_small_m_attention_projection.default
    except AttributeError:
        direct_register_custom_op(
            op_name="step5_small_m_attention_projection", op_func=_run,
            fake_impl=_fake, mutates_args=[])
        return torch.ops.vllm.step5_small_m_attention_projection.default
