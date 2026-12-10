"""Normalize directly into registered storage before gathering exact INT8 bits."""
import os
import torch
from vllm.triton_utils import triton, tl
from vllm.utils.torch_utils import direct_register_custom_op
from .step5_replicated_shared import _tp_group
from .step5_fabric_staged import staged_input, gather_staged

# Initialize from model setup before capture. TP1 retains local norm/quant
# fusion without building or loading an AllGather library it cannot use.
_native_collective = None


def initialize_owner_collective(tp_size: int) -> None:
    global _native_collective
    if (tp_size > 1 and _native_collective is None
            and os.environ.get("HCU_STEP5_OWNER_QUANT_GATHER", "0") == "1"):
        from ._step5_quant_collective import load_quant_collective
        _native_collective = load_quant_collective()


@triton.jit
def _unpack_soa(packed, q, scales, ROWS: tl.constexpr, H: tl.constexpr,
                BLOCK: tl.constexpr):
    row = tl.program_id(0)
    source_rank = row // ROWS
    local_row = row % ROWS
    rank_start = source_rank * ROWS * (H + 16)
    col = tl.arange(0, BLOCK)
    value = tl.load(packed + rank_start + local_row * H + col,
                    col < H, other=0)
    tl.store(q + row * H + col, value, col < H)
    words = packed.to(tl.pointer_type(tl.uint32))
    scale = tl.load(words + (rank_start + ROWS * H) // 4 + local_row)
    tl.store(scales + row, scale.to(tl.float32, bitcast=True))


def _norm_gather(x: torch.Tensor, weight: torch.Tensor, epsilon: float,
                 num_tokens: int, tp_size: int,
                 group_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    from lightop import op
    group = _tp_group(tp_size, group_name)
    rows, width = x.shape
    if x.dtype != torch.float32 or not x.is_contiguous() or width % 16:
        raise ValueError("owner normalization requires contiguous FP32 rows")
    if rows != (num_tokens + tp_size - 1) // tp_size:
        raise ValueError("owner normalization shape mismatch")
    if num_tokens == 0:
        return x.new_empty((0, width), dtype=torch.int8), x.new_empty((0, 1))
    if tp_size == 1:
        q = x.new_empty((num_tokens, width), dtype=torch.int8)
        scales = x.new_empty((num_tokens, 1))
        norm = x.new_empty(x.shape, dtype=torch.bfloat16)
        op.gemma_rms_norm_per_token_int8_quant_out(
            norm, q, scales, x, weight, epsilon, None, None,
        )
        return q, scales
    fabric = getattr(group, "_step5_shared_fabric", None)
    packed = staged_input(fabric, (rows, width + 16), torch.int8)
    use_stage = packed is not None and fabric.should_custom_ag(packed, 0)
    if not use_stage:
        packed = x.new_empty((rows, width + 16), dtype=torch.int8)
    flat = packed.view(-1)
    q = flat[:rows * width].view(rows, width)
    scales = flat[rows * width:rows * width + rows * 4].view(torch.float32).view(rows, 1)
    norm = x.new_empty(x.shape, dtype=torch.bfloat16)
    # Same native kernel, epsilon, BF16 rounding and FP32 scale as baseline.
    op.gemma_rms_norm_per_token_int8_quant_out(
        norm, q, scales, x, weight, epsilon, None, None,
    )
    result = x.new_empty((num_tokens, width), dtype=torch.int8)
    result_scale = x.new_empty((num_tokens, 1))
    if use_stage and _native_collective is not None:
        _native_collective.quant_gather(
            fabric._ptr, packed.data_ptr(), result.data_ptr(), result_scale.data_ptr(),
            rows, width, num_tokens, torch.cuda.current_stream(x.device).cuda_stream,
        )
        return result, result_scale
    gathered = gather_staged(fabric, packed) if use_stage else group.all_gather(packed, dim=0)
    _unpack_soa[(num_tokens,)](
        gathered, result, result_scale, rows, width,
        triton.next_power_of_2(width), num_warps=4,
    )
    return result, result_scale


def _fake(x, weight, epsilon, num_tokens, tp_size, group_name):
    return x.new_empty((num_tokens, x.shape[1]), dtype=torch.int8), x.new_empty((num_tokens, 1))


direct_register_custom_op(
    op_name="step5_owner_norm_quant_gather", op_func=_norm_gather,
    fake_impl=_fake, mutates_args=[],
)
