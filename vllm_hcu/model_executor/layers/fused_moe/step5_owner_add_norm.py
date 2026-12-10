"""Optional exact-order owner addition, normalization and existing quant gather."""
import os
import torch
from vllm.utils.torch_utils import direct_register_custom_op
from . import step5_owner_quant_gather as owner
from .step5_replicated_shared import _finish_owner, _tp_group
from .step5_fabric_staged import staged_input, gather_staged

from ._step5_native_cache import load_step5_native

# Import happens during model initialization, before warmup/graph capture.
_native = (load_step5_native("owner_add_norm")
           if os.getenv("HCU_STEP5_OWNER_ADD_NORM", "0") == "1" else None)

def _impl(shared: torch.Tensor, routed: torch.Tensor, residual: torch.Tensor,
          weight: torch.Tensor, epsilon: float, num_tokens: int, tp_size: int,
          group_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    group = _tp_group(tp_size, group_name)
    rows, width = shared.shape
    eligible = (
        _native is not None and shared.is_cuda and rows > 0 and width == 4096
        and rows == (num_tokens + tp_size - 1) // tp_size
        and shared.dtype == routed.dtype == torch.bfloat16
        and residual.dtype == weight.dtype == torch.float32
        and shared.shape == routed.shape == residual.shape
        and shared.device == routed.device == residual.device == weight.device
        and shared.is_contiguous() and routed.is_contiguous()
        and residual.stride(1) == 1 and residual.stride(0) >= width
        and residual.stride(0) % 4 == 0
        and weight.is_contiguous() and weight.numel() == width
        and all(t.data_ptr() % 16 == 0 for t in (shared, routed, residual, weight))
        and torch.cuda.get_device_properties(shared.device).gcnArchName.split(":")[0] == "gfx938"
    )
    if not eligible:
        summed = _finish_owner(shared, routed, residual, num_tokens,
                               tp_size, group_name, gather=False)
        q, scales = owner._norm_gather(summed, weight, epsilon,
                                      num_tokens, tp_size, group_name)
        return summed, q, scales
    from .step5_ll_runtime import take_pending_counters, finish_pending_counter_reset
    fabric = getattr(group, "_step5_shared_fabric", None)
    if tp_size == 1:
        # Independent outputs satisfy the custom-op alias contract. No wire
        # packing or clone kernels are needed for a local-only consumer.
        q = shared.new_empty((rows, width), dtype=torch.int8)
        scales = residual.new_empty((rows, 1))
        use_stage = False
    else:
        packed = staged_input(fabric, (rows, width + 16), torch.int8)
        use_stage = packed is not None and fabric.should_custom_ag(packed, 0)
        if not use_stage:
            packed = shared.new_empty((rows, width + 16), dtype=torch.int8)
        flat = packed.view(-1)
        q = flat[:rows * width].view(rows, width)
        scales = flat[rows * width:rows * width + rows * 4].view(torch.float32).view(rows, 1)
    summed = residual.new_empty((rows, width))
    counters = take_pending_counters(shared.device)
    _native.run(shared.data_ptr(), routed.data_ptr(), residual.data_ptr(), weight.data_ptr(),
                summed.data_ptr(), 0, q.data_ptr(), scales.data_ptr(),
                counters.data_ptr() if counters is not None else 0,
                rows, width, residual.stride(0), epsilon, True,
                torch.cuda.current_stream(shared.device).cuda_stream)
    finish_pending_counter_reset()
    if tp_size == 1:
        return summed, q, scales
    result = shared.new_empty((num_tokens, width), dtype=torch.int8)
    result_scale = residual.new_empty((num_tokens, 1))
    if use_stage and owner._native_collective is not None:
        owner._native_collective.quant_gather(
            fabric._ptr, packed.data_ptr(), result.data_ptr(), result_scale.data_ptr(),
            rows, width, num_tokens, torch.cuda.current_stream(shared.device).cuda_stream)
    else:
        gathered = gather_staged(fabric, packed) if use_stage else group.all_gather(packed, dim=0)
        owner._unpack_soa[(num_tokens,)](gathered, result, result_scale, rows, width,
                                       owner.triton.next_power_of_2(width), num_warps=4)
    return summed, result, result_scale

def _fake(shared, routed, residual, weight, epsilon, num_tokens, tp_size, group_name):
    return (residual.new_empty(shared.shape),
            shared.new_empty((num_tokens, shared.shape[1]), dtype=torch.int8),
            residual.new_empty((num_tokens, 1)))

direct_register_custom_op(op_name="step5_owner_add_norm_quant_gather", op_func=_impl,
                         fake_impl=_fake, mutates_args=[])
