"""Experiment adapter for the uncached input allocation owned by AITER Fabric.

Callers use the input on the existing serialized owner stream, and complete the
corresponding collective before invoking another collective on this handle.
"""
import torch


def staged_input(fabric, shape, dtype):
    if fabric is None or getattr(fabric, "transport", None) != "fabric":
        return None
    pool = getattr(fabric, "_pool", None)
    factory = getattr(torch._C, "_construct_storage_from_data_pointer", None)
    if factory is None or pool is None or "input" not in pool:
        return None
    buf = pool["input"]
    if not getattr(buf, "uncached", False) or not getattr(buf, "data_ptr", 0):
        return None
    required = shape[0] * shape[1] * dtype.itemsize
    if required == 0 or required > getattr(buf, "max_size", 0):
        return None
    # The communicator owns the allocation throughout graph capture and replay.
    storage = factory(buf.data_ptr, fabric.device, required)
    return torch.empty(0, device=fabric.device, dtype=dtype).set_(storage, 0, shape)


def gather_staged(fabric, data):
    from aiter import all_gather_reg
    out, inp, native_out, dim = fabric._all_gather_tensors(data, None, 0)
    if inp.data_ptr() != fabric._pool["input"].data_ptr:
        raise RuntimeError("Fabric input address differs from its registered staging allocation")
    all_gather_reg(fabric._ptr, inp, native_out, dim)
    return out


def scatter_staged(fabric, data, out):
    from aiter import reduce_scatter
    if data.data_ptr() != fabric._pool["input"].data_ptr:
        raise RuntimeError("Fabric input address differs from its registered staging allocation")
    reduce_scatter(fabric._ptr, data, out, 0, 0)
