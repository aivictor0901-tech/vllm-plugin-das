"""Experimental full-graph owner quant gather with per-layer input slots.

Only main layers 4..90 of the 92-layer TP4 main model can use this path.
Each complete captured forward uses every slot once. A later start barrier on
the same collective handle establishes completion before a slot can be reused.
The last layer completes peer reads before a different graph can reuse slots.
Eager, partial graphs, MTP and shapes above 64 token rows use the original.
"""
import ctypes,functools,os
import torch
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.forward_context import get_forward_context,is_forward_context_available
from . import step5_owner_add_norm as original

REPLICAS=int(os.getenv('HCU_STEP5_OWNER_GATHER_REPLICAS','1'))
assert REPLICAS in (1,2)
SLOT_BASE=(24 if REPLICAS==1 else 21)*1024*1024
SLOT_STRIDE=REPLICAS*16*(4096+16)
_captures={}

@functools.lru_cache(maxsize=1)
def native():
    from ._step5_native_cache import load_step5_native
    return load_step5_native("owner_gather_release")

@functools.lru_cache(maxsize=1)
def _capture_api():
    lib=ctypes.CDLL('libamdhip64.so')
    fn=lib.hipStreamGetCaptureInfo
    fn.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_ulonglong)]
    fn.restype=ctypes.c_int
    return lib,fn

def record_capture(device,layer):
    state=ctypes.c_int();identity=ctypes.c_ulonglong()
    error=_capture_api()[1](ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream),ctypes.byref(state),ctypes.byref(identity))
    if error or state.value!=1:raise RuntimeError(('Expected active HIP full graph capture',error,state.value))
    key=(device.index,identity.value)
    seen=_captures.setdefault(key,[])
    if layer!=4+len(seen):raise RuntimeError(('Slot path requires complete ordered main-layer capture',key,seen,layer))
    seen.append(layer)
    if layer==90:
        assert seen==list(range(4,91))
        print('[step5-quant-slots-capture] device=%d graph=%d layers=4..90 count=87'%(device.index,identity.value),flush=True)

def _impl(shared:torch.Tensor,routed:torch.Tensor,residual:torch.Tensor,
          weight:torch.Tensor,epsilon:float,num_tokens:int,tp_size:int,
          group_name:str,layer:int)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    rows,width=shared.shape
    capturing=torch.cuda.is_current_stream_capturing()
    # MRv2 deliberately invokes FULL capture with runtime NONE. Its audited
    # capture wrapper exposes the real descriptor in this scoped ContextVar.
    # Requiring an active HIP capture separately excludes descriptor warmup.
    from vllm_hcu.forward_context_runtime import _DEEPEP_AUTO_CAPTURE_MODE
    runtime_mode=(get_forward_context().cudagraph_runtime_mode.name
                  if is_forward_context_available() else None)
    descriptor_mode=getattr(_DEEPEP_AUTO_CAPTURE_MODE.get(),'name',None)
    full=(runtime_mode=='FULL' or (runtime_mode=='NONE' and descriptor_mode=='FULL'))
    eligible=(capturing and full and 4<=layer<=90 and tp_size==4 and 4<=num_tokens<=64 and num_tokens%4==0 and rows==num_tokens//4 and width==4096
        and original._native is not None and shared.is_cuda
        and shared.dtype==routed.dtype==torch.bfloat16
        and residual.dtype==weight.dtype==torch.float32
        and shared.shape==routed.shape==residual.shape
        and shared.device==routed.device==residual.device==weight.device
        and shared.is_contiguous() and routed.is_contiguous()
        and residual.stride(1)==1 and residual.stride(0)>=width and residual.stride(0)%4==0
        and weight.is_contiguous() and weight.numel()==width
        and all(t.data_ptr()%16==0 for t in (shared,routed,residual,weight))
        and torch.cuda.get_device_properties(shared.device).gcnArchName.split(':')[0]=='gfx938')
    group=original._tp_group(tp_size,group_name)
    fabric=getattr(group,'_step5_shared_fabric',None)
    pool=getattr(fabric,'_pool',None)
    buf=pool['input'] if pool is not None and 'input' in pool else None
    eligible=(eligible and getattr(fabric,'transport',None)=='fabric' and getattr(buf,'uncached',False)
        and getattr(buf,'data_ptr',0)>0 and getattr(buf,'max_size',0)>=32*1024*1024
        and callable(getattr(torch._C,'_construct_storage_from_data_pointer',None)))
    if not eligible:return original._impl(shared,routed,residual,weight,epsilon,num_tokens,tp_size,group_name)
    record_capture(shared.device,layer)
    if layer==4: print(f"[step5-quant-slots-shape] m={num_tokens} rows={rows}",flush=True)
    offset=SLOT_BASE+(layer-4)*SLOT_STRIDE
    assert offset+SLOT_STRIDE<=32*1024*1024
    summed=residual.new_empty((rows,width))
    result=shared.new_empty((num_tokens,width),dtype=torch.int8)
    result_scale=residual.new_empty((num_tokens,1))
    from .step5_ll_runtime import take_pending_counters,finish_pending_counter_reset
    counters=take_pending_counters(shared.device)
    (native().run if REPLICAS==1 else native().run_two)(fabric._ptr,buf.data_ptr,shared.data_ptr(),routed.data_ptr(),residual.data_ptr(),weight.data_ptr(),
        summed.data_ptr(),result.data_ptr(),result_scale.data_ptr(),counters.data_ptr() if counters is not None else 0,
        rows,residual.stride(0),epsilon,torch.cuda.current_stream(shared.device).cuda_stream,offset,layer!=90)
    finish_pending_counter_reset()
    return summed,result,result_scale

def _fake(shared,routed,residual,weight,epsilon,num_tokens,tp_size,group_name,layer):
    return original._fake(shared,routed,residual,weight,epsilon,num_tokens,tp_size,group_name)

direct_register_custom_op(op_name='step5_owner_add_norm_quant_gather_slots',op_func=_impl,fake_impl=_fake,mutates_args=[])
