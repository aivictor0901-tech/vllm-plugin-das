"""FULL main graphs up to 64 token rows: 88 RSNorm calls alternate two private slots.

The next collective's start barrier completes old reads before the slot from
two calls earlier is rewritten. Ordinary staging is below20MiB; quant slots
start24MiB. The last layer closes its read lifetime before another graph can run.
Partial graphs, eager, MTP and larger shapes retain the original path.
"""
import ctypes,functools
import torch
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.forward_context import get_forward_context,is_forward_context_available
from vllm_hcu.forward_context_runtime import _DEEPEP_AUTO_CAPTURE_MODE
from . import step5_rs_norm as original

SLOT_BASE=20*1024*1024
SLOT_STRIDE=512*1024
_captures={}

@functools.lru_cache(maxsize=1)
def native():
    from ._step5_native_cache import load_step5_native
    return load_step5_native("rs_slots")

@functools.lru_cache(maxsize=1)
def _capture_api():
    lib=ctypes.CDLL('libamdhip64.so');fn=lib.hipStreamGetCaptureInfo
    fn.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_ulonglong)];fn.restype=ctypes.c_int
    return lib,fn

def record_capture(device,layer):
    state=ctypes.c_int();identity=ctypes.c_ulonglong()
    error=_capture_api()[1](ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream),ctypes.byref(state),ctypes.byref(identity))
    if error or state.value!=1:raise RuntimeError(('Expected active HIP FULL capture',error,state.value))
    key=(device.index,identity.value);seen=_captures.setdefault(key,[])
    if layer!=3+len(seen):raise RuntimeError(('RS slots require ordered complete main capture',key,seen,layer))
    seen.append(layer)
    if layer==90:
        assert seen==list(range(3,91))
        print('[step5-rs-slots-capture] device=%d graph=%d layers=3..90 count=88'%(device.index,identity.value),flush=True)

def _impl(xq:torch.Tensor,xs:torch.Tensor,weight:torch.Tensor,ws:torch.Tensor,
          residual:torch.Tensor,norm_weight:torch.Tensor,epsilon:float,
          tp_size:int,group_name:str,layer:int)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    m,k=xq.shape;n=weight.shape[0];rows=(m+tp_size-1)//tp_size
    runtime=(get_forward_context().cudagraph_runtime_mode.name if is_forward_context_available() else None)
    descriptor=getattr(_DEEPEP_AUTO_CAPTURE_MODE.get(),'name',None)
    full=(runtime=='FULL' or (runtime=='NONE' and descriptor=='FULL'))
    eligible=(torch.cuda.is_current_stream_capturing() and full and 3<=layer<=90
        and tp_size==4 and 4<=m<=64 and m%4==0 and rows==m//4 and n==4096
        and xq.is_cuda and xq.dtype==weight.dtype==torch.int8
        and xs.dtype==ws.dtype==residual.dtype==norm_weight.dtype==torch.float32
        and tuple(residual.shape)==(rows,n) and residual.stride(1)==1 and residual.stride(0)>=n and residual.stride(0)%4==0
        and norm_weight.numel()==n and all(t.is_contiguous() for t in (xq,xs,weight,ws,norm_weight))
        and all(t.device==xq.device for t in (xs,weight,ws,residual,norm_weight))
        and all(t.data_ptr()%16==0 for t in (xq,weight,residual,norm_weight))
        and original.supported_device(xq.device.index))
    group=original._tp_group(tp_size,group_name);fabric=getattr(group,'_step5_shared_fabric',None)
    pool=getattr(fabric,'_pool',None);buf=pool['input'] if pool is not None and 'input' in pool else None
    eligible=(eligible and getattr(fabric,'transport',None)=='fabric' and getattr(buf,'uncached',False)
        and getattr(buf,'data_ptr',0)>0 and getattr(buf,'max_size',0)>=32*1024*1024
        and callable(getattr(torch._C,'_construct_storage_from_data_pointer',None)))
    if not eligible:return original._impl(xq,xs,weight,ws,residual,norm_weight,epsilon,tp_size,group_name)
    record_capture(xq.device,layer)
    if layer==3: print(f"[step5-rs-slots-shape] m={m} rows={rows}",flush=True)
    offset=SLOT_BASE+((layer-3)%2)*SLOT_STRIDE
    storage=torch._C._construct_storage_from_data_pointer(buf.data_ptr+offset,fabric.device,SLOT_STRIDE)
    stage=torch.empty(0,device=fabric.device,dtype=torch.bfloat16).set_(storage,0,(m,n))
    norm,q,scales,summed=original._fake(xq,xs,weight,ws,residual,norm_weight,epsilon,tp_size,group_name)
    torch.ops.lmslim.blaslt_w8a8_bf16_gemm(weight,xq,ws.reshape(n,1),xs.reshape(m,1),stage,m,n,k,1,'TN',None)
    native().run(fabric._ptr,buf.data_ptr,residual.data_ptr(),norm_weight.data_ptr(),summed.data_ptr(),norm.data_ptr(),q.data_ptr(),scales.data_ptr(),rows,residual.stride(0),epsilon,torch.cuda.current_stream(xq.device).cuda_stream,offset,layer!=90)
    return norm,q,scales,summed

def _fake(xq,xs,weight,ws,residual,norm_weight,epsilon,tp_size,group_name,layer):
    return original._fake(xq,xs,weight,ws,residual,norm_weight,epsilon,tp_size,group_name)

direct_register_custom_op(op_name='step5_projection_rs_norm_slots',op_func=_impl,fake_impl=_fake,mutates_args=[])
