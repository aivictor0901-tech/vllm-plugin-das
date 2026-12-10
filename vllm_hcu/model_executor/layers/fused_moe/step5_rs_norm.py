"""Guarded private TP4 projection+RS+postattention norm fusion."""
import functools
import torch
from vllm.utils.torch_utils import direct_register_custom_op
from .step5_replicated_shared import _tp_group,_projection_rs
from .step5_fabric_staged import staged_input

@functools.lru_cache(maxsize=1)
def native():
    from ._step5_native_cache import load_step5_native
    return load_step5_native("rs_norm")

@functools.lru_cache(maxsize=8)
def supported_device(index):
    p=torch.cuda.get_device_properties(index)
    return p.gcnArchName.split(':')[0]=='gfx938' and p.multi_processor_count==64

_announced=set()
def _impl(xq: torch.Tensor, xs: torch.Tensor, weight: torch.Tensor, ws: torch.Tensor, residual: torch.Tensor, norm_weight: torch.Tensor, epsilon: float, tp_size: int, group_name: str) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    group=_tp_group(tp_size,group_name);m,k=xq.shape;n=weight.shape[0];rows=(m+tp_size-1)//tp_size
    from lightop import op
    def alloc():
        return (torch.empty((rows,n),device=xq.device,dtype=torch.bfloat16),torch.empty((rows,n),device=xq.device,dtype=torch.int8),torch.empty((rows,1),device=xq.device,dtype=torch.float32),torch.empty((rows,n),device=xq.device,dtype=torch.float32))
    if m==0:return alloc()
    fabric=getattr(group,'_step5_shared_fabric',None)
    eligible=(tp_size==4 and n==4096 and m%4==0 and 1<=rows<=80
      and xq.is_cuda and xq.dtype==weight.dtype==torch.int8
      and xs.dtype==ws.dtype==residual.dtype==norm_weight.dtype==torch.float32
      and tuple(residual.shape)==(rows,n) and residual.stride(1)==1 and residual.stride(0)%4==0
      and norm_weight.numel()==n and all(t.is_contiguous() for t in (xq,xs,weight,ws,norm_weight))
      and all(t.device==xq.device for t in (xs,weight,ws,residual,norm_weight))
      and all(t.data_ptr()%16==0 for t in (xq,weight,residual,norm_weight))
      and supported_device(xq.device.index))
    stage=staged_input(fabric,(m,n),torch.bfloat16) if eligible else None
    eligible=stage is not None and fabric.should_custom_rs(stage,0)
    norm,q,scales,summed=alloc()
    if eligible:
        torch.ops.lmslim.blaslt_w8a8_bf16_gemm(weight,xq,ws.reshape(n,1),xs.reshape(m,1),stage,m,n,k,1,'TN',None)
        native().run(fabric._ptr,stage.data_ptr(),residual.data_ptr(),norm_weight.data_ptr(),summed.data_ptr(),norm.data_ptr(),q.data_ptr(),scales.data_ptr(),rows,residual.stride(0),epsilon,torch.cuda.current_stream(xq.device).cuda_stream)
        key=(xq.device.index,rows,torch.cuda.is_current_stream_capturing())
        if key not in _announced:
            print('[step5-rs-norm-used] device=%d rows=%d captured=%s'%key,flush=True);_announced.add(key)
    else:
        reduced=_projection_rs(xq,xs,weight,ws,tp_size,group_name)
        op.gemma_rms_norm_per_token_int8_quant_out(norm,q,scales,reduced,norm_weight,epsilon,residual.contiguous(),summed)
    return norm,q,scales,summed

def _fake(xq,xs,weight,ws,residual,norm_weight,epsilon,tp_size,group_name):
    shape=((xq.shape[0]+tp_size-1)//tp_size,weight.shape[0])
    return (xq.new_empty(shape,dtype=torch.bfloat16),xq.new_empty(shape),xs.new_empty((shape[0],1)),xs.new_empty(shape))

direct_register_custom_op(op_name='step5_projection_rs_norm',op_func=_impl,fake_impl=_fake,mutates_args=[])
