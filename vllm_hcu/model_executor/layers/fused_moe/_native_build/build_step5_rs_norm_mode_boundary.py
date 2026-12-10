"""Private TP4 RS+add+GemmaNorm+INT8, preserving native packed reduce and barriers."""
import argparse,hashlib,os
from pathlib import Path
parser=argparse.ArgumentParser(description='Build the qualified TP4 Step5 RSNorm kernel privately')
parser.add_argument('--output-dir',required=True)
args=parser.parse_args()
work=Path(args.output_dir).resolve();work.mkdir(parents=True,exist_ok=True)
os.environ['AITER_JIT_DIR']=str(work/'jit');os.environ['GPU_ARCHS']='gfx938';os.environ.setdefault('MAX_JOBS','2')
from aiter.jit import core
source=Path(core.AITER_CSRC_DIR)
header_path=source/'include/custom_all_reduce.cuh'
owner_path=(Path(__file__).resolve().parents[4] / 'csrc' / 'step5_owner_add_norm_kernel.cu')
expected={header_path:'9dd9668d0fb600fc5547bb6db22a42cb55867720ebdcade9cec12c6568e4c253',owner_path:'9a306c667bf70184a59864761e634eb8e27d6eeb04cf9255c155a2783034cf37'}
for path,digest in expected.items():
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise RuntimeError('RSNorm dependency changed; requalification required: '+str(path))
header=header_path.read_text();s=owner_path.read_text()
a=s.index('__device__ __forceinline__ float from_bf16');b=s.index('PYBIND11_MODULE')
k=s[a:b].replace('from_bf16','rsn_from_bf16').replace('to_bf16','rsn_to_bf16')
k=k.replace('template<bool Fuse>','template<int ngpus>').replace('void owner_add_norm(','void rs_norm_fused(')
k=k.replace('    const void* __restrict__ input, const uint16_t* __restrict__ routed, const float* __restrict__ residual,','    RankData* dp, RankSignals sg, Signal* self_sg, int rank, int rows,\n    const float* __restrict__ residual,')
k=k.replace('float* __restrict__ scales, int* __restrict__ counters, int width,','float* __restrict__ scales, int width,')
k=k.replace('    if(counters && row==0 && tid==0) { counters[0]=0; counters[1]=0; }','''    using P=typename opus::vector_t<opus::bf16_t,8>;
    using A=typename opus::vector_t<opus::fp32_t,8>;
    const P* ptrs[ngpus];
    #pragma unroll
    for(int i=0;i<ngpus;i++) ptrs[i]=reinterpret_cast<const P*>(dp->ptrs[(rank+i)%ngpus]);
    start_sync<ngpus>(sg,self_sg,rank);''')
a=k.index('        if constexpr(Fuse)');b=k.index('        if(summed)',a)
k=k[:a]+'''        B8 reduced;
        int reduce_index=(rank*rows+row)*512+tid;
        asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0\\n\\ts_nop 1"
                     : "+v"(reduce_index) : : "memory");
        P value=packed_reduce<P,ngpus,A>(ptrs,reduce_index);
        reduced.v=*reinterpret_cast<uint4*>(&value);
        asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 3\\n\\ts_nop 1"
                     : "+v"(reduced.v.x), "+v"(reduced.v.y),
                       "+v"(reduced.v.z), "+v"(reduced.v.w) : : "memory");
        F8 rv;
        rv.v[0]=reinterpret_cast<const float4*>(residual+row*residual_stride+col)[0];
        rv.v[1]=reinterpret_cast<const float4*>(residual+row*residual_stride+col)[1];
        #pragma unroll
        for(int j=0;j<8;j++) values.a[j]=rsn_from_bf16(reduced.a[j])+rv.a[j];
'''+k[b:]
i=k.rfind('}');k=k[:i]+'    end_sync<ngpus,true>(sg,self_sg,rank);\n'+k[i:]
needle='template <typename T, int ngpus>\n__global__ void __launch_bounds__(512, 1) allgather_naive('
assert needle in header;header=header.replace(needle,k+'\n'+needle,1)
method='''
void dispatchRSNorm(hipStream_t stream,void* input,void* residual,void* weight,
                   void* summed,void* norm,void* quant,void* scales,int rows,int residual_stride,float eps)
{
 if(world_size_!=4 || rows<1 || rows>80 || residual_stride<4096 || residual_stride%4)
   throw std::invalid_argument("RSNorm requires TP4,1..80rows,width4096,alignedresidual");
 RankData* ptrs=get_buffer_RD(stream,input);
 rs_norm_fused<4><<<dim3(rows),dim3(512),0,stream>>>(ptrs,sg_,self_sg_,rank_,rows,
   static_cast<const float*>(residual),static_cast<const float*>(weight),static_cast<float*>(summed),
   static_cast<uint16_t*>(norm),static_cast<int8_t*>(quant),static_cast<float*>(scales),4096,residual_stride,eps);
 auto err=hipGetLastError();if(err!=hipSuccess)throw std::runtime_error(hipGetErrorString(err));
}
'''
needle='template <typename T>\nvoid dispatchAllGather(';assert needle in header;header=header.replace(needle,method+needle,1)
(work/'custom_all_reduce.cuh').write_text(header)
binding='''
#include "rocm_ops.hpp"
#include "custom_all_reduce.h"
#include "HEADER_PATH"
PYBIND11_MODULE(step5_rs_norm_mode_boundary,m) {
 m.def("run",[](uint64_t handle,uint64_t input,uint64_t residual,uint64_t weight,uint64_t summed,uint64_t norm,uint64_t quant,uint64_t scales,int rows,int stride,float eps,uint64_t stream) {
 auto fa=reinterpret_cast<aiter::CustomAllreduce*>(handle);
 fa->dispatchRSNorm(reinterpret_cast<hipStream_t>(stream),(void*)input,(void*)residual,(void*)weight,(void*)summed,(void*)norm,(void*)quant,(void*)scales,rows,stride,eps);
 });
}
'''.replace('HEADER_PATH',str(work/'custom_all_reduce.cuh'))
(work/'rs_norm.cu').write_text(binding)
core.build_module(md_name='step5_rs_norm_mode_boundary',srcs=[str(work/'rs_norm.cu')],flags_extra_cc=[],flags_extra_hip=['-DAITER_ENABLE_SUPERNODE_AR','-fno-fast-math','-ffp-contract=off','-fno-gpu-flush-denormals-to-zero'],blob_gen_cmd='',extra_include=[],extra_ldflags=['-lhsa-runtime64'],verbose=True,is_python_module=True,is_standalone=False,torch_exclude=True)
print('compiled',work/'jit/step5_rs_norm_mode_boundary.so',flush=True)
