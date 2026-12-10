"""Private owner add/norm/quant plus row-wise TP4 gather prototype.

Do not import or build during serving measurements. No production mutation.
The original arithmetic text and compiler flags are preserved. Each CTA owns
one row copy, publishes it with the canonical AITER release/acquire barrier,
then reads the same row from all ranks. No cross-CTA row dependency exists.
"""
import argparse,hashlib,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);args=p.parse_args()
work=Path(args.output_dir).resolve();work.mkdir(parents=True,exist_ok=True)
os.environ['AITER_JIT_DIR']=str(work/'jit');os.environ['GPU_ARCHS']='gfx938';os.environ.setdefault('MAX_JOBS','2')
from aiter.jit import core
source=Path(core.AITER_CSRC_DIR)
header_path=source/'include/custom_all_reduce.cuh'
owner_path=(Path(__file__).resolve().parents[4] / 'csrc' / 'step5_owner_add_norm_kernel.cu')
for f,digest in [(header_path,'9dd9668d0fb600fc5547bb6db22a42cb55867720ebdcade9cec12c6568e4c253'),(owner_path,'9a306c667bf70184a59864761e634eb8e27d6eeb04cf9255c155a2783034cf37')]:
    assert hashlib.sha256(f.read_bytes()).hexdigest()==digest,str(f)
s=owner_path.read_text();k=s[s.index('__device__ __forceinline__ float from_bf16'):s.index('PYBIND11_MODULE')]
k=k.replace('from_bf16','ogf_from_bf16').replace('to_bf16','ogf_to_bf16')
k=k.replace('template<bool Fuse>','template<int ngpus, bool DeferEnd>').replace('void owner_add_norm(','void owner_gather_release(')
k=k.replace('    const void* __restrict__ input,','    RankData* dp, RankSignals sg, Signal* self_sg, int rank, int rows, int offset,\n    uint4* global_quant, uint32_t* global_scales,\n    const void* __restrict__ input,')
k=k.replace(' uint16_t* __restrict__ norm, int8_t* __restrict__ quant,',' uint16_t* __restrict__ norm,')
k=k.replace('    float* __restrict__ scales, int* __restrict__ counters,','    int* __restrict__ counters,')
k=k.replace('    const int tid=threadIdx.x, lane=tid&63, wave=tid>>6;', '''    char* stage=const_cast<char*>(static_cast<const char*>(dp->ptrs[rank]))+offset;
    int8_t* quant=reinterpret_cast<int8_t*>(stage);
    float* scales=reinterpret_cast<float*>(stage+rows*width);
    const int tid=threadIdx.x, lane=tid&63, wave=tid>>6;''')
k=k.replace('if constexpr(Fuse)','if constexpr(true)')
end=k.rfind('}')
k=k[:end]+r'''
    // Every producing thread completes its uncached staging writes before
    // the CTA's release flag. Every consumer acquires all four source rows.
    __threadfence_system();
    end_sync<ngpus,false>(sg,self_sg,rank);
    constexpr int lanes=512/ngpus;
    const int src=tid/lanes, index=tid%lanes;
    const char* remote=static_cast<const char*>(dp->ptrs[src])+offset;
    const uint4* qrow=reinterpret_cast<const uint4*>(remote+row*width);
    for(int v=index;v<width/16;v+=lanes)
        global_quant[(src*rows+row)*(width/16)+v]=qrow[v];
    if(tid<ngpus) {
        const char* scale_remote=static_cast<const char*>(dp->ptrs[tid])+offset;
        global_scales[tid*rows+row]=reinterpret_cast<const uint32_t*>(scale_remote+rows*width)[row];
    }
    if constexpr(!DeferEnd) end_sync<ngpus,true>(sg,self_sg,rank);
    else __syncthreads();
''' + k[end:]
header=header_path.read_text();needle='template <typename T, int ngpus>\n__global__ void __launch_bounds__(512, 1) allgather_naive('
assert header.count(needle)==1;header=header.replace(needle,k+'\n'+needle,1)
method=r'''
void dispatchOwnerGather(hipStream_t stream,void* registered_input,void* shared,void* routed,
                        void* residual,void* weight,void* summed,void* result,void* scales,
                        void* counters,int rows,int stride,float eps,int offset,bool defer_end)
{
    if(world_size_!=4 || (rows<1 || rows>16) || stride<4096 || stride%4 ||
       offset<24*1024*1024 || offset%256 || offset+rows*(4096+16)>32*1024*1024)
        throw std::invalid_argument("owner gather requires reserved TP4 FULL64 row slots");
    RankData* ptrs=get_buffer_RD(stream,registered_input);
    #define LAUNCH_OWNER_GATHER(D) owner_gather_release<4,D><<<dim3(rows),dim3(512),0,stream>>>(ptrs,sg_,self_sg_,rank_,rows,offset, \
        static_cast<uint4*>(result),static_cast<uint32_t*>(scales),shared,static_cast<const uint16_t*>(routed), \
        static_cast<const float*>(residual),static_cast<const float*>(weight),static_cast<float*>(summed),nullptr, \
        static_cast<int*>(counters),4096,stride,eps)
    if(defer_end) { LAUNCH_OWNER_GATHER(true); } else { LAUNCH_OWNER_GATHER(false); }
    #undef LAUNCH_OWNER_GATHER
    auto error=hipGetLastError();if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));
}
'''
needle='template <typename T>\nvoid dispatchAllGather(';assert header.count(needle)==1;header=header.replace(needle,method+needle,1)

# Match the installed AITER write->end_sync<false>->read protocol. On ROCm
# the existing barrier supplies CTA synchronization and system release/acquire.
a=header.index('template<int ngpus, bool DeferEnd>')
b=header.index('template <typename T, int ngpus>\n__global__ void __launch_bounds__(512, 1) allgather_naive(',a)
section=header[a:b]
section=section.replace('template<int ngpus, bool DeferEnd>','template<int ngpus, int Replicas, bool DeferEnd>')
section=section.replace('    char* stage=', '    const int replica=blockIdx.x/rows;\n    const int replica_offset=replica*rows*(width+16);\n    if(replica!=0) { summed=nullptr; counters=nullptr; }\n    char* stage=')
section=section.replace('))+offset;', '))+offset+replica_offset;')
section=section.replace('row=blockIdx.x;', 'row=blockIdx.x%rows;')
assert section.count('__threadfence_system();')==1
section=section.replace('    __threadfence_system();','    // Canonical AITER end_sync<false> publishes prior writes, as in its two-stage write-mode kernel.')
section=section.replace('constexpr int lanes=512/ngpus;', 'constexpr int sources=ngpus/Replicas;\n    constexpr int lanes=512/sources;')
section=section.replace('const int src=tid/lanes, index=tid%lanes;', 'const int src=replica*sources+tid/lanes, index=tid%lanes;')
section=section.replace('dp->ptrs[src])+offset;', 'dp->ptrs[src])+offset+replica_offset;')
section=section.replace('if(tid<ngpus) {\n        const char* scale_remote=static_cast<const char*>(dp->ptrs[tid])+offset;\n        global_scales[tid*rows+row]', 'if(tid<sources) {\n        const int scale_src=replica*sources+tid;\n        const char* scale_remote=static_cast<const char*>(dp->ptrs[scale_src])+offset+replica_offset;\n        global_scales[scale_src*rows+row]')
header=header[:a]+section+header[b:]
a=header.index('void dispatchOwnerGather(');b=header.index('template <typename T>\nvoid dispatchAllGather(',a)
section='template<int Replicas>\n'+header[a:b]
section=section.replace('offset<24*1024*1024', 'offset<(Replicas==1?24:21)*1024*1024').replace('offset+rows*(4096+16)>', 'offset+rows*(4096+16)*Replicas>')
section=section.replace('owner_gather_release<4,D><<<dim3(rows)', 'owner_gather_release<4,Replicas,D><<<dim3(rows*Replicas)')
header=header[:a]+section+header[b:]

(work/'custom_all_reduce.cuh').write_text(header)
binding=r'''
#include "rocm_ops.hpp"
#include "custom_all_reduce.h"
#include "HEADER_PATH"
__global__ void step5_owner_stagger(unsigned long long cycles) {
    if(threadIdx.x==0) { unsigned long long begin=clock64();while(clock64()-begin<cycles) {} }
}
PYBIND11_MODULE(step5_owner_gather_release,m) {
    m.def("stagger",[](uint64_t cycles,uint64_t stream) { step5_owner_stagger<<<1,64,0,reinterpret_cast<hipStream_t>(stream)>>>(cycles); });
    m.def("run",[](uint64_t handle,uint64_t registered_input,uint64_t shared,uint64_t routed,uint64_t residual,uint64_t weight,
                   uint64_t summed,uint64_t result,uint64_t scales,uint64_t counters,int rows,int stride,float eps,uint64_t stream,int offset,bool defer_end) {
        auto fa=reinterpret_cast<aiter::CustomAllreduce*>(handle);
        fa->dispatchOwnerGather(reinterpret_cast<hipStream_t>(stream),(void*)registered_input,(void*)shared,(void*)routed,
            (void*)residual,(void*)weight,(void*)summed,(void*)result,(void*)scales,(void*)counters,rows,stride,eps,offset,defer_end);
    });
}
'''.replace('HEADER_PATH',str(work/'custom_all_reduce.cuh'))
a=binding.index('    m.def("run",');b=binding.index('\n}',a)
block=binding[a:b]
binding=binding[:a]+block.replace('dispatchOwnerGather(', 'dispatchOwnerGather<1>(')+block.replace('m.def("run",','m.def("run_two",').replace('dispatchOwnerGather(', 'dispatchOwnerGather<2>(')+binding[b:]
(work/'owner_gather.cu').write_text(binding)
core.build_module(md_name='step5_owner_gather_release',srcs=[str(work/'owner_gather.cu')],flags_extra_cc=[],
    flags_extra_hip=['-DAITER_ENABLE_SUPERNODE_AR','-fno-fast-math','-ffp-contract=off'],blob_gen_cmd='',extra_include=[],extra_ldflags=['-lhsa-runtime64'],verbose=True,is_python_module=True,is_standalone=False,torch_exclude=True)
print('compiled',work/'jit/step5_owner_gather_release.so',flush=True)
