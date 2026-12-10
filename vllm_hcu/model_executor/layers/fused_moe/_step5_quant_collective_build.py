"""Build a private bit-preserving two-output AllGather using AITER barriers."""
import argparse
import os
import torch
from pathlib import Path
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
work = args.output_dir.expanduser().resolve()
work.mkdir(parents=True, exist_ok=True)
os.environ['AITER_JIT_DIR'] = str(work / 'jit')
if 'GPU_ARCHS' not in os.environ:
    os.environ['GPU_ARCHS'] = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
os.environ.setdefault('MAX_JOBS', '2')
from aiter.jit import core
source = Path(core.AITER_CSRC_DIR)
header = (source / 'include/custom_all_reduce.cuh').read_text()
kernel = r'''
// Input per rank: contiguous INT8 rows, contiguous FP32 scales, padding.
// Output: contiguous global INT8 rows and FP32 scales. No arithmetic on data.
template <int ngpus>
__global__ void __launch_bounds__(512, 1) allgather_quant_soa(
    RankData* dp, RankSignals sg, Signal* self_sg,
    uint4* result, uint32_t* scales, int rank, int rows, int width, int tokens)
{
    constexpr int lanes = 512 / ngpus;
    const int source_rank = threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int tid = blockIdx.x * lanes + lane;
    const int stride = gridDim.x * lanes;
    const int vectors = rows * (width / 16);
    const uint4* input = reinterpret_cast<const uint4*>(dp->ptrs[source_rank]);
    const uint32_t* input_scales = reinterpret_cast<const uint32_t*>(input + vectors);
    start_sync<ngpus>(sg, self_sg, rank);
    for(int idx = tid; idx < vectors; idx += stride)
    {
        const int out_idx = source_rank * vectors + idx;
        if(out_idx < tokens * (width / 16)) result[out_idx] = input[idx];
    }
    for(int row = tid; row < rows; row += stride)
    {
        const int out_row = source_rank * rows + row;
        if(out_row < tokens) scales[out_row] = input_scales[row];
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

'''
needle = 'template <typename T, int ngpus>\n__global__ void __launch_bounds__(512, 1) allgather_naive('
assert needle in header
header = header.replace(needle, kernel + needle, 1)
method = r'''
void dispatchQuantGather(hipStream_t stream, void* input, void* output,
                         void* scales, int rows, int width, int tokens)
{
    if(rows <= 0 || width <= 0 || width % 16 || tokens <= 0 ||
       rows != (tokens + world_size_ - 1) / world_size_)
        throw std::invalid_argument("invalid quantized gather layout");
    RankData* ptrs = get_buffer_RD(stream, input);
    int vectors = rows * (width / 16);
    int lanes = 512 / world_size_;
    dim3 grid(std::min((vectors + lanes - 1) / lanes, 80));
    dim3 block(512);
    switch(world_size_)
    {
    case 2: allgather_quant_soa<2><<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_,
        static_cast<uint4*>(output), static_cast<uint32_t*>(scales), rank_, rows, width, tokens); break;
    case 4: allgather_quant_soa<4><<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_,
        static_cast<uint4*>(output), static_cast<uint32_t*>(scales), rank_, rows, width, tokens); break;
    case 8: allgather_quant_soa<8><<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_,
        static_cast<uint4*>(output), static_cast<uint32_t*>(scales), rank_, rows, width, tokens); break;
    default: throw std::invalid_argument("unsupported native Fabric world size");
    }
}

'''
needle = 'template <typename T>\nvoid dispatchAllGather('
assert needle in header
header = header.replace(needle, method + needle, 1)
(work / 'custom_all_reduce.cuh').write_text(header)
binding = r'''
#include "rocm_ops.hpp"
#include "custom_all_reduce.h"
#include "HEADER_PATH"

PYBIND11_MODULE(step5_quant_collective, m)
{
    m.def("quant_gather", [](uint64_t handle, uint64_t input, uint64_t output,
            uint64_t scales, int rows, int width, int tokens, uint64_t stream) {
        auto fa = reinterpret_cast<aiter::CustomAllreduce*>(handle);
        fa->dispatchQuantGather(reinterpret_cast<hipStream_t>(stream),
            reinterpret_cast<void*>(input), reinterpret_cast<void*>(output),
            reinterpret_cast<void*>(scales), rows, width, tokens);
    });
}
'''.replace('HEADER_PATH', str(work / 'custom_all_reduce.cuh'))
(work / 'quant_collective.cu').write_text(binding)
core.build_module(md_name='step5_quant_collective', srcs=[str(work / 'quant_collective.cu')],
    flags_extra_cc=[], flags_extra_hip=['-DAITER_ENABLE_SUPERNODE_AR'],
    blob_gen_cmd='', extra_include=[], extra_ldflags=['-lhsa-runtime64'],
    verbose=True, is_python_module=True, is_standalone=False, torch_exclude=True)
print('STEP5_QUANT_GATHER_NATIVE_MODULE=' + str(work / 'jit/step5_quant_collective.so'), flush=True)
