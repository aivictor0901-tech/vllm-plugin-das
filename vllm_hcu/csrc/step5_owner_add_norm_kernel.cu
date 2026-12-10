// Private exact-order prototype derived from observed native arithmetic sequence.
#include "rocm_ops.hpp"
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cmath>

__device__ __forceinline__ float from_bf16(uint16_t x) {
    return __uint_as_float(uint32_t(x) << 16);
}
__device__ __forceinline__ uint16_t to_bf16(float x) {
    uint32_t u=__float_as_uint(x);
    return isnan(x) ? uint16_t(0x7fc0) : uint16_t((u+0x7fff+((u>>16)&1))>>16);
}

template<bool Fuse>
__global__ __launch_bounds__(512) void owner_add_norm(
    const void* __restrict__ input, const uint16_t* __restrict__ routed, const float* __restrict__ residual,
    const float* __restrict__ weight, float* __restrict__ summed, uint16_t* __restrict__ norm, int8_t* __restrict__ quant,
    float* __restrict__ scales, int* __restrict__ counters, int width, int residual_stride, float eps)
{
    const int tid=threadIdx.x, lane=tid&63, wave=tid>>6;
    const int col=tid*8, row=blockIdx.x;
    __shared__ float scratch[8];
    __shared__ float inverse_rms, maximum;
    union F8 { float a[8]; float4 v[2]; };
    union B8 { uint16_t a[8]; uint4 v; };
    union Q8 { int8_t a[8]; uint64_t v; };
    F8 values, weights;
    B8 norm_values;
    Q8 quant_values;
    float ss=0.f;
    if(counters && row==0 && tid==0) { counters[0]=0; counters[1]=0; }
    if(col<width) {
        weights.v[0]=reinterpret_cast<const float4*>(weight+col)[0];
        weights.v[1]=reinterpret_cast<const float4*>(weight+col)[1];
        if constexpr(Fuse) {
            B8 a,b;
            a.v=*reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(input)+row*width+col);
            b.v=*reinterpret_cast<const uint4*>(routed+row*width+col);
            F8 rv;
            rv.v[0]=reinterpret_cast<const float4*>(residual+row*residual_stride+col)[0];
            rv.v[1]=reinterpret_cast<const float4*>(residual+row*residual_stride+col)[1];
            #pragma unroll
            for(int j=0;j<8;j++) values.a[j]=(from_bf16(a.a[j])+from_bf16(b.a[j]))+rv.a[j];
        } else {
            values.v[0]=reinterpret_cast<const float4*>(static_cast<const float*>(input)+row*width+col)[0];
            values.v[1]=reinterpret_cast<const float4*>(static_cast<const float*>(input)+row*width+col)[1];
        }
        if(summed) {
            reinterpret_cast<float4*>(summed+row*width+col)[0]=values.v[0];
            reinterpret_cast<float4*>(summed+row*width+col)[1]=values.v[1];
        }
        #pragma unroll
        for(int j=0;j<8;j++) {
            weights.a[j]=1.f+weights.a[j];
            ss=fmaf(values.a[j],values.a[j],ss);
        }
    }
    #pragma unroll
    for(int d=32;d>0;d>>=1) ss+=__shfl_down(ss,d,64);
    if(lane==0) scratch[wave]=ss;
    __syncthreads();
    if(tid<8) {
        ss=scratch[tid];
        #pragma unroll
        for(int d=4;d>0;d>>=1) ss+=__shfl_down(ss,d,64);
        if(tid==0) inverse_rms=rsqrtf(ss/float(width)+eps);
    }
    __syncthreads();
    float hi=0.f;
    if(col<width) {
        #pragma unroll
        for(int j=0;j<8;j++) {
            uint16_t y=to_bf16((values.a[j]*inverse_rms)*weights.a[j]);
            values.a[j]=from_bf16(y);
            hi=fmaxf(hi,fabsf(values.a[j]));
            norm_values.a[j]=y;
        }
    }
    if(col<width && norm) *reinterpret_cast<uint4*>(norm+row*width+col)=norm_values.v;
    #pragma unroll
    for(int d=32;d>0;d>>=1) hi=fmaxf(hi,__shfl_down(hi,d,64));
    if(lane==0) scratch[wave]=hi;
    __syncthreads();
    if(tid<8) {
        hi=scratch[tid];
        #pragma unroll
        for(int d=4;d>0;d>>=1) hi=fmaxf(hi,__shfl_down(hi,d,64));
        if(tid==0) { maximum=fmaxf(hi,1.e-10f); scales[row]=maximum/127.f; }
    }
    __syncthreads();
    if(col<width) {
        float inv=127.f/maximum;
        #pragma unroll
        for(int j=0;j<8;j++) {
            float y=nearbyintf(values.a[j]*inv);
            // Comparisons preserve the native NaN conversion path.
            y=y>127.f ? 127.f:y;
            y=y< -128.f ? -128.f:y;
            quant_values.a[j]=static_cast<int8_t>(static_cast<int>(y));
        }
        *reinterpret_cast<uint64_t*>(quant+row*width+col)=quant_values.v;
    }
}

PYBIND11_MODULE(step5_owner_add_norm_vector, m) {
    m.def("run", [](uint64_t input,uint64_t routed,uint64_t residual,uint64_t weight,
                    uint64_t summed,uint64_t norm,uint64_t quant,uint64_t scales,
                    uint64_t counters,int rows,int width,int residual_stride,
                    float eps,bool fuse,uint64_t stream) {
        if(rows<0 || width!=4096 || residual_stride<width)
            throw std::invalid_argument("prototype supports width4096 and valid residual stride");
        if(rows==0) return;
        auto launch=[&](auto tag) {
            constexpr bool f=decltype(tag)::value;
            hipLaunchKernelGGL((owner_add_norm<f>),dim3(rows),dim3(512),0,
                reinterpret_cast<hipStream_t>(stream),reinterpret_cast<const void*>(input),
                reinterpret_cast<const uint16_t*>(routed),reinterpret_cast<const float*>(residual),
                reinterpret_cast<const float*>(weight),reinterpret_cast<float*>(summed),
                reinterpret_cast<uint16_t*>(norm),reinterpret_cast<int8_t*>(quant),
                reinterpret_cast<float*>(scales),reinterpret_cast<int*>(counters),width,residual_stride,eps);
        };
        if(fuse) launch(std::true_type{}); else launch(std::false_type{});
        auto err=hipGetLastError();
        if(err!=hipSuccess) throw std::runtime_error(hipGetErrorString(err));
    });
}
