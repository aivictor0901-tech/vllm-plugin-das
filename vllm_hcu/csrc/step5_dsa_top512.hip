#include <hip/hip_runtime.h>
#include <stdint.h>
using U=unsigned;
using L=unsigned long long;
constexpr int T=512, K=512, W=T/64;
struct State {
    U hist[1024], wave[W], pivot, earlier, nmatch, offset, tmp[1536];
    L gt[T], eq[T];
};
// Non-NaN FP32, LightOp ranks signed zero by encoding; producer makes all zeros +0. Larger ordered keys mean better scores.
__device__ __forceinline__ U key_of(float x){
    U u=__float_as_uint(x);
    return u ^ (int(u)<0 ? 0xffffffffu : 0x80000000u);
}
__device__ __forceinline__ U bin_of(U key){
    U mag=key>=0x80000000u ? key^0x80000000u : (key^0x7fffffffu);
    U e=min(511,max(0,int(mag>>18)-124*32));
    return key>=0x80000000u ? 512+e : 511-e;
}
__device__ __forceinline__ U prefix64(U v){
    U lane=threadIdx.x&63;
#pragma unroll
    for(int d=1;d<64;d*=2){
        U x=__shfl_up(v,d,64);
        if(lane>=d)v+=x;
    }
    return v;
}
__device__ __forceinline__ U prefix(U v, State &s, U *whole=nullptr){
    const int tid=threadIdx.x,l=tid&63,w=tid>>6;
    U inc=prefix64(v);
    if(l==63)s.wave[w]=inc;
    __syncthreads();
    U preceding=0;
#pragma unroll
    for(int j=0;j<W;j++){
        U q=s.wave[j];
        if(j<w)preceding+=q;
    }
    if(whole){
        U sum=0;
#pragma unroll
        for(int j=0;j<W;j++)sum+=s.wave[j];
        *whole=sum;
    }
    return inc-v+preceding;
}
template<int B>
__device__ __forceinline__ void pick(State &s,U rank){
    __syncthreads();
    int t=threadIdx.x,b=B-1-t*(B/T);
    U v=s.hist[b], z=B==T?0:s.hist[b-1];
    U before=prefix(v+z,s);
    if(before<rank && before+v+z>=rank){
        bool second=before+v<rank;
        s.pivot=b-int(second);
        s.earlier=before+(second?v:0u);
        s.nmatch=second?z:v;
    }
    __syncthreads();
    return;
}
__device__ __forceinline__ int word(const int *table,int region,int mask){
    int page=table[region>>3];
    return page<0?-1:((page<<3)|(region&7)|(mask<<24));
}
template<int N,bool CACHE>
__global__ __launch_bounds__(T) void bucket_top512(
    const float *__restrict__ x, int stride,int width,const int *__restrict__ pos,
    const int *__restrict__ owner,const int *__restrict__ page,int table_stride,
    int * __restrict__ out,int * __restrict__ counts,int tile,int group_stride,
    int * __restrict__ stats){
    __shared__ State s;
    int t=threadIdx.x,r=blockIdx.x;
    int q=pos[r], limit=min(width,max(0,q/8));
    auto row=x+(long long)r*stride;
    auto pages=page+owner[r]*table_stride;
    int dst=(r/tile)*group_stride+r%tile;
    auto packed=out+dst*513;
    if(t==0){
        counts[dst]=min(limit,K)+1;
        packed[min(limit,K)]=word(pages,q/8,(q&7)+1);
    }
    if(limit<=K){
        if(t<limit)packed[t]=word(pages,t,8);
        else packed[t+1]=-1;
        return;
    }
    s.hist[t]=s.hist[t+T]=0;
    if(t==0)s.offset=0;
    __syncthreads();
    U reg[CACHE?N:1];
#pragma unroll
    for(int j=0;j<N;++j){
        int id=t+j*T;
        U value=(id<limit)?key_of(row[id]):0u;
        if constexpr(CACHE)reg[j]=value;
        // Do not serialize padded lanes on a single counter.
        if(id<limit)atomicAdd(&s.hist[bin_of(value)],1u);
    }
    pick<1024>(s,K);
    U b=s.pivot, before=s.earlier, population=s.nmatch;
    U rank=K-before;
    bool fallback=b==0||b==1023||b==512||b==511||population>1536;
    if(stats && t==0){stats[3*r]=population;stats[3*r+1]=fallback;stats[3*r+2]=before;}
    U cutoff=0;
    if(!fallback){
        // Pull only the boundary bucket into LDS. All candidates agree on their high bits.
        U fixed=b>=512?((b-512+124*32)<<18)|0x80000000u :
              (0x7fffffffu^((511-b+124*32)<<18))&0xfffc0000u;
        if(rank==population)cutoff=fixed;
        else{
            s.hist[t]=0;
            __syncthreads();
#pragma unroll
            for(int j=0;j<N;++j){
                int id=t+j*T;
                U u=CACHE?reg[j]:(id<limit?key_of(row[id]):0u);
                if((u&0xfffc0000u)==fixed){
                    U place=atomicAdd(&s.offset,1u);
                    s.tmp[place]=u;
                    atomicAdd(&s.hist[(u>>9)&511],1u);
                }
            }
            pick<512>(s,rank);
            U mid=s.pivot;
            rank-=s.earlier;
            s.hist[t]=0;
            __syncthreads();
            for(U z=t;z<population;z+=T){
                U value=s.tmp[z];
                if(((value>>9)&511)==mid)atomicAdd(&s.hist[value&511],1u);
            }
            pick<512>(s,rank);
            cutoff=fixed|(mid<<9)|s.pivot;
        }
    }else{
        // Overflow, extreme exponents and rows dominated by ties use a full ordered radix.
        // Disjoint masks are refined from MSB to LSB with no truncation.
        U mask=0;
        rank=K;
        for(int shift=24;shift>=0;shift-=8){
            s.hist[t]=0;
            __syncthreads();
#pragma unroll
            for(int j=0;j<N;j++){
                int id=t+j*T;
                U u=CACHE?reg[j]:(id<limit?key_of(row[id]):0u);
                if(id<limit && (u&mask)==cutoff)atomicAdd(&s.hist[(u>>shift)&255],1u);
            }
            pick<512>(s,rank);
            cutoff|=s.pivot<<shift;
            mask|=255u<<shift;
            rank-=s.earlier;
            __syncthreads();
        }
    }
    __syncthreads();
    // One pair of bitmaps per 64 consecutive logical regions. Preserve stable ties.
#pragma unroll
    for(int j=0;j<N;j++){
        int id=t+j*T;
        U u=CACHE?reg[j]:(id<limit?key_of(row[id]):0u);
        L gt=__ballot(u>cutoff),eq=__ballot(u==cutoff);
        if((t&63)==0){s.gt[id/64]=gt;s.eq[id/64]=eq;}
    }
    __syncthreads();
    L gt=t<N*W?s.gt[t]:0,eq=t<N*W?s.eq[t]:0;
    U whole=0;
    U prev=prefix(U(__popcll(gt))+(U(__popcll(eq))<<16),s,&whole);
    int remaining=K-int(whole&65535);
    int n=min(remaining,int(prev>>16));
    int off=(prev&65535)+n;
    int need=remaining-n;
    if(__popcll(eq)>need){
        L a=0;
        while(need-->0){a|=(eq & (0ull-eq));eq&=eq-1;}
        eq=a;
    }
    L chosen=gt|eq;
    while(chosen && off<K){
        s.tmp[off++]=t*64+(__ffsll(chosen)-1);
        chosen&=chosen-1;
    }
    __syncthreads();
    packed[t]=word(pages,s.tmp[t],8);
}
extern "C" int run(const float* x,int rows,int stride,int width,const int* pos,const int* owners,
    const int* table,int ts,int* out,int* counts,int tile,int group_stride,int* stats,int cache,void* stream){
    if(width>32768||width<1||stride<width||tile<=0||group_stride<tile||rows<1||rows%tile!=0)return -1;
    auto st=reinterpret_cast<hipStream_t>(stream);
    #define LAUNCH(n,c) hipLaunchKernelGGL((bucket_top512<n,c>),dim3(rows),dim3(T),0,st,x,stride,width,pos,owners,table,ts,out,counts,tile,group_stride,stats)
    if(width<=8192){LAUNCH(16,true);}
    else if(width<=16384){LAUNCH(32,true);}
    else if(width<=20480){LAUNCH(40,true);}
    else if(width<=24576){LAUNCH(48,true);}
    else if(width<=28672){LAUNCH(56,true);}
    else{LAUNCH(64,true);}
    return int(hipGetLastError());
}
