#pragma once
#ifdef __CUDACC__
#include <cuda_bf16.h>
namespace hdlab::row8 {
__device__ __forceinline__ float4 unpack(unsigned v) {
    // Place biased bytes in the low mantissa of 2^23, then remove both biases.
    v ^= 0x80808080u;
    return {__uint_as_float(__byte_perm(v,0x4b000000,0x7650))-8388736.f,
            __uint_as_float(__byte_perm(v,0x4b000000,0x7651))-8388736.f,
            __uint_as_float(__byte_perm(v,0x4b000000,0x7652))-8388736.f,
            __uint_as_float(__byte_perm(v,0x4b000000,0x7653))-8388736.f};
}
__device__ __forceinline__ void pairs(unsigned v,unsigned& a,unsigned& b) {
    // Four adjacent lanes load 16 consecutive codes. BF16 MMA lane l
    // consumes pairs at 2*l and 8+2*l, not four consecutive elements.
    const unsigned l=threadIdx.x%4;
    unsigned lo=__shfl_sync(0xffffffff,v,l/2,4);
    unsigned hi=__shfl_sync(0xffffffff,v,2+l/2,4);
    float4 x=unpack(__byte_perm(lo,hi,(l&1) ? 0x7632 : 0x5410));
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(a) : "f"(x.y),"f"(x.x));
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(b) : "f"(x.w),"f"(x.z));
}
__device__ __forceinline__ void mma_m16n8k32_s8(int (&d)[4],unsigned a,unsigned b,unsigned c,
        unsigned e,unsigned x,unsigned y) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
        : "r"(a),"r"(b),"r"(c),"r"(e),"r"(x),"r"(y));
}
__device__ __forceinline__ float warp_peak(float x) {
    #pragma unroll
    for(int i=16;i;i/=2) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,i));
    return x;
}
__device__ __forceinline__ int8_t quantize(float x,float inv) {
    return int8_t(max(-127,min(127,__float2int_rn(x*inv))));
}
}
#endif
