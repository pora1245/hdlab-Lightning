// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <algorithm>
#include <new>

namespace hdlab::fitq20::prefill {
// All dense views have 8-byte aligned bases and pitches. Preserve the
// BF16 bit patterns explicitly. A byte copy from a BF16 array can lower
// to numeric F2I.U8 conversions for the low bytes on SM80.
__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* dst, float4 v) {
    const auto pair = [](float a, float b) {
        const unsigned lo = __bfloat16_as_ushort(__float2bfloat16_rn(a));
        const unsigned hi = __bfloat16_as_ushort(__float2bfloat16_rn(b));
        return lo | (hi << 16);
    };
    *reinterpret_cast<uint2*>(dst) = make_uint2(pair(v.x,v.y),pair(v.z,v.w));
}

// Write two signed row-major K16 packets, shared by dense and routed.
__device__ __forceinline__ void store_s8(const unsigned (&lo)[4], const unsigned (&hi)[4],
                                          int8_t* out, unsigned k) {
    const unsigned lane=threadIdx.x%32, warp=threadIdx.x/32;
    const unsigned r=blockIdx.x*128+lane/4*16+warp*2;
    const unsigned col=blockIdx.y*64+lane%4*16;
    #pragma unroll
    for (unsigned i=0; i<2; ++i)
        *reinterpret_cast<uint4*>(out+size_t(r+i)*k+col)=make_uint4(lo[i],lo[2+i],hi[i],hi[2+i]);
}

template<class Batch, class Codec>
__global__ __launch_bounds__(256,2)
void dense_expand(const __grid_constant__ Batch groups, int8_t* out) {
    const auto& w=groups.group[blockIdx.z].weight;
    unsigned lo[4], hi[4];
    Codec::read(w,lo,hi);
    store_s8(lo,hi,out+size_t(blockIdx.z)*w.rows*w.cols,w.cols);
}
} // namespace hdlab::fitq20::prefill
