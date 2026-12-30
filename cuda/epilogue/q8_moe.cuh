// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>

namespace hdlab::epilogue {
// Optional token-major BF16 [row,slot,width] source, already router weighted.
// A missing expert map means all slots are local. Unowned slots need not
// have been initialized. A producer returning a dense FP32 sum bypasses this.
struct MoeSlots {
    const void* values{};
    const int* ids{};
    const int* map{};
    unsigned experts{}, count{};
#ifdef __CUDACC__
    // Preserve combine_prefill's ordered FP32 sum. Multiplying after
    // BF16 storage and adding the shared expert last are both observable.
    __device__ __forceinline__ float4 weighted(size_t i,unsigned row,unsigned width,const float* weights) const {
        const auto* base=static_cast<const __nv_bfloat16*>(values);
        float4 x{};
        for (unsigned k=0;k<count;++k) {
            const size_t slot=size_t(row)*count+k;
            const unsigned id=ids[slot];
            if (id>=experts || map[id]<0) continue;
            const auto* v=base+slot*width+i-size_t(row)*width;
            const float w=weights[slot];
            x.x+=float(v[0])*w; x.y+=float(v[1])*w;
            x.z+=float(v[2])*w; x.w+=float(v[3])*w;
        }
        return x;
    }
    __device__ __forceinline__ float4 sum(size_t i, unsigned row, unsigned width) const {
        const auto *base = static_cast<const uint2*>(values);
        float4 x{};
        for (unsigned k = 0; k < count; ++k) {
            const auto index = size_t(row) * count + k;
            if (map) {
                const unsigned expert = ids[index];
                if (expert >= experts || map[expert] < 0) continue;
            }
            const auto v = base[(index * width + (i - size_t(row) * width)) / 4];
            const auto u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const auto u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            x.x += u0.x; x.y += u0.y; x.z += u1.x; x.w += u1.y;
        }
        return rounded(x);
    }
    __device__ __forceinline__ static float4 rounded(float4 x) {
        const auto a = __bfloat1622float2(__floats2bfloat162_rn(x.x, x.y));
        const auto b = __bfloat1622float2(__floats2bfloat162_rn(x.z, x.w));
        return {a.x,a.y,b.x,b.y};
    }
#endif
};
} // namespace hdlab::epilogue
