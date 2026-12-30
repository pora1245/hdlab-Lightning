// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_rht.cuh"
#include "quant/fitq20/fitq20_prefill.cuh"
#include "quant/fitq20/fitq20_grouped_prefill.cuh"

namespace hdlab::fitq20::gpu {
namespace pf = fitq20::prefill;

__device__ __forceinline__ float swiglu_bf16(float gate, float value, float limit) {
    if (limit > 0.f) {
        gate = fminf(gate, limit);
        value = fminf(fmaxf(value, -limit), limit);
    }
    float v = __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, __expf(-gate))), value);
    return __bfloat162float(__float2bfloat16_rn(v));
}

// Keep host launch closures out of device instantiations and vice versa.
template<unsigned I = 0, unsigned End = unsigned(Code::invalid), class Fn>
__device__ __forceinline__ DispatchStatus dispatch_device(Code code, Fn&& fn) {
    if constexpr (I < End) {
        if (code == Code(I)) return fn.template operator()<Code(I)>();
        return dispatch_device<I + 1, End>(code, fn);
    } else return DispatchStatus::Invalid;
}

struct PrefillRoutes {
    const int *ids, *map;
    const Fitq20ExpertSlot* device;
    unsigned experts, k;
    template<bool Pair>
    __device__ unsigned code(unsigned e) const {
        return unsigned(Pair ? device[e].gate.code : device[e].down.code);
    }
    template<bool Pair>
    __host__ __device__ static constexpr bool wide(unsigned c) {
        // V8/V16 gate pairs need extra unpack registers. Two independent
        // M32 jobs avoid both spilling and the mixed-code device switch.
        return !Pair || geometry(Code(c)).V == 4;
    }
    __device__ int local(unsigned s) const { return local_route(ids[s], map, experts); }
};

struct GatherA8 {
    RhtA8Rows a;
    pf::Job job;
    const unsigned* slots;
    unsigned k, cols;
    __device__ unsigned slot(unsigned i) const {
        const unsigned j = job.first + i;
        return slots ? slots[j] : j;
    }
    // Tail lanes reuse a valid input, never publish an extra output.
    __device__ unsigned row(unsigned i) const { return slot(i < job.count ? i : 0) / k; }
};

__device__ __forceinline__ float4 s8_result(const Fitq20Weight& w, const RhtA8Rows& a,
                                            unsigned row, unsigned j, int4 z) {
    const float4 scale=*reinterpret_cast<const float4*>(w.s_row+j);
    const float sx=a.scales[row], bias=effective_centre(w.code)*a.weighted_sum[row];
    auto cvt=[&](int v,float s){ return (float(v)*sx-bias)*w.unit*s; };
    float4 v=make_float4(cvt(z.x,scale.x),cvt(z.y,scale.y),cvt(z.z,scale.z),cvt(z.w,scale.w));
    warp_fwht_128(v,threadIdx.x%32,w.rot_out);
    v.x=apply_sign_bit(v.x,w.out_signs,j);
    v.y=apply_sign_bit(v.y,w.out_signs,j+1);
    v.z=apply_sign_bit(v.z,w.out_signs,j+2);
    v.w=apply_sign_bit(v.w,w.out_signs,j+3);
    return v;
}

__device__ __forceinline__ float4 activate_pair(const RhtA8Rows& compact,float limit,
                                                const Fitq20ExpertSlot* e,unsigned src,
                                                unsigned j,int4 z,int4 up) {
    float4 g=s8_result(e->gate,compact,src,j,z);
    float4 u=s8_result(e->up,compact,src,j,up);
    auto activate=[&](float a,float b,unsigned col) {
        if (!active_column(*e,col)) return 0.f;
        a=__bfloat162float(__float2bfloat16_rn(a));
        b=__bfloat162float(__float2bfloat16_rn(b));
        return swiglu_bf16(a,apply_sign_bit(b,e->down.sign_in,col),limit);
    };
    float4 v=make_float4(activate(g.x,u.x,j),activate(g.y,u.y,j+1),
                         activate(g.z,u.z,j+2),activate(g.w,u.w,j+3));
    warp_fwht_128(v,threadIdx.x%32,e->down.rot_in);
    return v;
}

struct ReuseArgs {
    PrefillRoutes routes;
    RhtA8Rows compact,down;
    float limit;
    MatrixView out;
};
void combine_reuse(PrefillRoutes,const float*,MatrixView,MatrixView,unsigned,unsigned,cudaStream_t);
} // namespace hdlab::fitq20::gpu
