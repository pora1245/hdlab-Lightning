#pragma once
#include "core/sm80_common.hpp"
#include "draft_ring.hpp"
#include "quant/rht_kv/rht_kv.cuh"

namespace hdlab::drafter {
HDLAB_HD int32_t auxiliary_id(uint32_t seed, uint32_t vocab, const int32_t* ids, unsigned n) {
    return n ? ids[seed%n] : int32_t(seed%vocab);
}
#ifdef __CUDACC__
using DraftVector = quant::rht_kv::Warp<128>;
constexpr unsigned draft_floats = 2*40*128+1;
// Each lane owns sixteen consecutive head channels. The corresponding
// channels in the other half of the head are four lanes away.
__device__ __forceinline__ void prepare(DraftVector& x,const float* src,
                                         const DraftRope& rotation,bool rope) {
    const unsigned lane = DraftVector::lane();
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned j = lane*16+i;
        float a = src[j];
        if (rope) {
            const float b = __shfl_xor_sync(0xff,a,4,8);
            a = rotation.rotate(j,a,b);
        }
        x.values[i] = a;
    }
    x.rotate();
}
template<unsigned Base>
__device__ __forceinline__ uint32_t pack_word(const DraftVector& x,float scale) {
    uint32_t word = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const auto q = quant::rht_kv::detail::quantize_one(x.values[Base+i],scale);
        word |= uint32_t(uint8_t(q))<<(8*i);
    }
    return word;
}
__global__ void append_vectors(DraftLayout l,int8_t* codes,float* scales,
                               uint64_t pos,float* input,const __grid_constant__ DraftRope rotation) {
    const auto plane = blockIdx.x;
    DraftVector x;
    prepare(x,input+128*((plane%2)*40+plane/2),rotation,!(plane%2));
    uint32_t peak = 0;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i)
        peak = max(peak,quant::bits(x.values[i])&0x7fffffffu);
    auto largest = quant::as_float(__reduce_max_sync(0xff,peak));
    float scale = quant::rht_kv::detail::vector_scale(largest);
    if (!quant::finite(largest) || !(scale > 0)) {
        if (!threadIdx.x) atomicExch(input+draft_floats-1,1.f);
        return;
    }
    const unsigned row = plane*l.physical()+l.slot(pos);
    if (!threadIdx.x) scales[row] = scale;
    reinterpret_cast<uint4*>(codes+128*row)[threadIdx.x] =
        make_uint4(pack_word<0>(x,scale),pack_word<4>(x,scale),
                   pack_word<8>(x,scale),pack_word<12>(x,scale));
}
__device__ __forceinline__ float unpack(const uint4& raw,unsigned j,float scale) {
    const uint32_t word = j < 4 ? raw.x : j < 8 ? raw.y : j < 12 ? raw.z : raw.w;
    return scale*float(int8_t(word>>(8*(j%4))));
}
__global__ void ring_attention(DraftLayout l,const int8_t* codes,const float* scales,
                               unsigned plane,uint64_t end,float* io,
                               const __grid_constant__ DraftRope rotation) {
    DraftVector q, acc{};
    prepare(q,io,rotation,true);
    const unsigned count = end < l.window ? unsigned(end) : l.window;
    float maximum = -INFINITY, mass = 0;
    for (unsigned i = 0; i < count; ++i) {
        uint64_t t = i < l.sink ? i : end-count+i;
        const unsigned kr = plane*l.physical()+l.slot(t), vr = kr+l.physical();
        const auto key = reinterpret_cast<const uint4*>(codes+128*kr)[threadIdx.x];
        const auto value = reinterpret_cast<const uint4*>(codes+128*vr)[threadIdx.x];
        const float ks = scales[kr], vs = scales[vr];
        float dot = 0;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) dot += q.values[j]*unpack(key,j,ks);
#pragma unroll
        for (unsigned step = 4; step; step /= 2) dot += __shfl_xor_sync(0xff,dot,step,8);
        dot /= sqrtf(128.f);
        float next = fmaxf(maximum,dot), a = expf(maximum-next), b = expf(dot-next);
        mass = a*mass+b;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) acc.values[j] = a*acc.values[j]+b*unpack(value,j,vs);
        maximum = next;
    }
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) acc.values[j] /= mass;
    acc.inverse();
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) io[threadIdx.x*16+j] = acc.values[j];
}
// Only the draft LM head consumes this gather. Target logits stay dense.
__global__ void gather_head(const uint16_t* head, const int32_t* ids,
                                    unsigned rows, unsigned width, uint16_t* pruned) {
    const uint64_t i = uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < uint64_t(rows)*width) pruned[i] = head[uint64_t(ids[i/width])*width+i%width];
}
#endif
} // namespace hdlab::drafter
