#pragma once
#include "quant/fitq10/fitq10_rht.cuh"
#include <type_traits>

#ifdef __CUDACC__
namespace hdlab::fitq10::routed {
using namespace sm80;

template<unsigned Hidden,unsigned ExpertWidth,unsigned TopK,unsigned LocalExperts = UINT32_MAX>
struct MoeShape {
    static constexpr unsigned local_experts = LocalExperts;
    static constexpr unsigned hidden = Hidden, expert_width = ExpertWidth, top_k = TopK;
    static constexpr unsigned gu_chunks = ExpertWidth/M_CTA;
};

template<class Shape>
__global__ void rht_reference(MatrixView input,const ExpertDesc* table,const Route* routes,
                       RhtRows rows,bool down) {
    __shared__ RhtTile tile;
    if (down && routes[blockIdx.x].expert >= Shape::local_experts) return;
    const auto& w = down ? table[routes[blockIdx.x].expert].down : table[0].gate_up;
    rht_whole_row_i8(tile,input,blockIdx.x,w,rows);
}

template<unsigned K>
struct RoutedRhtTile {
    float y[K+K/32], maxima[4];
    int sums[4];
    __device__ float& at(unsigned i) { return y[i+i/32]; }
};

// The five-warp path assigns one complete power-of-two rotation tile
// to each warp. Other lengths use the shared whole-row transform.
template<unsigned K>
inline constexpr unsigned warp_tile = K%5 == 0 ? K/5 : 0;

// An odd number of 256-value stripes bounds valid rotations to 256.
// Keep both halves in registers and reduce the scale across the row.
template<unsigned K>
inline constexpr bool warp_pair = K%512 == 256 && K <= 8192;

template<class Shape,bool Down>
__host__ __device__ constexpr unsigned rht_hq_threads() {
    constexpr unsigned K = Down ? Shape::expert_width : Shape::hidden;
    if constexpr (warp_tile<K> == 128 || warp_tile<K> == 512) return 160u;
    if constexpr (warp_pair<K>) return K/8;
    return 128u;
}

// One warp per row finishes the eight-column HC fragments in fixed order.
template<class Shape>
__device__ __forceinline__ void finish_router(const float* partial,float* scale,unsigned row) {
    const unsigned lane = threadIdx.x%32;
    float dot = 0.f;
    #pragma unroll
    for (unsigned i = lane; i < Shape::hidden/8; i += 32) dot += partial[row*(Shape::hidden/8)+i];
    #pragma unroll
    for (int d = 16; d; d >>= 1) dot += __shfl_down_sync(0xffffffffu,dot,d);
    if (!lane) scale[row] = dot;
}

// Small MoE and serial scheduling have no overlapping gate RHT launch.
template<class Shape>
__global__ void finish_router_decode(const float* partial,float* scale,unsigned n) {
    const unsigned row = blockIdx.x*4+threadIdx.x/32;
    if (row < n) finish_router<Shape>(partial,scale,row);
}

// Aligned FP32 gate input, one 256-value stripe per warp. At rot=512
// exchange one half with the neighboring warp for the last butterfly.
// Keep a single row-wide scale, including for shorter rotations.
template<class Shape>
__global__ __launch_bounds__(Shape::hidden/8, (Shape::hidden <= 4096 ? 4 : 2)) void rht_gate_decode(
        const float* input,const ExpertDesc* table,RhtRows out,const float* partial,float* scale) {
    static_assert(Shape::hidden && Shape::hidden%512 == 0 && Shape::hidden <= 8192);
    constexpr unsigned warps = Shape::hidden/256;
    // Extra CTAs see the packed HC partials after the fork. Inject waits for the join.
    if (blockIdx.x >= out.rows) {
        const unsigned r = (blockIdx.x-out.rows)*warps+threadIdx.x/32;
        if (r < out.rows) finish_router<Shape>(partial,scale,r);
        return;
    }
    __shared__ float4 exchange[Shape::hidden/8];
    __shared__ float maxima[warps];
    __shared__ int sums[warps];
    const unsigned row = blockIdx.x, tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const unsigned q = warp*64+lane;
    const auto& w = table[0].gate_up;
    const unsigned rot = w.rot_in;
    if constexpr (Shape::hidden%1024 == 0) if (rot > 512) asm volatile("trap;");
    const auto* signs = rht_signs<2*Shape::expert_width,Shape::hidden>(w);
    const auto* src = reinterpret_cast<const float4*>(input+row*Shape::hidden);
    float4 a = rht_load_signed4({},src,row,q,signs);
    float4 b = rht_load_signed4({},src,row,q+32,signs);
    const unsigned width = rot >= 128 ? 128 : rot;
    a = rht_warp128(a,lane,width);
    b = rht_warp128(b,lane,width);
    if (rot > 128) {
        const float4 t = a;
        a = rht_add4(t,b);
        b = rht_sub4(t,b);
    }
    unsigned dst = q, step = 32;
    if (rot > 256) {
        const bool upper = warp&1;
        exchange[tid] = upper ? a : b;
        __syncthreads();
        const float4 peer = exchange[tid^32];
        const float4 lo = upper ? peer : a, hi = upper ? b : peer;
        a = rht_add4(lo,hi);
        b = rht_sub4(lo,hi);
        dst = (warp/2)*128+tid%64;
        step = 64;
    }
    const float m = rht_decode_max(fmaxf(rht_amax4(a),rht_amax4(b)),maxima,warps);
    auto* words = reinterpret_cast<uint32_t*>(out.xq+row*out.stride);
    int sum = 0;
    words[dst] = rht_pack4(a,m,sum);
    words[dst+step] = rht_pack4(b,m,sum);
    sum = __reduce_add_sync(0xffffffffu,sum);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = __reduce_add_sync(0xffffffffu,lane < warps ? sums[lane] : 0);
        if (!lane) {
            out.xamax[row] = m;
            out.xsum[row] = sum;
        }
    }
}

template<class Shape,bool Down,bool Bf16>
__device__ __forceinline__ void quantize_entry(MatrixView x,const ExpertDesc* table,const Route* routes,RhtRows out) {
    constexpr unsigned K = Down ? Shape::expert_width : Shape::hidden, width = Down ? Shape::hidden : Shape::expert_width;
    if constexpr (K < 64 || width < M_CTA || K % 64 || width % M_CTA) return;
    else if constexpr (warp_tile<K> == 128 || warp_pair<K>) {
        constexpr bool pair = warp_tile<K> != 128;
        constexpr unsigned warps = pair ? K/256 : 5;
        __shared__ float maxima[warps];
        __shared__ int sums[warps];
        const unsigned token = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
        const auto& w = Down ? table[routes[token].expert].down : table[0].gate_up;
        const unsigned rot = w.rot_in;
        const uint8_t* signs = rht_signs<Down ? Shape::hidden : 2*Shape::expert_width,K>(w);
        const bool aligned_f32 = !(uintptr_t(x.data) & 15u) && !(x.stride_bytes & 15u);
        const auto* src4 = aligned_f32
            ? reinterpret_cast<const float4*>(static_cast<const uint8_t*>(x.data) + uint64_t(token) * x.stride_bytes)
            : nullptr;
        const unsigned base = pair ? warp*64 + lane : tid;
        const unsigned rot_half = pair ? min(rot,128u) : rot;
        float4 v0 = rht_warp128(rht_load_signed4<Bf16>(x, src4, token, base, signs), lane, rot_half);
        float4 v1{};
        float m;
        if constexpr (pair) {
            v1 = rht_warp128(rht_load_signed4<Bf16>(x, src4, token, base+32, signs), lane, rot_half);
            if (rot > 128) {
                const float4 lo = v0;
                v0 = rht_add4(lo,v1);
                v1 = rht_sub4(lo,v1);
            }
            m = rht_decode_max(fmaxf(rht_amax4(v0),rht_amax4(v1)),maxima,warps);
        } else {
            m = rht_warp_amax(rht_amax4(v0));
            if (!lane) maxima[warp] = m;
            __syncthreads();
            m = fmaxf(fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])), maxima[4]);
        }
        int sum = 0;
        auto* dst4 = reinterpret_cast<uint32_t*>(out.xq + uint64_t(token) * out.stride);
        __stcs(dst4 + base, rht_pack4(v0, m, sum));
        if constexpr (pair) __stcs(dst4 + base + 32, rht_pack4(v1, m, sum));
        if (K + tid < out.stride) out.xq[uint64_t(token) * out.stride + K + tid] = 0;
        sum = __reduce_add_sync(0xffffffffu, sum);
        if (!lane) sums[warp] = sum;
        __syncthreads();
        if (!warp) {
            sum = __reduce_add_sync(0xffffffffu, lane < warps ? sums[lane] : 0);
            if (!lane) {
                out.xamax[token] = m;
                out.xsum[token] = sum;
            }
        }
    } else if constexpr (warp_tile<K> == 512) {
        __shared__ float maxima[5];
        __shared__ int sums[5];
        const unsigned token = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
        const auto& w = Down ? table[routes[token].expert].down : table[0].gate_up;
        const unsigned rot = w.rot_in;
        const uint8_t* signs = rht_signs<Down ? Shape::hidden : 2*Shape::expert_width,K>(w);
        const bool aligned_f32 = !(uintptr_t(x.data) & 15u) && !(x.stride_bytes & 15u);
        const auto* src4 = aligned_f32
            ? reinterpret_cast<const float4*>(static_cast<const uint8_t*>(x.data) + uint64_t(token) * x.stride_bytes)
            : nullptr;
        float4 v0, v1, v2, v3;
        const unsigned base4 = warp * 128u;
        rht_warp512<Bf16>(x, src4, token, base4, lane, rot, signs, v0, v1, v2, v3);
        float m = fmaxf(fmaxf(rht_amax4(v0), rht_amax4(v1)), fmaxf(rht_amax4(v2), rht_amax4(v3)));
        m = rht_warp_amax(m);
        if (!lane) maxima[warp] = m;
        __syncthreads();
        m = fmaxf(fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])), maxima[4]);
        int sum = 0;
        auto* dst4 = reinterpret_cast<uint32_t*>(out.xq + uint64_t(token) * out.stride);
        __stcs(dst4 + base4 + lane, rht_pack4(v0, m, sum));
        __stcs(dst4 + base4 + 32u + lane, rht_pack4(v1, m, sum));
        __stcs(dst4 + base4 + 64u + lane, rht_pack4(v2, m, sum));
        __stcs(dst4 + base4 + 96u + lane, rht_pack4(v3, m, sum));
        if (K + tid < out.stride) out.xq[uint64_t(token) * out.stride + K + tid] = 0;
        sum = __reduce_add_sync(0xffffffffu, sum);
        if (!lane) sums[warp] = sum;
        __syncthreads();
        if (!warp) {
            sum = __reduce_add_sync(0xffffffffu, lane < 5 ? sums[lane] : 0);
            if (!lane) {
                out.xamax[token] = m;
                out.xsum[token] = sum;
            }
        }
    } else {
        __shared__ RoutedRhtTile<K> tile;
        const unsigned token = blockIdx.x, tid = threadIdx.x;
        const auto& w = Down ? table[routes[token].expert].down : table[0].gate_up;
        for (unsigned i = tid; i < K; i += 128) {
            const float a = quant::input_at(x,token,i);
            tile.at(i) = w.rot_in == 1u ? a : fneg_if(a,w.data+w.in_offset(),i);
        }
        __syncthreads();
        for (unsigned step = 1; step < w.rot_in; step *= 2) {
            for (unsigned j = tid; j < K/2; j += 128) {
                const unsigned i = 2*j-(j&(step-1));
                const float a = tile.at(i), b = tile.at(i+step);
                tile.at(i) = __fadd_rn(a,b);
                tile.at(i+step) = __fsub_rn(a,b);
            }
            __syncthreads();
        }
        float m = 0;
        for (unsigned i = tid; i < K; i += 128) m = fmaxf(m,fabsf(tile.at(i)));
        for (unsigned d = 16; d; d /= 2) m = fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
        if (!(tid%32)) tile.maxima[tid/32] = m;
        __syncthreads();
        m = fmaxf(fmaxf(tile.maxima[0],tile.maxima[1]),fmaxf(tile.maxima[2],tile.maxima[3]));
        int sum = 0;
        for (unsigned i = tid; i < K; i += 128) {
            const int v = quantize_rne(tile.at(i),m);
            out.xq[uint64_t(token)*out.stride+i] = int8_t(v);
            sum += v;
        }
        for (unsigned d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff,sum,d);
        if (!(tid%32)) tile.sums[tid/32] = sum;
        __syncthreads();
        if (!tid) {
            out.xamax[token] = m;
            out.xsum[token] = tile.sums[0]+tile.sums[1]+tile.sums[2]+tile.sums[3];
        }
    }
}

template<class Shape,bool Down,bool Bf16 = false>
__global__ __launch_bounds__(rht_hq_threads<Shape,Down>(), (rht_hq_threads<Shape,Down>() > 320 ? 2 : 6))
void rht_hq(MatrixView x,const ExpertDesc* table,const Route* routes,RhtRows out) {
    if constexpr (Down) if (routes[blockIdx.x].expert >= Shape::local_experts) return;
    quantize_entry<Shape,Down,Bf16>(x,table,routes,out);
}

// Only the standalone combine streams the down buffer. Keep the fused
// decode caller on ordinary cached loads.
template<class Shape,bool Stream = false,bool Bf16 = false>
__device__ __forceinline__ float4 combine4(const float* dbuf,const Route* routes,unsigned row,unsigned j) {
    constexpr unsigned width = Shape::hidden/4;
    using Packet = std::conditional_t<Bf16,uint2,float4>;
    const auto* row_data = reinterpret_cast<const Packet*>(dbuf) + uint64_t(row)*Shape::top_k*width + j;
    float4 sum{};
#pragma unroll
    for (unsigned k = 0; k < Shape::top_k; ++k) {
        const unsigned slot = row*Shape::top_k+k;
        if (routes[slot].expert >= Shape::local_experts) continue;
        const float weight = routes[slot].weight;
        const auto* src = row_data + k*width;
        float4 v;
        if constexpr (Bf16) {
            const uint2 bits = Stream ? __ldcs(src) : *src;
            v = {__uint_as_float(bits.x<<16), __uint_as_float(bits.x & 0xffff0000u),
                 __uint_as_float(bits.y<<16), __uint_as_float(bits.y & 0xffff0000u)};
        } else if constexpr (Stream) {
            asm("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                : "l"(src), "l"(l2_evict_first_policy()) : "memory");
        } else v = *src;
        sum.x = quant::add(sum.x,quant::mul(weight,v.x));
        sum.y = quant::add(sum.y,quant::mul(weight,v.y));
        sum.z = quant::add(sum.z,quant::mul(weight,v.z));
        sum.w = quant::add(sum.w,quant::mul(weight,v.w));
    }
    return sum;
}
template<class Shape,bool Bf16 = false>
__global__ void moe_combine(const float* dbuf,const Route* routes,float* output) {
    constexpr unsigned width = Shape::hidden/4;
    const unsigned j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j >= width) return;
    __stcs(reinterpret_cast<float4*>(output)+blockIdx.y*width+j, combine4<Shape,true,Bf16>(dbuf,routes,blockIdx.y,j));
}
} // namespace hdlab::fitq10::routed
#endif
