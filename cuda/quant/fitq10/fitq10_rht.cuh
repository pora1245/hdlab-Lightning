#pragma once
#include "hdlab/quant_ops.hpp"
#include "quant/fitq10/fitq10_device.cuh"
#include "quant/fitq10/fitq10_sm80.cuh"

#ifdef __CUDACC__
namespace hdlab::fitq10::sm80 {
#include "quant/fitq10/fitq10_rht_warp.inl"

// Consume a centered FP32 row in shared memory. A warp transforms each
// 128-element packet, then the CTA exchanges only the larger butterflies.
// The producer owns one CTA per row and at most eight elements per thread.
template<unsigned Threads>
__device__ __forceinline__ void rht_prenorm_row(float4* stage, unsigned K, unsigned rot,
        const uint8_t* signs, const PrequantPlan& plan) {
    constexpr unsigned warps = Threads / 32;
    __shared__ float maxima[warps];
    __shared__ int sums[warps];
    const unsigned t = threadIdx.x, lane = t % 32, row = blockIdx.x;
    if (!row)
        for (uint64_t i = t; i < plan.num_cnt; i += Threads) plan.split_cnt[i] = 0;
    __syncthreads();
    for (unsigned i = t; i < K / 4; i += Threads) {
        float4 v = stage[i];
        if (rot > 1) {
            const unsigned bits = signs[i / 2] >> ((i % 2) * 4);
            v.x = __uint_as_float(__float_as_uint(v.x) ^ (bits << 31));
            v.y = __uint_as_float(__float_as_uint(v.y) ^ ((bits & 2) << 30));
            v.z = __uint_as_float(__float_as_uint(v.z) ^ ((bits & 4) << 29));
            v.w = __uint_as_float(__float_as_uint(v.w) ^ ((bits & 8) << 28));
        }
        stage[i] = rht_warp128(v, lane, min(rot, 128u));
    }
    __syncthreads();
    for (unsigned step = 32; step < rot / 4; step *= 2) {
        if (t < K / 8) {
            const unsigned i = 2 * t - (t & (step - 1));
            const float4 a = stage[i], b = stage[i + step];
            stage[i] = rht_add4(a, b);
            stage[i + step] = rht_sub4(a, b);
        }
        __syncthreads();
    }
    float m = 0;
    for (unsigned i = t; i < K / 4; i += Threads) m = fmaxf(m, rht_amax4(stage[i]));
    m = rht_decode_max(m, maxima, warps);
    const auto x = plan.x;
    auto* dst = reinterpret_cast<uint32_t*>(x.xq + size_t(row) * x.stride);
    int sum = 0;
    for (unsigned i = t; i < K / 4; i += Threads) dst[i] = rht_pack4(stage[i], m, sum);
    sum = __reduce_add_sync(0xffffffffu, sum);
    if (!lane) sums[t / 32] = sum;
    __syncthreads();
    if (t < 32) {
        sum = __reduce_add_sync(0xffffffffu, t < warps ? sums[t] : 0);
        if (!t) {
            x.xamax[row] = m;
            x.xsum[row] = sum;
        }
    }
}

__host__ __device__ constexpr unsigned routed_words(Code code) {
    constexpr uint64_t sizes = [] {
        uint64_t bits = 0;
        for (unsigned c = 0; c <= unsigned(Code::plain8); ++c)
            bits |= uint64_t(fitq10::tile_words(Code(c))) << (7*c);
        return bits;
    }();
    static_assert(unsigned(Code::plain8) < 9 && fitq10::tile_words(Code::plain8) < 128);
    return unsigned(sizes >> (7*unsigned(code))) & 127u;
}
static_assert([] {
    for (unsigned c = 0; c <= unsigned(Code::plain8); ++c)
        if (routed_words(Code(c)) != fitq10::tile_words(Code(c))) return false;
    return true;
}());

template<unsigned Rows, unsigned Cols>
__device__ __forceinline__ const uint8_t* rht_signs(const fitq10::Sm80Weight& w) {
    const unsigned rows = Rows ? Rows : w.layout.rows;
    constexpr unsigned cols = Cols;
    // Issue the descriptor reads together. Waiting on rot_in before
    // loading code and data serializes the dependent sign-plane lookup.
    unsigned code = unsigned(w.layout.code);
    const auto* data = w.data;
    asm volatile("" : "+r"(code), "+l"(data));
    const unsigned words = routed_words(Code(code));
    const unsigned offset = rows*((cols/64)*words+2);
    return w.rot_in > 1 ? data+offset : nullptr;
}

// Check every selected descriptor before dispatch or use the whole-row path.
__host__ __device__ inline bool rht_down_1warp_eligible(unsigned rot_in,MatrixView x,RhtRows out) {
    return rot_in <= 128 && !(out.stride & 3u) && !(uintptr_t(out.xq) & 3u) &&
           (x.dtype == Dtype::F32 || (x.dtype == Dtype::Bf16 &&
            !(uintptr_t(x.data) & 7u) && !(x.stride_bytes & 7u)));
}

#if HDLAB_FAST_FMAD
// Eight independent rows per CTA. Each rotation must fit in 128
// elements. BF16 input requires 8-byte aligned rows.
template<unsigned K, bool Bf16 = false, unsigned Rows = 0, bool ValidatedPacked = false>
__global__ __launch_bounds__(256,4)
void rht_down_1warp_kernel(MatrixView x,const ExpertDesc* table,const Route* routes,RhtRows out) {
    static_assert(K && K%128 == 0);
    // valid_sm80 requires a power-of-two divisor of K. Only packed workspace
    // callers with this compile-time rotation bound can omit the dynamic check.
    static_assert(!ValidatedPacked || K%256 != 0);
    constexpr unsigned chunks = K/128;
    const unsigned slot = blockIdx.x*8u + (threadIdx.x >> 5);
    if (slot >= out.rows) return;
    const unsigned lane = threadIdx.x & 31u;
    const auto& w = table[routes[slot].expert].down;
    const unsigned rot = w.rot_in;
    const uint8_t* signs = rht_signs<Rows,K>(w);
    constexpr unsigned mask = Bf16 ? 7u : 15u;
    const bool aligned = !(uintptr_t(x.data) & mask) && !(x.stride_bytes & mask);
    // Descriptors can live only on device. Never truncate a cross-chunk butterfly.
    if constexpr (!ValidatedPacked) {
        if (rot > 128 || (out.stride & 3u) || (uintptr_t(out.xq) & 3u) || (Bf16 && !aligned))
            asm volatile("trap;");
    } else if constexpr (Bf16) {
        if (!aligned) asm volatile("trap;");
    }
    const auto* src4 = aligned
        ? reinterpret_cast<const float4*>(static_cast<const uint8_t*>(x.data)+uint64_t(slot)*x.stride_bytes)
        : nullptr;
    float4 v[chunks];
#pragma unroll
    for (unsigned c = 0; c < chunks; ++c)
        v[c] = rht_load_signed4<Bf16>(x,src4,slot,c*32u+lane,signs);
    rht_interleaved(v,lane,rot);
    float m = rht_amax4(v[0]);
#pragma unroll
    for (unsigned c = 1; c < chunks; ++c) m = fmaxf(m,rht_amax4(v[c]));
    m = rht_warp_amax(m);
    auto* dst = out.xq+uint64_t(slot)*out.stride;
    auto* dst4 = reinterpret_cast<uint32_t*>(dst);
    int sum = 0;
#pragma unroll
    for (unsigned c = 0; c < chunks; ++c)
        __stcs(dst4+c*32u+lane,rht_pack4(v[c],m,sum));
    for (unsigned i = K+lane; i < out.stride; i += 32u) dst[i] = 0;
    sum = __reduce_add_sync(0xffffffffu,sum);
    if (!lane) {
        out.xamax[slot] = m;
        out.xsum[slot] = sum;
    }
}
#endif
} // namespace hdlab::fitq10::sm80
#endif
