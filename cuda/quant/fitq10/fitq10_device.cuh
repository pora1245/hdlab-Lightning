#pragma once

#include "quant/common/epilogues.hpp"
#include "quant/fitq10/fitq10_decode.hpp"

namespace hdlab::fitq10::sm80 {
inline constexpr unsigned M_CTA = 128, activation_stride = 36;
HDLAB_HD constexpr uint32_t stride_u32(uint32_t W) { return W + ((W % 8 == 0) ? 4 : 0); }
HDLAB_HD constexpr uint32_t mrow(uint32_t j, uint32_t g, uint32_t b) {
    return 16 * g + 2 * j + b;
}
HDLAB_HD constexpr uint32_t a_row(uint32_t lane, uint32_t reg) {
    return lane / 4 + (reg % 2) * 8;
}
HDLAB_HD constexpr uint32_t k_offset(uint32_t lane, uint32_t half, uint32_t width) {
    return (lane % 4 + 4 * half) * width;
}
HDLAB_HD constexpr uint32_t out_col(uint32_t lane, uint32_t reg) {
    return 2 * (lane % 4) + reg % 2;
}
// Permute float4 groups within each 128-column output row. The producer
// writes adjacent pairs, and the consumer reads a whole group before FWHT.
HDLAB_HD constexpr unsigned z_group(unsigned group) {
    return group ^ (group >> 2);
}
HDLAB_HD constexpr unsigned z_pair(unsigned local) {
    return 2 * z_group(local / 4) + (local / 2) % 2;
}
HDLAB_HD uint32_t nibbles(uint32_t a, uint32_t b, unsigned shift) {
    a = (a >> shift) & 0x0f0f0f0fu;
    b = (b >> shift) & 0x0f0f0f0fu;
    a = (a | (a >> 4)) & 0x00ff00ffu;
    b = (b | (b >> 4)) & 0x00ff00ffu;
    return ((a | (a >> 8)) & 65535u) | ((b | (b >> 8)) << 16);
}

template<Code C>
HDLAB_HD uint32_t decode_step(const uint8_t* tile, uint32_t step) {
    if constexpr (C == Code::plain8) return quant::load32(tile + 4 * step);
    else return decode_four(geometry(C), tile, 64, step);
}

// Two or three independent coarse nibbles plus a two-bit fine plane.
// Each term fits U4, including 4*f. Never truncate the sum to a nibble.
struct Terms { uint32_t coarse, extra; };
template<Code C>
HDLAB_HD Terms u4_terms(const uint8_t* tile, uint32_t step) {
    static_assert(C == Code::t3p5 || C == Code::t4);
    constexpr auto g = geometry(C);
    constexpr auto bits = 64 * g.coarse_bits;
    const auto state = detail::window(tile, bits, (step + 1) * g.coarse_bits, g.L);
    const auto fine = detail::fine(tile + bits / 8, step, 2);
    const auto third = C == Code::t4 ? state * K_FITQ10_1(step % 4) & 0x0f0f0f0fu : 0;
    return {state * K_FITQ10_0(step % 4), third | (fine << 6)};
}

struct U4Packet { uint32_t c0, c1, c2, fine; };
template<Code C>
HDLAB_HD U4Packet u4_packet(const uint8_t* tile, unsigned step) {
    const auto a = u4_terms<C>(tile, step), b = u4_terms<C>(tile, step + 1);
    return {nibbles(a.coarse, b.coarse, 0), nibbles(a.coarse, b.coarse, 4),
            nibbles(a.extra, b.extra, 0), nibbles(a.extra, b.extra, 4)};
}
HDLAB_HD uint32_t u4_input(uint32_t x0, uint32_t x1, unsigned shift) {
    return nibbles(x0 ^ 0x80808080u, x1 ^ 0x80808080u, shift);
}

HDLAB_HD int finish_u4v(int low, int high, int row_sum) {
    return low + 16 * high - 128 * row_sum;
}

HDLAB_HD float fneg_if(float x, const uint8_t* bits, uint32_t r) {
    const uint32_t bit = (bits[r / 8] >> (r % 8)) & 1;
    return quant::as_float(quant::bits(x) ^ (bit << 31));
}

HDLAB_HD float epi_fitq_rne(int acc, int xsum, float xamax, const Sm80Weight& w, uint32_t r) {
    const float c = w.layout.code == Code::plain8 ? 128.f : geometry(w.layout.code).centre;
#ifdef __CUDA_ARCH__
    const float dot = __fsub_rn(__int2float_rn(acc), __fmul_rn(c, __int2float_rn(xsum)));
    return __fmul_rn(dot, __fmul_rn(__fmul_rn(xamax, w.g), w.s_row(r)));
#else
    const float dot = quant::add(float(acc), -quant::mul(c, float(xsum)));
    return quant::mul(dot, quant::mul(quant::mul(xamax, w.g), w.s_row(r)));
#endif
}

HDLAB_HD float rht_swiglu_value(uint16_t gate, uint16_t up, float clamp_limit = 0.0f) {
    float g = quant::from_bf16(gate), u = quant::from_bf16(up);
    if (clamp_limit > 0.0f) {
        g = g > clamp_limit ? clamp_limit : g;
        u = u > clamp_limit ? clamp_limit : u < -clamp_limit ? -clamp_limit : u;
    }
#ifdef __CUDA_ARCH__
    const float e = __expf(-g);
#else
    const float e = std::exp(-g);
#endif
    return (g / (1.f + e)) * u;
}

HDLAB_HD float centered_value(float x, float inv, float weight) {
    return x * inv * (1.f + weight);
}

HDLAB_HD int quantize_rne(float y, float amax) {
    if (!amax) return 0;
#ifdef __CUDA_ARCH__
    return __float2int_rn(__fdiv_rn(__fmul_rn(127.f, y), amax));
#else
    const float v = quant::mul(127.f, y) / amax;
    const int i = int(v);
    const float d = std::abs(v - i);
    return i + ((d > .5f || (d == .5f && (i & 1))) ? (v < 0 ? -1 : 1) : 0);
#endif
}

#ifdef __CUDACC__
// Each warp starts with two 128-element transforms. At stride D, exchange
// one half with the partner warp so bit D selects the lower/upper input,
// then keep both butterfly outputs in registers. Use separate storage per
// stage so that a fast warp cannot overwrite a slower partner's input.
template<unsigned D>
__device__ __forceinline__ void rht_exchange(float4& lo, float4& hi, float4* stage) {
    const unsigned tid = threadIdx.x;
    const bool upper = (tid & (32u * D)) != 0;
    stage[tid] = upper ? lo : hi;
    __syncthreads();
    const float4 peer = stage[tid ^ (32u * D)];
    const float4 a = upper ? peer : lo;
    const float4 b = upper ? hi : peer;
    lo = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
    hi = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
}

// Absolute values have unsigned bit order. Ignore NaNs like fmaxf with
// the zero padding in the final warp reduction.
__device__ __forceinline__ float rht_decode_max(float m, float* maxima, unsigned warps) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned bits = __reduce_max_sync(0xffffffffu, m >= 0.f ? __float_as_uint(m) : 0u);
    if (!lane) maxima[threadIdx.x >> 5] = __uint_as_float(bits);
    __syncthreads();
    return __uint_as_float(__reduce_max_sync(0xffffffffu, lane < warps ? __float_as_uint(maxima[lane]) : 0u));
}
#endif

struct RhtRows {
    int8_t* xq;
    float* xamax;
    int32_t* xsum;
    uint32_t stride, rows;
    const uint32_t* slots{};
    uint32_t fanout{1};
    HDLAB_HD uint32_t source(uint32_t t) const { return slots ? slots[t] / fanout : t; }
    HDLAB_HD uint32_t target(uint32_t t) const { return slots ? slots[t] : t; }
};

// Transpose complete bands of eight token tiles before segment lookup.
// Leave a short final band in launch order, including any partial token tile.
struct DenseBlock { unsigned chunk, tile; };
HDLAB_HD constexpr DenseBlock dense_prefill_block(unsigned x, unsigned y, unsigned chunks, unsigned tiles) {
    const unsigned base = y & ~7u;
    if (base + 8u > tiles) return {x, y};
    const unsigned i = (y - base) * chunks + x;
    return {i / 8u, base + i % 8u};
}

struct Frag { uint32_t x, y, z, w; };
struct alignas(16) Acc { int x, y, z, w; };

// A t3 row pair advances eight 12-bit symbols in a circular 24-word lane.
struct T3Pair {
    uint32_t prev, w0, w1, w2;

    template<unsigned P>
    HDLAB_HD static uint32_t step(uint32_t state) {
        const uint32_t r = state * K_T2(P);
        return r + (r & syav_mask) * syav_mul;
    }

    HDLAB_HD void fragments(Frag& lo, Frag& hi) const {
        lo = {step<0>((prev << 12) | (w0 >> 20)), step<0>((w0 << 28) | (w1 >> 4)),
              step<1>((prev << 24) | (w0 >> 8)), step<1>((w1 << 8) | (w2 >> 24))};
        hi = {step<2>((w0 << 4) | (w1 >> 28)), step<2>((w1 << 20) | (w2 >> 12)),
              step<3>((w0 << 16) | (w1 >> 16)), step<3>(w2)};
    }
};

HDLAB_HD T3Pair t3_pair(const uint32_t* tile, unsigned j) {
    const unsigned i = 3u * j;
    return {tile[(i + 23u) % 24u], tile[i], tile[i + 1], tile[i + 2]};
}

// A t2 row pair advances eight 8-bit symbols in a circular 16-word lane
// (same two-word coarse packet layout as t4, without a fine plane).
struct T2Pair {
    uint32_t prev, even, odd;

    HDLAB_HD void fragments(Frag& lo, Frag& hi) const {
        lo = {T3Pair::step<0>((prev << 8) | (even >> 24)),
              T3Pair::step<0>((even << 8) | (odd >> 24)),
              T3Pair::step<1>((prev << 16) | (even >> 16)),
              T3Pair::step<1>((even << 16) | (odd >> 16))};
        hi = {T3Pair::step<2>((prev << 24) | (even >> 8)),
              T3Pair::step<2>((even << 24) | (odd >> 8)),
              T3Pair::step<3>(even),
              T3Pair::step<3>(odd)};
    }
};

HDLAB_HD T2Pair t2_pair(const uint32_t* tile, unsigned j) {
    const unsigned i = 2u * j;
    return {tile[(i + 15u) & 15u], tile[i], tile[i + 1]};
}

#ifdef __CUDACC__
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}

// Streaming is an eviction hint. Keep intermediate gate values on normal stores.
__device__ __forceinline__ void store_prefill(float4* dst, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void mma_u8s8(Acc& d, Frag a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u4u4(Acc& d, Frag a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void stream16_policy(void* dst, const void* src, uint64_t policy) {
    const uint32_t addr = __cvta_generic_to_shared(dst);
    // CUDA 13.1 ptxas can encode an invalid LDGSTS descriptor on sm_120.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
    (void)policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(addr), "l"(src) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "l"(policy) : "memory");
#endif
}

__device__ __forceinline__ void stream16(void* dst, const void* src) {
    stream16_policy(dst, src, l2_evict_first_policy());
}

// The CTA reduction uses four warps. Padding separates adjacent 32-float
// groups of the RHT so each 4096-element window fits in 16.5 KiB.
struct RhtTile {
    float y[4096 + 128], maxima[4];
    int sums[4];
    __device__ __forceinline__ float& at(unsigned i) { return y[i + i / 32]; }
};

__device__ __forceinline__ void rht_window(RhtTile& tile, MatrixView x, uint32_t token,
                                           const Sm80Weight& w, unsigned start, unsigned len) {
    if (w.rot_in == 8192u) {
        const unsigned base = start & ~8191u;
        const bool sub = (start & 4096u) != 0u;
        const auto* signs = w.data + w.in_offset();
        for (unsigned i = threadIdx.x; i < len; i += 128) {
            const float a = fneg_if(quant::input_at(x, token, base + i), signs, base + i);
            const float b = fneg_if(quant::input_at(x, token, base + 4096u + i), signs, base + 4096u + i);
            tile.at(i) = sub ? __fsub_rn(a, b) : __fadd_rn(a, b);
        }
    } else {
        for (unsigned i = threadIdx.x; i < len; i += 128) {
            const auto a = quant::input_at(x, token, start + i);
            tile.at(i) = w.rot_in == 1 ? a : fneg_if(a, w.data + w.in_offset(), start + i);
        }
    }
    __syncthreads();
    const unsigned limit = min(w.rot_in, 4096u);
    for (unsigned step = 1; step < limit; step *= 2) {
        for (unsigned j = threadIdx.x; j < len / 2; j += 128) {
            const unsigned i = 2 * j - (j & (step - 1));
            const float a = tile.at(i), b = tile.at(i + step);
            tile.at(i) = __fadd_rn(a, b);
            tile.at(i + step) = __fsub_rn(a, b);
        }
        __syncthreads();
    }
}

// One CTA per row. For K > 4096 recompute block-local butterflies after
// reducing the one row maximum. No K-sized FP32 temporary in global memory.
__device__ __forceinline__ void rht_whole_row_i8(RhtTile& tile, MatrixView x,
        uint32_t token, const Sm80Weight& w, RhtRows out) {
    const unsigned tid = threadIdx.x, K = w.layout.columns;
    float m = 0;
    for (unsigned start = 0; start < K; start += 4096) {
        const unsigned len = min(4096u, K - start);
        rht_window(tile, x, token, w, start, len);
        for (unsigned i = tid; i < len; i += 128) m = fmaxf(m, fabsf(tile.at(i)));
        __syncthreads();
    }
    for (unsigned d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    if (!(tid % 32)) tile.maxima[tid / 32] = m;
    __syncthreads();
    m = fmaxf(fmaxf(tile.maxima[0], tile.maxima[1]), fmaxf(tile.maxima[2], tile.maxima[3]));
    int sum = 0;
    auto* q = out.xq + uint64_t(token) * out.stride;
    for (unsigned start = 0; start < K; start += 4096) {
        const unsigned len = min(4096u, K - start);
        if (K > 4096) rht_window(tile, x, token, w, start, len);
        for (unsigned i = tid; i < len; i += 128) {
            const int v = quantize_rne(tile.at(i), m);
            q[start + i] = int8_t(v);
            sum += v;
        }
        __syncthreads();
    }
    if (tid + K < out.stride) q[tid + K] = 0;
    for (unsigned d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (!(tid % 32)) tile.sums[tid / 32] = sum;
    __syncthreads();
    if (!tid) {
        out.xamax[token] = m;
        out.xsum[token] = tile.sums[0] + tile.sums[1] + tile.sums[2] + tile.sums[3];
    }
}

// Exchange mrow-strided accumulators before any contiguous butterfly.
// Each warp rotates one 128-float row (32 lanes x float4) in registers via
// __shfl_xor_sync, cutting rot_out=128 from 8 CTA barriers + 28 scalar SMEM
// ops/elem to 2 barriers + 2 float4 ops, bit-identical under --fmad=false.
__device__ __forceinline__ void smem_h_out(float (*z)[M_CTA], unsigned rot_out,
                                           unsigned active_rows = 8u) {
    __syncthreads();
    if (rot_out <= 1u) return;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned warps = blockDim.x >> 5;
    const unsigned rows = active_rows < 8u ? active_rows : 8u;
    for (unsigned row = warp; row < rows; row += warps) {
        auto* p = reinterpret_cast<float4*>(z[row]);
        float4 v = p[lane];
        if (rot_out > 1u) {
            const float x0 = __fadd_rn(v.x, v.y), x1 = __fsub_rn(v.x, v.y);
            const float x2 = __fadd_rn(v.z, v.w), x3 = __fsub_rn(v.z, v.w);
            v = {x0, x1, x2, x3};
        }
        if (rot_out > 2u) {
            const float x0 = __fadd_rn(v.x, v.z), x2 = __fsub_rn(v.x, v.z);
            const float x1 = __fadd_rn(v.y, v.w), x3 = __fsub_rn(v.y, v.w);
            v = {x0, x1, x2, x3};
        }
#pragma unroll 1
        for (unsigned d = 1u; d * 4u < rot_out && d < 32u; d *= 2u) {
            const bool hi = (lane & d) != 0u;
            auto step1 = [&](float& a) {
                const float b = __shfl_xor_sync(0xffffffffu, a, d);
                a = hi ? __fsub_rn(b, a) : __fadd_rn(a, b);
            };
            step1(v.x);
            step1(v.y);
            step1(v.z);
            step1(v.w);
        }
        p[lane] = v;
    }
    __syncthreads();
}
#endif
} // namespace hdlab::fitq10::sm80
