// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "quant/fitq20/fitq20_decode.hpp"
#include "hdlab/quant_ops.hpp"
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "core/int8_mma.cuh"
#endif

namespace hdlab::fitq20 {

// Compact 64-byte device weight descriptor for direct GPU execution of FITQ 2.0
// input-major [K/16, N/16, W] packed streams or [N, K] plain8 matrices (zero CPU repack).
struct Fitq20Weight {
    const void* data{};          // Packed: uint32_t[K/16, N/16, W]; Plain8: uint8_t[N, K]
    const float* s_row{};        // [N] FP32 linear scales
    const uint32_t* sign_in{};   // [ceil(K/32)] uint32 (nullptr iff rot_in == 1)
    const uint32_t* out_signs{}; // [ceil(N/32)] uint32 (nullptr iff rot_out == 1)
    uint32_t rows{};             // N (multiple of 16)
    uint32_t cols{};             // K (multiple of 16)
    Code code{Code::invalid};
    float unit{1.0f};            // Manifest FP32 unit (1.0f for plain8)
    uint32_t rot_in{1};          // power of 2 dividing K
    uint32_t rot_out{1};         // power of 2 dividing N
    uint32_t a8_block_size{128}; // resolved b_a8 (128 default; K for whole-token; 0 if unrotated)
    uint32_t layout{};           // 0 = canonical [K/16,N/16,W], 1 = Sm80Chunk128x64

    HDLAB_HD uint32_t n_tiles() const noexcept { return rows >> 4; }
    HDLAB_HD uint32_t k_tiles() const noexcept { return cols >> 4; }
    HDLAB_HD bool valid() const noexcept {
        return data != nullptr && s_row != nullptr && rows != 0u && cols != 0u &&
               (rows % 16u) == 0u && (cols % 16u) == 0u && code != Code::invalid;
    }
};
static_assert(std::is_trivially_copyable_v<Fitq20Weight>);

// Pre-quantized block-A8 rotated activation buffer stored in sealed scratch workspace.
struct RhtA8Rows {
    int8_t* xq{};           // [rows, cols] signed int8 quantized rotated activations (16B aligned)
    float* scales{};        // [rows, num_blocks] FP32 scale = amax / 127.0f
    float* weighted_sum{};  // [rows] FP32 exact sum_b (scales[r, b] * float(sum_a[r, b]))
    uint32_t rows{};
    uint32_t cols{};
    uint32_t b_a8{128};
    uint32_t num_blocks{};
};
static_assert(std::is_trivially_copyable_v<RhtA8Rows>);

struct Segment {
    Fitq20Weight weight{};
    MatrixView output{};
};

struct SegTab {
    uint32_t count{};
    uint32_t rot_in{1};
    uint32_t a8_block_size{128};
    uint32_t cols{};
    const uint32_t* sign_in{};
    Segment segments[8]{};

    bool append(const Fitq20Weight& w, MatrixView out) {
        if (count >= 8u || !w.valid()) return false;
        if (count == 0u) {
            rot_in = w.rot_in;
            a8_block_size = w.a8_block_size;
            cols = w.cols;
            sign_in = w.sign_in;
        } else {
            if (w.rot_in != rot_in || w.a8_block_size != a8_block_size ||
                w.cols != cols || w.sign_in != sign_in) {
                return false;
            }
        }
        segments[count++] = {w, out};
        return true;
    }
};
static_assert(std::is_trivially_copyable_v<SegTab>);

#ifdef __CUDACC__
namespace gpu {

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* p, uint64_t policy) {
#if __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void)policy;
    return __ldg(p);
#endif
}

template<uint32_t W>
__device__ __forceinline__ uint32_t shfl_tile_word(uint32_t w0, uint32_t w1, uint32_t idx) {
    if constexpr (W <= 32u) {
        return __shfl_sync(0xffffffffu, w0, static_cast<int>(idx));
    } else {
        const int lane_src = static_cast<int>(idx & 31u);
        const uint32_t lo = __shfl_sync(0xffffffffu, w0, lane_src);
        const uint32_t hi = __shfl_sync(0xffffffffu, w1, lane_src);
        return (idx < 32u) ? lo : hi;
    }
}

// Branchless circular L-bit state extraction for any full 16x16 FITQ 2.0 tile.
// For all 15 FITQ 2.0 codes, B = (256/V)*kS_c is an exact multiple of 32 and wc <= 20 < 32,
// so all coarse words reside in w0 and wraparound is exact modulo wc.
template<Code C>
__device__ __forceinline__ uint32_t extract_state_shfl(uint32_t w0, uint32_t step) {
    constexpr Geometry g = geometry(C);
    constexpr uint32_t n_steps = 256u / g.V;
    constexpr uint32_t B = n_steps * g.kS_c;
    constexpr uint32_t wc = B >> 5;
    static_assert((B & 31u) == 0u && wc <= 32u);

    const uint32_t end_bit = (step + 1u) * g.kS_c;
    const uint32_t start_bit = (end_bit >= g.L) ? (end_bit - g.L) : (B + end_bit - g.L);
    const uint32_t idx0 = start_bit >> 5;
    const uint32_t idx1 = (idx0 + 1u == wc) ? 0u : (idx0 + 1u);
    const uint32_t off = start_bit & 31u;

    const uint32_t u0 = __shfl_sync(0xffffffffu, w0, static_cast<int>(idx0));
    const uint32_t u1 = __shfl_sync(0xffffffffu, w0, static_cast<int>(idx1));
    const uint32_t shifted = __funnelshift_l(u1, u0, off);
    if constexpr (g.L == 32u) return shifted;
    else return shifted >> (32u - g.L);
}

// Lockstep (zero-divergent) planar fine word extraction for V=4 split codes.
template<Code C>
__device__ __forceinline__ uint32_t extract_fine_shfl(uint32_t w0, uint32_t w1, uint32_t step) {
    constexpr Geometry g = geometry(C);
    constexpr uint32_t wc = ((256u / g.V) * g.kS_c) >> 5;
    if constexpr (g.f_bits == 0u) {
        return 0u;
    } else if constexpr (g.f_bits == 1u) {
        const uint32_t u = shfl_tile_word<g.W>(w0, w1, wc + (step >> 3));
        return (u >> (step & 7u)) & 0x01010101u;
    } else if constexpr (g.f_bits == 2u) {
        const uint32_t u = shfl_tile_word<g.W>(w0, w1, wc + (step >> 2));
        return (u >> (2u * (step & 3u))) & 0x03030303u;
    } else if constexpr (g.f_bits == 4u) {
        const uint32_t u = shfl_tile_word<g.W>(w0, w1, wc + (step >> 1));
        return (u >> (4u * (step & 1u))) & 0x0F0F0F0Fu;
    } else {
        // f_bits == 3 (fq5: wc=16, W=40). All 32 lanes execute shuffles in lockstep!
        const uint32_t grp = step >> 3;
        const uint32_t i = step & 7u;
        const uint32_t base = wc + 3u * grp;
        const uint32_t idx_a = base + ((i < 6u) ? (i >> 1) : (i == 6u ? 0u : 1u));
        const uint32_t idx_b = base + ((i == 6u) ? 1u : 2u);
        const uint32_t ua = shfl_tile_word<g.W>(w0, w1, idx_a);
        const uint32_t ub = shfl_tile_word<g.W>(w0, w1, idx_b);
        if (i < 6u) return (ua >> (3u * (i & 1u))) & 0x07070707u;
        if (i == 6u) return ((ua >> 6) & 0x03030303u) | ((ub >> 4) & 0x04040404u);
        return ((ua >> 7) & 0x01010101u) | ((ub >> 5) & 0x06060606u);
    }
}

template<Code C>
__device__ __forceinline__ uint32_t eval_step_quad_s8(uint32_t w0, uint32_t w1,
                                                      uint32_t step, uint32_t q) {
    constexpr Geometry g = geometry(C);
    const uint32_t st = extract_state_shfl<C>(w0, step);
    const uint32_t ph = step & 3u;
    const uint32_t A = st * K0(ph);
    uint32_t cw = 0u;
    if constexpr (g.mode_id == ModeId::V16_LIN) {
        cw = (A >> (2u * q)) & 0x03030303u;
    } else if constexpr (g.mode_id == ModeId::V16_TERN) {
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        cw = (S >> (2u * q)) & 0x03030303u;
    } else if constexpr (g.mode_id == ModeId::U4_V8) {
        cw = (q == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (g.mode_id == ModeId::Q2) {
        if constexpr (g.V == 4u) {
            cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        } else {
            const uint32_t X = (q == 0u) ? A : (st * K1(ph));
            cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (g.mode_id == ModeId::Q3) {
        const uint32_t Bw = st * K1(ph);
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
    } else if constexpr (g.mode_id == ModeId::Q4) {
        const uint32_t Bw = st * K1(ph);
        cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
    }
    uint32_t qw = cw;
    if constexpr (g.f_bits > 0u) {
        const uint32_t fw = extract_fine_shfl<C>(w0, w1, step);
        qw = g.sc * cw + g.delta * fw;
    }
    if constexpr (g.signed_xor) {
        qw ^= 0x80808080u;
    }
    return qw;
}

// Decode one 16x16 FITQ 2.0 tile directly into MMA/GEMV signed-int8 register fragments:
// For lane = 4*g + t (g in 0..7, t in 0..3):
//   a0 = 4 signed int8 weights for row g,     cols [4*t .. 4*t + 3]
//   a1 = 4 signed int8 weights for row g + 8, cols [4*t .. 4*t + 3]
// Zero shared memory, zero post-decode shuffles, exact for all 15 trellis codes + plain8!
// Register tile packet for software-pipelined HBM streaming (1 reg for W<=32, 2 regs for W>32/plain8).
template<Code C>
struct TileRegs {
    uint32_t w0;
    uint32_t w1;
};

template<Code C>
__device__ __forceinline__ TileRegs<C> fetch_tile_regs(const Fitq20Weight& w,
                                                       uint32_t nt, uint32_t kt,
                                                       uint32_t lane, uint64_t policy) {
    TileRegs<C> r{0u, 0u};
    if constexpr (C == Code::plain8) {
        const uint32_t g = lane >> 2;
        const uint32_t t = lane & 3u;
        const uint32_t k_words = w.cols >> 2;
        const auto* base = reinterpret_cast<const uint32_t*>(w.data);
        const uint32_t r0 = nt * 16u + g;
        const uint32_t k0 = kt * 4u + t;
        r.w0 = ld_stream_u32(base + static_cast<size_t>(r0) * k_words + k0, policy);
        r.w1 = ld_stream_u32(base + static_cast<size_t>(r0 + 8u) * k_words + k0, policy);
    } else {
        constexpr Geometry geom = geometry(C);
        const uint32_t n_tiles = w.rows >> 4;
        const uint32_t* tile = reinterpret_cast<const uint32_t*>(w.data) +
                               (static_cast<size_t>(kt) * n_tiles + nt) * geom.W;
        // Sub-128B tiles (W < 32) share 32B L2 sectors across adjacent warps: keep normal L2 policy.
        if constexpr (geom.W < 32u) {
            (void)policy;
            r.w0 = (lane < geom.W) ? __ldg(tile + lane) : 0u;
        } else {
            r.w0 = (lane < geom.W) ? ld_stream_u32(tile + lane, policy) : 0u;
            if constexpr (geom.W > 32u) {
                r.w1 = (lane + 32u < geom.W) ? ld_stream_u32(tile + lane + 32u, policy) : 0u;
            }
        }
    }
    return r;
}

// Loop-invariant per-lane tile decoder plan:
// - Hoists all static bit offsets, word indices, K0/K1 multipliers, and fine offsets out of the K loop.
// - Exploits k0(sa) == k0(sb), k1(sa) == k1(sb), and fine_shift(sa) == fine_shift(sb) across all 15 codes.
// - For V == 8 codes (fq1, fq1p25, fq1p5), pairs even/odd lanes to halve coarse SHFL+funnelshift work!
template<Code C>
struct LaneDecodePlan {
    uint32_t i0a{}, i1a{}, offa{};
    uint32_t i0b{}, i1b{}, offb{};
    uint32_t k0{}, k1{};
    uint32_t fia{}, fib{}, fsh{};
    uint32_t q{};

    __device__ __forceinline__ void init(uint32_t lane) {
        if constexpr (C == Code::plain8) {
            (void)lane;
            return;
        } else {
            constexpr Geometry g = geometry(C);
            constexpr uint32_t n_steps = 256u / g.V;
            constexpr uint32_t B = n_steps * g.kS_c;
            constexpr uint32_t wc = B >> 5;
            uint32_t sa = 0u, sb = 0u;
            if constexpr (g.V == 4u) {
                sa = lane; sb = lane + 32u; q = 0u;
            } else if constexpr (g.V == 8u) {
                sa = lane >> 1; sb = sa + 16u; q = lane & 1u;
            } else {
                sa = lane >> 2; sb = sa + 8u; q = lane & 3u;
            }
            const uint32_t ph = sa & 3u;
            k0 = K0(ph);
            k1 = K1(ph);
            if constexpr (g.mode_id == ModeId::Q2 && g.V == 8u) {
                if (q == 1u) k0 = k1;
            }
            auto calc_st = [](uint32_t st, uint32_t& i0, uint32_t& i1, uint32_t& off) {
                constexpr Geometry gg = geometry(C);
                constexpr uint32_t BB = (256u / gg.V) * gg.kS_c;
                constexpr uint32_t wcc = BB >> 5;
                const uint32_t eb = (st + 1u) * gg.kS_c;
                const uint32_t sbit = (eb >= gg.L) ? (eb - gg.L) : (BB + eb - gg.L);
                i0 = sbit >> 5;
                i1 = (i0 + 1u == wcc) ? 0u : (i0 + 1u);
                off = sbit & 31u;
            };
            if constexpr (g.V == 8u) {
                // Even lane computes sa, odd lane computes sb; 1 __shfl_xor_sync exchanges them!
                calc_st((q == 0u) ? sa : sb, i0a, i1a, offa);
            } else {
                calc_st(sa, i0a, i1a, offa);
                calc_st(sb, i0b, i1b, offb);
            }
            if constexpr (g.f_bits == 1u) {
                fia = wc + (sa >> 3); fib = wc + (sb >> 3); fsh = sa & 7u;
            } else if constexpr (g.f_bits == 2u) {
                fia = wc + (sa >> 2); fib = wc + (sb >> 2); fsh = 2u * (sa & 3u);
            } else if constexpr (g.f_bits == 4u) {
                fia = wc + (sa >> 1); fib = wc + (sb >> 1); fsh = 4u * (sa & 1u);
            }
        }
    }

    __device__ __forceinline__ uint32_t eval_state(uint32_t st, uint32_t fw) const {
        constexpr Geometry g = geometry(C);
        uint32_t cw = 0u;
        if constexpr (g.mode_id == ModeId::V16_LIN) {
            const uint32_t A = st * k0;
            cw = (A >> (2u * q)) & 0x03030303u;
        } else if constexpr (g.mode_id == ModeId::V16_TERN) {
            const uint32_t A = st * k0;
            const uint32_t S = A - ((A >> 1) & 0x55555555u);
            cw = (S >> (2u * q)) & 0x03030303u;
        } else if constexpr (g.mode_id == ModeId::U4_V8) {
            const uint32_t A = st * k0;
            cw = (q == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
        } else if constexpr (g.mode_id == ModeId::Q2) {
            const uint32_t X = st * k0;
            cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
        } else if constexpr (g.mode_id == ModeId::Q3) {
            const uint32_t A = st * k0;
            const uint32_t Bw = st * k1;
            cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
        } else if constexpr (g.mode_id == ModeId::Q4) {
            const uint32_t A = st * k0;
            const uint32_t Bw = st * k1;
            cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
        }
        uint32_t qw = cw;
        if constexpr (g.f_bits > 0u) {
            qw = g.sc * cw + g.delta * fw;
        }
        if constexpr (g.signed_xor) {
            qw ^= 0x80808080u;
        }
        return qw;
    }

    __device__ __forceinline__ void decode(const TileRegs<C>& r, uint32_t lane,
                                           uint32_t& a0, uint32_t& a1) const {
        if constexpr (C == Code::plain8) {
            (void)lane;
            a0 = r.w0 ^ 0x80808080u;
            a1 = r.w1 ^ 0x80808080u;
        } else {
            constexpr Geometry g = geometry(C);
            uint32_t sta = 0u, stb = 0u;
            if constexpr (g.V == 8u) {
                const uint32_t u0 = __shfl_sync(0xffffffffu, r.w0, static_cast<int>(i0a));
                const uint32_t u1 = __shfl_sync(0xffffffffu, r.w0, static_cast<int>(i1a));
                uint32_t mine = __funnelshift_l(u1, u0, offa);
                if constexpr (g.L < 32u) mine >>= (32u - g.L);
                const uint32_t peer = __shfl_xor_sync(0xffffffffu, mine, 1);
                const bool odd = (q != 0u);
                sta = odd ? peer : mine;
                stb = odd ? mine : peer;
            } else {
                const uint32_t u0a = __shfl_sync(0xffffffffu, r.w0, static_cast<int>(i0a));
                const uint32_t u1a = __shfl_sync(0xffffffffu, r.w0, static_cast<int>(i1a));
                sta = __funnelshift_l(u1a, u0a, offa);
                if constexpr (g.L < 32u) sta >>= (32u - g.L);
                const uint32_t u0b = __shfl_sync(0xffffffffu, r.w0, static_cast<int>(i0b));
                const uint32_t u1b = __shfl_sync(0xffffffffu, r.w0, static_cast<int>(i1b));
                stb = __funnelshift_l(u1b, u0b, offb);
                if constexpr (g.L < 32u) stb >>= (32u - g.L);
            }
            uint32_t fwa = 0u, fwb = 0u;
            if constexpr (g.f_bits == 1u) {
                fwa = (shfl_tile_word<g.W>(r.w0, r.w1, fia) >> fsh) & 0x01010101u;
                fwb = (shfl_tile_word<g.W>(r.w0, r.w1, fib) >> fsh) & 0x01010101u;
            } else if constexpr (g.f_bits == 2u) {
                fwa = (shfl_tile_word<g.W>(r.w0, r.w1, fia) >> fsh) & 0x03030303u;
                fwb = (shfl_tile_word<g.W>(r.w0, r.w1, fib) >> fsh) & 0x03030303u;
            } else if constexpr (g.f_bits == 4u) {
                fwa = (shfl_tile_word<g.W>(r.w0, r.w1, fia) >> fsh) & 0x0F0F0F0Fu;
                fwb = (shfl_tile_word<g.W>(r.w0, r.w1, fib) >> fsh) & 0x0F0F0F0Fu;
            } else if constexpr (g.f_bits == 3u) {
                fwa = extract_fine_shfl<C>(r.w0, r.w1, lane);
                fwb = extract_fine_shfl<C>(r.w0, r.w1, lane + 32u);
            }
            a0 = eval_state(sta, fwa);
            a1 = eval_state(stb, fwb);
        }
    }
};

template<Code C>
__device__ __forceinline__ void decode_tile_regs(const TileRegs<C>& r, uint32_t lane,
                                                 uint32_t& a0, uint32_t& a1) {
    if constexpr (C == Code::plain8) {
        a0 = r.w0 ^ 0x80808080u;
        a1 = r.w1 ^ 0x80808080u;
    } else {
        constexpr Geometry geom = geometry(C);
        if constexpr (geom.V == 4u) {
            a0 = eval_step_quad_s8<C>(r.w0, r.w1, lane, 0u);
            a1 = eval_step_quad_s8<C>(r.w0, r.w1, lane + 32u, 0u);
        } else if constexpr (geom.V == 8u) {
            static_assert(geom.f_bits == 0u && !geom.signed_xor);
            const uint32_t s0 = lane >> 1;
            const uint32_t q = lane & 1u;
            const uint32_t step_mine = (q == 0u) ? s0 : (s0 + 16u);
            const uint32_t st_mine = extract_state_shfl<C>(r.w0, step_mine);
            const uint32_t st_peer = __shfl_xor_sync(0xffffffffu, st_mine, 1);
            const uint32_t sta = (q != 0u) ? st_peer : st_mine;
            const uint32_t stb = (q != 0u) ? st_mine : st_peer;
            const uint32_t ph = s0 & 3u;
            if constexpr (geom.mode_id == ModeId::U4_V8) {
                const uint32_t k0 = K0(ph);
                const uint32_t Aa = sta * k0, Ab = stb * k0;
                a0 = (q == 0u) ? (Aa & 0x0F0F0F0Fu) : ((Aa >> 4) & 0x0F0F0F0Fu);
                a1 = (q == 0u) ? (Ab & 0x0F0F0F0Fu) : ((Ab >> 4) & 0x0F0F0F0Fu);
            } else {
                const uint32_t ksel = (q == 0u) ? K0(ph) : K1(ph);
                const uint32_t Xa = sta * ksel, Xb = stb * ksel;
                a0 = Xa - 15u * ((Xa >> 4) & 0x0F0F0F0Fu);
                a1 = Xb - 15u * ((Xb >> 4) & 0x0F0F0F0Fu);
            }
        } else {
            const uint32_t s0 = lane >> 2;
            const uint32_t q = lane & 3u;
            a0 = eval_step_quad_s8<C>(r.w0, r.w1, s0, q);
            a1 = eval_step_quad_s8<C>(r.w0, r.w1, s0 + 8u, q);
        }
    }
}

template<Code C>
__device__ __forceinline__ void decode_tile_pair(const Fitq20Weight& w,
                                                 uint32_t nt, uint32_t kt,
                                                 uint32_t lane,
                                                 uint32_t& a0, uint32_t& a1) {
    const TileRegs<C> r = fetch_tile_regs<C>(w, nt, kt, lane, l2_evict_first_policy());
    decode_tile_regs<C>(r, lane, a0, a1);
}

__device__ __forceinline__ float apply_sign_bit(float x, const uint32_t* sign_words, uint32_t idx) {
    if (!sign_words) return x;
    const uint32_t bit = (sign_words[idx >> 5] >> (idx & 31u)) & 1u;
    return __uint_as_float(__float_as_uint(x) ^ (bit << 31));
}

__device__ __forceinline__ void write_matrix_elem(MatrixView out, uint32_t row, uint32_t col, float y) {
    uint8_t* dst = static_cast<uint8_t*>(out.data) + static_cast<size_t>(row) * out.stride_bytes;
    if (out.dtype == Dtype::Bf16) {
        reinterpret_cast<__nv_bfloat16*>(dst)[col] = __float2bfloat16_rn(y);
    } else {
        reinterpret_cast<float*>(dst)[col] = y;
    }
}

} // namespace gpu
#endif

} // namespace hdlab::fitq20
