// SPDX-License-Identifier: Apache-2.0
#pragma once

// Zero-shuffle SM80+ Chunk128x64 layout, GPU K-strip/N-strip repackers,
// register-pipelined Tensor Core decode/small-batch IMMA (M <= 8, WK in {1,2,4}),
// and 3-stage cp.async prefill IMMA (T=64 for W<=32, T=32 for W>32) for ALL 16 FITQ 2.0 codes.
//
// Included inside namespace hdlab::fitq20::gpu in fitq20_kernels.cu.

namespace sm80 {

// Exact byte size of one K=64 chunk for `lanes` tiles (32 for full 128-row chunk, 16 for 64-row tail).
template<Code C>
HDLAB_HD constexpr uint32_t chunk_k_bytes(uint32_t lanes) {
    return lanes * geometry(C).W * 4u;
}

template<Code C>
HDLAB_HD constexpr bool uses_v4_packets() {
    return (geometry(C).W % 4u) == 0u;
}

template<Code C>
HDLAB_HD constexpr uint32_t packet_bytes() {
    return uses_v4_packets<C>() ? 16u : 8u;
}

template<Code C>
HDLAB_HD constexpr uint32_t packet_count() {
    return uses_v4_packets<C>() ? (geometry(C).W / 4u) : (geometry(C).W / 2u);
}

// ============================================================================
// 1. GPU Repack Kernels (canonical disk order -> Sm80Chunk128x64 in W arena)
//    - Zero extra VRAM (byte-for-byte identical size to canonical!).
//    - Supports contiguous K-strips (Packed) and N-strips (Plain8) so transient
//      upload staging stays bounded (<= 32 MiB even for 672 MiB lm_head!).
// ============================================================================
template<Code C>
__global__ __launch_bounds__(256, 4)
void repack_packed_kstrip_kernel(const uint32_t* __restrict__ src_strip,
                                 uint8_t* __restrict__ dst_sm80,
                                 uint32_t rows, uint32_t cols,
                                 uint32_t kc_start, uint32_t kc_count) {
    static_assert(C != Code::plain8);
    constexpr uint32_t W = geometry(C).W;
    constexpr bool is_v4 = uses_v4_packets<C>();
    constexpr uint32_t P = packet_count<C>();
    const uint32_t n_tiles = rows >> 4;
    const uint32_t full_nc = rows >> 7;
    const bool has_tail = (rows & 127u) == 64u;
    const uint32_t k_chunks = cols >> 6;
    const uint32_t lanes_total = full_nc * 32u + (has_tail ? 16u : 0u);
    const uint64_t total = uint64_t(kc_count) * P * lanes_total;
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t glane = uint32_t(idx % lanes_total);
    const uint64_t t1 = idx / lanes_total;
    const uint32_t p = uint32_t(t1 % P);
    const uint32_t kc_rel = uint32_t(t1 / P);
    const uint32_t kc = kc_start + kc_rel;

    const uint32_t nc = glane >> 5;
    const uint32_t lane = glane & 31u;
    const bool is_tail = (nc == full_nc);
    const uint32_t lanes_nc = is_tail ? 16u : 32u;

    const uint32_t tr = lane >> 2;
    const uint32_t tc = lane & 3u;
    const uint32_t nt = nc * 8u + tr;
    const uint32_t kt_rel = kc_rel * 4u + tc;
    const uint32_t* s = src_strip + (uint64_t(kt_rel) * n_tiles + nt) * W;

    const uint64_t nc_base_bytes = uint64_t(nc) * k_chunks * 32ull * W * 4ull;
    const uint64_t dst_off = nc_base_bytes +
        (uint64_t(kc) * P + p) * lanes_nc * packet_bytes<C>() +
        uint64_t(lane) * packet_bytes<C>();
    if constexpr (is_v4) {
        *reinterpret_cast<uint4*>(dst_sm80 + dst_off) = reinterpret_cast<const uint4*>(s)[p];
    } else {
        *reinterpret_cast<uint2*>(dst_sm80 + dst_off) = reinterpret_cast<const uint2*>(s)[p];
    }
}

__global__ __launch_bounds__(256, 4)
void repack_plain8_nstrip_kernel(const uint8_t* __restrict__ src_strip,
                                 uint8_t* __restrict__ dst_sm80,
                                 uint32_t rows, uint32_t cols,
                                 uint32_t nc_start, uint32_t nc_count) {
    const uint32_t full_nc = rows >> 7;
    const uint32_t k_chunks = cols >> 6;
    const uint32_t rows_strip = min(rows - nc_start * 128u, nc_count * 128u);
    const uint32_t lanes_strip = rows_strip >> 2; // 32 lanes per 128 rows, 16 per 64-row tail
    const uint64_t total = uint64_t(k_chunks) * 16u * lanes_strip;
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t slane = uint32_t(idx % lanes_strip);
    const uint64_t t1 = idx / lanes_strip;
    const uint32_t p = uint32_t(t1 & 15u); // 0..15 -> row offset within 16-row tile
    const uint32_t kc = uint32_t(t1 >> 4);

    const uint32_t nc_rel = slane >> 5;
    const uint32_t lane = slane & 31u;
    const uint32_t nc = nc_start + nc_rel;
    const uint32_t lanes_nc = (nc == full_nc) ? 16u : 32u;

    const uint32_t tr = lane >> 2;
    const uint32_t tc = lane & 3u;
    const uint32_t row_rel = nc_rel * 128u + tr * 16u + p;
    const uint32_t col = kc * 64u + tc * 16u;

    const uint64_t nc_base_bytes = uint64_t(nc) * k_chunks * 32ull * 64ull * 4ull;
    const uint64_t dst_off = nc_base_bytes +
        (uint64_t(kc) * 16ull + p) * lanes_nc * 16ull +
        uint64_t(lane) * 16ull;
    *reinterpret_cast<uint4*>(dst_sm80 + dst_off) =
        *reinterpret_cast<const uint4*>(src_strip + uint64_t(row_rel) * cols + col);
}

// ============================================================================
// 2. Coalesced Zero-Shuffle Load & Compile-Time-Static Decode (All 16 Codes)
// ============================================================================
__device__ __forceinline__ uint64_t l2_evict_first_pol() {
    uint64_t pol = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}
__device__ __forceinline__ uint4 ld_nc_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ld_nc_v2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_nc_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ld_w_v4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(l2_evict_first_pol()));
    return v;
#else
    return ld_nc_v4(p);
#endif
}
__device__ __forceinline__ uint4 ld_w_priv_v4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(l2_evict_first_pol()));
    return v;
#else
    return ld_nc_v4(p);
#endif
}
__device__ __forceinline__ uint2 ld_w_v2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(l2_evict_first_pol()));
    return v;
#else
    return ld_nc_v2(p);
#endif
}
__device__ __forceinline__ uint32_t ld_w_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(l2_evict_first_pol()));
    return v;
#else
    return ld_nc_u32(p);
#endif
}

template<Code C>
__device__ __forceinline__ uint32_t word_byte_off(uint32_t wi, uint32_t pkt_stride) {
    if constexpr (uses_v4_packets<C>()) return (wi >> 2) * pkt_stride + (wi & 3u) * 4u;
    else                                return (wi >> 1) * pkt_stride + (wi & 1u) * 4u;
}

template<Code C>
struct SlicePlan {
    uint32_t p0{}, p1{}, p2{};
    uint32_t fo0{}, fo1{}, fo2{};
    uint32_t mode{};
    uint32_t fmode{};
    uint32_t sh{};

    __device__ __forceinline__ void init(uint32_t wn, uint32_t pkt_stride) {
        if constexpr (C == Code::plain8) {
            p0 = (2u * wn) * pkt_stride;
            p1 = (2u * wn + 1u) * pkt_stride;
        } else {
            constexpr Geometry g = geometry(C);
            constexpr uint32_t n_steps = 256u / g.V;
            constexpr uint32_t B = n_steps * g.kS_c;
            constexpr uint32_t wc = B >> 5;
            constexpr uint32_t spw = n_steps >> 3;
            const uint32_t eb0 = (wn * spw + 1u) * g.kS_c;
            const uint32_t sbit = (eb0 >= g.L) ? (eb0 - g.L) : (B + eb0 - g.L);
            const uint32_t w0 = sbit >> 5;
            sh = sbit & 31u;

            if constexpr (uses_v4_packets<C>()) {
                constexpr uint32_t np = wc >> 2;
                const uint32_t pk0 = w0 >> 2;
                const uint32_t pk1 = (pk0 + 1u == np) ? 0u : (pk0 + 1u);
                p0 = pk0 * pkt_stride;
                p1 = pk1 * pkt_stride;
                mode = w0 & 3u;
            } else {
                constexpr uint32_t np = wc >> 1;
                const uint32_t pk0 = w0 >> 1;
                const uint32_t pk1 = (pk0 + 1u == np) ? 0u : (pk0 + 1u);
                const uint32_t pk2 = (pk1 + 1u == np) ? 0u : (pk1 + 1u);
                p0 = pk0 * pkt_stride;
                p1 = pk1 * pkt_stride;
                p2 = pk2 * pkt_stride;
                mode = w0 & 1u;
            }

            if constexpr (g.f_bits == 1u) {
                fo0 = word_byte_off<C>(wc + wn, pkt_stride);
            } else if constexpr (g.f_bits == 2u) {
                fo0 = word_byte_off<C>(wc + 2u * wn, pkt_stride);
            } else if constexpr (g.f_bits == 3u) {
                const uint32_t fi = wc + 3u * wn;
                fo0 = word_byte_off<C>(fi, pkt_stride);
                fo1 = word_byte_off<C>(fi + 1u, pkt_stride);
                fo2 = word_byte_off<C>(fi + 2u, pkt_stride);
                fmode = fi & 3u;
            } else if constexpr (g.f_bits == 4u) {
                fo0 = word_byte_off<C>(wc + 4u * wn, pkt_stride);
            }
        }
    }
};

template<Code C>
struct LaneSlice {
    uint32_t c0, c1, c2, c3;
    uint32_t f0, f1, f2, f3;
};

template<Code C>
HDLAB_HD constexpr uint32_t max_coarse_words() {
    if constexpr (C == Code::plain8) return 0u;
    else if constexpr (C == Code::fq0p5 || C == Code::fq1) return 2u;
    else if constexpr (C == Code::fq1p75 || C == Code::fq2p5 || C == Code::fq4p5) return 4u;
    else return 3u;
}

template<Code C>
HDLAB_HD constexpr uint32_t aligned_words() {
    if constexpr (C == Code::plain8) return 0u;
    else {
        constexpr Geometry g = geometry(C);
        constexpr uint32_t spw = (256u / g.V) >> 3;
        constexpr uint32_t span = (spw - 1u) * g.kS_c + g.L;
        return (span + 31u) >> 5;
    }
}

template<Code C, bool FromSmem = false>
__device__ __forceinline__ LaneSlice<C> load_slice_fast(const uint8_t* p, const SlicePlan<C>& pl) {
    auto ldv4 = [&](uint32_t off) -> uint4 {
        if constexpr (FromSmem) return *reinterpret_cast<const uint4*>(p + off);
        else return ld_w_v4(p + off);
    };
    auto ldv4_priv = [&](uint32_t off) -> uint4 {
        if constexpr (FromSmem) return *reinterpret_cast<const uint4*>(p + off);
        else return ld_w_priv_v4(p + off);
    };
    auto ldv2 = [&](uint32_t off) -> uint2 {
        if constexpr (FromSmem) return *reinterpret_cast<const uint2*>(p + off);
        else return ld_w_v2(p + off);
    };
    auto ldu32 = [&](uint32_t off) -> uint32_t {
        if constexpr (FromSmem) return *reinterpret_cast<const uint32_t*>(p + off);
        else return ld_w_u32(p + off);
    };

    LaneSlice<C> s{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if constexpr (C == Code::plain8) {
        const uint4 ev = ldv4_priv(pl.p0);
        const uint4 od = ldv4_priv(pl.p1);
        s.c0 = ev.x; s.c1 = ev.y; s.c2 = ev.z; s.c3 = ev.w;
        s.f0 = od.x; s.f1 = od.y; s.f2 = od.z; s.f3 = od.w;
        return s;
    } else {
        constexpr Geometry g = geometry(C);
        constexpr uint32_t MCW = max_coarse_words<C>();
        if constexpr (uses_v4_packets<C>()) {
            if constexpr (C == Code::fq2 || C == Code::fq3 || C == Code::fq4 ||
                          C == Code::fq5 || C == Code::fq6) {
                // w0 = (2*wn + 15) % 16 -> mode is strictly 1 (odd wn) or 3 (even wn)!
                if (pl.mode == 1u) {
                    const uint4 v = ldv4(pl.p0);
                    s.c0 = v.y; s.c1 = v.z; s.c2 = v.w;
                } else {
                    const uint2 v = ldv2(pl.p1);
                    s.c0 = ldu32(pl.p0 + 12u); s.c1 = v.x; s.c2 = v.y;
                }
            } else {
                // Warp-uniform 128-bit packet loads for fq0p5, fq1, fq1p5, fq2p5, fq3p5, fq4p5, fq5p5.
                // pl.mode depends only on wn (warp-uniform): zero divergence, zero dead packet loads!
                const uint4 va = ldv4(pl.p0);
                if (pl.mode == 0u) {
                    s.c0 = va.x; s.c1 = va.y;
                    if constexpr (MCW >= 3u) s.c2 = va.z;
                    if constexpr (MCW == 4u) s.c3 = va.w;
                } else if (pl.mode == 1u) {
                    s.c0 = va.y; s.c1 = va.z;
                    if constexpr (MCW >= 3u) s.c2 = va.w;
                    if constexpr (MCW == 4u) s.c3 = ldu32(pl.p1);
                } else if (pl.mode == 2u) {
                    s.c0 = va.z; s.c1 = va.w;
                    if constexpr (MCW == 3u) s.c2 = ldu32(pl.p1);
                    if constexpr (MCW == 4u) { const uint2 vb = ldv2(pl.p1); s.c2 = vb.x; s.c3 = vb.y; }
                } else {
                    s.c0 = va.w;
                    if constexpr (MCW == 2u) { s.c1 = ldu32(pl.p1); }
                    else if constexpr (MCW == 3u) { const uint2 vb = ldv2(pl.p1); s.c1 = vb.x; s.c2 = vb.y; }
                    else { const uint4 vb = ldv4(pl.p1); s.c1 = vb.x; s.c2 = vb.y; s.c3 = vb.z; }
                }
            }
        } else {
            // Warp-uniform uint2 packets: fq0p75 (W=6, MCW=3), fq1p25 (W=10, MCW=3), fq1p75 (W=14, MCW=4)
            const uint2 va = ldv2(pl.p0);
            const uint2 vb = ldv2(pl.p1);
            if (pl.mode == 0u) {
                s.c0 = va.x; s.c1 = va.y; s.c2 = vb.x;
                if constexpr (MCW == 4u) s.c3 = vb.y;
            } else {
                s.c0 = va.y; s.c1 = vb.x; s.c2 = vb.y;
                if constexpr (MCW == 4u) s.c3 = ldu32(pl.p2);
            }
        }

        if constexpr (g.f_bits == 1u) {
            s.f0 = ldu32(pl.fo0);
        } else if constexpr (g.f_bits == 2u) {
            const uint2 fv = ldv2(pl.fo0);
            s.f0 = fv.x; s.f1 = fv.y;
        } else if constexpr (g.f_bits == 3u) {
            if (pl.fmode == 0u) {
                const uint4 fv = ldv4(pl.fo0);
                s.f0 = fv.x; s.f1 = fv.y; s.f2 = fv.z;
            } else if (pl.fmode == 1u) {
                const uint4 fv = ldv4(pl.fo0 - 4u);
                s.f0 = fv.y; s.f1 = fv.z; s.f2 = fv.w;
            } else if (pl.fmode == 2u) {
                const uint2 fv = ldv2(pl.fo0);
                s.f0 = fv.x; s.f1 = fv.y; s.f2 = ldu32(pl.fo2);
            } else {
                s.f0 = ldu32(pl.fo0);
                const uint2 fv = ldv2(pl.fo1);
                s.f1 = fv.x; s.f2 = fv.y;
            }
        } else if constexpr (g.f_bits == 4u) {
            const uint4 fv = ldv4_priv(pl.fo0);
            s.f0 = fv.x; s.f1 = fv.y; s.f2 = fv.z; s.f3 = fv.w;
        }
        return s;
    }
}

template<Code C>
__device__ __forceinline__ uint32_t eval_quad(uint32_t st, uint32_t ph, uint32_t q, uint32_t fw) {
    constexpr Geometry g = geometry(C);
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
            cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        } else {
            const uint32_t X = (q == 0u) ? A : (st * K1(ph));
            cw = (X & 0x0F0F0F0Fu) + ((X >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (g.mode_id == ModeId::Q3) {
        const uint32_t Bw = st * K1(ph);
        cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (Bw & 0x0F0F0F0Fu);
    } else if constexpr (g.mode_id == ModeId::Q4) {
        const uint32_t Bw = st * K1(ph);
        cw = ((A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu)) +
             ((Bw & 0x0F0F0F0Fu) + ((Bw >> 4) & 0x0F0F0F0Fu));
    }
    uint32_t qw = cw;
    if constexpr (g.f_bits > 0u) qw = g.sc * cw + g.delta * fw;
    if constexpr (g.signed_xor)  qw ^= 0x80808080u;
    return qw;
}

template<uint32_t BitOff, uint32_t LL, Code C>
__device__ __forceinline__ uint32_t extract_static(const LaneSlice<C>& s) {
    constexpr uint32_t wi = BitOff >> 5;
    constexpr uint32_t sh = BitOff & 31u;
    uint32_t a = 0u, b = 0u;
    if constexpr (wi == 0u)      { a = s.c0; b = s.c1; }
    else if constexpr (wi == 1u) { a = s.c1; b = s.c2; }
    else if constexpr (wi == 2u) { a = s.c2; b = s.c3; }
    else                         { a = s.c3; b = 0u;   }
    uint32_t st = (sh == 0u) ? a : __funnelshift_l(b, a, sh);
    if constexpr (LL < 32u) st >>= (32u - LL);
    return st;
}

template<Code C, uint32_t BaseSh>
__device__ __forceinline__ void decode_slice_static(const LaneSlice<C>& s, uint32_t wn,
                                                    uint32_t (&lo)[4], uint32_t (&hi)[4]) {
    constexpr Geometry g = geometry(C);
    if constexpr (g.V == 16u) {
        const uint32_t ph0 = (wn & 1u) << 1;
        const uint32_t ph1 = ph0 + 1u;
        const uint32_t st0 = extract_static<BaseSh, g.L>(s);
        const uint32_t st1 = extract_static<BaseSh + g.kS_c, g.L>(s);
        lo[0] = eval_quad<C>(st0, ph0, 0u, 0u);
        lo[2] = eval_quad<C>(st0, ph0, 1u, 0u);
        hi[0] = eval_quad<C>(st0, ph0, 2u, 0u);
        hi[2] = eval_quad<C>(st0, ph0, 3u, 0u);
        lo[1] = eval_quad<C>(st1, ph1, 0u, 0u);
        lo[3] = eval_quad<C>(st1, ph1, 1u, 0u);
        hi[1] = eval_quad<C>(st1, ph1, 2u, 0u);
        hi[3] = eval_quad<C>(st1, ph1, 3u, 0u);
    } else if constexpr (g.V == 8u) {
        (void)wn;
        const uint32_t st0 = extract_static<BaseSh + 0u * g.kS_c, g.L>(s);
        const uint32_t st1 = extract_static<BaseSh + 1u * g.kS_c, g.L>(s);
        const uint32_t st2 = extract_static<BaseSh + 2u * g.kS_c, g.L>(s);
        const uint32_t st3 = extract_static<BaseSh + 3u * g.kS_c, g.L>(s);
        lo[0] = eval_quad<C>(st0, 0u, 0u, 0u);
        lo[2] = eval_quad<C>(st0, 0u, 1u, 0u);
        hi[0] = eval_quad<C>(st1, 1u, 0u, 0u);
        hi[2] = eval_quad<C>(st1, 1u, 1u, 0u);
        lo[1] = eval_quad<C>(st2, 2u, 0u, 0u);
        lo[3] = eval_quad<C>(st2, 2u, 1u, 0u);
        hi[1] = eval_quad<C>(st3, 3u, 0u, 0u);
        hi[3] = eval_quad<C>(st3, 3u, 1u, 0u);
    } else {
        (void)wn;
        auto fine_i = [&](uint32_t i) -> uint32_t {
            constexpr uint32_t FB = geometry(C).f_bits;
            if constexpr (FB == 0u) {
                (void)i; return 0u;
            } else if constexpr (FB == 1u) {
                return (s.f0 >> i) & 0x01010101u;
            } else if constexpr (FB == 2u) {
                return (((i < 4u) ? s.f0 : s.f1) >> (2u * (i & 3u))) & 0x03030303u;
            } else if constexpr (FB == 3u) {
                if (i == 0u) return s.f0 & 0x07070707u;
                if (i == 1u) return (s.f0 >> 3) & 0x07070707u;
                if (i == 2u) return s.f1 & 0x07070707u;
                if (i == 3u) return (s.f1 >> 3) & 0x07070707u;
                if (i == 4u) return s.f2 & 0x07070707u;
                if (i == 5u) return (s.f2 >> 3) & 0x07070707u;
                if (i == 6u) return ((s.f0 >> 6) & 0x03030303u) | ((s.f1 >> 4) & 0x04040404u);
                return ((s.f1 >> 7) & 0x01010101u) | ((s.f2 >> 5) & 0x06060606u);
            } else {
                const uint32_t w = (i < 2u) ? s.f0 : ((i < 4u) ? s.f1 : ((i < 6u) ? s.f2 : s.f3));
                return (w >> (4u * (i & 1u))) & 0x0F0F0F0Fu;
            }
        };
        lo[0] = eval_quad<C>(extract_static<BaseSh + 0u * g.kS_c, g.L>(s), 0u, 0u, fine_i(0u));
        lo[1] = eval_quad<C>(extract_static<BaseSh + 4u * g.kS_c, g.L>(s), 0u, 0u, fine_i(4u));
        lo[2] = eval_quad<C>(extract_static<BaseSh + 1u * g.kS_c, g.L>(s), 1u, 0u, fine_i(1u));
        lo[3] = eval_quad<C>(extract_static<BaseSh + 5u * g.kS_c, g.L>(s), 1u, 0u, fine_i(5u));
        hi[0] = eval_quad<C>(extract_static<BaseSh + 2u * g.kS_c, g.L>(s), 2u, 0u, fine_i(2u));
        hi[1] = eval_quad<C>(extract_static<BaseSh + 6u * g.kS_c, g.L>(s), 2u, 0u, fine_i(6u));
        hi[2] = eval_quad<C>(extract_static<BaseSh + 3u * g.kS_c, g.L>(s), 3u, 0u, fine_i(3u));
        hi[3] = eval_quad<C>(extract_static<BaseSh + 7u * g.kS_c, g.L>(s), 3u, 0u, fine_i(7u));
    }
}

template<Code C>
__device__ __forceinline__ void decode_slice_mma(const LaneSlice<C>& s, uint32_t wn, uint32_t sh,
                                                 uint32_t (&lo)[4], uint32_t (&hi)[4]) {
    if constexpr (C == Code::plain8) {
        (void)wn; (void)sh;
        lo[0] = s.c0 ^ 0x80808080u; lo[1] = s.f0 ^ 0x80808080u;
        lo[2] = s.c1 ^ 0x80808080u; lo[3] = s.f1 ^ 0x80808080u;
        hi[0] = s.c2 ^ 0x80808080u; hi[1] = s.f2 ^ 0x80808080u;
        hi[2] = s.c3 ^ 0x80808080u; hi[3] = s.f3 ^ 0x80808080u;
    } else if constexpr (C == Code::fq1 || C == Code::fq2 || C == Code::fq3 ||
                         C == Code::fq4 || C == Code::fq5 || C == Code::fq6) {
        (void)sh;
        decode_slice_static<C, 8u>(s, wn, lo, hi);
    } else {
        // Branchless pre-shift by pl.sh (strictly in [2, 31] for all fractional codes!).
        // Eliminates all 2-way/4-way wn branches and cmem[2] jump tables!
        constexpr uint32_t MCW = max_coarse_words<C>();
        constexpr uint32_t AW = aligned_words<C>();
        LaneSlice<C> al = s;
        al.c0 = __funnelshift_l(s.c1, s.c0, sh);
        if constexpr (MCW >= 3u) al.c1 = __funnelshift_l(s.c2, s.c1, sh);
        else                     al.c1 = s.c1 << sh;
        if constexpr (AW >= 3u) {
            if constexpr (MCW == 4u) al.c2 = __funnelshift_l(s.c3, s.c2, sh);
            else                     al.c2 = s.c2 << sh;
        }
        if constexpr (AW == 4u) {
            al.c3 = s.c3 << sh;
        }
        decode_slice_static<C, 0u>(al, wn, lo, hi);
    }
}

// ============================================================================
// 3. Warp-Register 128-pt Output FWHT Epilogue (1 barrier for up to 8 tokens!)
// ============================================================================
__device__ __forceinline__ void warp_fwht_store_row(const float* row_z, uint32_t lane,
                                                    uint32_t tok, uint32_t r_base,
                                                    const Fitq20Weight& w, const MatrixView& out) {
    float4 a = reinterpret_cast<const float4*>(row_z)[lane];
    const uint32_t rot_out = w.rot_out;
    if (rot_out >= 2u) {
        const float t0 = __fadd_rn(a.x, a.y), t1 = __fsub_rn(a.x, a.y);
        const float t2 = __fadd_rn(a.z, a.w), t3 = __fsub_rn(a.z, a.w);
        a = make_float4(t0, t1, t2, t3);
    }
    if (rot_out >= 4u) {
        const float t0 = __fadd_rn(a.x, a.z), t2 = __fsub_rn(a.x, a.z);
        const float t1 = __fadd_rn(a.y, a.w), t3 = __fsub_rn(a.y, a.w);
        a = make_float4(t0, t1, t2, t3);
    }
    if (rot_out == 128u) {
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1) {
            const float px = __shfl_xor_sync(0xffffffffu, a.x, static_cast<int>(d));
            const float py = __shfl_xor_sync(0xffffffffu, a.y, static_cast<int>(d));
            const float pz = __shfl_xor_sync(0xffffffffu, a.z, static_cast<int>(d));
            const float pw = __shfl_xor_sync(0xffffffffu, a.w, static_cast<int>(d));
            const bool hi = (lane & d) != 0u;
            a.x = hi ? __fsub_rn(px, a.x) : __fadd_rn(a.x, px);
            a.y = hi ? __fsub_rn(py, a.y) : __fadd_rn(a.y, py);
            a.z = hi ? __fsub_rn(pz, a.z) : __fadd_rn(a.z, pz);
            a.w = hi ? __fsub_rn(pw, a.w) : __fadd_rn(a.w, pw);
        }
    } else if (rot_out > 4u) {
        for (uint32_t d = 1u; 4u * d < rot_out; d <<= 1) {
            const float px = __shfl_xor_sync(0xffffffffu, a.x, static_cast<int>(d));
            const float py = __shfl_xor_sync(0xffffffffu, a.y, static_cast<int>(d));
            const float pz = __shfl_xor_sync(0xffffffffu, a.z, static_cast<int>(d));
            const float pw = __shfl_xor_sync(0xffffffffu, a.w, static_cast<int>(d));
            const bool hi = (lane & d) != 0u;
            a.x = hi ? __fsub_rn(px, a.x) : __fadd_rn(a.x, px);
            a.y = hi ? __fsub_rn(py, a.y) : __fadd_rn(a.y, py);
            a.z = hi ? __fsub_rn(pz, a.z) : __fadd_rn(a.z, pz);
            a.w = hi ? __fsub_rn(pw, a.w) : __fadd_rn(a.w, pw);
        }
    }

    const uint32_t r0 = r_base + (lane << 2);
    if (r0 >= w.rows) return;
    const float inv = rsqrtf(static_cast<float>(rot_out));
    a.x = __fmul_rn(a.x, inv);
    a.y = __fmul_rn(a.y, inv);
    a.z = __fmul_rn(a.z, inv);
    a.w = __fmul_rn(a.w, inv);
    if (w.out_signs) {
        // r0 is always a multiple of 4, so all 4 sign bits live in one 32-bit word.
        const uint32_t bits = (__ldg(w.out_signs + (r0 >> 5)) >> (r0 & 31u)) & 0xFu;
        if (bits & 1u) a.x = -a.x;
        if (bits & 2u) a.y = -a.y;
        if (bits & 4u) a.z = -a.z;
        if (bits & 8u) a.w = -a.w;
    }

    auto* row_ptr = static_cast<uint8_t*>(out.data) + size_t(tok) * out.stride_bytes;
    if (out.dtype == Dtype::Bf16) {
        if (((reinterpret_cast<uintptr_t>(row_ptr) & 7u) == 0u) && (r0 + 4u <= w.rows)) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&b0);
            pk.y = *reinterpret_cast<const uint32_t*>(&b1);
            reinterpret_cast<uint2*>(row_ptr)[r0 >> 2] = pk;
        } else {
            auto* dst = reinterpret_cast<__nv_bfloat16*>(row_ptr);
            dst[r0 + 0u] = __float2bfloat16_rn(a.x);
            if (r0 + 1u < w.rows) dst[r0 + 1u] = __float2bfloat16_rn(a.y);
            if (r0 + 2u < w.rows) dst[r0 + 2u] = __float2bfloat16_rn(a.z);
            if (r0 + 3u < w.rows) dst[r0 + 3u] = __float2bfloat16_rn(a.w);
        }
    } else {
        if (((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) && (r0 + 4u <= w.rows)) {
            reinterpret_cast<float4*>(row_ptr)[r0 >> 2] = a;
        } else {
            auto* dst = reinterpret_cast<float*>(row_ptr);
            dst[r0 + 0u] = a.x;
            if (r0 + 1u < w.rows) dst[r0 + 1u] = a.y;
            if (r0 + 2u < w.rows) dst[r0 + 2u] = a.z;
            if (r0 + 3u < w.rows) dst[r0 + 3u] = a.w;
        }
    }
}

// ============================================================================
// 4. ZERO-SHUFFLE Decode / Verify Stream IMMA (M <= 8 with NT8=1, 9..16 with NT8=2; WK in {1,2,4})
//    - Supports GroupLaunch (fused qkvg / mlp_gu), full 128-row & 64-row tails,
//      rot_out <= 128 (warp_fwht_store_row), and Block-128 A8!
//    - NT8=2 shares 1 weight read & decode across both 8-row tiles (M=9..16 verify/propose).
// ============================================================================
template<Code C, uint32_t WK, uint32_t NT8 = 1u>
__global__ __launch_bounds__(256 * WK,
                             (geometry(C).W <= 32u)
                                 ? ((WK == 1u) ? 4 : ((WK == 2u) ? 2 : 1))
                                 : ((NT8 == 1u) ? ((WK == 1u) ? 4 : ((WK == 2u) ? 2 : 1))
                                                : ((WK == 1u) ? 2 : 1)))
void stream_imma_sm80_kernel(const __grid_constant__ GroupLaunch grp, RhtA8Rows x) {
    static_assert(WK == 1u || WK == 2u || WK == 4u);
    static_assert(NT8 == 1u || NT8 == 2u);
    constexpr uint32_t W = geometry(C).W;
    constexpr uint32_t PktBytes = packet_bytes<C>();
    constexpr float eff_c = effective_centre(C);

    const uint32_t tid = threadIdx.x;
    const uint32_t ltid = (WK == 1u) ? tid : (tid & 255u);
    const uint32_t wk = (WK == 1u) ? 0u : (tid >> 8);
    const uint32_t wn = ltid >> 5;
    const uint32_t lane = ltid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    float acc_f[NT8][4];
    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        acc_f[m8][0] = 0.0f; acc_f[m8][1] = 0.0f;
        acc_f[m8][2] = 0.0f; acc_f[m8][3] = 0.0f;
    }
    const uint32_t M = x.rows;
    const uint32_t n_blocks = x.cols >> 7;
    const uint32_t k_chunks = x.cols >> 6;

    // Resolve segment + chunk before K-loop, then let seg_idx die during K-loop (0 extra live regs!).
    {
        uint32_t seg_idx = 0u;
        uint32_t nc = blockIdx.x;
        if (grp.tab.count > 1u) {
            while (seg_idx + 1u < grp.tab.count && blockIdx.x >= grp.chunk_end[seg_idx]) ++seg_idx;
            if (seg_idx > 0u) nc = blockIdx.x - grp.chunk_end[seg_idx - 1u];
        }
        const Fitq20Weight& w = grp.tab.segments[seg_idx].weight;
        const bool is_compact = (nc * 128u + 64u == w.rows);
        const uint32_t lanes_nc = is_compact ? 16u : 32u;
        const uint32_t lane_eff = is_compact ? ((g & 3u) * 4u + t) : lane;
        const uint32_t pkt_stride = lanes_nc * PktBytes;
        const uint32_t chunk_k_b = lanes_nc * W * 4u;

        SlicePlan<C> pl;
        pl.init(wn, pkt_stride);

        const uint8_t* w_ptr = static_cast<const uint8_t*>(w.data) +
            uint64_t(nc) * k_chunks * (32ull * W * 4ull) +
            uint64_t(wk) * 2ull * chunk_k_b +
            uint64_t(lane_eff) * PktBytes;
        const uint32_t x_row0 = (NT8 == 2u || g < M) ? g : 0u;
        const uint8_t* x_ptr0 = reinterpret_cast<const uint8_t*>(x.xq) +
            uint64_t(x_row0) * x.cols + uint64_t(wk) * 128u + uint64_t(t) * 16u;
        // For NT8==2 (M in 9..16), g in 0..7 is always < M, so x_delta1=0 falls back to in-bounds row g.
        const size_t x_delta1 = (NT8 == 2u && (g + 8u) < M) ? (size_t(8u) * x.cols) : 0u;
        const uint8_t* x_ptr1 = x_ptr0 + x_delta1;
        const uint32_t tok0 = 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        const float* sc_p0 = (NT8 == 2u || tok0 < M) ? (x.scales + size_t(tok0) * n_blocks + wk) : nullptr;
        const float* sc_p1 = (NT8 == 1u && tok1 < M) ? (x.scales + size_t(tok1) * n_blocks + wk) : nullptr;
        const uint32_t sc_off2 = (NT8 == 2u && (tok0 + 8u) < M) ? (8u * n_blocks) : 0u;
        const uint32_t sc_off3 = (NT8 == 2u && (tok0 + 9u) < M) ? (9u * n_blocks) : 0u;

        auto accum_scales_nt1 = [&](const int32_t (&d)[NT8][4], bool has_next) {
            const float sc0 = sc_p0 ? __ldg(sc_p0) : 0.0f;
            const float sc1 = sc_p1 ? __ldg(sc_p1) : 0.0f;
            if (has_next) {
                if (sc_p0) sc_p0 += WK;
                if (sc_p1) sc_p1 += WK;
            }
            acc_f[0][0] = __fadd_rn(acc_f[0][0], __fmul_rn(sc0, __int2float_rn(d[0][0])));
            acc_f[0][1] = __fadd_rn(acc_f[0][1], __fmul_rn(sc1, __int2float_rn(d[0][1])));
            acc_f[0][2] = __fadd_rn(acc_f[0][2], __fmul_rn(sc0, __int2float_rn(d[0][2])));
            acc_f[0][3] = __fadd_rn(acc_f[0][3], __fmul_rn(sc1, __int2float_rn(d[0][3])));
        };

        if (wk < n_blocks) {
            const uint64_t w_step = uint64_t(WK) * 2u * chunk_k_b;
            if constexpr (NT8 == 1u) {
                constexpr bool pipeline_regs = (W <= 32u);
                if constexpr (pipeline_regs) {
                    LaneSlice<C> cur = load_slice_fast<C, false>(w_ptr, pl);
                    #pragma unroll 1
                    for (uint32_t b = wk; b < n_blocks; b += WK) {
                        const bool has_next = (b + WK < n_blocks);
                        LaneSlice<C> nxt = load_slice_fast<C, false>(w_ptr + chunk_k_b, pl);
                        if (has_next) w_ptr += w_step;
                        int32_t d[NT8][4] = {{0, 0, 0, 0}};
                        uint32_t lo[4], hi[4];
                        decode_slice_mma<C>(cur, wn, pl.sh, lo, hi);
                        {
                            const uint4 xv0 = ld_nc_v4(x_ptr0);
                            hdlab::row8::mma_m16n8k32_s8(d[0], lo[0], lo[1], lo[2], lo[3], xv0.x, xv0.y);
                            hdlab::row8::mma_m16n8k32_s8(d[0], hi[0], hi[1], hi[2], hi[3], xv0.z, xv0.w);
                        }
                        if (has_next) cur = load_slice_fast<C, false>(w_ptr, pl);
                        decode_slice_mma<C>(nxt, wn, pl.sh, lo, hi);
                        {
                            const uint4 xv1 = ld_nc_v4(x_ptr0 + 64u);
                            hdlab::row8::mma_m16n8k32_s8(d[0], lo[0], lo[1], lo[2], lo[3], xv1.x, xv1.y);
                            hdlab::row8::mma_m16n8k32_s8(d[0], hi[0], hi[1], hi[2], hi[3], xv1.z, xv1.w);
                        }
                        if (has_next) x_ptr0 += uint64_t(WK) * 128u;
                        accum_scales_nt1(d, has_next);
                    }
                } else {
                    #pragma unroll 1
                    for (uint32_t b = wk; b < n_blocks; b += WK) {
                        const bool has_next = (b + WK < n_blocks);
                        int32_t d[NT8][4] = {{0, 0, 0, 0}};
                        uint32_t lo[4], hi[4];
                        const LaneSlice<C> s0 = load_slice_fast<C, false>(w_ptr, pl);
                        decode_slice_mma<C>(s0, wn, pl.sh, lo, hi);
                        {
                            const uint4 xv0 = ld_nc_v4(x_ptr0);
                            hdlab::row8::mma_m16n8k32_s8(d[0], lo[0], lo[1], lo[2], lo[3], xv0.x, xv0.y);
                            hdlab::row8::mma_m16n8k32_s8(d[0], hi[0], hi[1], hi[2], hi[3], xv0.z, xv0.w);
                        }
                        const LaneSlice<C> s1 = load_slice_fast<C, false>(w_ptr + chunk_k_b, pl);
                        decode_slice_mma<C>(s1, wn, pl.sh, lo, hi);
                        {
                            const uint4 xv1 = ld_nc_v4(x_ptr0 + 64u);
                            hdlab::row8::mma_m16n8k32_s8(d[0], lo[0], lo[1], lo[2], lo[3], xv1.x, xv1.y);
                            hdlab::row8::mma_m16n8k32_s8(d[0], hi[0], hi[1], hi[2], hi[3], xv1.z, xv1.w);
                        }
                        if (has_next) {
                            w_ptr += w_step;
                            x_ptr0 += uint64_t(WK) * 128u;
                        }
                        accum_scales_nt1(d, has_next);
                    }
                }
            } else {
                // NT8 == 2u: sequential slice loads with L2::evict_first weight streaming,
                // warp-uniform packet loads, hoisted x_ptr1, and bit-exact separate mul/add
                // scale accumulation matching prefill (keeps register pressure tight for 0 spills).
                #pragma unroll 1
                for (uint32_t b = wk; b < n_blocks; b += WK) {
                    const bool has_next = (b + WK < n_blocks);
                    int32_t d[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                    uint32_t lo[4], hi[4];

                    const LaneSlice<C> s0 = load_slice_fast<C, false>(w_ptr, pl);
                    decode_slice_mma<C>(s0, wn, pl.sh, lo, hi);
                    {
                        const uint4 xv0 = ld_nc_v4(x_ptr0);
                        hdlab::row8::mma_m16n8k32_s8(d[0], lo[0], lo[1], lo[2], lo[3], xv0.x, xv0.y);
                        hdlab::row8::mma_m16n8k32_s8(d[0], hi[0], hi[1], hi[2], hi[3], xv0.z, xv0.w);
                        const uint4 xv0b = ld_nc_v4(x_ptr1);
                        hdlab::row8::mma_m16n8k32_s8(d[1], lo[0], lo[1], lo[2], lo[3], xv0b.x, xv0b.y);
                        hdlab::row8::mma_m16n8k32_s8(d[1], hi[0], hi[1], hi[2], hi[3], xv0b.z, xv0b.w);
                    }

                    const LaneSlice<C> s1 = load_slice_fast<C, false>(w_ptr + chunk_k_b, pl);
                    decode_slice_mma<C>(s1, wn, pl.sh, lo, hi);
                    {
                        const uint4 xv1 = ld_nc_v4(x_ptr0 + 64u);
                        hdlab::row8::mma_m16n8k32_s8(d[0], lo[0], lo[1], lo[2], lo[3], xv1.x, xv1.y);
                        hdlab::row8::mma_m16n8k32_s8(d[0], hi[0], hi[1], hi[2], hi[3], xv1.z, xv1.w);
                        const uint4 xv1b = ld_nc_v4(x_ptr1 + 64u);
                        hdlab::row8::mma_m16n8k32_s8(d[1], lo[0], lo[1], lo[2], lo[3], xv1b.x, xv1b.y);
                        hdlab::row8::mma_m16n8k32_s8(d[1], hi[0], hi[1], hi[2], hi[3], xv1b.z, xv1b.w);
                    }
                    const float sc0 = __ldg(sc_p0);
                    const float sc1 = __ldg(sc_p0 + n_blocks);
                    const float sc2 = sc_off2 ? __ldg(sc_p0 + sc_off2) : 0.0f;
                    const float sc3 = sc_off3 ? __ldg(sc_p0 + sc_off3) : 0.0f;
                    if (has_next) {
                        w_ptr += w_step;
                        x_ptr0 += uint64_t(WK) * 128u;
                        x_ptr1 += uint64_t(WK) * 128u;
                        sc_p0 += WK;
                    }
                    acc_f[0][0] = __fadd_rn(acc_f[0][0], __fmul_rn(sc0, __int2float_rn(d[0][0])));
                    acc_f[0][1] = __fadd_rn(acc_f[0][1], __fmul_rn(sc1, __int2float_rn(d[0][1])));
                    acc_f[0][2] = __fadd_rn(acc_f[0][2], __fmul_rn(sc0, __int2float_rn(d[0][2])));
                    acc_f[0][3] = __fadd_rn(acc_f[0][3], __fmul_rn(sc1, __int2float_rn(d[0][3])));
                    acc_f[1][0] = __fadd_rn(acc_f[1][0], __fmul_rn(sc2, __int2float_rn(d[1][0])));
                    acc_f[1][1] = __fadd_rn(acc_f[1][1], __fmul_rn(sc3, __int2float_rn(d[1][1])));
                    acc_f[1][2] = __fadd_rn(acc_f[1][2], __fmul_rn(sc2, __int2float_rn(d[1][2])));
                    acc_f[1][3] = __fadd_rn(acc_f[1][3], __fmul_rn(sc3, __int2float_rn(d[1][3])));
                }
            }
        }
    }

    union SmemEpi {
        float red[WK > 1u ? (WK - 1u) : 1u][WK > 1u ? 256 : 1][NT8 * 4u];
        float z[8][132];
    };
    __shared__ alignas(16) SmemEpi smem;

    if constexpr (WK > 1u) {
        if (wk > 0u) {
            #pragma unroll
            for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                smem.red[wk - 1u][ltid][m8 * 4u + 0u] = acc_f[m8][0];
                smem.red[wk - 1u][ltid][m8 * 4u + 1u] = acc_f[m8][1];
                smem.red[wk - 1u][ltid][m8 * 4u + 2u] = acc_f[m8][2];
                smem.red[wk - 1u][ltid][m8 * 4u + 3u] = acc_f[m8][3];
            }
        }
        __syncthreads();
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < WK - 1u; ++k) {
                #pragma unroll
                for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                    acc_f[m8][0] = __fadd_rn(acc_f[m8][0], smem.red[k][ltid][m8 * 4u + 0u]);
                    acc_f[m8][1] = __fadd_rn(acc_f[m8][1], smem.red[k][ltid][m8 * 4u + 1u]);
                    acc_f[m8][2] = __fadd_rn(acc_f[m8][2], smem.red[k][ltid][m8 * 4u + 2u]);
                    acc_f[m8][3] = __fadd_rn(acc_f[m8][3], smem.red[k][ltid][m8 * 4u + 3u]);
                }
            }
        }
        __syncthreads();
    }

    if (wk != 0u) return;

    // Re-resolve segment after K-loop (0 live regs during K-loop!).
    uint32_t seg_idx = 0u;
    uint32_t nc = blockIdx.x;
    if (grp.tab.count > 1u) {
        while (seg_idx + 1u < grp.tab.count && blockIdx.x >= grp.chunk_end[seg_idx]) ++seg_idx;
        if (seg_idx > 0u) nc = blockIdx.x - grp.chunk_end[seg_idx - 1u];
    }
    const Fitq20Weight& w = grp.tab.segments[seg_idx].weight;
    const MatrixView& out = grp.tab.segments[seg_idx].output;

    const uint32_t r_base = nc * 128u;
    const uint32_t r_loc0 = g * 16u + wn * 2u;
    const uint32_t r0 = r_base + r_loc0;
    const uint32_t r1 = r0 + 1u;
    const bool valid_r = (r0 < w.rows);
    const float sr0 = valid_r ? __ldg(w.s_row + r0) : 0.0f;
    const float sr1 = valid_r ? __ldg(w.s_row + r1) : 0.0f;

    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        const uint32_t tok_base = m8 * 8u;
        const uint32_t tok0 = tok_base + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        const float c0 = __fmul_rn(eff_c, (tok0 < M) ? x.weighted_sum[tok0] : 0.0f);
        const float c1 = __fmul_rn(eff_c, (tok1 < M) ? x.weighted_sum[tok1] : 0.0f);

        const float y0 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][0], c0), w.unit), sr0);
        const float y1 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][1], c1), w.unit), sr0);
        const float y2 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][2], c0), w.unit), sr1);
        const float y3 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][3], c1), w.unit), sr1);

        if (w.rot_out <= 1u || w.rot_out > 128u) {
            if (valid_r) {
                if (tok0 < M) {
                    write_matrix_elem(out, tok0, r0, y0);
                    write_matrix_elem(out, tok0, r1, y2);
                }
                if (tok1 < M) {
                    write_matrix_elem(out, tok1, r0, y1);
                    write_matrix_elem(out, tok1, r1, y3);
                }
            }
        } else {
            smem.z[2u * t + 0u][r_loc0]      = valid_r ? y0 : 0.0f;
            smem.z[2u * t + 0u][r_loc0 + 1u] = valid_r ? y2 : 0.0f;
            smem.z[2u * t + 1u][r_loc0]      = valid_r ? y1 : 0.0f;
            smem.z[2u * t + 1u][r_loc0 + 1u] = valid_r ? y3 : 0.0f;
            __syncthreads();
            const uint32_t tok_w = tok_base + wn;
            if (tok_w < M) {
                warp_fwht_store_row(smem.z[wn], lane, tok_w, r_base, w, out);
            }
            if constexpr (NT8 > 1u) {
                if (m8 + 1u < NT8) __syncthreads();
            }
        }
    }
}

// ============================================================================
// 5. ZERO-SHUFFLE 3-Stage cp.async Prefill IMMA (M > 8)
//    - T = 64 (W <= 32, full 128-row chunks): compile-time lanes=32 + post-loop coord recompute -> 0 spills!
//    - T = 32 (all 16 codes, full & compact 64-row tails): ~70 regs -> 0 spills across all 9 archs!
// ============================================================================
template<Code C, uint32_t T>
__global__ __launch_bounds__(256, 2)
void prefill_imma_sm80_kernel(const __grid_constant__ Fitq20Weight w, RhtA8Rows x, MatrixView out) {
    static_assert(T == 32u || T == 64u);
    constexpr bool full_only = (T == 64u);
    constexpr uint32_t NT8 = T / 8u;
    constexpr uint32_t W = geometry(C).W;
    constexpr uint32_t PktBytes = packet_bytes<C>();
    constexpr uint32_t FullChunkKBytes = 32u * W * 4u;
    constexpr float eff_c = effective_centre(C);

    union SmemUnion {
        struct {
            uint8_t w[3][FullChunkKBytes];
            uint4 x[3][T][4];
            float sc[3][T];
        } pipe;
        float z[8][132];
    };
    __shared__ alignas(16) SmemUnion smem;

    float acc_f[NT8][4];
    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        acc_f[m8][0] = 0.0f; acc_f[m8][1] = 0.0f;
        acc_f[m8][2] = 0.0f; acc_f[m8][3] = 0.0f;
    }

    // Scope K-loop temporaries so nc/mt/t_base/pl/w_base die before epilogue (0 spills across 9 archs!).
    {
        const uint32_t n_chunks = gridDim.x;
        const uint32_t m_tiles = gridDim.y;
        uint32_t nc = blockIdx.x;
        uint32_t mt = blockIdx.y;
        const uint32_t base_y = mt & ~7u;
        if (base_y + 8u <= m_tiles) {
            const uint64_t idx = uint64_t(mt - base_y) * uint64_t(n_chunks) + uint64_t(nc);
            nc = static_cast<uint32_t>(idx >> 3);
            mt = base_y + static_cast<uint32_t>(idx & 7ull);
        }

        const uint32_t tid = threadIdx.x;
        const uint32_t wn = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t g = lane >> 2;
        const uint32_t t = lane & 3u;
        const uint32_t t_base = mt * T;
        const uint32_t M = x.rows;
        const uint32_t n_blocks = x.cols >> 7;
        const uint32_t k_chunks = x.cols >> 6;

        const bool is_compact = full_only ? false : (nc * 128u + 64u == w.rows);
        const uint32_t lanes_nc = is_compact ? 16u : 32u;
        const uint32_t lane_eff = is_compact ? ((g & 3u) * 4u + t) : lane;
        const uint32_t pkt_stride = lanes_nc * PktBytes;
        const uint32_t chunk_k_b = lanes_nc * W * 4u;
        const uint32_t chunk_k_v4 = chunk_k_b >> 4;

        SlicePlan<C> pl;
        pl.init(wn, pkt_stride);

        const uint8_t* w_base = static_cast<const uint8_t*>(w.data) +
            uint64_t(nc) * k_chunks * (32ull * W * 4ull);

        auto issue_stage = [&](uint32_t st, uint32_t k64, bool load_sc) {
            const uint8_t* ws = w_base + uint64_t(k64) * chunk_k_b;
            for (uint32_t i = tid; i < chunk_k_v4; i += 256u) {
                const uint32_t dst_addr = __cvta_generic_to_shared(smem.pipe.w[st] + i * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(dst_addr), "l"(ws + i * 16u) : "memory");
            }
            if (tid < T * 4u) {
                const uint32_t r = tid >> 2;
                const uint32_t c = tid & 3u;
                const uint32_t tok = t_base + r;
                const uint32_t dst_addr = __cvta_generic_to_shared(&smem.pipe.x[st][r][c ^ (r & 3u)]);
                if (tok < M) {
                    const void* src = x.xq + uint64_t(tok) * x.cols + uint64_t(k64) * 64u + uint64_t(c) * 16u;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(dst_addr), "l"(src) : "memory");
                } else {
                    smem.pipe.x[st][r][c ^ (r & 3u)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (load_sc && tid < T) {
                const uint32_t st_tok = t_base + tid;
                const uint32_t blk = k64 >> 1;
                const uint32_t sc_addr = __cvta_generic_to_shared(&smem.pipe.sc[st][tid]);
                if (st_tok < M) {
                    const void* src_sc = x.scales + size_t(st_tok) * n_blocks + blk;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                                 :: "r"(sc_addr), "l"(src_sc) : "memory");
                } else {
                    smem.pipe.sc[st][tid] = 0.0f;
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        issue_stage(0u, 0u, true);
        issue_stage(1u, 1u, false);
        uint32_t st_rd = 0u;
        uint32_t st_wr = 2u;

        #pragma unroll 1
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            int32_t d[NT8][4];
            #pragma unroll
            for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                d[m8][0] = 0; d[m8][1] = 0; d[m8][2] = 0; d[m8][3] = 0;
            }

            // Half 0 (k64 = 2*b): at start of b, k=2*b and k=2*b+1 are always in flight -> wait_group 1!
            const uint32_t sc_slot = st_rd;
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            const bool has_next_blk = (b + 1u < n_blocks);
            if (has_next_blk) {
                issue_stage(st_wr, 2u * b + 2u, true);
            }
            {
                const LaneSlice<C> s0 = load_slice_fast<C, true>(smem.pipe.w[st_rd] + lane_eff * PktBytes, pl);
                uint32_t lo[4], hi[4];
                decode_slice_mma<C>(s0, wn, pl.sh, lo, hi);
                #pragma unroll
                for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                    const uint4 xv = smem.pipe.x[st_rd][m8 * 8u + g][t ^ (g & 3u)];
                    hdlab::row8::mma_m16n8k32_s8(d[m8], lo[0], lo[1], lo[2], lo[3], xv.x, xv.y);
                    hdlab::row8::mma_m16n8k32_s8(d[m8], hi[0], hi[1], hi[2], hi[3], xv.z, xv.w);
                }
            }
            st_rd = (st_rd == 2u) ? 0u : (st_rd + 1u);
            st_wr = (st_wr == 2u) ? 0u : (st_wr + 1u);

            // Half 1 (k64 = 2*b + 1): if has_next_blk, 2 groups in flight -> wait_group 1; else 1 group -> wait_group 0!
            if (has_next_blk) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
                __syncthreads();
                issue_stage(st_wr, 2u * b + 3u, false);
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
            }
            {
                const LaneSlice<C> s1 = load_slice_fast<C, true>(smem.pipe.w[st_rd] + lane_eff * PktBytes, pl);
                uint32_t lo[4], hi[4];
                decode_slice_mma<C>(s1, wn, pl.sh, lo, hi);
                #pragma unroll
                for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                    const uint4 xv = smem.pipe.x[st_rd][m8 * 8u + g][t ^ (g & 3u)];
                    hdlab::row8::mma_m16n8k32_s8(d[m8], lo[0], lo[1], lo[2], lo[3], xv.x, xv.y);
                    hdlab::row8::mma_m16n8k32_s8(d[m8], hi[0], hi[1], hi[2], hi[3], xv.z, xv.w);
                }
            }
            st_rd = (st_rd == 2u) ? 0u : (st_rd + 1u);
            st_wr = (st_wr == 2u) ? 0u : (st_wr + 1u);

            #pragma unroll
            for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                const float sc0 = smem.pipe.sc[sc_slot][m8 * 8u + 2u * t];
                const float sc1 = smem.pipe.sc[sc_slot][m8 * 8u + 2u * t + 1u];
                acc_f[m8][0] = __fadd_rn(acc_f[m8][0], __fmul_rn(sc0, __int2float_rn(d[m8][0])));
                acc_f[m8][1] = __fadd_rn(acc_f[m8][1], __fmul_rn(sc1, __int2float_rn(d[m8][1])));
                acc_f[m8][2] = __fadd_rn(acc_f[m8][2], __fmul_rn(sc0, __int2float_rn(d[m8][2])));
                acc_f[m8][3] = __fadd_rn(acc_f[m8][3], __fmul_rn(sc1, __int2float_rn(d[m8][3])));
            }
        }
    }

    // Recompute epilogue coordinates AFTER K-loop!
    const uint32_t n_chunks = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    uint32_t nc = blockIdx.x;
    uint32_t mt = blockIdx.y;
    const uint32_t base_y = mt & ~7u;
    if (base_y + 8u <= m_tiles) {
        const uint64_t idx = uint64_t(mt - base_y) * uint64_t(n_chunks) + uint64_t(nc);
        nc = static_cast<uint32_t>(idx >> 3);
        mt = base_y + static_cast<uint32_t>(idx & 7ull);
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t wn = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t t_base = mt * T;
    const uint32_t M = x.rows;

    const uint32_t r_base = nc * 128u;
    const uint32_t r_loc0 = g * 16u + wn * 2u;
    const uint32_t r0 = r_base + r_loc0;
    const uint32_t r1 = r0 + 1u;
    const bool valid_r = full_only ? true : (r0 < w.rows);
    const float sr0 = valid_r ? __ldg(w.s_row + r0) : 0.0f;
    const float sr1 = valid_r ? __ldg(w.s_row + r1) : 0.0f;

    if (w.rot_out > 1u && w.rot_out <= 128u) {
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        const uint32_t tok_base = t_base + m8 * 8u;
        if (tok_base >= M) break;
        const uint32_t tok0 = tok_base + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        const float c0 = __fmul_rn(eff_c, (tok0 < M) ? x.weighted_sum[tok0] : 0.0f);
        const float c1 = __fmul_rn(eff_c, (tok1 < M) ? x.weighted_sum[tok1] : 0.0f);

        const float y0 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][0], c0), w.unit), sr0);
        const float y1 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][1], c1), w.unit), sr0);
        const float y2 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][2], c0), w.unit), sr1);
        const float y3 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][3], c1), w.unit), sr1);

        if (w.rot_out <= 1u || w.rot_out > 128u) {
            if (valid_r) {
                if (tok0 < M) {
                    write_matrix_elem(out, tok0, r0, y0);
                    write_matrix_elem(out, tok0, r1, y2);
                }
                if (tok1 < M) {
                    write_matrix_elem(out, tok1, r0, y1);
                    write_matrix_elem(out, tok1, r1, y3);
                }
            }
        } else {
            smem.z[2u * t + 0u][r_loc0]      = valid_r ? y0 : 0.0f;
            smem.z[2u * t + 0u][r_loc0 + 1u] = valid_r ? y2 : 0.0f;
            smem.z[2u * t + 1u][r_loc0]      = valid_r ? y1 : 0.0f;
            smem.z[2u * t + 1u][r_loc0 + 1u] = valid_r ? y3 : 0.0f;
            __syncthreads();
            const uint32_t tok_w = tok_base + wn;
            if (tok_w < M) {
                warp_fwht_store_row(smem.z[wn], lane, tok_w, r_base, w, out);
            }
            __syncthreads();
        }
    }
}
// ============================================================================
// 6. ZERO-SHUFFLE 2-Stage Full-128K-Block Prefill IMMA (T in {64, 128}, GroupLaunch)
//    - T=64 (W <= 32) and T=128 (W <= 28), full 128-row chunks, <= 48,128 B static SMEM -> 2 CTAs/SM!
//    - const __grid_constant__ grp & x + #pragma unroll 1 in issue_block + d[4] (4 regs!)
//      -> T=64 ~78 regs, T=128 ~112 regs -> STRICT STACK:0 LOCAL:0 across ALL 9 archs (sm_80..sm_121)!
// ============================================================================
template<Code C, uint32_t T>
__global__ __launch_bounds__(256, 2)
void prefill_imma_sm80_block_kernel(const __grid_constant__ GroupLaunch grp,
                                    const __grid_constant__ RhtA8Rows x) {
    static_assert(T == 64u || T == 128u);
    static_assert((T == 64u && geometry(C).W <= 32u) || (T == 128u && geometry(C).W <= 28u));
    constexpr uint32_t NT8 = T / 8u;
    constexpr uint32_t W = geometry(C).W;
    constexpr uint32_t PktBytes = packet_bytes<C>();
    constexpr uint32_t HalfWBytes = 32u * W * 4u;
    constexpr uint32_t BlockWBytes = 2u * HalfWBytes;
    constexpr uint32_t BlockWV4 = BlockWBytes >> 4;
    constexpr uint32_t XLoadIters = (T * 8u) / 256u; // 2 for T=64, 4 for T=128
    constexpr uint32_t BandShift = (T == 128u) ? 2u : 3u; // 4-band (T=128) or 8-band (T=64) L2 swizzle
    constexpr uint32_t BandMask = (1u << BandShift) - 1u;
    constexpr float eff_c = effective_centre(C);

    union SmemUnion {
        struct {
            uint8_t w[2][BlockWBytes];
            uint4 x[2][T][8];
            float sc[2][T];
        } pipe;
        float z[8][132];
    };
    static_assert(sizeof(SmemUnion) <= 49152u);
    __shared__ alignas(16) SmemUnion smem;

    float acc_f[NT8][4];
    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        acc_f[m8][0] = 0.0f; acc_f[m8][1] = 0.0f;
        acc_f[m8][2] = 0.0f; acc_f[m8][3] = 0.0f;
    }

    {
        const uint32_t total_chunks = grp.chunk_end[grp.tab.count - 1u];
        const uint32_t m_tiles = gridDim.y;
        uint32_t gnc = blockIdx.x;
        uint32_t mt = blockIdx.y;
        const uint32_t base_y = mt & ~BandMask;
        if (base_y + (BandMask + 1u) <= m_tiles) {
            const uint32_t idx = (mt - base_y) * total_chunks + gnc;
            gnc = idx >> BandShift;
            mt = base_y + (idx & BandMask);
        }

        uint32_t seg_idx = 0u;
        uint32_t nc = gnc;
        if (grp.tab.count > 1u) {
            while (seg_idx + 1u < grp.tab.count && gnc >= grp.chunk_end[seg_idx]) ++seg_idx;
            if (seg_idx > 0u) nc = gnc - grp.chunk_end[seg_idx - 1u];
        }
        const Fitq20Weight& w = grp.tab.segments[seg_idx].weight;

        const uint32_t t_base = mt * T;
        const uint32_t M = x.rows;
        const uint32_t n_blocks = x.cols >> 7;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
        const uint32_t tid = threadIdx.x;
        const uint32_t wn = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t g = lane >> 2;
        const uint32_t t = lane & 3u;
#endif

        SlicePlan<C> pl;
        pl.init(threadIdx.x >> 5, 32u * PktBytes);

        const uint8_t* w_base = static_cast<const uint8_t*>(w.data) +
            uint64_t(nc) * n_blocks * BlockWBytes;

        auto issue_block = [&](uint32_t st, uint32_t blk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            const uint32_t tid = threadIdx.x;
#endif
            const uint8_t* ws = w_base + uint64_t(blk) * BlockWBytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            #pragma unroll 1
#endif
            for (uint32_t i = tid; i < BlockWV4; i += 256u) {
                const uint32_t dst_addr = __cvta_generic_to_shared(smem.pipe.w[st] + i * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(dst_addr), "l"(ws + i * 16u) : "memory");
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            #pragma unroll 1
#else
            #pragma unroll
#endif
            for (uint32_t it = 0u; it < XLoadIters; ++it) {
                const uint32_t i = it * 256u + tid;
                const uint32_t r = i >> 3;
                const uint32_t hc = i & 7u;
                const uint32_t tok = t_base + r;
                const uint32_t swz = hc ^ (r & 7u);
                if (tok < M) {
                    const uint32_t dst_addr = __cvta_generic_to_shared(&smem.pipe.x[st][r][swz]);
                    const void* src = x.xq + uint64_t(tok) * x.cols + uint64_t(blk) * 128u + uint64_t(hc) * 16u;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(dst_addr), "l"(src) : "memory");
                } else {
                    smem.pipe.x[st][r][swz] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < T) {
                const uint32_t st_tok = t_base + tid;
                if (st_tok < M) {
                    const uint32_t sc_addr = __cvta_generic_to_shared(&smem.pipe.sc[st][tid]);
                    const void* src_sc = x.scales + size_t(st_tok) * n_blocks + blk;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                                 :: "r"(sc_addr), "l"(src_sc) : "memory");
                } else {
                    smem.pipe.sc[st][tid] = 0.0f;
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        issue_block(0u, 0u);
        #pragma unroll 1
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const uint32_t st = b & 1u;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (b + 1u < n_blocks) {
                issue_block(st ^ 1u, b + 1u);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            const uint32_t wn = threadIdx.x >> 5;
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t g = lane >> 2;
            const uint32_t t = lane & 3u;
#endif

            uint32_t lo0[4], hi0[4], lo1[4], hi1[4];
            {
                const LaneSlice<C> s0 = load_slice_fast<C, true>(smem.pipe.w[st] + lane * PktBytes, pl);
                decode_slice_mma<C>(s0, wn, pl.sh, lo0, hi0);
                const LaneSlice<C> s1 = load_slice_fast<C, true>(smem.pipe.w[st] + HalfWBytes + lane * PktBytes, pl);
                decode_slice_mma<C>(s1, wn, pl.sh, lo1, hi1);
            }

            const uint32_t swz0 = t ^ g;
            const uint32_t swz1 = (4u + t) ^ g;
            #pragma unroll
            for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                int32_t d[4] = {0, 0, 0, 0};
                const uint4 xv0 = smem.pipe.x[st][m8 * 8u + g][swz0];
                hdlab::row8::mma_m16n8k32_s8(d, lo0[0], lo0[1], lo0[2], lo0[3], xv0.x, xv0.y);
                hdlab::row8::mma_m16n8k32_s8(d, hi0[0], hi0[1], hi0[2], hi0[3], xv0.z, xv0.w);
                const uint4 xv1 = smem.pipe.x[st][m8 * 8u + g][swz1];
                hdlab::row8::mma_m16n8k32_s8(d, lo1[0], lo1[1], lo1[2], lo1[3], xv1.x, xv1.y);
                hdlab::row8::mma_m16n8k32_s8(d, hi1[0], hi1[1], hi1[2], hi1[3], xv1.z, xv1.w);

                const float sc0 = smem.pipe.sc[st][m8 * 8u + 2u * t];
                const float sc1 = smem.pipe.sc[st][m8 * 8u + 2u * t + 1u];
                acc_f[m8][0] = __fadd_rn(acc_f[m8][0], __fmul_rn(sc0, __int2float_rn(d[0])));
                acc_f[m8][1] = __fadd_rn(acc_f[m8][1], __fmul_rn(sc1, __int2float_rn(d[1])));
                acc_f[m8][2] = __fadd_rn(acc_f[m8][2], __fmul_rn(sc0, __int2float_rn(d[2])));
                acc_f[m8][3] = __fadd_rn(acc_f[m8][3], __fmul_rn(sc1, __int2float_rn(d[3])));
            }
        }
    }

    const uint32_t total_chunks = grp.chunk_end[grp.tab.count - 1u];
    const uint32_t m_tiles = gridDim.y;
    uint32_t gnc = blockIdx.x;
    uint32_t mt = blockIdx.y;
    const uint32_t base_y = mt & ~BandMask;
    if (base_y + (BandMask + 1u) <= m_tiles) {
        const uint32_t idx = (mt - base_y) * total_chunks + gnc;
        gnc = idx >> BandShift;
        mt = base_y + (idx & BandMask);
    }
    uint32_t seg_idx = 0u;
    uint32_t nc = gnc;
    if (grp.tab.count > 1u) {
        while (seg_idx + 1u < grp.tab.count && gnc >= grp.chunk_end[seg_idx]) ++seg_idx;
        if (seg_idx > 0u) nc = gnc - grp.chunk_end[seg_idx - 1u];
    }
    const Fitq20Weight& w = grp.tab.segments[seg_idx].weight;
    const MatrixView& out = grp.tab.segments[seg_idx].output;

    const uint32_t tid = threadIdx.x;
    const uint32_t wn = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t t_base = mt * T;
    const uint32_t M = x.rows;

    const uint32_t r_base = nc * 128u;
    const uint32_t r_loc0 = g * 16u + wn * 2u;
    const uint32_t r0 = r_base + r_loc0;
    const uint32_t r1 = r0 + 1u;
    const float sr0 = __ldg(w.s_row + r0);
    const float sr1 = __ldg(w.s_row + r1);

    if (w.rot_out > 1u && w.rot_out <= 128u) {
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        const uint32_t tok_base = t_base + m8 * 8u;
        if (tok_base >= M) break;
        const uint32_t tok0 = tok_base + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        const float c0 = __fmul_rn(eff_c, (tok0 < M) ? x.weighted_sum[tok0] : 0.0f);
        const float c1 = __fmul_rn(eff_c, (tok1 < M) ? x.weighted_sum[tok1] : 0.0f);

        const float y0 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][0], c0), w.unit), sr0);
        const float y1 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][1], c1), w.unit), sr0);
        const float y2 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][2], c0), w.unit), sr1);
        const float y3 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][3], c1), w.unit), sr1);

        if (w.rot_out <= 1u || w.rot_out > 128u) {
            if (tok0 < M) {
                write_matrix_elem(out, tok0, r0, y0);
                write_matrix_elem(out, tok0, r1, y2);
            }
            if (tok1 < M) {
                write_matrix_elem(out, tok1, r0, y1);
                write_matrix_elem(out, tok1, r1, y3);
            }
        } else {
            smem.z[2u * t + 0u][r_loc0]      = y0;
            smem.z[2u * t + 0u][r_loc0 + 1u] = y2;
            smem.z[2u * t + 1u][r_loc0]      = y1;
            smem.z[2u * t + 1u][r_loc0 + 1u] = y3;
            __syncthreads();
            const uint32_t tok_w = tok_base + wn;
            if (tok_w < M) {
                warp_fwht_store_row(smem.z[wn], lane, tok_w, r_base, w, out);
            }
            __syncthreads();
        }
    }
}
} // namespace sm80
