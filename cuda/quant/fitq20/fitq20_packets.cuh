// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included inside hdlab::fitq20::gpu::sm80.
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
        cw = detail::q3_nibble_sum(A, Bw);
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
