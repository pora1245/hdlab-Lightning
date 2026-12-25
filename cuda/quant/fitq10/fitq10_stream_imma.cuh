#pragma once

// Zero-SMEM-pipeline HBM-streaming IMMA.16832 dense kernels for plain8 and t2 through t6
// at T=8/16, with plain8 and split packed projections at T=32.
//
// Key SM80 HBM saturation properties (verified against 2,150.4 GB/s GPU 1 SOL &
// 2,080.4 GB/s lm_head / 1,445.6 GB/s 48-layer cold graph SOL):
//   * WN = 8 warps along M = 128 (J = 1 per warp -> 4/8/16 acc regs at T=8/16/32).
//   * WK in {1, 2, 4} in-CTA K-groups (256t / 512t / 1024t):
//       - WK=4 (1024t = 32 warps/CTA) on <=160 CTA grids (e.g., 120-CTA out_proj/o_proj,
//         128-CTA qkv+z, 96-CTA q_proj) keeps 3,072-4,096 active warps (32 warps/SM!)
//         across all SMs without extra global split-K workspace!
//       - WK=2 (512t = 16 warps/CTA) on 161..383 CTA grids -> 32 warps/SM (2 CTAs/SM).
//       - WK=1 (256t = 8 warps/CTA) on >=384 CTA grids (e.g., 1940-CTA lm_head) -> 32 warps/SM (4 CTAs/SM).
//   * ZERO weight SMEM, ZERO activation SMEM, ZERO cp.async, ZERO K-loop __syncthreads().
//   * Explicit Depth-deep register software pipeline with running byte pointers and single
//     loop counter (0 IMAD.WIDE in inner loop, 0 BRX jump tables, 0 register spills).
//   * Prefer eviction of streamed packets in L2. Keep shared coarse words and x.xq cached.
//   * Bit-identical (--fmad=false --ftz=false) to mma_kernel and dense_fast_kernel.

__device__ __forceinline__ uint4 stream_private_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}

template<bool Fine = false>
__device__ __forceinline__ uint4 stream_ld_nc_v4(const void* p) {
    uint4 v;
    if constexpr (Fine) {
        asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(l2_evict_first_policy()));
    } else {
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}

template<bool Fine = false>
__device__ __forceinline__ uint2 stream_ld_nc_v2(const void* p) {
    uint2 v;
    if constexpr (Fine) {
        asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p), "l"(l2_evict_first_policy()));
    } else {
        asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p));
    }
    return v;
}

template<bool Fine = false>
__device__ __forceinline__ uint32_t stream_ld_nc_u32(const void* p) {
    uint32_t v;
    if constexpr (Fine) {
        asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                     : "=r"(v)
                     : "l"(p), "l"(l2_evict_first_policy()));
    } else {
        asm volatile("ld.global.nc.u32 %0, [%1];"
                     : "=r"(v)
                     : "l"(p));
    }
    return v;
}

template<Code C>
struct StreamPack;

template<>
struct StreamPack<Code::plain8> {
    uint4 even, odd;
};

template<>
struct StreamPack<Code::t6> {
    uint32_t prev, even, odd;
    uint4 fine;
};

template<>
struct StreamPack<Code::t2> : T2Pair {};

template<>
struct StreamPack<Code::t3> : T3Pair {};

template<>
struct StreamPack<Code::t4> {
    uint32_t prev, even, odd, f0, f1;
};

template<>
struct StreamPack<Code::t5> {
    uint32_t prev, even, odd, f0, f1, f2;
};

template<unsigned T, Code C, bool Split>
HDLAB_HD constexpr unsigned stream_depth() {
    if constexpr (T == 8u) {
        return C == Code::plain8 ? 4u : ((C == Code::t6 || C == Code::t4) ? 3u : 2u);
    } else if constexpr (T == 16u) {
        return (C == Code::plain8 && !Split) ? 3u : 2u;
    } else {
        return Split || C != Code::plain8 ? 1u : 2u;
    }
}

template<unsigned T, unsigned WK>
struct alignas(16) StreamSmem {
    float z[8][132];
    uint32_t last;
};

template<unsigned T>
struct alignas(16) StreamSmem<T, 2u> {
    Acc red[T / 8u][256];
    float z[8][132];
    uint32_t last;
};

template<unsigned T>
struct alignas(16) StreamSmem<T, 4u> {
    Acc red[3][T / 8u][256];
    float z[8][132];
    uint32_t last;
};

template<unsigned T, Code C, unsigned WK, bool Split, bool Independent, bool Mixed, bool Full,
         unsigned Lanes = 32, bool Compact = false>
__device__ __forceinline__ void stream_product(const Segment& seg0, unsigned c0, unsigned idx0,
                                               RhtRows x, SplitK split, Acc (&d)[T / 8u]) {
    static_assert(C == Code::plain8 || C == Code::t2 || C == Code::t3 || C == Code::t4 || C == Code::t5 || C == Code::t6);
    constexpr bool reuse_x = Compact && T == 8;
    constexpr unsigned W = tile_words(C);
    static_assert(Lanes == 32 || Lanes == 16);
    constexpr unsigned Packet = Lanes * 16u;
    constexpr unsigned TileBytes = Lanes * W * 4u;
    // The masked split CTA has only 64 registers per thread. CUDA 13
    // also spills the second t5 stage on SM80.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    constexpr bool heavy = C == Code::t6 || C == Code::t5;
#else
    constexpr bool heavy = C == Code::t6;
#endif
    constexpr bool shallow = Lanes == 16 || Mixed || (!Full && T == 16 && Split && WK == 2 && heavy);
    constexpr unsigned Depth = shallow ? 1u : stream_depth<T, C, Split>();
    constexpr unsigned Slices = T / 8u;
    const unsigned tid = threadIdx.x;
    const unsigned ltid = WK == 1u ? tid : (tid & 255u);
    const unsigned wk = WK == 1u ? 0u : (tid >> 8);
    const unsigned wn = ltid >> 5;   // 0..7 (j = wn)
    const unsigned lane = ltid & 31u;
    const unsigned g = lane >> 2;    // 0..7
    const unsigned t = lane & 3u;    // 0..3

    // Compute initial pointers, then let chunk/index/token/n_rows die during the K-loop
    // (recomputed cheaply from __grid_constant__ table afterwards to keep <= 64 regs, 0 spills).
    const uint8_t* w_load;
    const uint8_t* x_comp;
    unsigned total;
    unsigned x_mask = 0u;
    int32_t d_prev_t4 = 0;
    {
        const RhtRows x0 = Independent ? projection_rows(x, idx0) : x;
        const unsigned k_tiles = seg0.weight.layout.k_tiles();
        const unsigned begin = Split ? (k_tiles * blockIdx.z / split.splits) : 0u;
        const unsigned end = Split ? (k_tiles * (blockIdx.z + 1u) / split.splits) : k_tiles;
        total = (end > begin + wk) ? ((end - (begin + wk) + WK - 1u) / WK) : 0u;
        // Preceding chunks are full. The compact final chunk has half
        // the K and packet strides. Duplicate its low lanes for IMMA:
        // g >= 4 produces only rows >= 64, discarded by the epilogue.
        w_load = seg0.weight.data +
            uint64_t(c0) * uint64_t(k_tiles) * (32u * W * 4u) +
            uint64_t(begin + wk) * TileBytes +
            (lane % Lanes) * 16u;
        if constexpr (C == Code::plain8) w_load += (2u * wn) * Packet;
        else if constexpr (C == Code::t4 || C == Code::t2) {
            const unsigned pkt_c = wn >> 1;
            const bool odd_j = (wn & 1u) != 0u;
            w_load += pkt_c * Packet + (odd_j ? 8u : 0u);
            d_prev_t4 = odd_j ? -4 : (pkt_c == 0u ? 3 * int(Packet) + 12 : 12 - int(Packet));
        }
        const unsigned tok0 = blockIdx.y * T;
#pragma unroll
        for (unsigned v = 0; v < Slices; ++v) {
            if (tok0 + 8u * v + g < x0.rows) x_mask |= (1u << v);
        }
        // In the single-slice stream inactive tokens can reuse a live
        // row. This removes predication and zero fills from the K loop.
        const unsigned x_row = reuse_x ? min(tok0 + g, x0.rows - 1u) : tok0 + g;
        x_comp = reinterpret_cast<const uint8_t*>(x0.xq) +
            uint64_t(x_row) * x0.stride +
            uint64_t(begin + wk) * 64u +
            t * 16u;
    }

    const unsigned x_step8 = 8u * x.stride;

    auto load_w = [&](const uint8_t* p) -> StreamPack<C> {
        if constexpr (C == Code::plain8) {
            return {stream_private_v4(p), stream_private_v4(p + Packet)};
        } else if constexpr (C == Code::t2) {
            uint32_t prev, ev, od;
            if (wn & 1u) {
                const uint4 c = stream_ld_nc_v4(p - 8u);
                prev = c.y; ev = c.z; od = c.w;
            } else {
                const uint2 c = stream_ld_nc_v2(p);
                prev = stream_ld_nc_u32(p + d_prev_t4);
                ev = c.x; od = c.y;
            }
            return {{prev, ev, od}};
        } else if constexpr (C == Code::t3) {
            auto word = [&](unsigned i) {
                return stream_ld_nc_u32(p + (i >> 2) * Packet + (i & 3u) * 4u);
            };
            const unsigned i = 3u * wn;
            return {{word((i + 23u) % 24u), word(i), word(i + 1), word(i + 2)}};
        } else if constexpr (C == Code::t4) {
            uint32_t prev, ev, od;
            if (wn & 1u) {
                // Previous, even and odd words share the same 16-byte lane packet.
                const uint4 c = stream_ld_nc_v4(p - 8u);
                prev = c.y; ev = c.z; od = c.w;
            } else {
                const uint2 c = stream_ld_nc_v2(p);
                prev = stream_ld_nc_u32(p + d_prev_t4);
                ev = c.x; od = c.y;
            }
            const uint2 f = stream_ld_nc_v2<true>(p + 4u * Packet);
            return {prev, ev, od, f.x, f.y};
        } else if constexpr (C == Code::t6) {
            const unsigned pkt_c = wn >> 1;
            const bool odd_j = (wn & 1u) != 0u;
            StreamPack<Code::t6> wp;
            const auto* fine = p + (4u + wn) * Packet;
            wp.fine = stream_private_v4(fine);
            if (odd_j) {
                const uint4 c = stream_ld_nc_v4(p + pkt_c * Packet);
                wp.prev = c.y; wp.even = c.z; wp.odd = c.w;
            } else {
                const uint2 c2 = stream_ld_nc_v2(p + pkt_c * Packet);
                wp.even = c2.x; wp.odd = c2.y;
                wp.prev = stream_ld_nc_u32(p + ((pkt_c + 3u) & 3u) * Packet + 12u);
            }
            return wp;
        } else {
            const unsigned pkt_c = wn >> 1;
            const bool odd_j = (wn & 1u) != 0u;
            StreamPack<Code::t5> wp;
            if (odd_j) {
                const uint4 c = stream_ld_nc_v4(p + pkt_c * Packet);
                wp.prev = c.y; wp.even = c.z; wp.odd = c.w;
            } else {
                const uint2 c2 = stream_ld_nc_v2(p + pkt_c * Packet);
                wp.even = c2.x; wp.odd = c2.y;
                wp.prev = stream_ld_nc_u32(p + ((pkt_c + 3u) & 3u) * Packet + 12u);
            }
            // Adjacent t5 warps share sectors. Retain L1 reuse for fine words.
            const unsigned base_f = 4u + 3u * (wn >> 2);
            const unsigned sub = wn & 3u;
            if (sub == 0u || sub == 3u) {
                const uint4 a = stream_ld_nc_v4<true>(p + (base_f + (sub == 3u ? 2u : 0u)) * Packet);
                wp.f0 = (sub == 0u) ? a.x : a.y;
                wp.f1 = (sub == 0u) ? a.y : a.z;
                wp.f2 = (sub == 0u) ? a.z : a.w;
            } else {
                const uint32_t u = stream_ld_nc_u32<true>(p + ((sub == 1u) ? (base_f * Packet + 12u) : ((base_f + 2u) * Packet)));
                const uint2 v2 = stream_ld_nc_v2<true>(p + (base_f + 1u) * Packet + ((sub == 2u) ? 8u : 0u));
                wp.f0 = (sub == 1u) ? u : v2.x;
                wp.f1 = (sub == 1u) ? v2.x : v2.y;
                wp.f2 = (sub == 1u) ? v2.y : u;
            }
            return wp;
        }
    };

    auto consume = [&](const StreamPack<C>& wp, const uint8_t* xp) {
        Frag lo, hi;
        if constexpr (C == Code::plain8) {
            lo = {wp.even.x, wp.odd.x, wp.even.y, wp.odd.y};
            hi = {wp.even.z, wp.odd.z, wp.even.w, wp.odd.w};
        } else if constexpr (C == Code::t2 || C == Code::t3) {
            wp.fragments(lo, hi);
        } else if constexpr (C == Code::t6) {
            lo = {t6_step<0>(wp.prev, wp.even, wp.fine.x), t6_step<0>(wp.even, wp.odd, wp.fine.z),
                  t6_step<1>(wp.prev, wp.even, wp.fine.x), t6_step<1>(wp.even, wp.odd, wp.fine.z)};
            hi = {t6_step<2>(wp.prev, wp.even, wp.fine.y), t6_step<2>(wp.even, wp.odd, wp.fine.w),
                  t6_step<3>(wp.prev, wp.even, wp.fine.y), t6_step<3>(wp.even, wp.odd, wp.fine.w)};
        } else if constexpr (C == Code::t4) {
            const TrellisPair<Code::t4> pair{wp.prev, wp.even, wp.odd, wp.f0, wp.f1, 0u};
            lo = pair.fragment(0);
            hi = pair.fragment(1);
        } else {
            const TrellisPair<Code::t5> pair{wp.prev, wp.even, wp.odd, wp.f0, wp.f1, wp.f2};
            lo = pair.fragment(0);
            hi = pair.fragment(1);
        }
        if constexpr (Slices == 1u) {
            const uint4 b0 = reuse_x || (x_mask & 1u)
                ? __ldg(reinterpret_cast<const uint4*>(xp)) : make_uint4(0u, 0u, 0u, 0u);
            mma_u8s8(d[0], lo, b0.x, b0.y);
            mma_u8s8(d[0], hi, b0.z, b0.w);
        } else {
#pragma unroll
            for (unsigned v = 0; v < Slices; ++v) {
                const uint4 b = Full || (x_mask & (1u << v))
                    ? __ldg(reinterpret_cast<const uint4*>(xp + uint64_t(v) * x_step8))
                    : make_uint4(0u, 0u, 0u, 0u);
                mma_u8s8(d[v], lo, b.x, b.y);
                mma_u8s8(d[v], hi, b.z, b.w);
            }
        }
    };

    // Depth-deep continuous register software pipeline (0 CTA barriers in K-loop).
    if constexpr (Depth == 1u) {
#pragma unroll 1
        for (unsigned it = 0; it < total; ++it) {
            const StreamPack<C> wp = load_w(w_load);
            w_load += WK * TileBytes;
            consume(wp, x_comp);
            x_comp += WK * 64u;
        }
    } else if (total >= Depth) {
        StreamPack<C> ring[Depth];
        unsigned rem_load = total - Depth;
#pragma unroll
        for (unsigned st = 0; st < Depth; ++st) {
            ring[st] = load_w(w_load);
            w_load += WK * TileBytes;
        }
#pragma unroll 1
        while (rem_load >= Depth) {
#pragma unroll
            for (unsigned st = 0; st < Depth; ++st) {
                consume(ring[st], x_comp);
                x_comp += WK * 64u;
                ring[st] = load_w(w_load);
                w_load += WK * TileBytes;
            }
            rem_load -= Depth;
        }
#pragma unroll
        for (unsigned st = 0; st < Depth; ++st) {
            consume(ring[st], x_comp);
            x_comp += WK * 64u;
            if (st < rem_load) {
                ring[st] = load_w(w_load);
                w_load += WK * TileBytes;
            }
        }
#pragma unroll
        for (unsigned st = 0; st < Depth - 1u; ++st) {
            if (st < rem_load) {
                consume(ring[st], x_comp);
                x_comp += WK * 64u;
            }
        }
    } else if (total > 0u) {
#pragma unroll 1
        for (unsigned it = 0; it < total; ++it) {
            const StreamPack<C> wp = load_w(w_load);
            w_load += WK * TileBytes;
            consume(wp, x_comp);
            x_comp += WK * 64u;
        }
    }
}

HDLAB_HD constexpr unsigned stream_min_blocks(unsigned t, Code c, unsigned wk,
                                               bool split, bool independent, bool full, bool compact) {
    if (compact) {
        // The two constant-stride paths share the epilogue. Allow extra
        // registers only for variants that spill with CUDA 13.
        const bool heavy = c == Code::t6 || c == Code::plain8;
        const unsigned blocks = split && (t >= 16 || heavy) ? 3 : 4;
        return sm120_min_blocks(blocks, (t == 16 && c == (split ? Code::t6 : Code::plain8)) ||
                                        hdlab::sm90_relax_blocks(2) == 1);
    }
    const unsigned blocks = !full && t >= 16 && split && wk == 1 ? 3 : 4 / wk;
    const bool plain = t == 8 && c == Code::plain8 && wk == 1 && split;
    const bool packed = t == 16 && ((c == Code::t5 && full) ||
                                    (c == Code::t6 && wk == 2 && (full || !split)));
    return sm120_min_blocks(blocks, (!independent && (plain || packed)) ||
                                    hdlab::sm90_relax_blocks(2) == 1);
}

template<unsigned T, Code C, unsigned WK, bool Split, bool Independent = false, bool Full = false,
         bool CompactTail = false>
__global__ __launch_bounds__(256u * WK, stream_min_blocks(T, C, WK, Split, Independent, Full, CompactTail))
void dense_stream_kernel(const __grid_constant__ SegTab table, RhtRows x, SplitK split,
                         const uint32_t* skip) {
    if (skip && *skip) return;
    static_assert(T == 8u || T == 16u || T == 32u);
    static_assert(WK == 1u || WK == 2u || (WK == 4u && T == 8u));
    static_assert(!Full || (Split && T >= 16 && C != Code::invalid && !Independent));
    constexpr unsigned Threads = 256u * WK;
    constexpr unsigned Slices = T / 8u;
    __shared__ StreamSmem<T, WK> s;

    if (blockIdx.y * T >= x.rows) return;

    Acc d[Slices]{};
    if constexpr (CompactTail) {
        static_assert(WK == 1 && !Full && !Independent && C != Code::invalid);
        // One segment. Select a constant packet stride before the K loop.
        const auto& seg = table.segments[0];
        if (blockIdx.x + 1u == gridDim.x)
            stream_product<T, C, WK, Split, false, false, false, 16, true>(seg, blockIdx.x, 0, x, split, d);
        else
            stream_product<T, C, WK, Split, false, false, false, 32, true>(seg, blockIdx.x, 0, x, split, d);
    } else {
        unsigned chunk = blockIdx.x, index = 0u;
        while (chunk >= ceil_div(table.segments[index].output.columns, M_CTA))
            chunk -= ceil_div(table.segments[index++].output.columns, M_CTA);
        const auto& seg = table.segments[index];
        // Mixed tables resolve once per CTA, outside the register pipeline.
        auto product = [&]<Code Codec>() {
            stream_product<T, Codec, WK, Split, Independent, C == Code::invalid, Full>(seg, chunk, index, x, split, d);
        };
        if constexpr (C == Code::invalid) {
            switch (seg.weight.layout.code) {
            case Code::plain8: product.template operator()<Code::plain8>(); break;
            case Code::t2: product.template operator()<Code::t2>(); break;
            case Code::t3: product.template operator()<Code::t3>(); break;
            case Code::t4: product.template operator()<Code::t4>(); break;
            case Code::t5: product.template operator()<Code::t5>(); break;
            case Code::t6: product.template operator()<Code::t6>(); break;
            default: return;
            }
        } else product.template operator()<C>();
    }

    // Re-read threadIdx.x after K-loop so lane/wn/wk/g are not kept live across K-loop.
    const unsigned etid = threadIdx.x;
    const unsigned eltid = WK == 1u ? etid : (etid & 255u);
    const unsigned ewk = WK == 1u ? 0u : (etid >> 8);
    const unsigned ewn = eltid >> 5;
    const unsigned elane = eltid & 31u;
    const unsigned eg = elane >> 2;

    // In-CTA WK reduction (1 single barrier when WK > 1).
    if constexpr (WK == 2u) {
        if (ewk == 1u) {
#pragma unroll
            for (unsigned v = 0; v < Slices; ++v) s.red[v][eltid] = d[v];
        }
        __syncthreads();
        if (ewk == 0u) {
#pragma unroll
            for (unsigned v = 0; v < Slices; ++v) {
                const Acc other = s.red[v][eltid];
                d[v].x += other.x; d[v].y += other.y;
                d[v].z += other.z; d[v].w += other.w;
            }
        }
    } else if constexpr (WK == 4u) {
        if (ewk > 0u) {
#pragma unroll
            for (unsigned v = 0; v < Slices; ++v) s.red[ewk - 1u][v][eltid] = d[v];
        }
        __syncthreads();
        if (ewk == 0u) {
#pragma unroll
            for (unsigned k = 0; k < 3u; ++k) {
#pragma unroll
                for (unsigned v = 0; v < Slices; ++v) {
                    const Acc other = s.red[k][v][eltid];
                    d[v].x += other.x; d[v].y += other.y;
                    d[v].z += other.z; d[v].w += other.w;
                }
            }
        }
    }

    // Resolve epilogue descriptors AFTER K-loop (0 live regs during K-loop!).
    unsigned chunk = blockIdx.x, index = 0u;
    int32_t* split_ws = split.ws;
    while (!CompactTail && chunk >= ceil_div(table.segments[index].output.columns, M_CTA)) {
        const auto& prior = table.segments[index++];
        chunk -= ceil_div(prior.output.columns, M_CTA);
        if constexpr (Split)
            split_ws += uint64_t(prior.weight.layout.rows) * x.rows * split.splits;
    }
    const auto& seg = table.segments[index];
    if constexpr (Independent) x = projection_rows(x, index);
    const auto& w = seg.weight;
    const Code codec = C == Code::invalid ? w.layout.code : C;
    const float centre = codec == Code::plain8 ? 128.f : geometry(codec).centre;
    const unsigned token = blockIdx.y * T;
    const unsigned n_rows = Full ? T : min(T, x.rows - token);
    const unsigned w_rows = w.layout.rows;
    const unsigned out_cols = seg.output.columns;
    const unsigned rot_out = w.rot_out;
    const float w_g = w.g;
    const uint8_t* const out_signs = rot_out > 1u ? w.data + w.out_offset() : nullptr;
    const unsigned r_vec0 = chunk * M_CTA + (elane << 2);
    const uint8_t sbyte = (out_signs && r_vec0 < w_rows) ? out_signs[(chunk * M_CTA >> 3) + (elane >> 1)] : 0u;
    const unsigned sbits = (sbyte >> ((elane & 1u) << 2)) & 0xfu;
    const bool full_vec = Full || (seg.output.dtype == Dtype::F32 &&
                          (chunk + 1u) * M_CTA <= out_cols &&
                          !(seg.output.stride_bytes & 15u) &&
                          !(uintptr_t(seg.output.data) & 15u));
    auto store_row = [&](unsigned row_idx, unsigned row_in_z) {
        float4 val = sm80_warp_h_out(s.z[row_in_z], elane, rot_out);
        if (rot_out > 1u) {
            val.x = __uint_as_float(__float_as_uint(val.x) ^ ((sbits & 1u) << 31));
            val.y = __uint_as_float(__float_as_uint(val.y) ^ (((sbits >> 1) & 1u) << 31));
            val.z = __uint_as_float(__float_as_uint(val.z) ^ (((sbits >> 2) & 1u) << 31));
            val.w = __uint_as_float(__float_as_uint(val.w) ^ (((sbits >> 3) & 1u) << 31));
        }
        if (full_vec) {
            auto* dst = static_cast<uint8_t*>(seg.output.data) +
                        uint64_t(token + row_idx) * seg.output.stride_bytes;
            reinterpret_cast<float4*>(dst)[chunk * 32u + elane] = val;
        } else {
            if constexpr (C != Code::t5 && !Full) {
                if (seg.output.dtype == Dtype::Bf16 && (chunk + 1u) * M_CTA <= out_cols &&
                    !(seg.output.stride_bytes & 7u) && !(uintptr_t(seg.output.data) & 7u)) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(val.x, val.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(val.z, val.w);
                    auto* dst = static_cast<uint8_t*>(seg.output.data) +
                                uint64_t(token + row_idx) * seg.output.stride_bytes;
                    reinterpret_cast<uint2*>(dst)[chunk * 32u + elane] =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                   *reinterpret_cast<const uint32_t*>(&b1));
                    return;
                }
            }
            const float ys[4] = {val.x, val.y, val.z, val.w};
#pragma unroll
            for (unsigned q = 0; q < 4u; ++q) {
                const unsigned r = r_vec0 + q;
                if (r < out_cols) quant::write_output(seg.output, token + row_idx, r, ys[q]);
            }
        }
    };

    if constexpr (Full) {
        // Full token planes and 128-wide chunks: keep each lane's four IMMA
        // outputs together. Each split owns x.rows*w_rows ints as before.
        // The last CTA restores the fragments for the ordinary RHT epilogue.
        const uint64_t pitch = uint64_t(x.rows) * w_rows / 4;
        auto* partial = reinterpret_cast<Acc*>(split_ws) + uint64_t(token) * w_rows / 4
                      + chunk * (T * 256u / 8u) + eltid;
        if (ewk == 0u) {
#pragma unroll
            for (unsigned v = 0; v < Slices; ++v)
                partial[blockIdx.z * pitch + v * 256u] = d[v];
        }
        auto* cnt = split.cnt + uint64_t(blockIdx.y) * gridDim.x + blockIdx.x;
        if (!arrive(cnt, split.splits, s.last)) return;
        if (ewk == 0u) {
            // Issue the independent 128-bit loads for all slices together.
#pragma unroll
            for (unsigned v = 0; v < Slices; ++v) d[v] = {};
#pragma unroll 1
            for (unsigned sk = 0; sk < split.splits; ++sk) {
#pragma unroll
                for (unsigned v = 0; v < Slices; ++v) {
                    const Acc a = partial[sk * pitch + v * 256u];
                    d[v].x += a.x; d[v].y += a.y; d[v].z += a.z; d[v].w += a.w;
                }
            }
        }
        reset_counter(cnt);
    }

    if constexpr (Split && !Full) {
        if (ewk == 0u) {
            const unsigned col0 = out_col(elane, 0u), col1 = out_col(elane, 1u);
            const unsigned r0 = chunk * M_CTA + mrow(ewn, eg, 0u);
            const unsigned r1 = chunk * M_CTA + mrow(ewn, eg, 1u);
            const bool ok0 = r0 < out_cols, ok1 = r1 < out_cols;
            int32_t* const ws_z = split_ws + (uint64_t(blockIdx.z) * x.rows + token) * w_rows;
#pragma unroll
            for (unsigned v = 0; v < Slices; ++v) {
                const unsigned ri0 = 8u * v + col0, ri1 = 8u * v + col1;
                if (ri0 < n_rows) {
                    int32_t* const row_ws = ws_z + uint64_t(ri0) * w_rows;
                    if (ok0) row_ws[r0] = d[v].x;
                    if (ok1) row_ws[r1] = d[v].z;
                }
                if (ri1 < n_rows) {
                    int32_t* const row_ws = ws_z + uint64_t(ri1) * w_rows;
                    if (ok0) row_ws[r0] = d[v].y;
                    if (ok1) row_ws[r1] = d[v].w;
                }
            }
        }
        auto* cnt = split.cnt + uint64_t(blockIdx.y) * gridDim.x + blockIdx.x;
        if (!arrive(cnt, split.splits, s.last)) return;

#pragma unroll 1
        for (unsigned v = 0; v < Slices; ++v) {
            const unsigned row_base = 8u * v;
            if (row_base >= n_rows) break;
            // T=8 only consumes live rows. At n=1 this saves seven
            // rows of shared stores and three loop trips for WK=1.
            const unsigned entries = (T == 8 ? n_rows : 8u) * M_CTA;
            for (unsigned i = etid; i < entries; i += Threads) {
                const unsigned local = i & 127u, col = i >> 7;
                const unsigned r_idx = row_base + col;
                const unsigned r = chunk * M_CTA + local;
                float z = 0.f;
                if (r_idx < n_rows && r < out_cols) {
                    const unsigned tok = token + r_idx;
                    int acc_sum = 0;
#pragma unroll 4
                    for (unsigned sk = 0; sk < split.splits; ++sk)
                        acc_sum += split_ws[(uint64_t(sk) * x.rows + tok) * w_rows + r];
                    const float csum = __fmul_rn(centre, __int2float_rn(__ldg(x.xsum + tok)));
                    const float gx = __fmul_rn(__ldg(x.xamax + tok), w_g);
                    z = __fmul_rn(__fsub_rn(__int2float_rn(acc_sum), csum), __fmul_rn(gx, w.s_row(r)));
                }
                s.z[col][local] = z;
            }
            __syncthreads();
            if (ewk == 0u && row_base + ewn < n_rows) store_row(row_base + ewn, ewn);
            if constexpr (Slices > 1u) {
                if (v + 1u < Slices) __syncthreads();
            }
        }
        reset_counter(cnt);
    } else {
        const unsigned col0 = out_col(elane, 0u), col1 = out_col(elane, 1u);
        const unsigned local0 = mrow(ewn, eg, 0u), local1 = mrow(ewn, eg, 1u);
        const unsigned r0 = chunk * M_CTA + local0, r1 = chunk * M_CTA + local1;
        const bool ok0 = Full || r0 < out_cols, ok1 = Full || r1 < out_cols;
        const float sr0 = (ewk == 0u && ok0) ? w.s_row(r0) : 0.f;
        const float sr1 = (ewk == 0u && ok1) ? w.s_row(r1) : 0.f;
#pragma unroll
        for (unsigned v = 0; v < Slices; ++v) {
            const unsigned row_base = 8u * v;
            if (row_base >= n_rows) break;
            if (ewk == 0u) {
                const unsigned ri0 = row_base + col0, ri1 = row_base + col1;
                const bool act0 = ri0 < n_rows, act1 = ri1 < n_rows;
                const float csum0 = act0 ? __fmul_rn(centre, __int2float_rn(__ldg(x.xsum + token + ri0))) : 0.f;
                const float gx0 = act0 ? __fmul_rn(__ldg(x.xamax + token + ri0), w_g) : 0.f;
                const float csum1 = act1 ? __fmul_rn(centre, __int2float_rn(__ldg(x.xsum + token + ri1))) : 0.f;
                const float gx1 = act1 ? __fmul_rn(__ldg(x.xamax + token + ri1), w_g) : 0.f;
                s.z[col0][local0] = (act0 && ok0) ? __fmul_rn(__fsub_rn(__int2float_rn(d[v].x), csum0), __fmul_rn(gx0, sr0)) : 0.f;
                s.z[col1][local0] = (act1 && ok0) ? __fmul_rn(__fsub_rn(__int2float_rn(d[v].y), csum1), __fmul_rn(gx1, sr0)) : 0.f;
                s.z[col0][local1] = (act0 && ok1) ? __fmul_rn(__fsub_rn(__int2float_rn(d[v].z), csum0), __fmul_rn(gx0, sr1)) : 0.f;
                s.z[col1][local1] = (act1 && ok1) ? __fmul_rn(__fsub_rn(__int2float_rn(d[v].w), csum1), __fmul_rn(gx1, sr1)) : 0.f;
            }
            __syncthreads();
            if (ewk == 0u && row_base + ewn < n_rows) store_row(row_base + ewn, ewn);
            if constexpr (Slices > 1u) {
                if (v + 1u < Slices) __syncthreads();
            }
        }
    }
}
