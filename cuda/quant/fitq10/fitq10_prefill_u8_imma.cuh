#pragma once

// Permute whole K16 packets within a row. Each MMA lane t needs
// words 4*t + {0,1,2,3}, so keep the four words together for LDS.128.
__device__ __forceinline__ unsigned prefill_u8_x_packet(unsigned i) {
    return i ^ ((i >> 3) & 3u);
}

__global__ void unpack_dense_u8_kernel(const __grid_constant__ SegTab table, uint4* dst,
#if HDLAB_FAST_FMAD
                                      const uint32_t* skip, unsigned kt) {
#else
                                      const uint32_t* skip) {
#endif
    if (skip && *skip) return;
    const unsigned k = 2 * blockIdx.y;
#if !HDLAB_FAST_FMAD
    const unsigned kt = gridDim.y;
    if (k >= kt) return;
#endif
    __shared__ __align__(16) uint32_t banks[2][32 * 48];
    unsigned chunk = blockIdx.x, index = 0;
    while (chunk >= table.segments[index].output.columns / M_CTA)
        chunk -= table.segments[index++].output.columns / M_CTA;
    const auto& w = table.segments[index].weight;
    const unsigned tid = threadIdx.x, lane = tid % 32, j = tid / 32;
    const auto tile = uint64_t(chunk) * kt + k;
    dst += (uint64_t(blockIdx.x) * kt + k) * 512 + tid;
    // Keep the four words that one MMA lane consumes together. The old
    // planar layout used a warp transpose here and LDSM.x4 to undo it.
    auto store = [](Frag v, uint4* out) {
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(out), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w),
                        "l"(l2_evict_first_policy()) : "memory");
    };
    auto decode = [&]<Code C>() {
        constexpr unsigned W = tile_words(C);
        uint2 coarse{};
        uint3 fine{};
        prefill::packet_offsets<C>(lane, j, coarse, fine);
        const auto* src = w.data + tile * (32 * W * 4);
        const unsigned count = min(2u, kt - k);
        if constexpr (C != Code::plain8) {
#pragma unroll
            for (unsigned st = 0; st < 2; ++st) {
                if (st < count) {
#pragma unroll
                    for (unsigned i = tid; i < 32 * W / 4; i += 256) {
                        cp_async16(banks[st] + 4 * i, src + st * (32 * W * 4) + i * 16);
                    }
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }
#pragma unroll 1
        for (unsigned st = 0; st < count; ++st) {
            Frag lo, hi;
            if constexpr (C == Code::plain8) {
                const auto* packets = reinterpret_cast<const uint4*>(src) + st * 512 + j * 64 + lane;
                const uint4 even = packets[0], odd = packets[32];
                lo = {even.x, odd.x, even.y, odd.y};
                hi = {even.z, odd.z, even.w, odd.w};
            } else {
                // Let the second group run during the first decode and stores.
                if (!st) asm volatile("cp.async.wait_group 1;" ::: "memory");
                else asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                prefill::packet_fragments<C>(banks[st], lane, j, fine, coarse, lo, hi);
            }
            store(lo, dst + st * 512);
            store(hi, dst + st * 512 + 256);
        }
    };
    // Segment selection is CTA-uniform, including for mixed RHT groups.
    switch (w.layout.code) {
    case Code::t2: decode.template operator()<Code::t2>(); break;
    case Code::t2p5: decode.template operator()<Code::t2p5>(); break;
    case Code::t3: decode.template operator()<Code::t3>(); break;
    case Code::t3p5: decode.template operator()<Code::t3p5>(); break;
    case Code::t4: decode.template operator()<Code::t4>(); break;
    case Code::t5: decode.template operator()<Code::t5>(); break;
    case Code::t6: decode.template operator()<Code::t6>(); break;
    case Code::plain8: decode.template operator()<Code::plain8>(); break;
    default: return;
    }
}

template<unsigned Stages, bool Direct = false, unsigned Rows = 128>
union PrefillU8Storage {
    struct {
        uint4 a[Direct ? 256 : 512], b[4 * Rows];
    } pipe[Stages];
    struct {
        float4 z[Rows / 64][32][33];
        float2 scale[Rows];
    } epi;
};
#ifdef HDLAB_FITQ10_SMALL_SMEM
constexpr unsigned prefill_u8_stages = 3;
#else
constexpr unsigned prefill_u8_stages = 4;
#endif
using PrefillU8Stage = PrefillU8Storage<prefill_u8_stages>;
static_assert(sizeof(PrefillU8Storage<3>) == 48 * 1024);
static_assert(sizeof(PrefillU8Storage<4>) == 64 * 1024);

#if HDLAB_FAST_FMAD
template<bool OutBf16>
__device__ __forceinline__ void store_dense4(uint8_t* dst, unsigned i, float4 v) {
    if constexpr (OutBf16) {
        uint2 p;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p.x) : "f"(v.y), "f"(v.x));
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p.y) : "f"(v.w), "f"(v.z));
        __stcs(reinterpret_cast<uint2*>(dst) + i, p);
    } else store_prefill(reinterpret_cast<float4*>(dst) + i, v);
}

template<bool Half2Fwht = false, bool OutBf16 = false>
#endif
__global__ __launch_bounds__(256, 2)
void dense_u8s8_imma128_kernel(const __grid_constant__ SegTab table, RhtRows x,
                              const uint4* weights, const uint32_t* skip,
#if HDLAB_FAST_FMAD
                              bool fast_fwht = prefill::fwht_interleave(),
#endif
                              unsigned l2_bytes = decode_device().l2_bytes) {
    if (skip && *skip) return;
    extern __shared__ PrefillU8Stage stages[];
    auto& s = stages[0];
    // Transpose within each band, including a possibly short final band.
    const unsigned width = l2_band_tiles(l2_bytes, 128, x.stride);
    const unsigned band = blockIdx.y & ~(width - 1);
    const unsigned count = min(width, gridDim.y - band);
    const unsigned i = (blockIdx.y - band) * gridDim.x + blockIdx.x;
    const DenseBlock pos{i / count, band + i % count};
    const unsigned token = pos.tile * 128, rows = min(128u, x.rows - token);
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    constexpr unsigned A = 2, B = 16 / A, MWarps = 8 / A;
    const unsigned m = (warp % MWarps) * A, n = (warp / MWarps) * B;
    const unsigned kt = x.stride / 64;
    weights += uint64_t(pos.chunk) * kt * 512 + tid;
    const auto* src = x.xq + uint64_t(token + min(tid / 4, rows - 1)) * x.stride + (tid % 4) * 16;
    // Invalid tokens are discarded in the epilogue. Duplicate a valid row
    // for the last partial tile so every thread issues the same copies.
    const auto* upper = src + (tid / 4 + 64 < rows ? 64ull * x.stride : 0);
    auto load = [&](unsigned st, unsigned k) {
        auto& p = s.pipe[st];
        cp_async16(p.a + tid, weights + uint64_t(k) * 512);
        cp_async16(p.a + tid + 256, weights + uint64_t(k) * 512 + 256);
        cp_async16(p.b + prefill_u8_x_packet(tid), src + k * 64);
        cp_async16(p.b + prefill_u8_x_packet(tid) + 256, upper + k * 64);
    };
    constexpr unsigned Stages = prefill_u8_stages;
#pragma unroll
    for (unsigned i = 0; i < Stages - 1; ++i) {
        if (i < kt) load(i, i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    Acc d[B][A]{};
    unsigned cur = 0;
    for (unsigned k = 0; k < kt; ++k) {
        // Keep Stages - 1 committed groups even on short K and during drain.
        asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 2) : "memory");
        __syncthreads();
        if (k + Stages - 1 < kt) load(cur ? cur - 1 : Stages - 1, k + Stages - 1);
        asm volatile("cp.async.commit_group;" ::: "memory");
        const auto& p = s.pipe[cur];
        // A is lane-major after unpack. B is linear K64, with one K16
        // packet per lane and eight rows per N8 tile.
        const auto* base = p.b + n * 32 + prefill_u8_x_packet(lane);
        // Retire one K32 half at a time to bound live fragments at 128 registers.
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            Frag fragA[A];
#pragma unroll
            for (unsigned a = 0; a < A; ++a) {
                const uint4 v = p.a[h * 256 + (m + a) * 32 + lane];
                fragA[a] = {v.x, v.y, v.z, v.w};
            }
#pragma unroll
            for (unsigned b = 0; b < B; ++b) {
                const uint2 v = reinterpret_cast<const uint2*>(base + b * 32)[h];
#pragma unroll
                for (unsigned a = 0; a < A; ++a) mma_u8s8(d[b][a], fragA[a], v.x, v.y);
            }
            __syncwarp();
        }
        cur = cur + 1 == Stages ? 0 : cur + 1;
    }
    __syncthreads();

    unsigned chunk = pos.chunk, index = 0;
    while (chunk >= table.segments[index].output.columns / M_CTA)
        chunk -= table.segments[index++].output.columns / M_CTA;
    const auto& seg = table.segments[index];
    const auto& w = seg.weight;
    const unsigned local = mrow(m, lane / 4, 0), r = chunk * M_CTA + local;
    const float centre = w.layout.code == Code::plain8 ? 128.f : geometry(w.layout.code).centre;
#if HDLAB_FAST_FMAD
    // Share the codec-dependent layout calculation with the sign loads.
    const auto* scales = w.data + w.layout.bytes();
    const auto* scale = scales + 2ull * r;
#else
    const auto* scale = w.data + w.layout.bytes() + 2ull * r;
#endif
    // m is even, so the four adjacent half scales form one aligned load.
    const uint2 packed = *reinterpret_cast<const uint2*>(scale);
    const float2 lower = prefill::scale_pair(packed.x), higher = prefill::scale_pair(packed.y);
    const float s0 = lower.x, s1 = lower.y, s2 = higher.x, s3 = higher.y;
#if HDLAB_FAST_FMAD
    // Sm80Weight stores input signs between the scales and output signs.
    const auto* out_signs = scales + 2ull * w.layout.rows +
                            (w.rot_in > 1 ? 4 * ceil_div(w.layout.columns, 32) : 0) + chunk * 16;
    const unsigned signs = w.rot_out > 1 && !(Half2Fwht && w.rot_out == 128u)
        ? out_signs[lane / 2] : 0;
#else
    const unsigned signs = w.rot_out > 1 ? w.data[w.out_offset() + chunk * 16 + lane / 2] : 0;
#endif
    const unsigned bits = signs >> ((lane % 2) * 4);
    auto& e = s.epi;
    if (tid < rows)
        e.scale[tid] = make_float2(__fmul_rn(centre, __int2float_rn(x.xsum[token + tid])),
                                   __fmul_rn(x.xamax[token + tid], w.g));
    __syncthreads();

#if HDLAB_FAST_FMAD
    const unsigned t8 = lane & 7u;
    uint8_t h2_sg[4]{};
    if constexpr (Half2Fwht) {
        if (w.rot_out == 128u) {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned g = t8 + j * 8;
                h2_sg[j] = (out_signs[g / 2] >> ((g & 1) * 4)) & 15u;
            }
        }
    }
#endif
    // Each producer owns four adjacent M rows. Publish two N8 groups
    // per warp cohort directly in FWHT order. Alternate buffers so the
    // next publish barrier also protects the preceding batch of reads.
#pragma unroll
    for (unsigned b = 0; b < B; b += 2) {
        auto& z = e.z[(b / 2) % 2];
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const Acc v = d[b + i][0], u = d[b + i][1];
            auto emit = [&](unsigned col, int a0, int a1, int a2, int a3) {
                const unsigned t = (n + b + i) * 8 + col;
                if (t < rows) {
                    const float2 f = e.scale[t];
                    auto value = [&](int acc, float sc) {
                        return __fmul_rn(__fsub_rn(__int2float_rn(acc), f.x), __fmul_rn(f.y, sc));
                    };
                    z[warp / MWarps * 16 + i * 8 + col][z_group(local / 4)] =
                        make_float4(value(a0, s0), value(a1, s1), value(a2, s2), value(a3, s3));
                }
            };
            emit(out_col(lane, 0), v.x, v.z, u.x, u.z);
            emit(out_col(lane, 1), v.y, v.w, u.y, u.w);
        }
        __syncthreads();
#if HDLAB_FAST_FMAD
        if ((Half2Fwht || fast_fwht) && w.rot_out == 128u) {
            if constexpr (Half2Fwht) {
                const unsigned sub = lane >> 3;
                const unsigned row = (b + sub % 2 + (sub / 2) * B) * 8 + warp;
                float4 v[4];
#pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    v[j] = row < rows ? z[sub * 8 + warp][z_group(t8 + j * 8)] : float4{};
                prefill::subwarp_h128(v, t8);
                if (row < rows) {
                    auto* dst = static_cast<uint8_t*>(seg.output.data) +
                                uint64_t(token + row) * seg.output.stride_bytes;
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j) {
                        const unsigned g = t8 + j * 8;
                        const unsigned sg = h2_sg[j];
                        float4 y = v[j];
                        y.x = __uint_as_float(__float_as_uint(y.x) ^ ((sg & 1u) << 31));
                        y.y = __uint_as_float(__float_as_uint(y.y) ^ (((sg >> 1) & 1u) << 31));
                        y.z = __uint_as_float(__float_as_uint(y.z) ^ (((sg >> 2) & 1u) << 31));
                        y.w = __uint_as_float(__float_as_uint(y.w) ^ (((sg >> 3) & 1u) << 31));
                        store_dense4<OutBf16>(dst, chunk * 32 + g, y);
                    }
                }
            } else {
                float4 v[4];
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const unsigned base = (b + i % 2 + (i / 2) * B) * 8;
                    v[i] = base + warp < rows ? z[i * 8 + warp][z_group(lane)] : float4{};
                }
                prefill::warp_h128(v, lane);
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const unsigned base = (b + i % 2 + (i / 2) * B) * 8;
                    if (base + warp >= rows) continue;
                    float4 y = v[i];
                    y.x = __uint_as_float(__float_as_uint(y.x) ^ ((bits & 1u) << 31));
                    y.y = __uint_as_float(__float_as_uint(y.y) ^ (((bits >> 1) & 1u) << 31));
                    y.z = __uint_as_float(__float_as_uint(y.z) ^ (((bits >> 2) & 1u) << 31));
                    y.w = __uint_as_float(__float_as_uint(y.w) ^ (((bits >> 3) & 1u) << 31));
                    auto* dst = static_cast<uint8_t*>(seg.output.data) +
                                uint64_t(token + base + warp) * seg.output.stride_bytes;
                    store_dense4<OutBf16>(dst, chunk * 32 + lane, y);
                }
            }
            continue;
        }
#endif
#pragma unroll 1
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned base = (b + i % 2 + (i / 2) * B) * 8;
            if (base + warp < rows) {
                const auto* row = reinterpret_cast<const float*>(z[i * 8 + warp]);
                float4 y = prefill::warp_h_out(row, lane, w.rot_out);
                if (w.rot_out > 1) {
                    y.x = __uint_as_float(__float_as_uint(y.x) ^ ((bits & 1u) << 31));
                    y.y = __uint_as_float(__float_as_uint(y.y) ^ (((bits >> 1) & 1u) << 31));
                    y.z = __uint_as_float(__float_as_uint(y.z) ^ (((bits >> 2) & 1u) << 31));
                    y.w = __uint_as_float(__float_as_uint(y.w) ^ (((bits >> 3) & 1u) << 31));
                }
                auto* dst = static_cast<uint8_t*>(seg.output.data) +
                            uint64_t(token + base + warp) * seg.output.stride_bytes;
#if HDLAB_FAST_FMAD
                store_dense4<OutBf16>(dst, chunk * 32 + lane, y);
#else
                store_prefill(reinterpret_cast<float4*>(dst) + chunk * 32 + lane, y);
#endif
            }
        }
    }
}

#if HDLAB_FAST_FMAD
using PrefillPacked64Stage = PrefillU8Storage<3, true, 64>;
static_assert(sizeof(PrefillPacked64Stage) == 24 * 1024);
using PrefillPackedStage = PrefillU8Storage<3, true>;
static_assert(sizeof(PrefillPackedStage) == 36 * 1024);

// Each packet supplies two adjacent row pairs. The predecessor wraps
// within the four coarse planes, independently of the four fine planes.
__device__ __forceinline__ void t4_fragments(const uint4* packets, unsigned lane, unsigned m,
                                              Frag (&lo)[4], Frag (&hi)[4]) {
    const unsigned plane = m / 2;
    uint32_t prev = packets[((plane + 3) & 3u) * 32 + lane].w;
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const uint4 c = packets[(plane + i) * 32 + lane];
        const uint4 f = packets[(plane + i + 4) * 32 + lane];
        const TrellisPair<Code::t4> even{prev, c.x, c.y, f.x, f.y, 0};
        const TrellisPair<Code::t4> odd{c.y, c.z, c.w, f.z, f.w, 0};
        lo[2 * i] = even.fragment(0);
        hi[2 * i] = even.fragment(1);
        lo[2 * i + 1] = odd.fragment(0);
        hi[2 * i + 1] = odd.fragment(1);
        prev = c.w;
    }
}

// Same two-word coarse packet layout as t4, without a fine plane.
__device__ __forceinline__ void t2_fragments(const uint4* packets, unsigned lane, unsigned m,
                                             Frag (&lo)[4], Frag (&hi)[4]) {
    const unsigned plane = m / 2;
    uint32_t prev = packets[((plane + 3) & 3u) * 32 + lane].w;
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const uint4 c = packets[(plane + i) * 32 + lane];
        T2Pair{prev, c.x, c.y}.fragments(lo[2 * i], hi[2 * i]);
        T2Pair{c.y, c.z, c.w}.fragments(lo[2 * i + 1], hi[2 * i + 1]);
        prev = c.w;
    }
}

// The first word of each pair follows its predecessor in the circular lane.
__device__ __forceinline__ void t3_fragments(const uint4* packets, unsigned lane, unsigned m,
                                             Frag (&lo)[4], Frag (&hi)[4]) {
    const unsigned plane = 3u * (m / 4u);
    const uint4 a = packets[plane * 32 + lane];
    const uint4 b = packets[(plane + 1) * 32 + lane];
    const uint4 c = packets[(plane + 2) * 32 + lane];
    const uint32_t prev = packets[(plane ? 2 : 5) * 32 + lane].w;
    T3Pair{prev, a.x, a.y, a.z}.fragments(lo[0], hi[0]);
    T3Pair{a.z, a.w, b.x, b.y}.fragments(lo[1], hi[1]);
    T3Pair{b.y, b.z, b.w, c.x}.fragments(lo[2], hi[2]);
    T3Pair{c.x, c.y, c.z, c.w}.fragments(lo[3], hi[3]);
}

// Bias U8 weights by -128 for signed IMMA, then restore the integer dot before rounding.
__device__ __forceinline__ void mma_t3(Acc& d, Frag a, uint32_t b0, uint32_t b1) {
    constexpr uint32_t bias = 0x80808080u;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a.x ^ bias), "r"(a.y ^ bias), "r"(a.z ^ bias), "r"(a.w ^ bias), "r"(b0), "r"(b1));
}

// Both loaders feed the same 2x2 warp tile, scale, rotation and store.
template<bool OutBf16, Code C, bool Compact = false, unsigned Rows = 128>
__device__ __forceinline__ void dense_imma_2x2(const SegTab& table, RhtRows x,
        const uint4* weights, unsigned l2_bytes, PrefillU8Storage<3, C != Code::invalid, Rows>& s, unsigned panel) {
    static_assert(Rows == 128 || (Rows == 64 && (C == Code::t3 || C == Code::t4)));
    constexpr bool Direct = C != Code::invalid;
    constexpr unsigned Stages = 3;
    // Transpose within each band, including a possibly short final band.
    const unsigned width = l2_band_tiles(l2_bytes, Rows, x.stride);
    const unsigned band = blockIdx.y & ~(width - 1);
    const unsigned count = min(width, gridDim.y - band);
    const unsigned i = (blockIdx.y - band) * gridDim.x + blockIdx.x;
    const DenseBlock pos{i / count, band + i % count};
    // Strip-mine the tile to keep only 32 accumulators per thread live.
    const unsigned token = pos.tile * Rows + panel;
    if (token >= x.rows) return;
    const unsigned rows = min(32u, x.rows - token);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    constexpr unsigned A = 4, B = 2;
    const unsigned m = (warp & 1u) * A, n = (warp >> 1) * B;
    const unsigned kt = x.stride / 64;
    unsigned chunk = pos.chunk, index = 0;
    static_assert(!Compact || Direct);
    while (!Compact && chunk >= table.segments[index].output.columns / M_CTA)
        chunk -= table.segments[index++].output.columns / M_CTA;
    const auto& seg = table.segments[index];
    const auto& w = seg.weight;
    constexpr unsigned packets = Direct ? 8u * tile_words(C) : 512u;
    if constexpr (Direct) weights = reinterpret_cast<const uint4*>(w.data);
    const unsigned lanes = Compact ? w.layout.lanes(chunk) : 32u;
    const unsigned src = Compact ? packed_packet_index(tid, lanes) : tid;
    weights += uint64_t(Direct ? chunk : pos.chunk) * kt * packets + src;
    const auto* src0 = x.xq + uint64_t(token + min(tid / 4u, rows - 1u)) * x.stride + (tid & 3u) * 16u;
    const auto* src1 = x.xq + uint64_t(token + min(tid / 4u + 32u, rows - 1u)) * x.stride + (tid & 3u) * 16u;
    const auto* src2 = x.xq + uint64_t(token + min(tid / 4u + 64u, rows - 1u)) * x.stride + (tid & 3u) * 16u;
    const auto* src3 = x.xq + uint64_t(token + min(tid / 4u + 96u, rows - 1u)) * x.stride + (tid & 3u) * 16u;
    const unsigned xb0 = prefill_u8_x_packet(tid);
    const unsigned xb1 = prefill_u8_x_packet(tid + 128u);
    const unsigned b_off = n * 32u + prefill_u8_x_packet(lane);
    const unsigned a_off = m * 32u + lane;
    auto load = [&](unsigned st, unsigned k) {
        auto& p = s.pipe[st];
        const uint64_t wo = uint64_t(k) * (packets / 32) * lanes;
        cp_async16(p.a + tid + 0u,   weights + wo + 0u);
        if constexpr (packets >= 256u) {
            cp_async16(p.a + tid + 128u, weights + wo + 4u * lanes);
        } else if constexpr (packets > 128u) {
            if (tid + 128u < packets) cp_async16(p.a + tid + 128u, weights + wo + 4u * lanes);
        }
        if constexpr (!Direct) {
            cp_async16(p.a + tid + 256u, weights + wo + 256u);
            cp_async16(p.a + tid + 384u, weights + wo + 384u);
        }
        const uint64_t xo = uint64_t(k) * 64u;
        // Sources clamp to the last valid row. Keep all packets initialized
        // even for partial tiles, whose excess results are discarded below.
        cp_async16(p.b + xb0,        src0 + xo);
        cp_async16(p.b + xb1,        src1 + xo);
        if constexpr (Rows == 128) {
            cp_async16(p.b + xb0 + 256u, src2 + xo);
            cp_async16(p.b + xb1 + 256u, src3 + xo);
        }
    };
#pragma unroll
    for (unsigned i = 0; i < Stages - 1; ++i) {
        if (i < kt) load(i, i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    Acc d[B][A]{};
    unsigned cur = 0;
    for (unsigned k = 0; k < kt; ++k) {
        // Keep Stages - 1 committed groups even on short K and during drain.
        asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 2) : "memory");
        __syncthreads();
        if (k + Stages - 1 < kt) load(cur ? cur - 1 : Stages - 1, k + Stages - 1);
        asm volatile("cp.async.commit_group;" ::: "memory");
        const auto& p = s.pipe[cur];
        const auto* base = p.b + b_off;
        if constexpr (Direct) {
            // Same (lane, j) packets as unpack_dense_u8_kernel. Decode each
            // row pair once for all B N8 fragments without a global tile.
            Frag lo[A], hi[A];
            if constexpr (C == Code::t2) t2_fragments(p.a, lane, m, lo, hi);
            else if constexpr (C == Code::t3) t3_fragments(p.a, lane, m, lo, hi);
            else t4_fragments(p.a, lane, m, lo, hi);
#pragma unroll
            for (unsigned b = 0; b < B; ++b) {
                const uint4 v = base[b * 32];
#pragma unroll
                for (unsigned a = 0; a < A; ++a) {
                    if constexpr (C == Code::t3) {
                        mma_t3(d[b][a], lo[a], v.x, v.y);
                        mma_t3(d[b][a], hi[a], v.z, v.w);
                    } else {
                        mma_u8s8(d[b][a], lo[a], v.x, v.y);
                        mma_u8s8(d[b][a], hi[a], v.z, v.w);
                    }
                }
            }
        } else {
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                Frag fragA[A];
#pragma unroll
                for (unsigned a = 0; a < A; ++a) {
                    const uint4 v = p.a[h * 256 + a * 32 + a_off];
                    fragA[a] = {v.x, v.y, v.z, v.w};
                }
                const uint2* base2 = reinterpret_cast<const uint2*>(base) + h;
#pragma unroll
                for (unsigned b = 0; b < B; ++b) {
                    const uint2 v2 = base2[b * 64];
#pragma unroll
                    for (unsigned a = 0; a < A; ++a)
                        mma_u8s8(d[b][a], fragA[a], v2.x, v2.y);
                }
            }
        }
        cur = cur + 1 == Stages ? 0 : cur + 1;
    }
    __syncthreads();

    const unsigned local0 = mrow(m, lane / 4, 0), local1 = mrow(m + 2, lane / 4, 0);
    const float centre = w.layout.code == Code::plain8 ? 128.f : geometry(w.layout.code).centre;
    const auto* scales = w.data + w.layout.bytes();
    auto scale4 = [&](unsigned local) {
        const unsigned r = chunk * M_CTA + (Compact ? local & (4 * lanes - 1) : local);
        const uint2 packed = *reinterpret_cast<const uint2*>(scales + 2ull * r);
        const float2 lo = prefill::scale_pair(packed.x), hi = prefill::scale_pair(packed.y);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    };
    const float4 sc0 = scale4(local0), sc1 = scale4(local1);
    // Sm80Weight stores input signs between the scales and output signs.
    const auto* out_signs = scales + 2ull * w.layout.rows +
                            (w.rot_in > 1 ? 4 * ceil_div(w.layout.columns, 32) : 0) + chunk * 16;
    const unsigned signs = w.rot_out > 1 && w.rot_out != 128u
        ? out_signs[(lane & (lanes - 1)) / 2] : 0;
    const unsigned bits = signs >> ((lane % 2) * 4);
    auto& e = s.epi;
    if (tid < rows)
        e.scale[tid] = make_float2(__fmul_rn(centre, __int2float_rn(x.xsum[token + tid])),
                                   __fmul_rn(x.xamax[token + tid], w.g));
    __syncthreads();

    const unsigned t8 = lane & 7u, sub = lane >> 3;
    uint8_t h2_sg[4]{};
    if (!Compact && w.rot_out == 128u) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned g = t8 + j * 8;
            h2_sg[j] = (out_signs[g / 2] >> ((g & 1) * 4)) & 15u;
        }
    }
    auto store = [&](unsigned row, unsigned g, float4 y, unsigned sg) {
        y.x = __uint_as_float(__float_as_uint(y.x) ^ ((sg & 1u) << 31));
        y.y = __uint_as_float(__float_as_uint(y.y) ^ (((sg >> 1) & 1u) << 31));
        y.z = __uint_as_float(__float_as_uint(y.z) ^ (((sg >> 2) & 1u) << 31));
        y.w = __uint_as_float(__float_as_uint(y.w) ^ (((sg >> 3) & 1u) << 31));
        auto* dst = static_cast<uint8_t*>(seg.output.data) + uint64_t(token + row) * seg.output.stride_bytes;
        store_dense4<OutBf16>(dst, chunk * 32 + g, y);
    };
    // The 64-row tile reuses one buffer to stay within the 24 KiB pipe.
    // Retire its first set of reads before publishing the second set.
#pragma unroll
    for (unsigned b = 0; b < B; b += 2) {
        if constexpr (Rows == 64) {
            if (b) __syncthreads();
        }
        auto& z = e.z[(b / 2) % (Rows / 64)];
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
#pragma unroll
            for (unsigned pair = 0; pair < 2; ++pair) {
                const Acc v = d[b + i][2 * pair], u = d[b + i][2 * pair + 1];
                const unsigned local = pair ? local1 : local0;
                const float4 sc = pair ? sc1 : sc0;
                auto emit = [&](unsigned col, int a0, int a1, int a2, int a3) {
                    const unsigned t = (n + b + i) * 8 + col;
                    if (t < rows) {
                        const float2 f = e.scale[t];
                        auto value = [&](int acc, float sc) {
                            if constexpr (C == Code::t3) acc += 128 * x.xsum[token + t];
                            return __fmul_rn(__fsub_rn(__int2float_rn(acc), f.x), __fmul_rn(f.y, sc));
                        };
                        z[(warp >> 1) * 16 + i * 8 + col][z_group(local / 4)] =
                            make_float4(value(a0, sc.x), value(a1, sc.y), value(a2, sc.z), value(a3, sc.w));
                    }
                };
                emit(out_col(lane, 0), v.x, v.z, u.x, u.z);
                emit(out_col(lane, 1), v.y, v.w, u.y, u.w);
            }
        }
        __syncthreads();
        // Each warp retires two rows from each of the four N8 groups.
        if (!Compact && w.rot_out == 128u) {
#pragma unroll
            for (unsigned rp = 0; rp < 2; ++rp) {
                const unsigned zrow = sub * 8 + rp * 4 + warp;
                const unsigned row = (b + sub % 2 + (sub / 2) * B) * 8 + rp * 4 + warp;
                float4 v[4];
#pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    v[j] = row < rows ? z[zrow][z_group(t8 + j * 8)] : float4{};
                prefill::subwarp_h128(v, t8);
                if (row < rows) {
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j) store(row, t8 + j * 8, v[j], h2_sg[j]);
                }
            }
        } else {
#pragma unroll 1
            for (unsigned i = 0; i < 4; ++i) {
#pragma unroll
                for (unsigned rp = 0; rp < 2; ++rp) {
                    const unsigned row = (b + i % 2 + (i / 2) * B) * 8 + rp * 4 + warp;
                    if (row >= rows) continue;
                    const auto* src = reinterpret_cast<const float*>(z[i * 8 + rp * 4 + warp]);
                    // All lanes participate in the shuffle, even on a half chunk.
                    const float4 y = prefill::warp_h_out(src, lane, w.rot_out);
                    if (lane < lanes) store(row, lane, y, bits);
                }
            }
        }
    }
}

template<bool OutBf16 = false>
__global__ __launch_bounds__(128, 4)
void dense_u8s8_imma128_2x2_kernel(const __grid_constant__ SegTab table, RhtRows x,
                                  const uint4* weights, const uint32_t* skip,
                                  unsigned l2_bytes = decode_device().l2_bytes) {
    if (skip && *skip) return;
    extern __shared__ PrefillU8Storage<3> pipe128[];
    #pragma unroll 1
    for (unsigned panel = 0; panel < 128; panel += 32) {
        dense_imma_2x2<OutBf16, Code::invalid>(table, x, weights, l2_bytes, pipe128[0], panel);
        __syncthreads();
    }
}

// T3 restores the signed MMA bias in the epilogue.
template<Code C, bool OutBf16, bool Compact = false>
__global__ __launch_bounds__(128, 4)
void dense_packed_imma64_2x2_kernel(const __grid_constant__ SegTab table, RhtRows x,
                                   const uint32_t* skip, unsigned l2_bytes) {
    if (skip && *skip) return;
    extern __shared__ PrefillPacked64Stage packed64[];
    #pragma unroll 1
    for (unsigned panel = 0; panel < 64; panel += 32) {
        dense_imma_2x2<OutBf16, C, Compact>(table, x, nullptr, l2_bytes, packed64[0], panel);
        __syncthreads();
    }
}

template<Code C, bool OutBf16, bool Compact = false>
__global__ __launch_bounds__(128, 4)
void dense_packed_imma128_2x2_kernel(const __grid_constant__ SegTab table, RhtRows x,
                                const uint32_t* skip, unsigned l2_bytes) {
    if (skip && *skip) return;
    extern __shared__ PrefillPackedStage packed128[];
    #pragma unroll 1
    for (unsigned panel = 0; panel < 128; panel += 32) {
        dense_imma_2x2<OutBf16, C, Compact>(table, x, nullptr, l2_bytes, packed128[0], panel);
        __syncthreads();
    }
}
#endif
