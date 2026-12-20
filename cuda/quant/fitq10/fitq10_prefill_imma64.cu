#include "quant/fitq10/fitq10_prefill_imma64.cuh"

#if defined(__CUDACC__) && defined(HDLAB_FITQ10_IMMA64_IMPL)
#include "quant/fitq10/fitq10_stream_pair.cuh"
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <type_traits>

namespace hdlab::fitq10::prefill {
namespace {
using namespace sm80;
constexpr unsigned N = 64;
static_assert(Stage<N>::threads == 256 && Stage<N>::groups == 1 && 4u * N <= Stage<N>::threads);

bool high_only() {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    return prefill_high_only();
#else
    const char* value = std::getenv("HDLAB_PF_HI");
    return value && value[0] == '1' && value[1] == 0;
#endif
}

// One transform per token, shared by all output blocks and segments. Four
// adjacent features per lane keep the first two butterflies in registers.
__device__ __forceinline__ void fwht128(RhtTile& tile, MatrixView input, const Sm80Weight& w,
                                        unsigned token, unsigned start, unsigned len) {
    const unsigned lane = threadIdx.x % 32;
    for (unsigned i = 4 * threadIdx.x; i < len; i += 512) {
        float a[4];
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned k = start + i + j;
            a[j] = fneg_if(quant::input_at(input, token, k), w.data + w.in_offset(), k);
        }
#pragma unroll
        for (unsigned d = 1; d <= 2; d *= 2) {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if (!(j & d)) {
                    const float x = a[j], y = a[j + d];
                    a[j] = __fadd_rn(x, y);
                    a[j + d] = __fsub_rn(x, y);
                }
            }
        }
#pragma unroll
        for (unsigned d = 1; d < 32; d *= 2) {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const float peer = __shfl_xor_sync(0xffffffffu, a[j], d);
                a[j] = lane & d ? __fsub_rn(peer, a[j]) : __fadd_rn(a[j], peer);
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) tile.at(i + j) = a[j];
    }
    __syncthreads();
}

template<bool Hi>
__global__ __launch_bounds__(128) void pack_tokens(MatrixView input, const __grid_constant__ Sm80Weight w,
                                                    RhtRows rows) {
    __shared__ RhtTile tile;
    const unsigned token = blockIdx.x, tid = threadIdx.x, width = input.columns;
    auto rotate = [&](unsigned start, unsigned len) {
        if (w.rot_in == 128) fwht128(tile, input, w, token, start, len);
        else rht_window(tile, input, token, w, start, len);
    };
    float peak = 0;
    for (unsigned start = 0; start < width; start += 4096) {
        const unsigned len = min(4096u, width - start);
        rotate(start, len);
        for (unsigned i = tid; i < len; i += 128) peak = fmaxf(peak, fabsf(tile.at(i)));
        __syncthreads();
    }
    for (unsigned d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    if (!(tid % 32)) tile.maxima[tid / 32] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(tile.maxima[0], tile.maxima[1]), fmaxf(tile.maxima[2], tile.maxima[3]));
    int sum = 0;
    auto* dst = rows.xq + uint64_t(token) * rows.stride;
    for (unsigned start = 0; start < width; start += 4096) {
        const unsigned len = min(4096u, width - start);
        if (width > 4096) rotate(start, len);
        for (unsigned i = tid; i < len; i += 128) {
            int v;
            if constexpr (Hi) {
                const float a = peak ? __fdividef(tile.at(i), peak) : 0.f;
                v = __float2int_rn(127.f * __half2float(__float2half_rn(a)));
            } else v = quantize_rne(tile.at(i), peak);
            dst[start + i] = int8_t(v);
            sum += v;
        }
        __syncthreads();
    }
    if (width + tid < rows.stride) dst[width + tid] = 0;
    sum = __reduce_add_sync(0xffffffffu, sum);
    if (!(tid % 32)) tile.sums[tid / 32] = sum;
    __syncthreads();
    if (!tid) {
        rows.xamax[token] = peak;
        rows.xsum[token] = tile.sums[0] + tile.sums[1] + tile.sums[2] + tile.sums[3];
    }
}

template<Code C>
HDLAB_HD constexpr unsigned bank_words() {
    return 32u * tile_words(C == Code::invalid ? Code::plain8 : C);
}

// Select the smaller per-CTA budget at compile time for a 100 KiB SM.
#ifdef HDLAB_FITQ10_SMALL_SMEM
constexpr unsigned tile_kib = 48u;
#else
constexpr unsigned tile_kib = 81u;
#endif

template<unsigned T>
struct alignas(16) RowMeta {
    uint32_t src[T];
    uint32_t target[T];
    float2 scale[T]; // centre * xsum, xamax * g
};

// Wide jobs transpose several accumulator slices directly into alternating
// z banks. Narrow jobs keep the smaller register working set via pending.
template<unsigned T, unsigned Batch>
struct Epilogue {
    Acc pending[Batch][256];
    float z[2][8][132];
};

template<unsigned Batch>
struct Epilogue<128, Batch> {
    float z[2 * Batch][8][132];
};

// Non-SwiGLU (Down / Linear): 3-stage cp.async for t4/t5, 2-stage for generic.
// Wide Down retires four slices (32 rows) per CTA barrier.
template<Code C, unsigned T = N, unsigned Depth = (tile_kib == 81 && C != Code::invalid ? 3 : 2)>
struct alignas(16) DownTile {
    static_assert(Depth == 2 || Depth == 3);
    static constexpr unsigned Stages = Depth;
    static constexpr unsigned WWords = bank_words<C>();
    static constexpr unsigned Rows = T;
    RowMeta<T> meta;
    union {
        struct {
            uint32_t weights[Stages][WWords];
            uint4 x[Stages][4 * T];
        } pipe;
        Epilogue<T, 4> epi;
    };
};

// SwiGLU (Gate+Up): keep two CTAs resident on SM80 even with a wide gate.
struct alignas(8) Gate4 {
    __nv_bfloat162 xy, zw;
};

template<Code C, unsigned T = N, bool Compact = false,
         unsigned Depth = Compact && tile_kib == 81 && C != Code::invalid ? 3 : 2>
struct alignas(16) GateTile {
    static_assert(Depth == 2 || Depth == 3);
    static constexpr unsigned Stages = Depth;
    static constexpr unsigned WWords = bank_words<C>();
    static constexpr unsigned Rows = T;
    RowMeta<T> meta;
    // Reserve the larger side of the union, including the padded z rows.
    static constexpr unsigned PipeBytes = Stages * (WWords + T * 16u) * sizeof(uint32_t);
    static constexpr unsigned EpiBytes = sizeof(Epilogue<T, 2>);
    static constexpr unsigned Scratch = PipeBytes > EpiBytes ? PipeBytes : EpiBytes;
    static_assert(sizeof(RowMeta<T>) + Scratch < tile_kib * 1024u);
    static constexpr bool BF16 = Compact;
    static_assert(!Compact || T == 128);
    using Packet = std::conditional_t<Compact, Gate4, float4>;
    static constexpr unsigned Capacity =
        (tile_kib * 1024u - sizeof(RowMeta<T>) - Scratch) / (32u * sizeof(Packet));
    static constexpr unsigned SharedRows = T < Capacity ? T : Capacity;
    // A 48 KiB tile keeps the last few 8-row slices in the producing
    // lanes across passes. The same lane always consumes its own packet.
    static constexpr unsigned Cached = Compact ? T : SharedRows;
    static constexpr unsigned RegSlices = (Cached - SharedRows) / 8;
    static_assert(!Compact || (SharedRows % 8 == 0 && (tile_kib == 48 || SharedRows == T)));
    Packet h[SharedRows][32];
    union {
        struct {
            uint32_t weights[Stages][WWords];
            uint4 x[Stages][4 * T];
        } pipe;
        Epilogue<T, 2> epi;
    };
};

static_assert(sizeof(Gate4) == 8);
static_assert(sizeof(GateTile<Code::t4, 128, true>) == (tile_kib == 81 ? 71680 : 49152));
static_assert(sizeof(GateTile<Code::t5, 128, true>) == (tile_kib == 81 ? 74752 : 49152));

static_assert(sizeof(DownTile<Code::t4>) <= 28u * 1024u);
static_assert(sizeof(DownTile<Code::t5>) <= 32u * 1024u);
static_assert(sizeof(DownTile<Code::invalid>) <= 28u * 1024u);
static_assert(sizeof(GateTile<Code::t4>) <= 55u * 1024u);
static_assert(sizeof(GateTile<Code::t5>) <= 55u * 1024u);

static_assert(sizeof(GateTile<Code::t4, 128>) <= tile_kib * 1024u);
static_assert(sizeof(GateTile<Code::t5, 128>) <= tile_kib * 1024u);
static_assert(sizeof(GateTile<Code::invalid, 128>) <= tile_kib * 1024u);

#if HDLAB_FAST_FMAD
bool fwht_interleave() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_FWHT_INTERLEAVE");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

bool h128_half2() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_H128_HALF2");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

// Logical column bits are [register j | subwarp lane t | float4 component].
// The three butterflies act on disjoint bits, so doing j before t preserves order.
template<unsigned Groups>
__device__ __forceinline__ void subwarp_h128(float4 (&v)[Groups], unsigned t) {
    static_assert(Groups == 2 || Groups == 4);
    __half2 h[Groups][2];
#pragma unroll
    for (unsigned j = 0; j < Groups; ++j) {
        const float4 a = v[j];
        const float x = a.x + a.y, y = a.x - a.y, z = a.z + a.w, w = a.z - a.w;
        h[j][0] = __floats2half2_rn((x + z) * .25f, (y + w) * .25f);
        h[j][1] = __floats2half2_rn((x - z) * .25f, (y - w) * .25f);
    }
#pragma unroll
    for (unsigned step = 1; step < Groups; step *= 2)
#pragma unroll
        for (unsigned j = 0; j < Groups; ++j) {
            if (j & step) continue;
#pragma unroll
            for (unsigned k = 0; k < 2; ++k) {
                const __half2 a = h[j][k], b = h[j + step][k];
                h[j][k] = __hadd2(a, b);
                h[j + step][k] = __hsub2(a, b);
            }
        }
#pragma unroll
    for (unsigned step = 1; step < 32 / Groups; step *= 2)
#pragma unroll
        for (unsigned j = 0; j < Groups; ++j)
#pragma unroll
            for (unsigned k = 0; k < 2; ++k) {
                const __half2 a = h[j][k], b = __shfl_xor_sync(0xffffffffu, a, step);
                h[j][k] = t & step ? __hsub2(b, a) : __hadd2(a, b);
            }
#pragma unroll
    for (unsigned j = 0; j < Groups; ++j) {
        const float2 a = __half22float2(h[j][0]), b = __half22float2(h[j][1]);
        v[j] = {a.x * 4.f, a.y * 4.f, b.x * 4.f, b.y * 4.f};
    }
}

// Each row has the same lane permutation and independent shuffle chain.
template<unsigned Rows>
__device__ __forceinline__ void warp_h128(float4 (&v)[Rows], unsigned lane) {
#pragma unroll
    for (unsigned i = 0; i < Rows; ++i) {
        const float4 a = v[i];
        const float x = __fadd_rn(a.x, a.y), y = __fsub_rn(a.x, a.y);
        const float z = __fadd_rn(a.z, a.w), w = __fsub_rn(a.z, a.w);
        v[i] = {__fadd_rn(x, z), __fadd_rn(y, w), __fsub_rn(x, z), __fsub_rn(y, w)};
    }
#pragma unroll
    for (unsigned step = 1; step < 32; step *= 2) {
        float4 peer[Rows];
#pragma unroll
        for (unsigned i = 0; i < Rows; ++i) {
            peer[i] = {__shfl_xor_sync(0xffffffffu, v[i].x, step),
                       __shfl_xor_sync(0xffffffffu, v[i].y, step),
                       __shfl_xor_sync(0xffffffffu, v[i].z, step),
                       __shfl_xor_sync(0xffffffffu, v[i].w, step)};
        }
        auto combine = [=](float a, float b) {
            return lane & step ? __fsub_rn(b, a) : __fadd_rn(a, b);
        };
#pragma unroll
        for (unsigned i = 0; i < Rows; ++i) {
            const float4 a = v[i], b = peer[i];
            v[i] = {combine(a.x, b.x), combine(a.y, b.y), combine(a.z, b.z), combine(a.w, b.w)};
        }
    }
}
#endif

// Bit-exact warp-register inverse Hadamard transform (up to 128-pt) on one 128-float row.
__device__ __forceinline__ float4 warp_h_out(const float* row_z, unsigned lane, unsigned rot_out) {
    // The producer XORs the 16-column group into the float4 index.
    float4 a = reinterpret_cast<const float4*>(row_z)[z_group(lane)];
    if (rot_out > 1u) {
        const float t0 = __fadd_rn(a.x, a.y), t1 = __fsub_rn(a.x, a.y);
        const float t2 = __fadd_rn(a.z, a.w), t3 = __fsub_rn(a.z, a.w);
        a = {t0, t1, t2, t3};
    }
    if (rot_out > 2u) {
        const float t0 = __fadd_rn(a.x, a.z), t2 = __fsub_rn(a.x, a.z);
        const float t1 = __fadd_rn(a.y, a.w), t3 = __fsub_rn(a.y, a.w);
        a = {t0, t1, t2, t3};
    }
    if (rot_out == 128u) {
#pragma unroll
        for (unsigned d = 1u; d < 32u; d *= 2u) {
            // The product by +/-1 is exact, including signed zero. One
            // RN instruction per element replaces two predicated adds.
            const float sign = lane & d ? -1.f : 1.f;
            const float px = __shfl_xor_sync(0xffffffffu, a.x, d);
            const float py = __shfl_xor_sync(0xffffffffu, a.y, d);
            const float pz = __shfl_xor_sync(0xffffffffu, a.z, d);
            const float pw = __shfl_xor_sync(0xffffffffu, a.w, d);
            a.x = __fmaf_rn(sign, a.x, px);
            a.y = __fmaf_rn(sign, a.y, py);
            a.z = __fmaf_rn(sign, a.z, pz);
            a.w = __fmaf_rn(sign, a.w, pw);
        }
    } else if (rot_out > 4u) {
        for (unsigned d = 1u; 4u * d < rot_out; d *= 2u) {
            const bool hi = (lane & d) != 0;
            const float px = __shfl_xor_sync(0xffffffffu, a.x, d);
            const float py = __shfl_xor_sync(0xffffffffu, a.y, d);
            const float pz = __shfl_xor_sync(0xffffffffu, a.z, d);
            const float pw = __shfl_xor_sync(0xffffffffu, a.w, d);
            a.x = hi ? __fsub_rn(px, a.x) : __fadd_rn(a.x, px);
            a.y = hi ? __fsub_rn(py, a.y) : __fadd_rn(a.y, py);
            a.z = hi ? __fsub_rn(pz, a.z) : __fadd_rn(a.z, pz);
            a.w = hi ? __fsub_rn(pw, a.w) : __fadd_rn(a.w, pw);
        }
    }
    return a;
}

// The loader rejects non-finite FP16 scales. Conversion to FP32 is
// exact even for half subnormals. Each MMA pair starts on an even row.
__device__ __forceinline__ float2 scale_pair(uint32_t packed) {
    return make_float2(__half2float(__ushort_as_half(packed)),
                       __half2float(__ushort_as_half(packed >> 16)));
}

template<Code C>
__device__ __forceinline__ void packet_offsets(unsigned lane, unsigned warp, uint2& coarse, uint3& fine) {
    // Eight-bit coarse symbols use two adjacent words per warp. Hoist
    // both the pair and the wrapped predecessor. T4 fine pairs follow
    // four planes later, while T5 triples can straddle planes.
    if constexpr (geometry(C).coarse_bits == 8) {
        auto offset = [&](unsigned i) {
            return lane * 4 + (i / 4) * 128 + i % 4;
        };
        const unsigned first = 2 * warp;
        coarse = make_uint2(offset(first), offset((first + 15) % 16));
        asm volatile("" : "+r"(coarse.x), "+r"(coarse.y));
        if constexpr (C == Code::t5) {
            const unsigned i = 16 + 3 * warp;
            fine = make_uint3(offset(i), offset(i + 1), offset(i + 2));
            asm volatile("" : "+r"(fine.x), "+r"(fine.y), "+r"(fine.z));
        }
    }
}

// The file already interleaves lanes in 32-packet planes. Preserve those
// planes in shared memory. StreamRowPair::load is for global memory only.
template<Code C>
__device__ __forceinline__ void packet_fragments(const uint32_t* bank, unsigned lane, unsigned warp,
                                                 const uint3& fine, uint2 coarse, Frag& lo, Frag& hi) {
    const auto* packets = reinterpret_cast<const uint4*>(bank) + lane;
    if constexpr (C == Code::plain8) {
        const uint4 a = packets[64 * warp], b = packets[64 * warp + 32];
        lo = {a.x, b.x, a.y, b.y};
        hi = {a.z, b.z, a.w, b.w};
    } else {
        constexpr auto g = geometry(C);
        constexpr unsigned words = 2 * g.coarse_bits;
        auto word = [&](unsigned i) { return bank[lane * 4 + (i / 4) * 128 + i % 4]; };
        StreamRowPair<C> v{};
        if constexpr (g.coarse_bits == 8) {
            const uint2 pair = *reinterpret_cast<const uint2*>(bank + coarse.x);
            v.prev = bank[coarse.y];
            v.a = pair.x;
            v.b = pair.y;
        } else {
            const unsigned i = warp * g.coarse_bits / 4;
            v.prev = word(i ? i - 1 : words - 1);
            v.a = word(i);
            v.b = word(i + 1);
            if constexpr (g.coarse_bits > 8) v.c = word(i + 2);
        }
        if constexpr (C == Code::t4) {
            const uint2 f = *reinterpret_cast<const uint2*>(bank + coarse.x + 4 * 128);
            v.f0 = f.x;
            v.f1 = f.y;
        } else if constexpr (g.fine_bits == 2) {
            const unsigned i = 2 * warp;
            const uint2 f = *reinterpret_cast<const uint2*>(bank + lane * 4 + ((words + i) / 4) * 128 + i % 4);
            v.f0 = f.x;
            v.f1 = f.y;
        } else if constexpr (C == Code::t5) {
            v.f0 = bank[fine.x];
            v.f1 = bank[fine.y];
            v.f2 = bank[fine.z];
        } else if constexpr (C == Code::t6) {
            const uint4 f = packets[32 * (4 + warp)];
            v.f0 = f.x;
            v.f1 = f.y;
            v.f2 = f.z;
            v.f3 = f.w;
        }
        // Only T2.5 and T3.5 can start halfway through a word.
        auto emit = [&](unsigned j) {
            lo = {v.template decode<0>(j), v.template decode<4>(j),
                  v.template decode<1>(j), v.template decode<5>(j)};
            hi = {v.template decode<2>(j), v.template decode<6>(j),
                  v.template decode<3>(j), v.template decode<7>(j)};
        };
        if constexpr (g.coarse_bits % 4) {
            if (warp & 1) emit(1);
            else emit(0);
        } else emit(0);
    }
}

// Preserve the two-stage T4/T5 schedule, including small-SMEM tiles.
template<Code C, class TileT>
inline constexpr bool keep_two_stage = TileT::Stages == 2u && (C == Code::t4 || C == Code::t5);

#if HDLAB_FAST_FMAD
template<Code C, bool Interleave = false, class TileT>
#else
template<Code C, class TileT>
#endif
__device__ __forceinline__ void product(TileT& s, const uint8_t* w_base, unsigned end,
                                        unsigned lanes, const int8_t* x_src, unsigned n_rows,
                                        const int8_t* x_upper, Acc (&acc)[TileT::Rows / 8u]) {
    constexpr unsigned Stages = TileT::Stages;
    constexpr unsigned W = tile_words(C), TotalPkts = 32u * W / 4u;
    static_assert(TileT::WWords >= 32u * W && sizeof(TileT) <= tile_kib * 1024u);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;

    // Only linear projections can have a compact final weight block.
    if (lane >= lanes) {
#pragma unroll
        for (unsigned st = 0; st < Stages; ++st) {
#pragma unroll
            for (unsigned i = tid; i < TotalPkts; i += 256u) {
                auto* dst = s.pipe.weights[st] + 4 * i;
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    }

    // A routed block spans every lane. Fold the thread offset into
    // the base once, including for a second partial packet plane.
    constexpr bool fold_tid = !keep_two_stage<C, TileT> && TileT::Rows == 128 && TotalPkts >= 256;
    if constexpr (fold_tid) {
        w_base += tid * 16u;
        asm volatile("" : "+l"(w_base));
    }
    const uint64_t k_w_bytes = uint64_t(lanes) * (W * 4u);
    auto load_stage = [&](unsigned st, unsigned k) {
        const auto* w_src = w_base + uint64_t(k) * k_w_bytes;
        if (lane < lanes) {
#pragma unroll
            for (unsigned i = 0; i < TotalPkts; i += 256u) {
                if (TotalPkts - i >= 256u || tid < TotalPkts - i) {
                    const unsigned packet = fold_tid ? i : (warp + i / 32) * lanes + lane;
                    stream16(s.pipe.weights[st] + 4 * (tid + i), w_src + packet * 16u);
                }
            }
        }
        if constexpr (keep_two_stage<C, TileT>) {
            cp_async16(s.pipe.x[st] + tid, x_src + uint64_t(k) * 64u);
            if constexpr (TileT::Rows == 128u) {
                if (n_rows > N) cp_async16(s.pipe.x[st] + tid + 256, x_upper + uint64_t(k) * 64u);
            }
        } else {
            const uint64_t x_offset = uint64_t(k) * 64u;
            cp_async16(s.pipe.x[st] + tid, x_src + x_offset);
            if constexpr (TileT::Rows == 128u) {
                if (n_rows > N) cp_async16(s.pipe.x[st] + tid + 256, x_upper + x_offset);
            }
        }
    };

    if (!end) return;
    // Commit empty groups during drain, including K=1, so a three-stage
    // consumer can always wait for all but the newest group.
    load_stage(0u, 0u);
    asm volatile("cp.async.commit_group;" ::: "memory");
    if constexpr (Stages == 3u) {
        if (1u < end) load_stage(1u, 1u);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    uint2 coarse{};
    uint3 fine{};
    packet_offsets<C>(lane, warp, coarse, fine);
    unsigned cur_st = 0u;
    for (unsigned k = 0; k < end; ++k) {
        const unsigned next_st = keep_two_stage<C, TileT>
            ? (cur_st == 0 ? Stages - 1 : cur_st - 1)
            : Stages == 2 ? 1u - cur_st : (cur_st == 0 ? 2u : cur_st - 1u);
        if constexpr (Stages == 3u) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            if (k + 2u < end) load_stage(next_st, k + 2u);
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 1u < end) load_stage(next_st, k + 1u);
        }

        asm volatile("cp.async.commit_group;" ::: "memory");
#if HDLAB_FAST_FMAD
        if constexpr (Interleave) {
            static_assert(C == Code::t4);
            const auto* bank = s.pipe.weights[cur_st];
            const uint2 pair = *reinterpret_cast<const uint2*>(bank + coarse.x);
            const uint2 f = *reinterpret_cast<const uint2*>(bank + coarse.x + 4 * 128);
            StreamRowPair<C> v{};
            v.prev = bank[coarse.y];
            v.a = pair.x;
            v.b = pair.y;
            v.f0 = f.x;
            v.f1 = f.y;
            const auto* x_base = s.pipe.x[cur_st] + lane;
            constexpr unsigned Slices = 4;
            const Frag lo{v.template decode<0>(0), v.template decode<4>(0),
                          v.template decode<1>(0), v.template decode<5>(0)};
            uint4 b0[Slices];
#pragma unroll
            for (unsigned i = 0; i < Slices; ++i) b0[i] = x_base[32u * i];
#pragma unroll
            for (unsigned i = 0; i < Slices; ++i) mma_u8s8(acc[i], lo, b0[i].x, b0[i].y);
            const Frag hi{v.template decode<2>(0), v.template decode<6>(0),
                          v.template decode<3>(0), v.template decode<7>(0)};
#pragma unroll
            for (unsigned i = 0; i < Slices; ++i) mma_u8s8(acc[i], hi, b0[i].z, b0[i].w);
#pragma unroll
            for (unsigned p = Slices; p < TileT::Rows / 8u; p += Slices) {
                if (8u * p >= n_rows) break;
                uint4 b[Slices];
#pragma unroll
                for (unsigned i = 0; i < Slices; ++i) b[i] = x_base[32u * (p + i)];
#pragma unroll
                for (unsigned i = 0; i < Slices; ++i) mma_u8s8(acc[p + i], lo, b[i].x, b[i].y);
#pragma unroll
                for (unsigned i = 0; i < Slices; ++i) mma_u8s8(acc[p + i], hi, b[i].z, b[i].w);
            }
        } else {
#endif
        Frag lo, hi;
        packet_fragments<C>(s.pipe.weights[cur_st], lane, warp, fine, coarse, lo, hi);
        const auto* x_base = s.pipe.x[cur_st] + lane;
        // Wide jobs expose four independent accumulators between dependent
        // IMMA instructions. Both 64-row activation halves are padded.
        constexpr unsigned Slices = TileT::Rows == 128 ? 4 : 2;
#pragma unroll
        for (unsigned p = 0; p < TileT::Rows / 8u; p += Slices) {
            if (p && 8u * p >= n_rows) break;
            uint4 b[Slices];
#pragma unroll
            for (unsigned i = 0; i < Slices; ++i) b[i] = x_base[32u * (p + i)];
#pragma unroll
            for (unsigned i = 0; i < Slices; ++i) mma_u8s8(acc[p + i], lo, b[i].x, b[i].y);
#pragma unroll
            for (unsigned i = 0; i < Slices; ++i) mma_u8s8(acc[p + i], hi, b[i].z, b[i].w);
        }

#if HDLAB_FAST_FMAD
        }
#endif
        if constexpr (Stages == 3u) {
            cur_st = (cur_st == 2u) ? 0u : cur_st + 1u;
        } else {
            cur_st ^= 1u;
        }
    }
    __syncthreads();
}

#if HDLAB_FAST_FMAD
template<Code Fixed, bool Gate, bool Routed, bool Half2Fwht = false, bool FastSwiglu = false, bool Interleave = false, class TileT>
#else
template<Code Fixed, bool Gate, bool Routed, class TileT>
#endif
__device__ __forceinline__ void project_impl(TileT& s, const Sm80Weight& w, RhtRows rows,
                                             unsigned first, MatrixView out, bool fast_fwht = false) {
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    constexpr unsigned T = TileT::Rows;
    // Read the coordinate at each use to avoid extending its live range.
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    constexpr bool panel_grid = Gate && T == 128 && std::is_same_v<TileT, GateTile<Fixed, 128, true>>;
#endif
    static_assert(T != 128 || Routed); // Wide packet addressing assumes full lanes.
    const unsigned n_rows = min(T, rows.rows - first);

    const Code runtime_code = Fixed != Code::invalid ? Fixed : w.layout.code;
    const float centre = Fixed != Code::invalid
        ? (Fixed == Code::plain8 ? 128.f : geometry(Fixed).centre)
        : (runtime_code == Code::plain8 ? 128.f : geometry(runtime_code).centre);

    // Round each scale exactly as in the epilogue, once per token across
    // all output lanes and both Gate passes. Keep the row-scale multiply last.
    if (tid < n_rows) {
        const unsigned idx = first + tid;
        const unsigned tgt = Routed ? rows.slots[idx] : idx;
        const unsigned src = (Routed && (Gate || rows.fanout != 1u)) ? (tgt / rows.fanout) : tgt;
        s.meta.src[tid] = src;
        s.meta.target[tid] = tgt;
        s.meta.scale[tid] = make_float2(__fmul_rn(centre, __int2float_rn(rows.xsum[src])),
                                       __fmul_rn(rows.xamax[src], w.g));
    } else if constexpr (T == 128) {
        // The wide transpose handles a full batch, even on the final tail.
        if (tid < T) s.meta.scale[tid] = make_float2(0.f, 0.f);
    }
    __syncthreads();

    // Hoist weight metadata and per-thread activation pointer out of the K-loop.
    const unsigned x_row = tid >> 2;
    // Both launchers exclude empty jobs. Repeat the last valid source in
    // a partial half. MMA columns are independent and only live rows retire.
    auto source = [&](unsigned row) {
        const unsigned src = s.meta.src[min(row, n_rows - 1)];
        return rows.xq + uint64_t(src) * rows.stride + (tid & 3u) * 16u;
    };
    const int8_t* x_src = source(x_row);
    const int8_t* x_upper = T == 128u ? source(x_row + N) : nullptr;
    const unsigned k_tiles = w.layout.k_tiles();
    const unsigned rot_out = w.rot_out;
    const uint8_t* w_data = w.data;
    const unsigned w_words = Fixed != Code::invalid ? tile_words(Fixed) : tile_words(runtime_code);
    const uint64_t scale_base = uint64_t(w.layout.rows) * k_tiles * w_words;
    const uint64_t out_sign_off = w.out_offset();
    const unsigned chunks_per_half = out.columns / M_CTA;
    const unsigned local0 = mrow(warp, lane >> 2, 0u);
    const unsigned col0 = out_col(lane, 0u);
    const unsigned col1 = out_col(lane, 1u);
    const unsigned sign_shift = (lane & 1u) << 2;

    constexpr unsigned RegSlices = [] {
        if constexpr (Gate) return TileT::RegSlices;
        else return 0u;
    }();
    [[maybe_unused]] Gate4 tail[RegSlices ? RegSlices : 1]{};
#if HDLAB_FAST_FMAD
    const unsigned t16 = lane & 15u;
    uint8_t h2_bits[2]{};
    if constexpr (Half2Fwht) {
        static_assert(T == 128);
        // Gate and Up use distinct sign blocks. Pack one nibble per pass.
        if (rot_out == 128u) {
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned g = t16 + j * 16;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                const auto* sign = w_data + out_sign_off + (panel_grid ? blockIdx.y : blockIdx.x) * 16 + g / 2;
#else
                const auto* sign = w_data + out_sign_off + blockIdx.x * 16 + g / 2;
#endif
                h2_bits[j] = (*sign >> sign_shift) & 15u;
                if constexpr (Gate)
                    h2_bits[j] |= (sign[chunks_per_half * 16] >> sign_shift) << 4;
            }
        }
    }
#endif
    for (unsigned pass = 0; pass <= unsigned(Gate); ++pass) {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        const unsigned block = (panel_grid ? blockIdx.y : blockIdx.x) + pass * chunks_per_half;
#else
        const unsigned block = blockIdx.x + pass * chunks_per_half;
#endif
        // Routed prefill is only launched for whole 128-column blocks.
        const unsigned lanes = Routed ? 32u : w.layout.lanes(block);
        const uint8_t* w_base = w_data + uint64_t(block) * 32ull * k_tiles * w_words * 4ull;
        // Load the aligned pair of FP16 scales once across all row slices.
        const auto* scales = w_data + scale_base + 2ull * (block * M_CTA + local0);
        constexpr bool early_scale = keep_two_stage<Fixed, TileT>;
        // Other schedules keep the pair packed through K to shorten FP32 lifetimes.
        const unsigned packed = *reinterpret_cast<const uint32_t*>(scales);
        float2 pair;
        if constexpr (early_scale) pair = scale_pair(packed);
        Acc acc[T / 8u]{};
        if constexpr (Fixed != Code::invalid) {
#if HDLAB_FAST_FMAD
            product<Fixed, Interleave>(s, w_base, k_tiles, lanes, x_src, n_rows, x_upper, acc);
#else
            product<Fixed>(s, w_base, k_tiles, lanes, x_src, n_rows, x_upper, acc);
#endif
        } else {
            switch (runtime_code) {
#define HDLAB_PF_CASE(c) case Code::c: product<Code::c>(s, w_base, k_tiles, lanes, x_src, n_rows, x_upper, acc); break
            HDLAB_PF_CASE(t2);
            HDLAB_PF_CASE(t2p5);
            HDLAB_PF_CASE(t3);
            HDLAB_PF_CASE(t3p5);
            HDLAB_PF_CASE(t6);
            HDLAB_PF_CASE(plain8);
#undef HDLAB_PF_CASE
            default: return;
            }
        }

        if constexpr (!early_scale) pair = scale_pair(packed);
        const float s0 = pair.x, s1 = pair.y;
        // Defer the sign load to keep wide T5 Gate spill-free during K.
        const uint8_t out_sbyte = rot_out > 1u ? w_data[out_sign_off + ((block * M_CTA) >> 3) + (lane >> 1)] : 0u;
        const unsigned s_bits = (out_sbyte >> sign_shift) & 0xfu;

        // Alternate banks so the next producer cannot overwrite a row
        // while a slower warp is still reading it after the barrier.
        constexpr unsigned Batch = Gate ? 2u : 4u;
#pragma unroll 1
        for (unsigned base = 0; base < T / 8u; base += Batch) {
            if (8u * base >= n_rows) break;
            Acc batch[Batch];
#pragma unroll
            for (unsigned i = 0; i < T / 8u; i += Batch) {
                // Seed the wide register batch directly, then select later slices.
                if (base == i || (!early_scale && T == 128 && i == 0)) {
#pragma unroll
                    for (unsigned u = 0; u < Batch; ++u) {
                        if constexpr (T == 128) batch[u] = acc[i + u];
                        else s.epi.pending[u][tid] = acc[i + u];
                    }
                }
            }
            auto transpose = [&](unsigned u, Acc d, float* z_buf) {
                const unsigned row_base = 8u * (base + u);
                // Exact epi_fitq_rne preserving IEEE-754 parenthesization under --fmad=false.
                const unsigned r0 = row_base + col0;
                const unsigned r1 = row_base + col1;
                float z00 = 0.f, z01 = 0.f, z10 = 0.f, z11 = 0.f;
                if (T == 128 || r0 < n_rows) {
                    const float2 scale = s.meta.scale[r0];
                    z00 = __fmul_rn(__fsub_rn(__int2float_rn(d.x), scale.x), __fmul_rn(scale.y, s0));
                    z10 = __fmul_rn(__fsub_rn(__int2float_rn(d.z), scale.x), __fmul_rn(scale.y, s1));
                }
                if (T == 128 || r1 < n_rows) {
                    const float2 scale = s.meta.scale[r1];
                    z01 = __fmul_rn(__fsub_rn(__int2float_rn(d.y), scale.x), __fmul_rn(scale.y, s0));
                    z11 = __fmul_rn(__fsub_rn(__int2float_rn(d.w), scale.x), __fmul_rn(scale.y, s1));
                }
                // The two output rows are adjacent. Preserve both values in one aligned store.
                auto* pairs = reinterpret_cast<float2*>(z_buf);
                pairs[col0 * 66u + z_pair(local0)] = make_float2(z00, z10);
                pairs[col1 * 66u + z_pair(local0)] = make_float2(z01, z11);
            };
            const unsigned bank = base & Batch;
            if constexpr (T == 128) {
#pragma unroll
                for (unsigned u = 0; u < Batch; ++u)
                    transpose(u, batch[u], &s.epi.z[bank + u][0][0]);
                __syncthreads();
            }
#if HDLAB_FAST_FMAD
            auto retire_group = [&](unsigned u, unsigned row_idx, float4 val, unsigned lane, unsigned s_bits) {
#else
            auto retire = [&](unsigned u, unsigned row_idx, float4 val) {
#endif
                if (rot_out > 1u) {
                    val.x = __uint_as_float(__float_as_uint(val.x) ^ ((s_bits & 1u) << 31));
                    val.y = __uint_as_float(__float_as_uint(val.y) ^ (((s_bits >> 1) & 1u) << 31));
                    val.z = __uint_as_float(__float_as_uint(val.z) ^ (((s_bits >> 2) & 1u) << 31));
                    val.w = __uint_as_float(__float_as_uint(val.w) ^ (((s_bits >> 3) & 1u) << 31));
                }
                if constexpr (Gate) {
                    auto* dst = static_cast<uint8_t*>(out.data) +
                                uint64_t(s.meta.target[row_idx]) * out.stride_bytes;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                    auto* out4_ptr = reinterpret_cast<float4*>(dst) + (panel_grid ? blockIdx.y : blockIdx.x) * 32u + lane;
#else
                    auto* out4_ptr = reinterpret_cast<float4*>(dst) + blockIdx.x * 32u + lane;
#endif
#if HDLAB_FAST_FMAD
                    const bool compact_gate = Routed && out.dtype == Dtype::Bf16;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                    auto* packet_ptr = reinterpret_cast<Gate4*>(dst) + (panel_grid ? blockIdx.y : blockIdx.x) * 32u + lane;
#else
                    auto* packet_ptr = reinterpret_cast<Gate4*>(dst) + blockIdx.x * 32u + lane;
#endif
#endif
                    float4 gv;
                    if constexpr (TileT::BF16) {
                        Gate4 packet{};
                        if (!pass) packet = {__floats2bfloat162_rn(val.x, val.y),
                                             __floats2bfloat162_rn(val.z, val.w)};
#if HDLAB_FAST_FMAD && defined(HDLAB_FITQ10_SMALL_SMEM)
                        // As in the FP32 gate, borrow the destination for rows
                        // beyond the shared cache. The same lane reads it on Up.
                        if (row_idx >= TileT::SharedRows) {
                            auto* tmp = compact_gate ? packet_ptr : reinterpret_cast<Gate4*>(out4_ptr);
                            if (!pass) *tmp = packet;
                            else packet = *tmp;
                        } else {
                            if (!pass) s.h[row_idx][lane] = packet;
                            else packet = s.h[row_idx][lane];
                        }
#else
                        if (RegSlices == 0 || row_idx < TileT::SharedRows) {
                            if (!pass) s.h[row_idx][lane] = packet;
                            else packet = s.h[row_idx][lane];
                        } else if constexpr (RegSlices > 0) {
#pragma unroll
                            for (unsigned i = 0; i < RegSlices; ++i) {
                                if (base + u == TileT::SharedRows / 8 + i) {
                                    if (!pass) tail[i] = packet;
                                    else packet = tail[i];
                                }
                            }
                        }
#endif
                        if (!pass) return;
                        const float2 xy = __bfloat1622float2(packet.xy);
                        const float2 zw = __bfloat1622float2(packet.zw);
                        gv = {xy.x, xy.y, zw.x, zw.y};
                    } else {
                        const bool cached = row_idx < TileT::Cached;
#if HDLAB_FAST_FMAD
                        if (compact_gate && !cached) {
                            if (!pass) {
                                *packet_ptr = {__floats2bfloat162_rn(val.x,val.y), __floats2bfloat162_rn(val.z,val.w)};
                                return;
                            }
                            const Gate4 packet = *packet_ptr;
                            const float2 xy = __bfloat1622float2(packet.xy);
                            const float2 zw = __bfloat1622float2(packet.zw);
                            gv = {xy.x,xy.y,zw.x,zw.y};
                        } else {
#endif
                            if (!pass) {
                                if (cached) s.h[row_idx][lane] = val;
                                else *out4_ptr = val;
                                return;
                            }
                            gv = cached ? s.h[row_idx][lane] : *out4_ptr;
#if HDLAB_FAST_FMAD
                        }
#endif
                    }
#if HDLAB_FAST_FMAD
                    auto combine = [](float g, float v) {
                        if constexpr (FastSwiglu) return SwiGLUEpilogue{}.combine_fast(g, v);
                        return SwiGLUEpilogue{}.combine(g, v);
                    };
                    const float4 out4 = {combine(gv.x, val.x), combine(gv.y, val.y),
                                         combine(gv.z, val.z), combine(gv.w, val.w)};
#else
                    const float4 out4 = {
                        SwiGLUEpilogue{}.combine(gv.x, val.x),
                        SwiGLUEpilogue{}.combine(gv.y, val.y),
                        SwiGLUEpilogue{}.combine(gv.z, val.z),
                        SwiGLUEpilogue{}.combine(gv.w, val.w),
                    };
#endif
#if HDLAB_FAST_FMAD
                    if (compact_gate)
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                        __stcs(reinterpret_cast<uint2*>(dst) + (panel_grid ? blockIdx.y : blockIdx.x) * 32u + lane, pack_down(out4));
#else
                        __stcs(reinterpret_cast<uint2*>(dst) + blockIdx.x * 32u + lane, pack_down(out4));
#endif
                    else
#endif
                        store_prefill(out4_ptr, out4);
                } else {
                    auto* dst = static_cast<uint8_t*>(out.data) +
                                uint64_t(s.meta.target[row_idx]) * out.stride_bytes;
                    const unsigned i = blockIdx.x * 32u + lane;
                    const bool compact = Routed && out.dtype == Dtype::Bf16;
                    dst += i * (compact ? 8u : 16u);
                    if (compact)
                        __stcs(reinterpret_cast<uint2*>(dst), pack_down(val));
                    else
                        store_prefill(reinterpret_cast<float4*>(dst), val);
                }
            };
#if HDLAB_FAST_FMAD
            auto retire = [&](unsigned u, unsigned row_idx, float4 val) {
                retire_group(u, row_idx, val, lane, s_bits);
            };
            if constexpr (T == 128) {
                if constexpr (Half2Fwht) {
                    if (rot_out == 128u) {
                        const unsigned sub = lane >> 4;
                        // Gate has one pair, Down has two. Both Gate passes use
                        // the same (row,g) for the shared packet or global scratch.
#pragma unroll
                        for (unsigned pair = 0; pair < Batch; pair += 2) {
                            const unsigned u = pair + sub, row = 8u * (base + u) + warp;
                            const auto* z = reinterpret_cast<const float4*>(s.epi.z[bank + u][warp]);
                            float4 v[2] = {z[z_group(t16)], z[z_group(t16 + 16)]};
                            subwarp_h128(v, t16);
                            if (row < n_rows) {
#pragma unroll
                                for (unsigned j = 0; j < 2; ++j) {
                                    const unsigned g = t16 + j * 16;
                                    const unsigned bits = h2_bits[j] >> (pass * 4);
                                    retire_group(u, row, v[j], g, bits);
                                }
                            }
                        }
                        continue;
                    }
                } else if (fast_fwht && rot_out == 128u) {
                    float4 v[Batch];
#pragma unroll
                    for (unsigned u = 0; u < Batch; ++u)
                        v[u] = reinterpret_cast<const float4*>(s.epi.z[bank + u][warp])[z_group(lane)];
                    warp_h128(v, lane);
#pragma unroll
                    for (unsigned u = 0; u < Batch; ++u) {
                        const unsigned row = 8u * (base + u) + warp;
                        if (row < n_rows) retire(u, row, v[u]);
                    }
                    continue;
                }
            }
#endif
#pragma unroll 1
            for (unsigned u = 0; u < Batch; ++u) {
                const unsigned row_base = 8u * (base + u);
                if (row_base >= n_rows) break;
                float* z_buf = &s.epi.z[T == 128 ? bank + u : u & 1u][0][0];
                if constexpr (T != 128) {
                    transpose(u, s.epi.pending[u][tid], z_buf);
                    __syncthreads();
                }
                const unsigned row_idx = row_base + warp;
                if (row_idx < n_rows) {
                    float4 val = warp_h_out(z_buf + warp * 132u, lane, rot_out);
                    retire(u, row_idx, val);
                }
            }
        }
        // Pass 0 -> Pass 1 transition needs z[] reads complete before Pass 1 cp.async reuses pipe.
        if constexpr (Gate) {
            if (!pass) __syncthreads();
        }
    }
}

template<Code C, bool Swiglu>
__global__ __launch_bounds__(256, sm120_min_blocks((C == Code::t4 || C == Code::t5) ? 3 : 2,
                                                   C == Code::t4 && Swiglu))
void linear(const __grid_constant__ Segment seg, RhtRows rows) {
    extern __shared__ __align__(16) unsigned char storage[];
    rows.slots = nullptr;
    if (N * blockIdx.y >= rows.rows) return;
    if constexpr (Swiglu) {
        project_impl<C, true, false>(*reinterpret_cast<GateTile<C>*>(storage),
                                     seg.weight, rows, N * blockIdx.y, seg.output);
    } else {
        project_impl<C, false, false>(*reinterpret_cast<DownTile<C>*>(storage),
                                      seg.weight, rows, N * blockIdx.y, seg.output);
    }
}

#if HDLAB_FAST_FMAD
template<Code C, bool Gate, unsigned T, bool Compact = false, bool Half2Fwht = false, bool FastSwiglu = false, bool Interleave = false>
#else
template<Code C, bool Gate, unsigned T, bool Compact = false>
#endif
__device__ __forceinline__ void grouped_impl(const ExpertDesc* experts, Bucket bucket, RhtRows rows, MatrixView out) {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    const unsigned index = Compact ? blockIdx.z * gridDim.x + blockIdx.x : blockIdx.y;
    if (index >= *bucket.count) return;
    const auto job = bucket.jobs[bucket.ids[index]];
#else
    if (blockIdx.y >= *bucket.count) return;
    const auto job = bucket.jobs[bucket.ids[blockIdx.y]];
#endif
    if (!job.count) return;
    const auto& expert = experts[job.expert];
    rows.slots = bucket.slots + job.first;
    rows.fanout = bucket.fanout;
    rows.rows = job.count;
    extern __shared__ __align__(16) unsigned char storage[];
    if constexpr (Gate) {
#if HDLAB_FAST_FMAD
        project_impl<C, true, true, Half2Fwht, FastSwiglu, Interleave>(*reinterpret_cast<GateTile<C, T, Compact>*>(storage),
#else
        project_impl<C, true, true>(*reinterpret_cast<GateTile<C, T, Compact>*>(storage),
#endif
                                    expert.gate_up, rows, 0u, out, bucket.fast_fwht);
    } else {
#if HDLAB_FAST_FMAD
        project_impl<C, false, true, Half2Fwht, FastSwiglu>(*reinterpret_cast<DownTile<C, T>*>(storage),
#else
        project_impl<C, false, true>(*reinterpret_cast<DownTile<C, T>*>(storage),
#endif
                                     expert.down, rows, 0u, out, bucket.fast_fwht);
    }
}

#if HDLAB_FAST_FMAD
template<Code C, bool Half2Fwht = false, bool FastSwiglu = false, bool Interleave = false>
__global__ __launch_bounds__(256, 2)
#else
template<Code C>
__global__ __launch_bounds__(256, tile_kib == 48 ? 1 : 2)
#endif
void grouped_gate128(const ExpertDesc* experts, Bucket bucket, RhtRows rows, MatrixView out) {
#if HDLAB_FAST_FMAD
    grouped_impl<C, true, 128, true, Half2Fwht, FastSwiglu, Interleave>(experts, bucket, rows, out);
#else
    grouped_impl<C, true, 128, true>(experts, bucket, rows, out);
#endif
}

// The generic T64 gate needs more than 80 registers to stay spill-free.
#if HDLAB_FAST_FMAD
template<Code C, bool Gate, unsigned T = N, bool Half2Fwht = false, bool FastSwiglu = false>
#else
template<Code C, bool Gate, unsigned T = N>
#endif
requires (C != Code::invalid || Gate || T != 128)
__global__ __launch_bounds__(256, T == N && (!Gate || C != Code::invalid) ?
                                  sm120_min_blocks(3, C == Code::t5) : 2)
void grouped(const ExpertDesc* experts, Bucket bucket, RhtRows rows, MatrixView out) {
#if HDLAB_FAST_FMAD
    grouped_impl<C, Gate, T, false, Half2Fwht, FastSwiglu>(experts, bucket, rows, out);
#else
    grouped_impl<C, Gate, T>(experts, bucket, rows, out);
#endif
}

// Two blocks alone allow 128 registers. Bound the six-codec Down path
// explicitly so that it retains the same headroom as the fixed codecs.
#if HDLAB_FAST_FMAD
template<Code C, bool Gate, unsigned T, bool Half2Fwht = false>
#else
template<Code C, bool Gate, unsigned T>
#endif
requires (C == Code::invalid && !Gate && T == 128)
__global__ __maxnreg__(123)
void grouped(const ExpertDesc* experts, Bucket bucket, RhtRows rows, MatrixView out) {
#if HDLAB_FAST_FMAD
    grouped_impl<C, Gate, T, false, Half2Fwht>(experts, bucket, rows, out);
#else
    grouped_impl<C, Gate, T>(experts, bucket, rows, out);
#endif
}

#if HDLAB_FAST_FMAD
bool grouped_down_128t_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_GROUPED_DOWN_128T");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

template<Code C>
struct alignas(16) DownTile128 {
    static constexpr unsigned Words = bank_words<C>();
    static constexpr unsigned Stages = tile_kib == 48 && C == Code::invalid ? 2 : 3;
    struct : RowMeta<128> {
        const int8_t* x_row_ptr[128];
        const uint8_t* w_base;
    } meta;
    union {
        struct {
            uint32_t weights[Stages][Words];
            uint4 x[Stages][512];
        } pipe;
        Epilogue<128, 4> epi;
    };
};

template<Code C, class Tile>
__device__ __forceinline__ void down_product(Tile& s, unsigned end, unsigned n_rows, Acc (&acc)[16][2]) {
    constexpr unsigned Stages = Tile::Stages, TotalPkts = 8 * tile_words(C);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    auto load = [&](unsigned st, unsigned k) {
        const auto* w = s.meta.w_base + uint64_t(k) * TotalPkts * 16u;
#pragma unroll
        for (unsigned i = 0; i < TotalPkts; i += 128)
            if (tid + i < TotalPkts)
                stream16(s.pipe.weights[st] + (tid + i) * 4, w + (tid + i) * 16);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned row = (tid >> 2) + j * 32;
            if (row < n_rows)
                cp_async16(s.pipe.x[st] + tid + j * 128,
                           s.meta.x_row_ptr[row] + ((tid & 3) * 16 + k * 64));
        }
    };
    // Empty commits on drain keep wait_group valid even for a single K tile.
#pragma unroll
    for (unsigned i = 0; i < Stages - 1; ++i) {
        if (i < end) load(i, i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    unsigned cur = 0;
    for (unsigned k = 0; k < end; ++k) {
        asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 2) : "memory");
        __syncthreads();
        if (k + Stages - 1 < end) load(cur ? cur - 1 : Stages - 1, k + Stages - 1);
        asm volatile("cp.async.commit_group;" ::: "memory");
        Frag lo[2], hi[2];
#pragma unroll
        for (unsigned a = 0; a < 2; ++a) {
            uint2 coarse{};
            uint3 fine{};
            packet_offsets<C>(lane, 2 * warp + a, coarse, fine);
            packet_fragments<C>(s.pipe.weights[cur], lane, 2 * warp + a, fine, coarse, lo[a], hi[a]);
        }
        // The runtime codec switch needs more decode registers than T4/T5.
        constexpr unsigned Slices = C == Code::t4 || C == Code::t5 ? 4 : 2;
#pragma unroll
        for (unsigned p = 0; p < 16; p += Slices) {
            if (p && 8 * p >= n_rows) break;
            uint4 b[Slices];
#pragma unroll
            for (unsigned i = 0; i < Slices; ++i) b[i] = s.pipe.x[cur][32 * (p + i) + lane];
#pragma unroll
            for (unsigned i = 0; i < Slices; ++i) {
                mma_u8s8(acc[p+i][0], lo[0], b[i].x, b[i].y);
                mma_u8s8(acc[p+i][1], lo[1], b[i].x, b[i].y);
            }
#pragma unroll
            for (unsigned i = 0; i < Slices; ++i) {
                mma_u8s8(acc[p+i][0], hi[0], b[i].z, b[i].w);
                mma_u8s8(acc[p+i][1], hi[1], b[i].z, b[i].w);
            }
        }
        cur = cur + 1 == Stages ? 0 : cur + 1;
    }
    __syncthreads();
}

template<Code C>
#ifdef HDLAB_FITQ10_SMALL_SMEM
__global__ __launch_bounds__(128, 2)
#else
__global__ __launch_bounds__(128, sm120_min_blocks(3))
#endif
void grouped_down128_4x1(const ExpertDesc* experts, Bucket bucket, RhtRows rows, MatrixView out) {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    const unsigned index = blockIdx.z * gridDim.x + blockIdx.x;
    if (index >= *bucket.count) return;
    const auto job = bucket.jobs[bucket.ids[index]];
    const unsigned chunk = blockIdx.y;
#else
    if (blockIdx.y >= *bucket.count) return;
    const auto job = bucket.jobs[bucket.ids[blockIdx.y]];
#endif
    const unsigned n_rows = job.count;
    if (!n_rows) return;
    const auto& w = experts[job.expert].down;
    extern __shared__ __align__(16) unsigned char storage[];
    static_assert(sizeof(DownTile128<C>) <= (tile_kib == 48 ? 48 : 53) * 1024);
    auto& s = *reinterpret_cast<DownTile128<C>*>(storage);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const Code code = C == Code::invalid ? w.layout.code : C;
    const unsigned kt = w.layout.k_tiles(), words = tile_words(code);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if (!tid) s.meta.w_base = w.data + uint64_t(chunk) * 128 * kt * words;
#else
    if (!tid) s.meta.w_base = w.data + uint64_t(blockIdx.x) * 128 * kt * words;
#endif
    if (tid < n_rows) {
        const unsigned target = bucket.slots[job.first + tid];
        const unsigned src = bucket.fanout == 1 ? target : target / bucket.fanout;
        const float centre = code == Code::plain8 ? 128.f : geometry(code).centre;
        s.meta.src[tid] = src;
        s.meta.target[tid] = target;
        s.meta.scale[tid] = make_float2(__fmul_rn(centre, __int2float_rn(rows.xsum[src])),
                                       __fmul_rn(rows.xamax[src], w.g));
        s.meta.x_row_ptr[tid] = rows.xq + uint64_t(src) * rows.stride;
    } else s.meta.scale[tid] = make_float2(0.f, 0.f);
    __syncthreads();
    Acc acc[16][2]{};
    if constexpr (C != Code::invalid) down_product<C>(s, kt, n_rows, acc);
    else {
        switch (code) {
#define HDLAB_DOWN_CASE(c) case Code::c: down_product<Code::c>(s, kt, n_rows, acc); break
        HDLAB_DOWN_CASE(t2);
        HDLAB_DOWN_CASE(t2p5);
        HDLAB_DOWN_CASE(t3);
        HDLAB_DOWN_CASE(t3p5);
        HDLAB_DOWN_CASE(t6);
        HDLAB_DOWN_CASE(plain8);
#undef HDLAB_DOWN_CASE
        default: return;
        }
    }

    const unsigned rot = w.rot_out, t16 = lane & 15u;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    const auto* signs = w.data + w.out_offset() + chunk * 16;
    const auto* scales = w.data + uint64_t(w.layout.rows) * kt * words + chunk * 256;
#else
    const auto* signs = w.data + w.out_offset() + blockIdx.x * 16;
    const auto* scales = w.data + uint64_t(w.layout.rows) * kt * words + blockIdx.x * 256;
#endif
    float2 scale[2];
#pragma unroll
    for (unsigned a = 0; a < 2; ++a) {
        const unsigned local = mrow(2 * warp + a, lane >> 2, 0);
        scale[a] = scale_pair(*reinterpret_cast<const uint32_t*>(scales + 2 * local));
    }
    auto retire = [&](unsigned row, unsigned g, float4 v) {
        if (rot > 1) {
            const unsigned bits = signs[g / 2] >> (4 * (g & 1));
            v.x = __uint_as_float(__float_as_uint(v.x) ^ (bits << 31));
            v.y = __uint_as_float(__float_as_uint(v.y) ^ ((bits >> 1) << 31));
            v.z = __uint_as_float(__float_as_uint(v.z) ^ ((bits >> 2) << 31));
            v.w = __uint_as_float(__float_as_uint(v.w) ^ ((bits >> 3) << 31));
        }
        auto* dst = static_cast<uint8_t*>(out.data) + uint64_t(s.meta.target[row]) * out.stride_bytes;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        const unsigned i = chunk * 32 + g;
#else
        const unsigned i = blockIdx.x * 32 + g;
#endif
        if (out.dtype == Dtype::Bf16) __stcs(reinterpret_cast<uint2*>(dst) + i, pack_down(v));
        else store_prefill(reinterpret_cast<float4*>(dst) + i, v);
    };
#pragma unroll
    for (unsigned base = 0; base < 16; base += 4) {
        if (8 * base >= n_rows) break;
        const unsigned bank = base & 4;
#pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
#pragma unroll
            for (unsigned a = 0; a < 2; ++a) {
                const Acc d = acc[base + u][a];
                const unsigned local = mrow(2 * warp + a, lane >> 2, 0);
                auto put = [&](unsigned col, int x, int y) {
                    const float2 f = s.meta.scale[8 * (base + u) + col];
                    auto* z = reinterpret_cast<float2*>(s.epi.z[bank + u][col]);
                    z[z_pair(local)] = make_float2(
                        __fmul_rn(__fsub_rn(__int2float_rn(x), f.x), __fmul_rn(f.y, scale[a].x)),
                        __fmul_rn(__fsub_rn(__int2float_rn(y), f.x), __fmul_rn(f.y, scale[a].y)));
                };
                put(out_col(lane, 0), d.x, d.z);
                put(out_col(lane, 1), d.y, d.w);
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned rp = 0; rp < 2; ++rp) {
            const unsigned r = rp * 4 + warp;
            if (rot == 128) {
#pragma unroll
                for (unsigned pair = 0; pair < 4; pair += 2) {
                    const unsigned u = pair + (lane >> 4), row = 8 * (base + u) + r;
                    const auto* z = reinterpret_cast<const float4*>(s.epi.z[bank + u][r]);
                    float4 v[2] = {z[z_group(t16)], z[z_group(t16 + 16)]};
                    subwarp_h128<2>(v, t16);
                    if (row < n_rows) {
                        retire(row, t16, v[0]);
                        retire(row, t16 + 16, v[1]);
                    }
                }
            } else {
#pragma unroll
                for (unsigned u = 0; u < 4; ++u) {
                    const unsigned row = 8 * (base + u) + r;
                    if (row < n_rows) retire(row, lane, warp_h_out(s.epi.z[bank + u][r], lane, rot));
                }
            }
        }
    }
}
#endif

template<class F>
void dispatch(Code code, F launch) {
    if (code == Code::t4) launch.template operator()<Code::t4>();
    else if (code == Code::t5) launch.template operator()<Code::t5>();
    else launch.template operator()<Code::invalid>();
}

bool configure_max_smem(const void* fn, size_t bytes) {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) return false;
    if (bytes <= 48u * 1024u) return true;
    return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(bytes)) == cudaSuccess;
}

template<Code C>
bool configure_code() {
    const bool down_ok =
        configure_sm80_kernel_attrs(reinterpret_cast<const void*>(linear<C, false>), sizeof(DownTile<C>)) == cudaSuccess &&
        configure_sm80_kernel_attrs(reinterpret_cast<const void*>(grouped<C, false>), sizeof(DownTile<C>)) == cudaSuccess;
    const bool gate_ok = (C == Code::t4 || C == Code::t5 || sizeof(GateTile<C>) > 48u * 1024u)
        ? (configure_max_smem(reinterpret_cast<const void*>(linear<C, true>), sizeof(GateTile<C>)) &&
           configure_max_smem(reinterpret_cast<const void*>(grouped<C, true>), sizeof(GateTile<C>)))
        : (configure_sm80_kernel_attrs(reinterpret_cast<const void*>(linear<C, true>), sizeof(GateTile<C>)) == cudaSuccess &&
           configure_sm80_kernel_attrs(reinterpret_cast<const void*>(grouped<C, true>), sizeof(GateTile<C>)) == cudaSuccess);
    return down_ok && gate_ok &&
#if HDLAB_FAST_FMAD
        configure_max_smem(reinterpret_cast<const void*>(grouped_gate128<Code::t4, true, true, true>), sizeof(GateTile<Code::t4, 128, true>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped_gate128<Code::t4, true, false, true>), sizeof(GateTile<Code::t4, 128, true>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped_gate128<Code::t4, false, true, true>), sizeof(GateTile<Code::t4, 128, true>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped_gate128<Code::t4, false, false, true>), sizeof(GateTile<Code::t4, 128, true>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped_gate128<C, false, true>), sizeof(GateTile<C, 128, true>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped_gate128<C, true, true>), sizeof(GateTile<C, 128, true>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped<C, true, 128, false, true>), sizeof(GateTile<C, 128>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped<C, true, 128, true, true>), sizeof(GateTile<C, 128>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped_gate128<C, true>), sizeof(GateTile<C, 128, true>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped_down128_4x1<C>), sizeof(DownTile128<C>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped<C, false, 128, true>), sizeof(DownTile<C, 128>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped<C, true, 128, true>), sizeof(GateTile<C, 128>)) &&
#endif
        configure_max_smem(reinterpret_cast<const void*>(grouped_gate128<C>), sizeof(GateTile<C, 128, true>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped<C, false, 128>), sizeof(DownTile<C, 128>)) &&
        configure_max_smem(reinterpret_cast<const void*>(grouped<C, true, 128>), sizeof(GateTile<C, 128>));
}
} // namespace

#if HDLAB_FAST_FMAD && defined(HDLAB_TEST_DENSE_128T)
void test_grouped_down(const ExpertDesc* experts, Bucket bucket, sm80::RhtRows rows,
                       MatrixView ref, MatrixView got, Code code) {
    const dim3 grid(ref.columns / M_CTA, 1);
    dispatch(code, [&]<Code C>() {
        grouped<C, false, 128, true><<<grid, 256, sizeof(DownTile<C, 128>)>>>(experts, bucket, rows, ref);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        const dim3 panel_grid(1, grid.x, 1);
        grouped_down128_4x1<C><<<panel_grid, 128, sizeof(DownTile128<C>)>>>(experts, bucket, rows, got);
#else
        grouped_down128_4x1<C><<<grid, 128, sizeof(DownTile128<C>)>>>(experts, bucket, rows, got);
#endif
    });
}
#endif

bool configure() {
    return configure_code<Code::t4>() &&
           configure_code<Code::t5>() &&
           configure_code<Code::invalid>();
}

bool eligible(const SegTab& table) {
    for (unsigned i = 0; i < table.count; ++i) {
        const auto& out = table.segments[i].output;
        if (out.dtype != Dtype::F32 || out.columns % M_CTA || out.stride_bytes % 16 ||
            uintptr_t(out.data) % 16) return false;
    }
    return true;
}

DispatchStatus dense(MatrixView input, const SegTab& table, RhtRows rows, cudaStream_t stream) {
    const auto& w = table.segments[0].weight;
    if (high_only()) pack_tokens<true><<<input.rows, 128, 0, stream>>>(input, w, rows);
    else pack_tokens<false><<<input.rows, 128, 0, stream>>>(input, w, rows);
    if (cudaGetLastError() != cudaSuccess) return DispatchStatus::Invalid;
    for (unsigned i = 0; i < table.count; ++i) {
        const auto& seg = table.segments[i];
        const dim3 grid(seg.output.columns / M_CTA, (input.rows + N - 1) / N);
        dispatch(seg.weight.layout.code, [&]<Code C>() {
            if (seg.swiglu)
                linear<C, true><<<grid, 256, sizeof(GateTile<C>), stream>>>(seg, rows);
            else
                linear<C, false><<<grid, 256, sizeof(DownTile<C>), stream>>>(seg, rows);
        });
        if (cudaGetLastError() != cudaSuccess) return DispatchStatus::Invalid;
    }
    return DispatchStatus::Ok;
}

void routed(const ExpertDesc* experts, Bucket bucket, unsigned cap, RhtRows rows,
            MatrixView output, bool gate, Code code, bool wide, cudaStream_t stream) {
    // Only Fast bucketed prefill calls routed(). Keep the original FP32
    // wide gate available for ablation without changing the launch count.
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    const bool compact = !wide || !gate || gate128_fast();
#else
    const char* flag = wide && gate ? std::getenv("HDLAB_GATE128_FAST") : nullptr;
    const bool compact = !flag || flag[0] != '0' || flag[1] != 0;
#endif
#if HDLAB_FAST_FMAD
    bucket.fast_fwht = wide && bucket.fast_fwht && fwht_interleave();
#endif
    const dim3 grid(output.columns / M_CTA, cap);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    // x walks nearby panels sharing W, y walks chunks reusing their X.
    // The bucket count masks the last group. Width one restores job-major order.
    const unsigned panels = !wide || moe_sched_v2() ? 4u : 1u;
    const dim3 panel_grid(panels, grid.x, (cap + panels - 1) / panels);
#endif
    dispatch(code, [&]<Code C>() {
        if (wide) {
#if HDLAB_FAST_FMAD
            if (gate) {
                auto launch = [&]<bool Half2, bool Fast>() {
                    if constexpr (C == Code::t4) {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                        if (compact && gate128_t4_interleave()) {
#else
                        const char* v = std::getenv("HDLAB_GATE128_T4_INTERLEAVE");
                        if (compact && (!v || *v != '0')) {
#endif
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                            grouped_gate128<C, Half2, Fast, true><<<panel_grid, 256, sizeof(GateTile<C, 128, true>), stream>>>(
#else
                            grouped_gate128<C, Half2, Fast, true><<<grid, 256, sizeof(GateTile<C, 128, true>), stream>>>(
#endif
                                experts, bucket, rows, output);
                            return;
                        }
                    }
                    if (compact)
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                        grouped_gate128<C, Half2 && C != Code::t5, Fast><<<panel_grid, 256, sizeof(GateTile<C, 128, true>), stream>>>(experts, bucket, rows, output);
#else
                        grouped_gate128<C, Half2 && C != Code::t5, Fast><<<grid, 256, sizeof(GateTile<C, 128, true>), stream>>>(experts, bucket, rows, output);
#endif
                    else
                        grouped<C, true, 128, Half2, Fast><<<grid, 256, sizeof(GateTile<C, 128>), stream>>>(experts, bucket, rows, output);
                };
                auto select = [&]<bool Half2>() {
                    if (fast_swiglu()) launch.template operator()<Half2, true>();
                    else launch.template operator()<Half2, false>();
                };
                if (bucket.fast_fwht && h128_half2()) select.template operator()<true>();
                else select.template operator()<false>();
                return;
            }
            if (bucket.fast_fwht && h128_half2()) {
                if (grouped_down_128t_fast())
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                    grouped_down128_4x1<C><<<panel_grid, 128, sizeof(DownTile128<C>), stream>>>(experts, bucket, rows, output);
#else
                    grouped_down128_4x1<C><<<grid, 128, sizeof(DownTile128<C>), stream>>>(experts, bucket, rows, output);
#endif
                else
                    grouped<C, false, 128, true><<<grid, 256, sizeof(DownTile<C, 128>), stream>>>(experts, bucket, rows, output);
                return;
            }
#endif
            if (gate && compact)
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                grouped_gate128<C><<<panel_grid, 256, sizeof(GateTile<C, 128, true>), stream>>>(experts, bucket, rows, output);
#else
                grouped_gate128<C><<<grid, 256, sizeof(GateTile<C, 128, true>), stream>>>(experts, bucket, rows, output);
#endif
            else if (gate)
                grouped<C, true, 128><<<grid, 256, sizeof(GateTile<C, 128>), stream>>>(experts, bucket, rows, output);
            else
                grouped<C, false, 128><<<grid, 256, sizeof(DownTile<C, 128>), stream>>>(experts, bucket, rows, output);
        } else if (gate)
            grouped<C, true><<<grid, 256, sizeof(GateTile<C>), stream>>>(experts, bucket, rows, output);
        else
            grouped<C, false><<<grid, 256, sizeof(DownTile<C>), stream>>>(experts, bucket, rows, output);
    });
}
} // namespace hdlab::fitq10::prefill
#endif
