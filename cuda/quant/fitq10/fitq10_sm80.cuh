#pragma once

#include "quant/fitq10/fitq10_device.cuh"
#ifdef __CUDACC__
#include <cuda_bf16.h>
#endif

#if defined(__CUDACC__) && HDLAB_FAST_FMAD
#include <cstdlib>
#include <cstring>
#endif

namespace hdlab::fitq10 {

#if HDLAB_FAST_FMAD
namespace prefill {
bool fwht_interleave();
bool h128_half2();
bool dense_128t_fast();
}
// Shared by the arena planner and the dense dispatcher.
bool t4_prefill_direct_policy(bool env_ok, bool fwht_ok, bool half2_ok, int dense128_env);
bool t4_prefill_direct();
bool wide_prefill_direct(Code code);
#endif

#if defined(__CUDACC__) && HDLAB_FAST_FMAD

// Both Fast paths share one process-wide rollback switch.
inline bool qsa_norm_rope_fuse() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_QSA_NORM_ROPE_FUSE");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}
#endif

struct Segment {
    Sm80Weight weight;
    MatrixView output;
    bool swiglu{}; // W contains [gate; up]
};
struct SegTab {
    SharedRhtGroupSpec group{};
    uint32_t count{};
    Segment segments[8]{};

    // A mismatch returns Unsupported without changing the existing group.
    DispatchStatus append(const SharedRhtGroupSpec& spec, const Segment& next);
};
static_assert(std::is_trivially_copyable_v<SegTab> && sizeof(SegTab) <= 1200);

struct LaunchOptions {
    Mode mode{Mode::Strict};
    uint32_t splits{1};
    const uint32_t* skip{}; // Optional stream-ordered device predicate.
    bool prequantized{};    // Caller already populated RhtRows and cleared split counters.
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    // Same ordered weight segments, joined before dispatch and disjoint from scratch.
    const void* preunpacked_weights{};
#endif
    // Only the dense linear frontend opts in. Shared and routed projections
    // retain their own schedules and pre-unpack workspace contracts.
    uint32_t linear_sms{};
};

DispatchStatus gemv(MatrixView input, const WeightView& w, MatrixView output, Workspace scratch);
// Compatibility entry for canonical packed views and pre-rotated I8 rows.
// Such views have no W_row_sum and therefore always use U8S8.
enum class Mma { U8S8, U4U4 };
DispatchStatus integer_mma(MatrixView x, StorageView scales, const WeightView& w,
                           MatrixView output, Workspace scratch, Mma mode);
// Minimum 16-byte aligned, stream-exclusive lease. Fast RHT can borrow
// surplus space after RhtRows before split partials and counters go live.
// Fast RHT may also use the tail from workspace_bytes() to scratch.bytes.
// Callers must keep that tail free of live data.
// integer_mma initializes split counters on the launch stream.
uint64_t workspace_bytes(const SegTab& table, LaunchOptions options = {});
DispatchStatus integer_mma(MatrixView input, const SegTab& table, Workspace scratch,
                           LaunchOptions options = {});
// Fast small batches with a common source but independent input signs.
// Unsupported and Capacity are returned before any work is submitted.
DispatchStatus independent_t5(MatrixView input, std::span<const Segment> segments,
                              Workspace scratch, unsigned sms, const uint32_t* skip = nullptr);
DispatchStatus init_sm80();
DispatchStatus bind_l2_window(Workspace prefix);

struct ExpertDesc {
    Sm80Weight gate_up, down;
};
struct Selection {
    uint32_t expert;
    float weight;
};
struct ExpertTable {
    std::span<const ExpertDesc> host;
    const ExpertDesc* device{}; // immutable mirror in W, unused on host
    SharedRhtGroupSpec input;
};
// Also used by device-generated queues that share the routed lease.
inline constexpr unsigned routed_queue_bytes_per_slot = 44;
struct RoutedBytes {
    uint64_t queues{}, scratch{}, l2_prefix{};
};
// A row-major [rows, fanout] selection array. The compact queues lease
// mapped UVA memory, the larger activation lease can be device-only.
RoutedBytes routed_bytes(uint32_t rows, uint32_t fanout, uint32_t hidden, uint32_t ff);
DispatchStatus routed_moe(MatrixView input, const ExpertTable& experts,
                          std::span<const Selection> selection, MatrixView output,
                          Workspace queues, Workspace scratch, Mode mode = Mode::Strict);

namespace sm80 {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST) && defined(__CUDACC__)
// Zero for groups outside wide dense dispatch. Destination must be 128-byte aligned.
uint64_t dense_unpack_bytes(const SegTab& table);
DispatchStatus unpack_dense_async(const SegTab& table, void* dst, uint64_t bytes, cudaStream_t stream);
#endif
#if HDLAB_FAST_FMAD
bool dense_out_bf16_fast();
bool dense_bf16_fits(const SegTab&, Workspace);
#endif
// Dense groups use the actual input population. For routed work this is
// the number of rows of one expert, independent of the batch size.
HDLAB_HD constexpr unsigned token_tile(unsigned rows) {
    return rows <= 8 ? 8 : rows < 24 ? 16 : rows <= 64 ? 32 : 64;
}

// Keep the routed population thresholds, but avoid halving the number of
// dense CTAs at 24 rows when the projection already underfills an A100.
HDLAB_HD constexpr unsigned dense_tile(unsigned rows, unsigned chunks) {
    return chunks < 128 && rows >= 17 && rows <= 32 ? 16 : token_tile(rows);
}

constexpr bool packed_stream_code(Code code) {
    return code == Code::t2 || code == Code::t3 || code == Code::t4;
}

// The routed register decoder supports an additional 10-bit step format.
// Dense dispatch has separate fixed-code specializations.
constexpr bool stream_code(Code code, bool routed = false) {
    if (routed && code == Code::t2p5) return true;
    return packed_stream_code(code) || code == Code::plain8 || code == Code::t5 || code == Code::t6;
}

// Only masked, single-segment kernels can consume compact packets.
// Unpackers and Full stream kernels still require full chunks.
inline Code dense_code(const SegTab& table, bool allow_compact = false) {
    const unsigned multiple = allow_compact && table.count == 1 ? M_CTA / 2 : M_CTA;
    const auto code = table.segments[0].weight.layout.code;
    if (!stream_code(code)) return Code::invalid;
    for (unsigned i = 0; i < table.count; ++i) {
        const auto& l = table.segments[i].weight.layout;
        if (l.code != code || l.rows % multiple) return Code::invalid;
    }
    return code;
}

constexpr bool mixed_stream_weight(const Sm80Weight& w) {
    return stream_code(w.layout.code) && w.layout.rows % M_CTA == 0 && w.rot_out <= 128;
}

// A WK team consumes one 256-thread slot. Packed streams only widen
// a CTA when all teams fit in one wave, including on unsplit grids.
constexpr unsigned stream_wk(unsigned sms, uint64_t ctas, unsigned kt, unsigned tile, Code code) {
    if (!sms || code == Code::invalid) return 1;
    const uint64_t slots = 4ull * sms;
    if (packed_stream_code(code)) {
        if (tile == 8 && ctas <= slots / 4 && kt >= 8) return 4;
        return ctas <= slots / 2 && kt >= 4 ? 2 : 1;
    }
    unsigned best = 1;
    uint64_t cost = ceil_div(ctas, slots) * kt;
    for (unsigned wk = 2; wk <= (tile == 8 ? 4u : 2u) && kt >= 2 * wk; wk *= 2) {
        const auto candidate = ceil_div(ctas * wk, slots) * ceil_div(kt, wk);
        if (candidate < cost) {
            best = wk;
            cost = candidate;
        }
    }
    return best;
}

// Unsplit packed linear groups. Policy 0 keeps the legacy schedule, 1
// selects by grid width, and explicit tile sizes allow like-for-like timing.
HDLAB_HD constexpr unsigned packed_linear_tile(unsigned rows, unsigned chunks, unsigned sms,
                                               unsigned policy = 1, bool reuse = true) {
    if (rows <= 32u) return 32u;
    const uint64_t blocks = uint64_t(chunks) * ceil_div(rows, 128u);
    if (rows <= 128 && (policy == 32 || policy == 64 || policy == 128)) return policy;
    if (!sms) return 32;
    // Share weight reads only if the 64-row grid still fills the device.
    // For taller inputs, subdivide a severely underfilled 128-row grid.
    if (rows <= 64) return policy && reuse && blocks >= sms ? 64 : 32;
    if (blocks * 4 < uint64_t(sms) * 3) return policy && rows <= 128 && reuse ? 64 : 32;
    return 128;
}

// A compact final chunk mirrors its 16 physical lanes into both halves
// of a 32-lane shared packet. The preceding chunks always have 32 lanes.
HDLAB_HD constexpr unsigned packed_packet_index(unsigned i, unsigned lanes) {
    return (i / 32) * lanes + (i & (lanes - 1));
}

HDLAB_HD constexpr unsigned l2_band_tiles(unsigned l2, unsigned tile, unsigned k) {
    unsigned n = 1;
    while (n < 16 && 4ull * n * tile * k <= l2) n *= 2;
    return n;
}

constexpr bool wide_rht(unsigned rows, unsigned k, unsigned sms, unsigned l2, uint64_t temp) {
    return rows <= 16 && k > 8192 && k <= 33280 &&
           (k > 24576 || (2u * rows < sms && (2 * temp <= l2 || 4u * rows < sms)));
}

unsigned decode_sms();
bool decode_large_l2();
enum class WideUnpackKind : uint8_t {
    None = 0,
    Imma128_2x2 = 1,
    Imma128_256tFast = 2,
    Imma128_256tBase = 3,
};
struct PlanInfo {
    uint32_t tile{};
    bool packed_direct{};
    bool wide_grid{};
    bool wide_direct{};
    WideUnpackKind wide_unpack{};
    const char* kernel_path{};
    uint64_t total_bytes{};
};
bool inspect_plan(const SegTab& table, LaunchOptions options, PlanInfo& info);
// Zero delegates unsupported layouts to the legacy schedule.
unsigned packed_stream_splits(const SegTab& table, unsigned sms, uint64_t bytes);

// Fast dense dispatch for up to 16 tokens. Use the same physical grid and
// scratch accounting as integer_mma, including fused segments.
unsigned small_batch_splits(const SegTab& table, unsigned sms, uint64_t bytes);
unsigned decode_splits(const SegTab& table, unsigned sms, uint64_t bytes);
struct PrequantPlan {
    RhtRows x{};
    uint32_t* split_cnt{};
    uint64_t num_cnt{};
    uint32_t splits{1};
    bool ok{};
    float* wide_temp{};
};
PrequantPlan prequant_plan(const SegTab& table, Workspace scratch, LaunchOptions options);

#ifdef __CUDACC__
// False means the shape cannot use the single-pass register path. No work submitted.
bool rht_hq_swiglu(cudaStream_t stream, const __nv_bfloat16* gate, const __nv_bfloat16* up,
                   const Sm80Weight& w, const PrequantPlan& plan, float clamp_limit = 0.0f);
#endif

// Rotations are powers of two, so a window never cuts a butterfly in half.
inline constexpr unsigned quant_window = 256;
inline constexpr unsigned rht_width(unsigned rotation) {
    const unsigned clamped = rotation > 4096u ? 4096u : rotation;
    return clamped > quant_window ? clamped : quant_window;
}

struct SplitK {
    int32_t* ws;
    uint32_t* cnt;
    uint32_t splits;
};

// One gate chunk can straddle two physical chunks of the up projection.
struct Slice {
    uint32_t base, first, count;
    HDLAB_HD bool contains(uint32_t row) const { return row - first < count; }
};
HDLAB_HD Slice slice(const Segment& s, uint32_t chunk, uint32_t pass) {
    const unsigned n = s.output.columns, start = chunk * M_CTA;
    const unsigned first = start + (pass ? n : 0);
    const unsigned base = first / M_CTA * M_CTA + (pass == 2 ? M_CTA : 0);
    return {base, first, n - start < M_CTA ? n - start : M_CTA};
}
HDLAB_HD unsigned passes(const Segment& s, unsigned chunk) {
    const Slice gate = slice(s, chunk, 0);
    return s.swiglu ? 2 + unsigned((s.output.columns % M_CTA) + gate.count > M_CTA) : 1;
}

// Four rows per warp in file order. Each thread owns a shared-memory
// column, so the fragment reads need no inter-thread synchronization.
struct CanonicalTile {
    uint32_t words[16][M_CTA];

    HDLAB_HD void decode(unsigned tid, Geometry g, const uint8_t* tile) {
        // Keep one variable-width decoder live even for split codes.
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
        for (unsigned i = 0; i < 16; ++i)
            words[i][tid] = tile ? decode_four(g, tile, 64, 16 * (tid / 32) + i) : 0;
    }
    HDLAB_HD Frag fragment(unsigned tid, unsigned a, unsigned f) const {
        const unsigned i = 8 * a + 2 * f;
        return {words[i][tid], words[i + 4][tid], words[i + 1][tid], words[i + 5][tid]};
    }
};

template<unsigned T>
struct alignas(16) Stage {
    static constexpr unsigned threads = T <= 16 ? 128 : 256;
    static constexpr unsigned groups = 256 / threads;
    union {
        uint32_t weights[2][32 * stride_u32(64)];
        // After the last K stage, the dense 64-row epilogue can reuse
        // these 17 KiB for four 8-row fragments per thread.
        Acc pending[4][256];
    };
    uint32_t x[T][activation_stride]; // two 64-byte K stages
    float z[8][M_CTA];
    float h[T][132]; // h[64][132] in the large-tile kernel
    uint32_t last;
};
// Both weight banks (17 KiB total) and both 16-word activation halves
// are resident even for the 128-thread tiles. No dynamic SMEM opt-in.
static_assert(sizeof(Stage<8>) == 26896 && sizeof(Stage<16>) == 32272);
static_assert(sizeof(Stage<8>) <= 32 * 1024 && sizeof(Stage<16>) <= 32 * 1024 && sizeof(Stage<32>) <= 48 * 1024 &&
              sizeof(Stage<64>) <= 65 * 1024);

// Each lane owns the 16x16 tile (g,t). A and B both permute K as
// 16*t + 8*f + 4*h + e, so the output row is mrow(j,g,b).
template<Code C, bool Dense64 = false>
HDLAB_HD Frag u8_fragment(const uint8_t* tile, unsigned j, unsigned f) {
    const unsigned i = 8 * j + 2 * f;
#ifdef __CUDA_ARCH__
    if constexpr (C == Code::plain8) {
        // Stage lanes are 16-byte aligned and i is even.
        const auto* words = reinterpret_cast<const uint2*>(tile) + i / 2;
        const uint2 lo = words[0], hi = words[2];
        return {lo.x, hi.x, lo.y, hi.y};
    }
#endif
    if constexpr (Dense64 && C != Code::plain8) {
        // All 32 accumulators are live here. Limit the decoder to two
        // bit windows at a time, preserving the MMA order i, i+4, i+1, i+5.
        Frag result{};
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
        for (unsigned p = 0; p < 2; ++p)
            result = {result.z, result.w, decode_step<C>(tile, i + p),
                      decode_step<C>(tile, i + p + 4)};
        return result;
    }
    return {decode_step<C>(tile, i), decode_step<C>(tile, i + 4),
            decode_step<C>(tile, i + 1), decode_step<C>(tile, i + 5)};
}

#ifdef __CUDACC__
// One 128-byte shared transaction per eight lanes. XOR permutes the
// eight 16-byte packets bijectively for both cp.async and vector reads.
__device__ __forceinline__ unsigned t4_offset(unsigned lane, unsigned packet) {
    return 32 * lane + 4 * (packet ^ (lane % 8));
}
__device__ __forceinline__ uint4 shared_packet(const uint32_t* p) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(uint32_t(__cvta_generic_to_shared(p))));
    return v;
}

#endif

// Eight steps share two coarse words and the preceding tail-biting word.
// The three coarse nibbles and fine term sum to at most 229 per byte.
template<Code C>
struct TrellisPair {
    uint32_t prev, lo, hi, fine0, fine1, fine2;
    template<unsigned I>
    HDLAB_HD uint32_t fine() const {
        if constexpr (C == Code::t4)
            return ((I < 4 ? fine0 : fine1) >> (2 * (I % 4))) & 0x03030303u;
        else if constexpr (I < 6)
            return ((I < 2 ? fine0 : I < 4 ? fine1 : fine2) >> (3 * (I % 2))) & 0x07070707u;
        else if constexpr (I == 6)
            return ((fine0 >> 6) & 0x03030303u) | ((fine1 >> 4) & 0x04040404u);
        else
            return ((fine1 >> 7) & 0x01010101u) | ((fine2 >> 5) & 0x06060606u);
    }
    template<unsigned I>
    HDLAB_HD uint32_t decode() const {
        constexpr unsigned mask = 0x0f0f0f0fu, P = I % 4;
        constexpr auto g = geometry(C);
        constexpr unsigned shift = 8 * (P + 1);
        const unsigned cur = I < 4 ? lo : hi, prior = I < 4 ? prev : lo;
#ifdef __CUDA_ARCH__
        const unsigned state = __funnelshift_lc(cur, prior, shift);
#else
        const unsigned state = unsigned(((uint64_t(prior) << 32) | cur) >> (32 - shift));
#endif
        const unsigned a = state * K_FITQ10_0(P);
        const unsigned coarse = (a & mask) + ((a >> 4) & mask) + ((state * K_FITQ10_1(P)) & mask);
        return coarse * g.sc + fine<I>() * g.delta;
    }
    HDLAB_HD Frag fragment(unsigned f) const {
        if (!f) return {decode<0>(), decode<4>(), decode<1>(), decode<5>()};
        return {decode<2>(), decode<6>(), decode<3>(), decode<7>()};
    }
};

// GEMV owns one row (four steps), so only the first half of the pair
// is live. The two half-warps are four lanes apart, or 16 banks at stride
// 36. One scalar fine load per thread covers all 32 banks exactly once.
HDLAB_HD Frag packed_t4_weights(const uint32_t* tile, unsigned row) {
    const TrellisPair<Code::t4> pair{tile[(row + 15u) & 15u], tile[row], 0, tile[16u + row], 0, 0};
    return {pair.decode<0>(), pair.decode<1>(), pair.decode<2>(), pair.decode<3>()};
}

#ifdef __CUDACC__
template<Code C>
__device__ __forceinline__ TrellisPair<C> trellis_pair(const uint32_t* base, unsigned lane, unsigned j) {
    static_assert(C == Code::t4 || C == Code::t5);
    const unsigned packet = j / 2;
    auto load = [&](unsigned p) {
        // T5's padded stride is 11 packets, coprime with eight bank groups.
        const unsigned offset = C == Code::t4 ? t4_offset(lane, p) : lane * stride_u32(tile_words(C)) + 4 * p;
        return shared_packet(base + offset);
    };
    const auto c = load(packet);
    const unsigned prev = j % 2 ? c.y : load((packet + 3) % 4).w;
    const unsigned lo = j % 2 ? c.z : c.x, hi = j % 2 ? c.w : c.y;
    if constexpr (C == Code::t4) {
        const auto f = load(packet + 4);
        return {prev,lo,hi,j % 2 ? f.z : f.x,j % 2 ? f.w : f.y,0};
    } else {
        // Two adjacent j's use six fine words, starting at word 0 or 2
        // of a packet. Both aligned reads stay within packets 4..9.
        const unsigned first = 4 + 6 * packet / 4;
        const auto a = load(first), b = load(first + 1);
        if (j % 4 == 0) return {prev,lo,hi,a.x,a.y,a.z};
        if (j % 4 == 1) return {prev,lo,hi,a.w,b.x,b.y};
        if (j % 4 == 2) return {prev,lo,hi,a.z,a.w,b.x};
        return {prev,lo,hi,b.y,b.z,b.w};
    }
}

template<Code C, bool Routed, bool Vector, unsigned T, bool HoistPolicy = false>
__device__ __forceinline__ void prefetch(Stage<T>& s, const Sm80Weight& w, unsigned block,
                                         RhtRows x, unsigned token, unsigned k,
                                         const int8_t* gathered, uint64_t policy = 0ull) {
    constexpr unsigned W = tile_words(C), stride = stride_u32(W);
    const unsigned lanes = w.layout.lanes(block), stage = k % 2;
    const auto* src = w.data + w.layout.offset(block, k);
    for (unsigned i = threadIdx.x; i < 32 * W / 4; i += Stage<T>::threads) {
        const unsigned lane = i % 32, packet = i / 32;
        auto* dst = s.weights[stage] + (Vector && C == Code::t4 ? t4_offset(lane, packet) : lane * stride + packet * 4);
        if (lane < lanes) {
            if constexpr (HoistPolicy) stream16_policy(dst, src + (packet * lanes + lane) * 16, policy);
            else stream16(dst, src + (packet * lanes + lane) * 16);
        } else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
    for (unsigned i = threadIdx.x; i < 4 * T; i += Stage<T>::threads) {
        const unsigned row = token + i / 4, offset = (i % 4) * 16;
        auto* dst = s.x[i / 4] + 16 * stage + offset / 4;
        // Two rows per 128-byte transaction, alternating the stage halves.
        if constexpr (Vector)
            dst = reinterpret_cast<uint32_t*>(s.x) + 32 * (i / 4) + 16 * (stage ^ (i / 4 % 2)) + offset / 4;
        if (row < x.rows) {
            const auto* base = Routed ? gathered : x.xq + uint64_t(x.source(row)) * x.stride;
            const auto* p = base + k * 64 + offset;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(p) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<Code C>
__device__ __forceinline__ void u4_fragment(Acc& acc, const uint8_t* tile,
                                            unsigned j, const uint32_t* x, unsigned g) {
    // Adjacent MMA columns hold the low and high nibbles of one token.
    const unsigned shift = 4 * (g % 2);
    const auto u0 = u4_input(x[0], x[1], shift);
    const auto u1 = u4_input(x[2], x[3], shift);
    Frag c0, c1, c2, fine;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned start = 8 * j + (i % 2) * 4 + (i / 2) * 2;
        const auto packet = u4_packet<C>(tile, start);
        auto put = [i](Frag& f, uint32_t v) {
            if (i == 0) f.x = v;
            if (i == 1) f.y = v;
            if (i == 2) f.z = v;
            if (i == 3) f.w = v;
        };
        put(c0, packet.c0);
        put(c1, packet.c1);
        if constexpr (C == Code::t4) put(c2, packet.c2);
        put(fine, packet.fine);
    }
    mma_u4u4(acc, c0, u0, u1);
    mma_u4u4(acc, c1, u0, u1);
    if constexpr (C == Code::t4) mma_u4u4(acc, c2, u0, u1);
    mma_u4u4(acc, fine, u0, u1);
}

template<Code C, bool U4, unsigned T, bool Dense64 = false, bool Routed = false, bool Vector = false>
__device__ __forceinline__ void accumulate(Stage<T>& s, const Sm80Weight& w,
        unsigned block, RhtRows x, unsigned token, unsigned begin, unsigned end,
        Acc (&d)[T / 8][Stage<T>::groups]) {
    constexpr unsigned J = Stage<T>::groups;
    const unsigned lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    // Each activation loader issues one 16-byte copy per K stage. Resolve
    // the indirect slot once, before starting the two-stage async pipeline.
    const int8_t* gathered = nullptr;
    if constexpr (Routed) {
        static_assert(4 * T <= Stage<T>::threads);
        const unsigned row = token + threadIdx.x / 4;
        if (threadIdx.x < 4 * T && row < x.rows)
            gathered = x.xq + uint64_t(x.source(row)) * x.stride;
    }
    const uint64_t policy = Dense64 ? 0ull : l2_evict_first_policy();
    prefetch<C, Routed, Vector, T, !Dense64>(s, w, block, x, token, begin, gathered, policy);
    for (unsigned k = begin; k < end; ++k) {
        if constexpr (Dense64) {
            // Only k is in flight. This barrier both publishes k and
            // retires k-1 before k+1 overwrites that same buffer.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 1 < end) prefetch<C, Routed, Vector, T, false>(s, w, block, x, token, k + 1, gathered);
        } else {
            if (k + 1 < end) {
                prefetch<C, Routed, Vector, T, true>(s, w, block, x, token, k + 1, gathered, policy);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        const auto* tile = reinterpret_cast<const uint8_t*>(
            s.weights[k % 2] + lane * stride_u32(tile_words(C)));
        const unsigned col = (k % 2) * 16 + t * 4;
#pragma unroll
        for (unsigned a = 0; a < J; ++a) {
            const unsigned j = J * (threadIdx.x / 32) + a;
            if constexpr (Vector) {
                static_assert(!U4 && Routed);
                const auto pair = trellis_pair<C>(s.weights[k % 2], lane, j);
#pragma unroll
                for (unsigned v = 0; v < T / 8; ++v) {
                    if (token + 8 * v >= x.rows) continue;
                    const auto* p = reinterpret_cast<const uint32_t*>(s.x) + 32 * (8 * v + g)
                                    + 16 * ((k % 2) ^ (g % 2)) + 4 * t;
                    const auto b = shared_packet(p);
#pragma unroll 2
                    for (unsigned f = 0; f < 2; ++f)
                        mma_u8s8(d[v][a], pair.fragment(f), f ? b.z : b.x, f ? b.w : b.y);
                }
            } else if constexpr (U4) {
                static_assert(T == 8);
                u4_fragment<C>(d[0][a], tile, j, s.x[g / 2] + col, g);
            } else {
                // With 32 accumulator registers per lane, decode one half
                // at a time. Keep v unrolled so every d index is constant.
#pragma unroll (T == 64 ? 1 : 2)
                for (unsigned f = 0; f < 2; ++f) {
                    const auto weights = u8_fragment<C, Dense64>(tile, j, f);
#pragma unroll
                    for (unsigned v = 0; v < T / 8; ++v) {
                        if constexpr (Routed) {
                            if (token + 8 * v >= x.rows) continue;
                        }
                        const auto* b = s.x[8 * v + g] + col + f * 2;
                        mma_u8s8(d[v][a], weights, b[0], b[1]);
                    }
                }
            }
        }
        if constexpr (!Dense64) __syncthreads();
    }
    // Protect the final stage from pending[] or the next projection.
    if constexpr (Dense64) __syncthreads();
}

__device__ __forceinline__ bool arrive(uint32_t* cnt, uint32_t splits, uint32_t& last) {
    __syncthreads();
    if (!threadIdx.x) {
        uint32_t old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(cnt) : "memory");
        last = old + 1 == splits;
    }
    __syncthreads();
    return last;
}
__device__ __forceinline__ void reset_counter(uint32_t* cnt) {
    __syncthreads(); // every ws read must precede releasing the counter
    if (!threadIdx.x)
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(cnt), "r"(0u) : "memory");
}
#endif
} // namespace sm80
} // namespace hdlab::fitq10
