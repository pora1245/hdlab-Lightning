#pragma once

#include "hdlab/comm_iface.hpp"
#include "topology_probe.hpp"
#include <bit>
#include <cstddef>
#include <cmath>
#include <cstdlib>

namespace hdlab::comm {

using hdlab::CommMode;
using hdlab::parse_comm_mode;

// Set environment switches before constructing configs and keep them fixed
// for the lifetime of the process (including graph planning and replay).
namespace detail {
inline uint32_t crossover(const char* value) {
    // Small batches use direct reads. Larger ones use the copy stream.
    constexpr uint32_t fallback = 6;
    uint32_t n = 0;
    if (value) for (; *value; ++value) {
        const unsigned digit = *value - '0';
        if (digit > 9 || n > (INT32_MAX - digit) / 10) return fallback;
        n = 10 * n + digit;
    }
    return n ? n : fallback;
}
inline uint64_t ring_threshold(const char* value) {
    constexpr uint64_t fallback = 262144;
    if (!value || !*value) return fallback;
    uint64_t n = 0;
    for (; *value; ++value) {
        const unsigned digit = *value - '0';
        if (digit > 9 || n > (UINT64_MAX - digit) / 10) return fallback;
        n = 10 * n + digit;
    }
    return n;
}
inline bool default_enabled(const char* value) {
    return !value || value[0] != '0' || value[1] != 0;
}
inline bool opt_in_enabled(const char* value) {
    return value && value[0] == '1' && value[1] == 0;
}
// Preserve the numeric expression used by graph planners without global
// mutable storage. Config snapshots settings outside the launch path.
struct Crossover {
    operator uint32_t() const { return crossover(std::getenv("HDLAB_COMM_BF16_STAGED_MIN_ROWS")); }
};
} // namespace detail
inline constexpr detail::Crossover bf16_staged_min_rows{};

struct Config {
    Topology topology{Topology::Tp1Local};
    Tp2Mode tp2{Tp2Mode::Unset};
    uint32_t max_rows{}, max_columns{};
    uint32_t polls{1u << 22};
    // Sharded exchanges share the reduction banks. Set shard_degree to
    // the rank count and topk_stride to the largest local K. Head exchange
    // requires two ranks. Degree one never takes a shard ticket.
    uint32_t shard_degree{1}, topk_stride{}, max_heads{}, max_head_dim{};
    bool allow_bf16_override{false};
    uint32_t allgather_bytes_per_row{0};
    uint32_t staged_min_rows{bf16_staged_min_rows};
    // Opt-in only: SM posted PCIe writes (~1.5 GB/s) trail CE staging (~11 GB/s) on CMP 170HX.
    bool peer_push{detail::opt_in_enabled(std::getenv("HDLAB_COMM_PEER_PUSH"))};
    // Group-wide. Set to 0 to poll remote headers instead of local inboxes.
    bool local_mailbox{detail::default_enabled(std::getenv("HDLAB_COMM_LOCAL_MAILBOX"))};
    CommMode comm_mode{parse_comm_mode(std::getenv("HDLAB_COMM_MODE"))};
    // Threshold in bytes of FP32 input per rank.
    uint64_t ce_ring_min_bytes{detail::ring_threshold(std::getenv("HDLAB_COMM_CE_RING_MIN_BYTES"))};
};

enum class Path : uint32_t {
    Invalid, Local, Bf16, FullFloat, SplitFloat, BlockInt8, TopkPairs, HeadBf16, HeadFloat,
    AllGather, Bf16Staged, AllGatherStaged, Bf16Push, BlockInt8Push, AllGatherInt8,
    CeRing, HostMailbox, BlockInt8Direct, BlockInt8Staged, FloatStaged, FloatPush, TopkLse
};
// path_for retains the logical precision selector used by existing plans.
// Use transfer_path_for with uses_staging to check graph eligibility.
Path path_for(const Config&, const Collective&);
Path transfer_path_for(const Config&, const Collective&);

struct alignas(8) ScoredPair {
    float score;
    uint32_t global_id;
};
static_assert(sizeof(ScoredPair) == 8);

enum class PartialType : uint32_t { Bf16, Float32 };
struct HeadPartials {
    uint32_t heads;
    PartialType type;
    const void* partials;
    const float* lse;
    void* peer_partials;
    float* peer_lse;
};

#ifdef __CUDACC__
#define COMM_HD __host__ __device__ __forceinline__
#else
#define COMM_HD inline
#endif

COMM_HD constexpr bool uses_staging(uint32_t count, Path path) {
    return count >= 2 && (path == Path::CeRing || path == Path::Bf16Staged ||
                          path == Path::FloatStaged || path == Path::BlockInt8Staged ||
                          path == Path::BlockInt8 || path == Path::AllGatherStaged ||
                          path == Path::AllGatherInt8);
}

namespace detail {
COMM_HD uint32_t bits(float x) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    return std::bit_cast<uint32_t>(x);
#endif
}
COMM_HD float as_float(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    return std::bit_cast<float>(u);
#endif
}
COMM_HD bool finite(float x) { return (bits(x) & 0x7fffffffU) < 0x7f800000U; }
COMM_HD float widen(uint16_t x) { return as_float(uint32_t(x) << 16); }
struct Batch;
struct Exchange;
} // namespace detail

COMM_HD bool scored_pair_before(ScoredPair a, ScoredPair b) {
    // Put NaNs last, with the same ID ordering on either rank.
    const bool a_nan = a.score != a.score, b_nan = b.score != b.score;
    if (a_nan != b_nan) return b_nan;
    if (a.score > b.score) return true;
    if (a.score < b.score) return false;
    return a.global_id < b.global_id;
}

// Merge one row of two sorted, disjoint lists into separate storage.
// Null input is valid for an empty list. Return the number written.
COMM_HD uint64_t merge_topk_pairs(const ScoredPair* self, uint64_t n,
                                      const ScoredPair* peer, uint64_t m,
                                      ScoredPair* out, uint64_t k) {
    uint64_t i = 0, j = 0, written = 0;
    while (written < k && (i < n || j < m)) {
        const bool take_self = j == m || (i < n && scored_pair_before(self[i], peer[j]));
        out[written++] = take_self ? self[i++] : peer[j++];
    }
    return written;
}

// One merged row. sum_exp is relative to max_logit. Probabilities use
// the full vocabulary denominator, including tokens absent from the lists.
struct alignas(8) ShardedTopkLse {
    static constexpr uint32_t capacity = 64;
    float max_logit{}, sum_exp{}, lse{}, tail_mass_bound{1.f};
    uint32_t size{};
    bool needs_full_vocab_fallback{true};
    ScoredPair pairs[capacity]{};
    float probabilities[capacity]{};
};

// Rank-major [count, rows, k] and [count, rows]. Each local list is sorted
// by scored_pair_before and uses globally unique IDs. Pad with -inf and
// use -inf LSE for an empty shard. Inputs and output must be disjoint.
COMM_HD bool merge_sharded_topk_lse(const ScoredPair* pairs, const float* lse,
                                     uint32_t count, uint32_t k, float target_mass,
                                     ShardedTopkLse& out, uint32_t rows = 1, uint32_t row = 0) {
    out.size = 0;
    out.needs_full_vocab_fallback = true;
    out.tail_mass_bound = 1.f;
    if (!pairs || !lse || !count || count > max_ranks || !k ||
        k > ShardedTopkLse::capacity || row >= rows ||
        !(target_mass >= 0.f && target_mass <= 1.f)) return false;

    // Online log-sum-exp. Rescale the running denominator whenever the
    // maximum changes, retaining the shifted sum for softmax.
    uint64_t cursor[max_ranks]{};
    float peak = -INFINITY, sum = 0.f;
    for (uint32_t r = 0; r < count; ++r) {
        const auto index = uint64_t(r) * rows + row;
        cursor[r] = index * k;
        const float best = pairs[cursor[r]].score;
        if (lse[index] == -INFINITY && best == -INFINITY) continue;
        if (!detail::finite(best) || !detail::finite(lse[index]) || lse[index] < best) return false;
        if (best > peak) {
            sum *= expf(peak - best);
            peak = best;
        }
        sum += expf(lse[index] - peak);
    }
    if (!detail::finite(sum) || sum <= 0.f) return false;
    out.max_logit = peak;
    out.sum_exp = sum;
    out.lse = peak + logf(sum);

    double mass = 0.;
    for (uint32_t i = 0; i < k; ++i) {
        // Before iteration i every rank has consumed at most i < k pairs.
        uint32_t best = 0;
        for (uint32_t r = 1; r < count; ++r)
            if (scored_pair_before(pairs[cursor[r]], pairs[cursor[best]])) best = r;
        const auto pair = pairs[cursor[best]++];
        if (pair.score == -INFINITY) break;
        if (!detail::finite(pair.score)) return false;
        out.pairs[i] = pair;
        out.probabilities[i] = expf(pair.score - peak) / sum;
        mass += out.probabilities[i];
        ++out.size;
    }
    out.tail_mass_bound = fmaxf(0.f, float(1. - mass));
    out.needs_full_vocab_fallback = mass < target_mass;
    return true;
}

// Compute once per head and reuse across its components, widening BF16 to
// float before merging. Skip empty operands even if their values are NaNs.
struct HeadWeights {
    float self, peer;

    COMM_HD float merge(float a, float b) const {
        const float x = self == 0 ? 0.f : self * a;
        const float y = peer == 0 ? 0.f : peer * b;
        return (x + y) / fmaxf(self + peer, 1.e-20f);
    }
    COMM_HD float merge_bf16(uint16_t a, uint16_t b) const {
        return merge(detail::widen(a), detail::widen(b));
    }
};

COMM_HD HeadWeights head_weights(float self, float peer) {
    const float m = fmaxf(self, peer);
    return {detail::finite(self) ? expf(self - m) : 0.f,
            detail::finite(peer) ? expf(peer - m) : 0.f};
}
#undef COMM_HD

struct Block64 {
    float scale;
    int8_t codes[Tp4BlockInt8::block_elements];
};
static_assert(sizeof(Block64) == 68);
bool pack_block64_int8(const float* src, uint32_t count, Block64& out);

inline constexpr uint64_t workspace_alignment = 64;
struct Layout {
    uint64_t stride{}, bytes{}; // per payload, per rank
};
bool plan_collective(const Config&, Layout&);

// One arena slice per rank. The first field of each nonempty slice is its
// DeviceSequence. Copy-engine paths and two-rank exchanges borrow a
// dedicated copy stream and two events per rank, including TP2 rings.
// The caller owns all resources until the last operation drains.
struct RankBuffers {
    void* data{};
    uint64_t bytes{};
    void* copy_stream{};
    void* pack_done{};
    void* copy_done{};
    // Per-rank, caller-owned, first-touched on the local NUMA node before
    // initialization. CUDA requires mapped pinned memory with a common UVA.
    // Reserve a header and two payload banks (host_mailbox_size below).
    void* host_mailbox{nullptr};
    uint64_t host_mailbox_bytes{0};
    DeviceSequence* sequence() const { return static_cast<DeviceSequence*>(data); }
};

uint64_t host_mailbox_size(const Layout&);

// Once per rank on its owning thread, before seal. A fresh group can start
// at the sequence supplied by the arena layout.
bool initialize_rank(const Config&, const RankBuffers&, uint64_t epoch, uint64_t first_seq = 0);

class Transport final : public CommIface {
public:
    // The caller updates this scalar on the compute stream before replay.
    void set_graph_seq_base(const uint64_t* dev_base_seq) { base_seq_ = dev_base_seq; }
    bool bind(const Config&, const ProbeTable&, uint32_t rank,
              std::span<const RankBuffers> buffers);
    Topology topology() const noexcept override { return config_.topology; }
    uint64_t workspace_bytes() const noexcept override { return layout_.bytes; }

    // Contiguous FP32 values in/out. The selector controls the wire format.
    // One ordered compute stream per rank. CUDA return reports submission only.
    // Check every rank's error and next sequence after draining before commit.
    // The host implementation runs synchronously on one thread per rank.
    bool enqueue(const Collective&, void* values, DeviceSequence*, void* stream) override;

    // The optional second lane owns independent tickets, peer banks and
    // staging. Each lane consumes one ticket. Without aux, the legacy
    // single-stream API consumes two consecutive primary tickets.
    void set_slice_lane(Transport& lane) { slice_lane_ = &lane; }
    uint64_t slice_sequence() const { return slice_seq_; }
    bool enqueue_slices(const Collective& op, float* values, uint32_t slices,
                        DeviceSequence* device, void* primary_stream, void* aux_stream = nullptr) override;

    // op.columns is bytes per row, a multiple of eight. Output is rank-major.
    // All ranks, including a singleton, take a ticket for this operation.
    bool hdlab_comm_allgather_bytes(const Collective&, std::span<const std::byte> send,
                                    std::span<std::byte> recv, DeviceSequence*, void* stream);

    // Lossy rank-major AllGather. columns counts BF16 words, with the original
    // row size bounded by allgather_bytes_per_row. TP3+ uses the copy stream.
    // Any NaN or infinity permanently fences the group until reinitialization.
    bool hdlab_comm_allgather_bf16_int8(const Collective&, std::span<const uint16_t> send,
                                        std::span<uint16_t> recv, DeviceSequence*, void* stream);

    // op.columns == k_per_rank. Inputs [rows, k] and [rows] are
    // gathered into [count, rows, k] and [count, rows] in one ticket.
    // A singleton copies locally without taking a ticket.
    bool hdlab_comm_allgather_topk_lse(const Collective& op, std::span<const ScoredPair> local_pairs,
                                       std::span<const float> local_lse, std::span<ScoredPair> gathered_pairs,
                                       std::span<float> gathered_lse, uint32_t k_per_rank,
                                       DeviceSequence* device, void* stream);

    // Same ordering and lifetime as enqueue. Degree one leaves every buffer
    // untouched. All data pointers, including received, are device pointers
    // on CUDA. Use distinct input and output storage.
    // TP2 advertises variable counts up to rows * columns. TP3/4 send
    // exactly rows * columns and receive every other rank in rank order.
    // received counts the total pairs from peers, excluding our own.
    bool hdlab_comm_exchange_topk_pairs(const Collective&, std::span<const ScoredPair> send,
                                        std::span<ScoredPair> recv, uint64_t* received,
                                        DeviceSequence*, void* stream);

    // op.columns is the head dimension. Inputs [rows, heads, columns] and
    // [rows, heads] yield peer data for our contiguous half of the heads,
    // compacted per row. BF16 uses raw uint16_t words. LSE is always FP32.
    bool hdlab_comm_exchange_head_partials_lse(const Collective&, const HeadPartials&,
                                               DeviceSequence*, void* stream);

private:
    bool submit(detail::Batch&, const detail::Exchange&, DeviceSequence*, void* stream);
    Transport* slice_lane_{};
    uint64_t slice_seq_{};
    const uint64_t* base_seq_{};
    Config config_{};
    Layout layout_{};
    RankBuffers buffers_[max_ranks]{};
    uint32_t rank_{}, count_{}, local_sms_{}, min_sms_{};
};

} // namespace hdlab::comm
