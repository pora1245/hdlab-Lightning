#pragma once

#include "hdlab/comm_iface.hpp"
#include "topology_probe.hpp"
#include <bit>
#include <cstddef>
#include <cmath>

namespace hdlab::comm {

// Keep up to five rows graph-capturable. Staged peer copies start at six rows.
inline constexpr uint32_t bf16_staged_min_rows = 6;

struct Config {
    Topology topology{Topology::Tp1Local};
    Tp2Mode tp2{Tp2Mode::Unset};
    uint32_t max_rows{}, max_columns{};
    uint32_t polls{1u << 22};
    // Optional two-rank exchanges share the reduction banks. Zero limits
    // disable the corresponding operation. Degree one never takes a ticket.
    uint32_t shard_degree{1}, topk_stride{}, max_heads{}, max_head_dim{};
    bool allow_bf16_override{false};
    uint32_t allgather_bytes_per_row{0};
};

enum class Path : uint32_t {
    Invalid, Local, Bf16, FullFloat, SplitFloat, BlockInt8, TopkPairs, HeadBf16, HeadFloat, AllGather, Bf16Staged, AllGatherStaged
};
Path path_for(const Config&, const Collective&);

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
#define COMM_INLINE __host__ __device__ __forceinline__
#else
#define COMM_INLINE inline
#endif

COMM_INLINE constexpr bool uses_staging(uint32_t count, Path path) {
    return count >= 3 && (path == Path::BlockInt8 || path == Path::Bf16Staged ||
                          path == Path::AllGatherStaged);
}

namespace detail {
COMM_INLINE uint32_t bits(float x) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    return std::bit_cast<uint32_t>(x);
#endif
}
COMM_INLINE float as_float(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    return std::bit_cast<float>(u);
#endif
}
COMM_INLINE bool finite(float x) { return (bits(x) & 0x7fffffffU) < 0x7f800000U; }
COMM_INLINE float widen(uint16_t x) { return as_float(uint32_t(x) << 16); }
struct Batch;
struct Exchange;
} // namespace detail

COMM_INLINE bool scored_pair_before(ScoredPair a, ScoredPair b) {
    // Put NaNs last, with the same ID ordering on either rank.
    const bool a_nan = a.score != a.score, b_nan = b.score != b.score;
    if (a_nan != b_nan) return b_nan;
    if (a.score > b.score) return true;
    if (a.score < b.score) return false;
    return a.global_id < b.global_id;
}

// Merge one row of two sorted, disjoint lists into separate storage.
// Null input is valid for an empty list. Return the number written.
COMM_INLINE uint64_t merge_topk_pairs(const ScoredPair* self, uint64_t n,
                                      const ScoredPair* peer, uint64_t m,
                                      ScoredPair* out, uint64_t k) {
    uint64_t i = 0, j = 0, written = 0;
    while (written < k && (i < n || j < m)) {
        const bool take_self = j == m || (i < n && scored_pair_before(self[i], peer[j]));
        out[written++] = take_self ? self[i++] : peer[j++];
    }
    return written;
}

// Compute once per head and reuse across its components, widening BF16 to
// float before merging. Skip empty operands even if their values are NaNs.
struct HeadWeights {
    float self, peer;

    COMM_INLINE float merge(float a, float b) const {
        const float x = self == 0 ? 0.f : self * a;
        const float y = peer == 0 ? 0.f : peer * b;
        return (x + y) / fmaxf(self + peer, 1.e-20f);
    }
    COMM_INLINE float merge_bf16(uint16_t a, uint16_t b) const {
        return merge(detail::widen(a), detail::widen(b));
    }
};

COMM_INLINE HeadWeights head_weights(float self, float peer) {
    const float m = fmaxf(self, peer);
    return {detail::finite(self) ? expf(self - m) : 0.f,
            detail::finite(peer) ? expf(peer - m) : 0.f};
}
#undef COMM_INLINE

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
// DeviceSequence. TP3/TP4 and two-rank exchanges borrow a dedicated copy stream
// and two events per rank.
// The caller owns all resources until the last operation drains.
struct RankBuffers {
    void* data{};
    uint64_t bytes{};
    void* copy_stream{};
    void* pack_done{};
    void* copy_done{};
    DeviceSequence* sequence() const { return static_cast<DeviceSequence*>(data); }
};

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

    // op.columns is bytes per row, a multiple of eight. Output is rank-major.
    // All ranks, including a singleton, take a ticket for this operation.
    bool hdlab_comm_allgather_bytes(const Collective&, std::span<const std::byte> send,
                                    std::span<std::byte> recv, DeviceSequence*, void* stream);

    // Same ordering and lifetime as enqueue. Degree one leaves every buffer
    // untouched. All data pointers, including received, are device pointers
    // on CUDA. Use distinct input and output storage.
    // op.columns is the pair limit per row. Exchange up to rows * columns
    // packed pairs. Each side advertises its own count and receive capacity.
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
    const uint64_t* base_seq_{};
    Config config_{};
    Layout layout_{};
    RankBuffers buffers_[max_ranks]{};
    int ids_[max_ranks]{};
    uint32_t rank_{}, count_{}, local_sms_{}, min_sms_{};
};

} // namespace hdlab::comm
