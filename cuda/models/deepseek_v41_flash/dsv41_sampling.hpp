#pragma once
#include "dsv41_config.hpp"
#include "dsv41_page_table.hpp"
#include "comm/collective.hpp"
#include "dsv41_sampling_types.hpp"
#if HDLAB_DSV41_DRAFTER
#include "dsv41_prob_draft.hpp"
#endif
#include <cstdlib>
#include <algorithm>
#include <span>
#include <vector>
namespace hdlab::dsv41 {
constexpr int noise_token = 128799;
constexpr int expert_local(Vocab e, int global) {
    return global >= e.offset && global < e.offset + e.rows ? global - e.offset : -1;
}
// Validate every indexed entry (including unused vision biases) before device allocation.
std::array<float, 5376> validate_mtp(const Config &);
constexpr int carry_row(int ratio, int start, int end) {
    return ratio == 2 && end > start && (end & 1) ? end - start - 1 : -1;
}
struct DraftState {
    bool desynced{};
    bool enabled(int active, int limit) {
        if (active > limit)
            desynced = true;
        return !desynced;
    }
};
inline int cutoff(std::span<const float> confidence, float threshold) {
    return std::find_if(confidence.begin(), confidence.end(), [=](float p) { return p < threshold; }) -
           confidence.begin();
}
inline int accepted(std::span<const int> draft, std::span<const int> target) {
    return std::mismatch(draft.begin(), draft.end(), target.begin(), target.end()).first - draft.begin();
}
// Logical reference indices [0,128) refer to the Python 128-row ring.
// Translate the latest occurrence of each slot into our 192-row backing ring.
#ifdef __CUDACC__
__host__ __device__
#endif
    constexpr int draft_index(int len, int j, int k = block_size) {
    if (j < 0 || len < 0 || unsigned(k) > max_draft_k) return -1;
    int hist = len < 128 ? len : 128;
    if (j >= hist)
        return j < hist + k ? 192 + j - hist : -1;
    return (len - 1 - ((len - 1 - j) % 128)) % 192;
}
inline bool enabled_by_default(const char *name) {
    const char *value = std::getenv(name);
    if (!value || !*value || std::string_view(value) == "1")
        return true;
    if (std::string_view(value) == "0")
        return false;
    throw std::invalid_argument(std::string("invalid ") + name);
}
constexpr unsigned stop_capacity = 16;
// A uniform proposal width for a dense head invocation. Allocate [slots,k]
// base/hidden rows and proposals, and [k,slots] chain entries.
struct DraftControls {
    unsigned k = block_size;
    SamplingParams params[max_draft_slots];
    unsigned stop_count[max_draft_slots];
    int stops[max_draft_slots][stop_capacity];
};
constexpr size_t draft_bytes(unsigned slots, unsigned tp_ranks = 3, unsigned max_k = block_size) {
    if (!slots || slots > max_draft_slots || !tp_ranks || tp_ranks > max_draft_ranks || max_k > max_draft_k)
        return 0;
    return size_t(slots) * (max_k * sizeof(DraftProposal) + tp_ranks * 16 * sizeof(DraftTopK)) +
           sizeof(DraftControls);
}
struct Sampling {
    float temperature{}, top_p = 1;
    unsigned top_k{};
    uint64_t seed{};
    const unsigned *mask{};
    float min_p{}, repetition_penalty = 1, presence_penalty{}, frequency_penalty{};
    unsigned logprobs_k{};
    bool logprobs_requested{};
    uint64_t offset{};
    uint64_t slot_generation{}, proposal_generation{};
    std::span<const int> stops{};
    unsigned draft_limit = block_size;
    bool ddtree{};

    bool penalties() const {
        return repetition_penalty != 1 || presence_penalty || frequency_penalty;
    }
    bool parallel() const {
        return temperature || penalties() || logprobs_requested || logprobs_k;
    }
    SamplingParams params(unsigned row) const {
        return {temperature, top_p, min_p, repetition_penalty, presence_penalty, frequency_penalty,
                top_k, logprobs_k, logprobs_requested || logprobs_k, seed, offset + (temperature ? row : 0)};
    }
};
// Greedy TP uses the same 16-byte reduction as single-rank decoding.
template<class Segments>
bool parallel_sampling(const Segments& segments, bool draft, bool relaxed) {
    return !draft && (relaxed || std::any_of(segments.begin(), segments.end(),
        [](const auto& seg) { return seg.sampling.parallel(); }));
}
// Only the device address may be captured. A common vocabulary mask is
// refreshed on the rank stream before replay, including for a single row.
enum class GraphMask { None, Shared, PerRow };
template<class Segments>
GraphMask graph_mask(const Segments& segments, bool separate_sampler, bool three) {
    if (separate_sampler || segments.empty()) return GraphMask::None;
    const auto* first = segments.front().sampling.mask;
    for (const auto& seg : segments)
        if (seg.sampling.mask != first) return GraphMask::PerRow;
    if (!first) return GraphMask::None;
    return three ? GraphMask::Shared : GraphMask::PerRow;
}
template<class Segments>
bool can_pad_decode(const Segments& segments) {
    return graph_mask(segments, false, true) != GraphMask::PerRow &&
           std::all_of(segments.begin(), segments.end(), [](const auto& seg) { return seg.active_rows == 1; });
}
// One-shot binding for a resident slot. A shorter Verify prefix is legal.
struct ProposalBinding {
    int slot = -1, position{}, anchor{}, count{};
    uint64_t generation{}, proposal{}, seed{}, offset{};
    int tokens[max_draft_k]{};

    bool matches(int id, int start, std::span<const int> input, const Sampling &s) const {
        return s.temperature > 0 && seed == s.seed && offset == s.offset &&
               matches_chain(id, start, input, s);
    }
    bool matches_chain(int id, int start, std::span<const int> input, const Sampling &s) const {
        return slot == id && position == start && generation == s.slot_generation &&
               proposal == s.proposal_generation &&
               unsigned(count) <= max_draft_k && input.size() > 1 && input.size() <= size_t(count + 1) &&
               input.front() == anchor && std::equal(input.begin() + 1, input.end(), tokens);
    }
};
constexpr unsigned sample_vocab = 129280, sample_rows = max_draft_slots, sample_top = 128,
                   chain_rows = max_chain_rows;
// Keep asymmetric partitions where provided, otherwise split aligned tiles.
constexpr Vocab draft_shard(const PartitionPlan &plan, unsigned rank, unsigned ranks) {
    if (rank >= ranks || ranks > max_draft_ranks) return {};
    if (ranks == unsigned(plan.tp)) return plan.head[rank];
    constexpr unsigned tiles = sample_vocab / 128;
    const unsigned offset = rank * (tiles / ranks) + std::min(rank, tiles % ranks);
    return {int(offset * 128), int((tiles / ranks + (rank < tiles % ranks)) * 128)};
}
struct TokenScores {
    float chosen{};
    unsigned count{};
    Logprob top[sample_top]{};
};
struct HistorySlice {
    unsigned start, committed, chain;
};
struct SampleDescriptors {
    unsigned histogram_slots;
    int64_t chain[sample_rows];
    HistorySlice history[sample_rows];
    SampleInput inputs[sample_rows];
    SampleBuffers buffers[sample_rows];
};
struct SampleResults {
    SampleOutput outputs[sample_rows];
    SampleStatus status[sample_rows];
    DraftCommit commits[max_draft_slots + 1];
    Logprob top[sample_rows][sample_top];
};
// sampling_parallel.cuh uses at most 256 histogram parts across the batch.
// Each Part fits in 6,400 bytes and each compact Workspace in 16,640 bytes.
constexpr unsigned part_bytes = 6400, compact_bytes = 16640;
struct SampleWorkspace {
    float logits[sample_rows][sample_vocab];
    unsigned masks[sample_rows][sample_vocab / 32];
    Candidate scratch[(256 * part_bytes + sample_rows * compact_bytes) / sizeof(Candidate)];
    SampleDescriptors desc;
    SampleResults results;
};
constexpr size_t sampler_bytes(unsigned slots, unsigned context) {
    return sizeof(SampleWorkspace) + sizeof(unsigned) * (slots * (sample_vocab + chain_rows) + context);
}
} // namespace hdlab::dsv41
