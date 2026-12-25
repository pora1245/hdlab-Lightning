#pragma once
#include "dsv41_config.hpp"
#include "comm/collective.hpp"
#include <algorithm>
#include <functional>
#include <span>
#include <vector>
namespace hdlab::dsv41 {
constexpr int block_size = 5, noise_token = 128799;
constexpr int expert_local(Vocab e, int global) {
    return global >= e.offset && global < e.offset + e.rows ? global - e.offset : -1;
}
constexpr int expert_local(int rank, int global) {
    return expert_local(expert_shard(rank), global);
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
    constexpr int draft_index(int len, int j) {
    int hist = len < 128 ? len : 128;
    if (j >= hist)
        return j < hist + block_size ? 192 + j - hist : -1;
    return (len - 1 - ((len - 1 - j) % 128)) % 192;
}
struct Sampling {
    float temperature{}, top_p = 1;
    unsigned top_k{};
    uint64_t seed{};
    const unsigned *mask{};
    unsigned count() const { return top_k ? std::min(top_k, 129280u) : 129280u; }
};
using Pair = comm::ScoredPair;
double exponentiate(std::span<float>, float maximum, float temperature);
std::vector<Pair> candidates_for(std::span<const float>, double sum, int offset, unsigned k);
// AllGather n bytes from each rank into rank-major host storage.
using Gather = std::function<void(const void *, void *, size_t)>;
int distributed_draw(std::span<const float>, int rank, Sampling, const PartitionPlan &, const Gather &);
int distributed_draw(std::span<const float>, int rank, Sampling, const Gather &);
} // namespace hdlab::dsv41
