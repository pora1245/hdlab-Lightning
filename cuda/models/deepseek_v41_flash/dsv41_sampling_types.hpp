#pragma once

#include "core/sampling_ops.hpp"
#include <cuda_runtime_api.h>
#include <cmath>

namespace hdlab::dsv41 {

inline constexpr int block_size = 5;
inline constexpr int max_draft_k = 63;
inline constexpr int max_chain_rows = max_draft_k + 1;
inline constexpr unsigned max_draft_slots = 128;
inline constexpr unsigned max_draft_ranks = 4;

struct alignas(8) DraftTopK {
    float logit;
    uint32_t token_id;
};
static_assert(sizeof(DraftTopK) == 8 && alignof(DraftTopK) == 8);

struct DraftStops {
    const uint32_t* ids{}; // Include EOS here.
    unsigned count{};
};

struct DraftCommit {
    unsigned accepted{}, count{};
    uint32_t tokens[max_chain_rows]{};
    SampleStatus status{SampleStatus::Ok};
    bool stopped{};
};
} // namespace hdlab::dsv41
