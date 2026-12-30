// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "core/sm80_common.hpp"

namespace hdlab::dsv41 {

inline constexpr int sere_neighbors = 8;

struct RoutingPolicy {
    const uint8_t* active_row_mask{nullptr}; // [m], zero suppresses all routes
    float mass_threshold{1.0f};
    int min_experts{6};
    float relative_drop_tau{0.0f};
    bool renorm_surviving{true};
    float sere_threshold{0.0f};
    const int32_t* sere_top_neighbors{nullptr}; // [num_experts, sere_k], global IDs
    const float* sere_top_sims{nullptr};        // same layout, need not be sorted
    int sere_k{0};
    int32_t* router_barrier{}; // Optional private ticket block for concurrent launches.
};

HDLAB_HD bool sere_enabled(const RoutingPolicy& p, int m) {
    return m >= 2 && p.sere_threshold > 0 && p.sere_k > 0 &&
           p.sere_top_neighbors && p.sere_top_sims;
}

// ids and weights point at the start of this row. The router selects by biased
// score but pruning uses the actual (unbiased, already scaled) route weights.
HDLAB_HD void apply_routing_policy_row(const RoutingPolicy& p, int row, int topk,
                                       int32_t* ids, float* weights) {
    if (p.active_row_mask && !p.active_row_mask[row]) {
        for (int i = 0; i < topk; ++i) {
            ids[i] = -1;
            weights[i] = 0;
        }
        return;
    }
    const int floor = p.min_experts < 1 ? 1 : (p.min_experts > topk ? topk : p.min_experts);
    if (floor >= topk || (p.mass_threshold >= 1 && p.relative_drop_tau <= 0)) return;

    float total = 0;
    for (int i = 0; i < topk; ++i) {
        const float w = weights[i];
        const int32_t id = ids[i];
        total += w;
        int j = i;
        while (j > 0 && weights[j - 1] < w) {
            weights[j] = weights[j - 1];
            ids[j] = ids[j - 1];
            --j;
        }
        weights[j] = w;
        ids[j] = id;
    }
    if (!(total > 0)) return;
    float kept = 0;
    int n = 0;
    for (; n < topk; ++n) {
        if (n >= floor && ((p.mass_threshold < 1 && kept >= p.mass_threshold * total) ||
                           weights[n] < p.relative_drop_tau * total)) break;
        kept += weights[n];
    }
    if (n == topk) return;
    if (p.renorm_surviving && kept > 0) {
        const float scale = total / kept;
        float prefix = 0;
        for (int i = 0; i < n - 1; ++i) {
            weights[i] *= scale;
            prefix += weights[i];
        }
        // Assign the rounding residual to the final surviving route.
        weights[n - 1] = prefix < total ? total - prefix : 0;
    }
    for (int i = n; i < topk; ++i) {
        ids[i] = -1;
        weights[i] = 0;
    }
}

// Only slot zero survives every reroute, so only those experts can be destinations.
// A self entry is not a neighbor. Equal similarities prefer the smaller ID.
HDLAB_HD int32_t sere_destination(const RoutingPolicy& p, int32_t id, int experts,
                                  const int32_t* active) {
    if (id < 0 || id >= experts) return id;
    int32_t best = id;
    float score = p.sere_threshold;
    for (int j = 0; j < p.sere_k; ++j) {
        const size_t i = size_t(id) * p.sere_k + j;
        const int32_t dst = p.sere_top_neighbors[i];
        if (dst < 0 || dst >= experts || dst == id || !active[dst]) continue;
        const float sim = p.sere_top_sims[i];
        if (sim > score || (sim == score && (best == id || dst < best))) {
            best = dst;
            score = sim;
        }
    }
    return best;
}

// The route queue stores one bit per token and expert. Keep the first slot.
HDLAB_HD void merge_sere_duplicates(int topk, int32_t* ids, float* weights) {
    for (int j = 1; j < topk; ++j) {
        if (ids[j] < 0) continue;
        for (int i = 0; i < j; ++i) {
            if (ids[i] != ids[j]) continue;
            weights[i] += weights[j];
            weights[j] = 0.f;
            ids[j] = -1;
            break;
        }
    }
}

// Call after apply_routing_policy_row on all rows, as in the device align stage.
inline void apply_sere_batch_host(const RoutingPolicy& p, int m, int topk, int experts, int32_t* ids, float* weights) {
    int32_t active[512]{};
    if (!sere_enabled(p, m) || experts <= 0 || experts > 512 || topk <= 1) return;
    for (int r = 0; r < m; ++r) {
        const int id = ids[r * topk];
        if (id >= 0 && id < experts) active[id] = 1;
    }
    for (int r = 0; r < m; ++r) {
        for (int s = 1; s < topk; ++s) {
            auto& id = ids[r * topk + s];
            id = sere_destination(p, id, experts, active);
        }
        merge_sere_duplicates(topk, ids + r * topk, weights + r * topk);
    }
}

} // namespace hdlab::dsv41
