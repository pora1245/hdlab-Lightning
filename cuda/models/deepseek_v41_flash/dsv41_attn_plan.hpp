#pragma once
#include "dsv41_decode_policy.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace hdlab::dsv41 {

// 64 heads in nonempty TP slices of at least eight heads.
inline constexpr int max_attn_ranks = 64 / 8;
enum class AttnPolicy { Auto, TpOnly, DpOnly };
enum class AttnStepMode { TpAttention, DpAttention };

struct AttnReplicationPlan {
    bool fits{}, replicated{};
    int hot_kv_multiplier{}; // independent owner pools available to DP
    uint64_t attention_bytes_per_rank{}, kv_bytes_per_rank{};
};

struct AttnReplicationPlanner {
    // base_weights excludes attention. Reserve the guard and minimum KV before
    // choosing the layout. Subtractions keep even untrusted byte budgets safe.
    static constexpr AttnReplicationPlan decide(
        int tp_size, uint64_t usable_vram_per_rank, uint64_t base_weights_per_rank,
        uint64_t workspace_guard_per_rank, uint64_t min_kv_bytes_per_rank,
        uint64_t full_attn_total_bytes, AttnPolicy policy = AttnPolicy::Auto) {
        if (tp_size < 1 || tp_size > max_attn_ranks || base_weights_per_rank > usable_vram_per_rank) return {};
        uint64_t available = usable_vram_per_rank - base_weights_per_rank;
        if (workspace_guard_per_rank > available) return {};
        available -= workspace_guard_per_rank;
        if (min_kv_bytes_per_rank > available) return {};
        const uint64_t limit = available - min_kv_bytes_per_rank;
        const uint64_t shard = full_attn_total_bytes / tp_size + (full_attn_total_bytes % tp_size != 0);
        if (shard > limit) return {};
        bool replica = policy == AttnPolicy::Auto && tp_size > 1 && full_attn_total_bytes <= limit;
        uint64_t attention = replica ? full_attn_total_bytes : shard;
        return {true, replica, replica ? tp_size : 1, attention, available - attention};
    }
};

struct AttnRankSlice {
    int head_begin{}, head_count{};
    int slot_begin{}, slot_count{}; // offsets in the caller's active slot list
};

struct AttnStepPlan {
    AttnStepMode mode{};
    int attention_allreduces_per_layer{};
    std::array<AttnRankSlice, max_attn_ranks> ranks{};
};

struct DynamicAttnScheduler {
    // The caller schedules a lone long sequence with active_slots == 1.
    // A nonnegative priority slot forces TP for the entire step.
    static AttnStepPlan plan_step(int active_slots, std::span<const int> worker_sms, int tp_size,
                                  bool replicated, AttnPolicy policy = AttnPolicy::Auto,
                                  int priority_slot = -1, int num_heads = 64) {
        AttnStepPlan step;
        if (active_slots <= 0 || tp_size <= 0 || size_t(tp_size) != worker_sms.size() ||
            worker_sms.size() > step.ranks.size() || num_heads % 8 || num_heads / 8 < tp_size)
            throw std::invalid_argument("invalid attention step shape");
        int64_t total = 0;
        for (int sm : worker_sms) {
            if (sm <= 0) throw std::invalid_argument("invalid SM count");
            total += sm;
        }
        const bool dp = replicated && policy != AttnPolicy::TpOnly && tp_size > 1 &&
                        (active_slots >= decode_min_rows("HDLAB_DSV41_DP_ATTN_MIN_ROWS", 24) || policy == AttnPolicy::DpOnly) && priority_slot < 0;
        step.mode = dp ? AttnStepMode::DpAttention : AttnStepMode::TpAttention;
        step.attention_allreduces_per_layer = !dp && tp_size > 1 ? 1 : 0;

        // Largest remainders with deterministic rank-order ties. TP requires
        // one group per rank even with very different SM counts.
        const int units = dp ? active_slots : num_heads / 8;
        std::array<int64_t, max_attn_ranks> remainder{};
        std::array<int, max_attn_ranks> counts{};
        int assigned = 0;
        for (int i = 0; i < tp_size; ++i) {
            int64_t numerator = int64_t(units) * worker_sms[i];
            int count = std::max(dp ? 0 : 1, int(numerator / total));
            counts[i] = count;
            assigned += count;
            remainder[i] = numerator - count * total;
        }
        while (assigned < units) {
            int i = int(std::max_element(remainder.begin(), remainder.begin() + tp_size) - remainder.begin());
            ++counts[i];
            remainder[i] -= total;
            ++assigned;
        }
        while (assigned > units) {
            int donor = -1;
            for (int i = 0; i < tp_size; ++i)
                if (counts[i] > 1 && (donor < 0 || remainder[i] < remainder[donor]))
                    donor = i;
            --counts[donor];
            remainder[donor] += total;
            --assigned;
        }
        int first = 0;
        for (int i = 0; i < tp_size; ++i) {
            int count = counts[i];
            step.ranks[i] = dp ? AttnRankSlice{0, num_heads, first, count}
                               : AttnRankSlice{8 * first, 8 * count, 0, active_slots};
            first += count;
        }
        return step;
    }
};
} // namespace hdlab::dsv41
