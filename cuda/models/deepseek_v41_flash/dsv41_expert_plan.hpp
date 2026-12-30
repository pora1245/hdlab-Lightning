#pragma once
#include "dsv41_plan.hpp"
#include <array>
#include <cstdint>
#include <numeric>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <vector>

namespace hdlab::dsv41 {
enum class MoeBalanceMode { Auto, UniformEp, SmWeightedEp, RotatedColumnSplit, HybridHotReplica };

// Hamilton apportionment with exact integer remainders and stable rank ties.
inline std::array<int, max_tp> apportion(int units, std::span<const int> sms) {
    group_min_sm(sms);
    if (units < 0) throw std::invalid_argument("negative partition size");
    const int64_t sum = std::accumulate(sms.begin(), sms.end(), int64_t{});
    std::array<int, max_tp> counts{}, order{};
    std::array<int64_t, max_tp> rem{};
    int left = units;
    for (size_t r = 0; r < sms.size(); ++r) {
        int64_t product = int64_t(units) * sms[r];
        counts[r] = product / sum;
        rem[r] = product % sum;
        order[r] = r;
        left -= counts[r];
    }
    std::stable_sort(order.begin(), order.begin() + sms.size(), [&](int a, int b) { return rem[a] > rem[b]; });
    for (int i = 0; i < left; ++i) ++counts[order[i]];
    return counts;
}

struct ExpertSlice {
    int global_expert, offset, width;
};
struct ExpertPartitionPlan {
    int tp{}, num_experts{}, full_inter_dim{};
    MoeBalanceMode mode{};
    std::array<std::vector<ExpertSlice>, max_tp> ranks;
    std::array<std::vector<int>, max_tp> local_ids;
    std::vector<int> owners;
    std::vector<bool> hot;

    // Start at the existing placement and exchange pairs. Stop when no
    // equal-count swap can move the measured mass closer to the target.
    void balance_traffic(std::span<const double> weights,double fraction) {
        if (tp!=2 || mode!=MoeBalanceMode::UniformEp || num_experts%2 ||
            weights.size()!=owners.size() || !(fraction>0 && fraction<1))
            throw std::invalid_argument("invalid traffic partition");
        double total=0,load=0;
        for (int i=0;i<num_experts;++i) {
            if (!std::isfinite(weights[i]) || weights[i]<0) throw std::invalid_argument("bad expert weight");
            total+=weights[i];
            if (!owners[i]) load+=weights[i];
        }
        if (!(total>0 && std::isfinite(total))) throw std::invalid_argument("empty expert traffic");
        const double target=total*fraction;
        for (int step=0;step<num_experts;++step) {
            double best=std::abs(target-load);
            int a=-1,b=-1;
            for (int i=0;i<num_experts;++i) if (!owners[i])
                for (int j=0;j<num_experts;++j) if (owners[j]) {
                    const double error=std::abs(target-(load+weights[j]-weights[i]));
                    if (error<best) { best=error; a=i; b=j; }
                }
            if (a<0) break;
            std::swap(owners[a],owners[b]);
            load+=weights[b]-weights[a];
        }
        for (int rank=0;rank<tp;++rank) {
            ranks[rank].clear();
            std::fill(local_ids[rank].begin(),local_ids[rank].end(),-1);
            for (int e=0;e<num_experts;++e) if (owners[e]==rank) {
                local_ids[rank][e]=int(ranks[rank].size());
                ranks[rank].push_back({e,0,full_inter_dim});
            }
        }
    }
    void configure_traffic() {
        const auto* value=std::getenv("HDLAB_DSV41_EP_WEIGHT_R0");
        if (tp!=2 || mode!=MoeBalanceMode::UniformEp || num_experts%2) return;
        if (!value) value="0.53";
        char* end=nullptr;
        const double fraction=std::strtod(value,&end);
        if (*end || !(fraction>0 && fraction<1)) throw std::invalid_argument("invalid rank 0 fraction");
        if (fraction==0.5) return;
        std::vector<double> weights(num_experts);
        if (const auto* file=std::getenv("HDLAB_DSV41_EP_TRAFFIC")) {
            std::ifstream in(file);
            for (auto &w:weights) if (!(in>>w)) throw std::invalid_argument("missing expert traffic");
            if (!(in>>std::ws).eof()) throw std::invalid_argument("extra expert traffic");
        } else {
            // Static prior from the mixed uniform / Zipf route stress test.
            // Supply measured, depth-summed slot counts for production A/B.
            double z=0;
            for (int i=0;i<num_experts;++i) z+=(weights[i]=std::pow(i+1.,-1.2));
            for (auto& w:weights) w=0.75/num_experts+0.25*w/z;
        }
        balance_traffic(weights,fraction);
    }

    int owner_for_token(int e, uint64_t token_seed) const {
        if (e < 0 || e >= num_experts) throw std::out_of_range("expert");
        // Column splits have no single owner. Every rank contributes.
        return hot[e] ? int(token_seed % tp + owners[e]) % tp : owners[e];
    }
    int local_for_token(int rank, int e, uint64_t seed) const {
        if (rank < 0 || rank >= tp) throw std::out_of_range("expert rank");
        int owner = owner_for_token(e, seed);
        return owner < 0 || owner == rank ? local_ids.at(rank).at(e) : -1;
    }
    static ExpertPartitionPlan build_bounded(int experts, int inter, std::span<const int> sms,
                                              MoeBalanceMode mode, std::span<const int> max_experts_per_rank) {
        if (max_experts_per_rank.size() != sms.size() ||
            std::any_of(max_experts_per_rank.begin(), max_experts_per_rank.end(), [](int n) { return n <= 0; }))
            throw std::invalid_argument("invalid expert ceilings");
        return build(experts, inter, sms, mode, {}, max_experts_per_rank);
    }
    static ExpertPartitionPlan build(int experts, int inter, std::span<const int> sms,
                                     MoeBalanceMode mode, std::span<const int> hot_experts = {},
                                     std::span<const int> ceilings = {}) {
        group_min_sm(sms);
        if (experts <= 0 || inter <= 0 || (!hot_experts.empty() && mode != MoeBalanceMode::HybridHotReplica))
            throw std::invalid_argument("invalid expert plan");
        ExpertPartitionPlan p;
        const int tp = p.tp = int(sms.size());
        p.num_experts = experts;
        p.full_inter_dim = inter;
        // SM count does not predict HBM bandwidth. Balance expert reads by default.
        p.mode = mode == MoeBalanceMode::Auto ? MoeBalanceMode::UniformEp : mode;
        p.owners.assign(experts, -1);
        p.hot.assign(experts, false);
        for (int e : hot_experts) {
            if (e < 0 || e >= experts || p.hot[e]) throw std::invalid_argument("invalid hot expert");
            p.hot[e] = true;
        }
        for (int r = 0; r < tp; ++r) p.local_ids[r].assign(experts, -1);
        auto add = [&](int r, int e, int offset, int width) {
            p.local_ids[r][e] = int(p.ranks[r].size());
            p.ranks[r].push_back({e, offset, width});
        };
        if (p.mode == MoeBalanceMode::RotatedColumnSplit) {
            const int blocks = inter / 128;
            if (inter % 128 || blocks < tp) throw std::invalid_argument("invalid column split");
            for (int e = 0; e < experts; ++e) {
                int offset = 0;
                for (int r = 0; r < tp; ++r) {
                    int width = 128 * (blocks / tp + ((e % tp + r) % tp < blocks % tp));
                    add(r, e, offset, width);
                    offset += width;
                }
            }
        } else {
            std::array<int, max_tp> equal;
            equal.fill(1);
            const bool uniform = p.mode == MoeBalanceMode::UniformEp;
            auto counts = apportion(experts, uniform ? std::span<const int>(equal.data(), tp) : sms);
            // Prefer even batches for weighted EP only when apportioning
            // pairs still satisfies every rank's individual floor/ceil quota.
            if (!uniform && experts % 2 == 0 && experts >= 2 * tp) {
                auto pairs = apportion(experts / 2, sms);
                const auto sum = std::accumulate(sms.begin(), sms.end(), int64_t{});
                bool within_quota = true;
                for (int r = 0; r < tp; ++r) {
                    auto product = int64_t(experts) * sms[r];
                    pairs[r] *= 2;
                    within_quota &= pairs[r] >= product / sum && pairs[r] <= (product + sum - 1) / sum;
                }
                if (within_quota) counts = pairs;
            }
            if (p.mode == MoeBalanceMode::SmWeightedEp && !ceilings.empty()) {
                // Freeze saturated ranks and reapportion the remaining pool.
                // If all ceilings equal the balanced share this yields uniform EP.
                if (ceilings.size() != sms.size() ||
                    std::accumulate(ceilings.begin(), ceilings.end(), int64_t{}) < experts)
                    throw std::invalid_argument("insufficient expert capacity");
                std::array<bool, max_tp> frozen{};
                int remaining = experts;
                for (;;) {
                    bool saturated = false;
                    std::vector<int> ranks, weights;
                    for (int r = 0; r < tp; ++r) {
                        if (frozen[r]) continue;
                        if (counts[r] > ceilings[r]) {
                            counts[r] = ceilings[r];
                            remaining -= counts[r];
                            frozen[r] = true;
                            saturated = true;
                        } else {
                            ranks.push_back(r);
                            weights.push_back(sms[r]);
                        }
                    }
                    if (!saturated) break;
                    auto next = apportion(remaining, weights);
                    for (size_t i = 0; i < ranks.size(); ++i) counts[ranks[i]] = next[i];
                }
            }
            int e = 0;
            for (int r = 0; r < tp; ++r)
                for (int i = 0; i < counts[r]; ++i, ++e) {
                    p.owners[e] = r;
                    add(r, e, 0, inter);
                }
            for (int id : hot_experts)
                for (int r = 0; r < tp; ++r)
                    if (p.owners[id] != r) add(r, id, 0, inter);
        }
        p.configure_traffic();
        return p;
    }
};

class EplbTracker {
    std::vector<uint64_t> counts_;
    uint64_t total_{};
public:
    explicit EplbTracker(int experts) {
        if (experts < 1) throw std::invalid_argument("empty routing histogram");
        counts_.resize(experts);
    }
    void record(int e) { ++counts_.at(e); ++total_; }
    void record(std::span<const int> ids) { for (int e : ids) record(e); }
    std::span<const uint64_t> histogram() const { return counts_; }
    double imbalance_ratio() const {
        return total_ ? double(*std::max_element(counts_.begin(), counts_.end())) * counts_.size() / total_ : 0.;
    }
    std::vector<int> recommend_hot_experts(size_t top_k) const {
        std::vector<int> ids;
        for (size_t e = 0; e < counts_.size(); ++e)
            if (counts_[e]) ids.push_back(e);
        top_k = std::min(top_k, ids.size());
        std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(), [&](int a, int b) {
            return counts_[a] == counts_[b] ? a < b : counts_[a] > counts_[b];
        });
        ids.resize(top_k);
        return ids;
    }
};
} // namespace hdlab::dsv41
