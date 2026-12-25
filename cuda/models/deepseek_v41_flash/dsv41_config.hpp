#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <string>
#include <unordered_map>
namespace hdlab::dsv41 {
struct Config {
    std::string root;
    std::unordered_map<std::string, std::string> files;
    std::array<bool, 40> mx{}, kv{}, index{}, engram{};
    static constexpr int compression(int layer) { return layer < 2 || layer >= 40 ? 0 : layer < 20 ? 2 : 1; }
    explicit Config(const std::string &, bool dspark = false);
};
struct Vocab {
    int offset, rows;
};
// BF16 elements per input row in the attention slice reused by shared experts.
constexpr int slice_width = 8192, shared_x_offset = 1024, max_shared_rows = 896;
struct ExecutionOptions {
    bool host_embed, fused_path, cuda_graph, attn_sp;
    int attn_sp_min_m;
    bool overlap_shared = true;
    bool fast_mla = true, async_engram_l1 = true;
    bool batch_index = true, fused_mhc = true;
    static ExecutionOptions parse(const char *host, const char *fused, const char *graph, const char *split,
                                  const char *threshold, const char *overlap = nullptr,
                                  const char *fast = nullptr, const char *async_l1 = nullptr,
                                  const char *batch = nullptr, const char *mhc = nullptr);
    static ExecutionOptions environment();
};
struct AttnSplitPlan {
    // Absolute row ranges for one 512-row panel, packed consecutively per rank.
    using Panel = std::array<Vocab, 3>;
    std::array<Panel, 6> panels{};
    std::array<int, 3> totals{};
    int count{}, longest{};
    static AttnSplitPlan partition(int rows, std::array<int, 3> sms);
    static std::array<Vocab, 3> compute(int rows, std::array<int, 3> sms);
};
std::vector<uint16_t> load_embedding(const Config &);
void gather_embedding(std::span<const uint16_t>, std::span<const int>, uint16_t *);
constexpr Vocab shard(int rank) {
    return {43136 * rank, rank == 2 ? 43008 : 43136};
}
constexpr Vocab expert_shard(int rank) {
    return {43 * rank, rank == 2 ? 42 : 43};
}
struct PartitionPlan {
    bool is_asymmetric{};
    std::array<Vocab, 3> embed{}, head{}, shared{}, dspark_ep{};

    static constexpr PartitionPlan uniform() {
        PartitionPlan p;
        for (int r = 0; r < 3; ++r) {
            p.embed[r] = p.head[r] = shard(r);
            p.shared[r] = {768 * r, 768};
            p.dspark_ep[r] = expert_shard(r);
        }
        return p;
    }
    static PartitionPlan asymmetric(std::array<int, 3> sms) {
        std::array<int, 3> order{0, 1, 2};
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sms[a] > sms[b]; });
        auto split = [&](std::array<int, 3> counts) {
            std::array<Vocab, 3> parts{};
            for (int i = 0; i < 3; ++i)
                parts[order[i]].rows = counts[i];
            for (int i = 1; i < 3; ++i)
                parts[i].offset = parts[i - 1].offset + parts[i - 1].rows;
            return parts;
        };
        return {true, split({0, 64640, 64640}), split({47744, 41088, 40448}), split({896, 704, 704}),
                split({47, 41, 40})};
    }
    static PartitionPlan select(std::array<int, 3> sms, const char *env) {
        std::string_view mode = env ? env : "";
        if (mode.empty() || mode == "auto") {
            auto [lo, hi] = std::minmax_element(sms.begin(), sms.end());
            return *hi - *lo >= 8 ? asymmetric(sms) : uniform();
        }
        if (mode == "1")
            return asymmetric(sms);
        if (mode == "0")
            return uniform();
        throw std::invalid_argument("invalid HDLAB_DSV41_ASYM_TP3");
    }
};
} // namespace hdlab::dsv41
