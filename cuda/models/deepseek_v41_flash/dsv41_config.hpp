#pragma once
#include "dsv41_decode_policy.hpp"
#include "dsv41_yoco.hpp"
#include "dsv41_expert_plan.hpp"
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
enum class CheckpointFormat { Auto, Fitq20, Mxfp4Fp8, FitqHybrid };
struct Config {
    CedGeometry ced{};
    CheckpointFormat format{};
    int num_layers{}, num_routed_experts{}, moe_intermediate_size{}, hidden_size{}, vocab_size{}, num_heads{};
    int max_position_embeddings = 1048576, top_k = 6;
    float clamp_limit = 10;
    std::string root;
    std::unordered_map<std::string, std::string> files;
    std::vector<bool> mx{}, kv{}, index{}, engram{};
    static constexpr int compression(int layer) { return layer < 2 || layer >= 40 ? 0 : layer < 20 ? 2 : 1; }
    explicit Config(const std::string &, bool dspark = false, CheckpointFormat req = CheckpointFormat::Auto);
};
struct Vocab {
    int offset, rows;
};
// BF16 elements per input row in the attention slice reused by shared experts.
constexpr int slice_width = 8192, shared_x_offset = 2304, max_shared_rows = shared_x_offset;
// Immutable per-rank layout. The union of external taps also protects
// residuals on steps where the built-in capture is inactive.
struct TapLayout {
    uint64_t internal{}, external{};
    static uint64_t mask(std::span<const unsigned> ids, unsigned layers);
    static size_t elements(std::span<const unsigned> ids, size_t rows, unsigned hidden) {
        return ids.size() * rows * hidden;
    }
    bool permits_precollapse(unsigned layer, bool capture) const {
        return !((external | (capture ? internal : 0)) & (uint64_t{1} << layer));
    }
};
struct ExecutionOptions {
    bool host_embed, fused_path, cuda_graph;
    bool overlap_shared = true;
    bool fast_mla = true, async_engram_l1 = true;
    bool batch_index = true, fused_mhc = true;
    static ExecutionOptions parse(const char *host, const char *fused, const char *graph, const char *overlap = nullptr,
                                  const char *fast = nullptr, const char *async_l1 = nullptr,
                                  const char *batch = nullptr, const char *mhc = nullptr);
    static ExecutionOptions environment();
};
std::vector<uint16_t> load_embedding(const Config &);
// With codes present table holds one FP16 scale per row, otherwise BF16 values.
void gather_embedding(std::span<const uint16_t>, std::span<const int>, uint16_t *, int hidden = 5120,
                      const uint8_t* codes = nullptr);
int gather_unique_embedding(std::span<const uint16_t>, std::span<const int>, uint16_t *, int hidden,
                            std::span<int> slots, std::span<int> inverse, std::span<const int> helper_cpus = {},
                            const uint8_t* codes = nullptr);
struct PartitionPlan {
    bool is_asymmetric{};
    Vocab attn{}; // Stored head range. Empty denotes a full replica.
    int tp{};
    std::vector<Vocab> embed{}, head{}, shared{}, dspark_ep{};
    std::array<int, max_tp> sms{};
    bool replicate_lm_head{};
    static PartitionPlan uniform(int tp, int vocab = 129280, int inter = 2304, int draft = 128);
    static PartitionPlan sm_weighted(std::span<const int>, int vocab = 129280, int inter = 2304, int draft = 128);
    static PartitionPlan select(std::span<const int>, const char *env, int vocab = 129280,
                                int inter = 2304, int draft = 128);
    // Original three-rank profile also redistributes embedding memory.
    static PartitionPlan asymmetric(std::array<int, 3>);
    static PartitionPlan select(std::array<int, 3>, const char *env);
};
inline bool local_sampling(bool replica, bool dp, bool target_rows, bool full, int rows) {
    return replica && dp && target_rows && !full && rows >= decode_min_rows("HDLAB_DSV41_LOCAL_SAMPLE_MIN_ROWS", 2);
}
constexpr Vocab uniform_shard(int rank, int tp, int units, int alignment) {
    int base = units / tp, extra = units % tp;
    return {(rank * base + std::min(rank, extra)) * alignment, (base + (rank < extra)) * alignment};
}
} // namespace hdlab::dsv41
