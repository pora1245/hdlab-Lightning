#pragma once
#include "dsv41_engram.hpp"
#include "dsv41_snapshot.hpp"
#include "dsv41_dspark.hpp"
#include "core/timetable.hpp"
#include <memory>
#include <string_view>
namespace hdlab::dsv41 {
struct StepContext {
    timetable::Context previous{};
    explicit StepContext(timetable::Context ctx) {
        if (timetable::sink) {
            previous = timetable::current;
            timetable::current = ctx;
        }
    }
    ~StepContext() {
        if (timetable::sink)
            timetable::current = previous;
    }
};
struct Options {
    std::string checkpoint, tables;
    TableMode mode = TableMode::Hybrid;
    uint64_t cache = 2ull << 30;
    int rows = 2048, context = 66048;
    bool debug_check_rank_determinism = false, capture_taps = false;
    bool enable_dspark = false;
    int draft_max_active = 1, slots = 1;
    float confidence_threshold = 0;
    bool timetable_events = false, timetable_detail = false;
};
enum ProfileBucket {
    ProfEmbed = 0, ProfMhc, ProfQkv, ProfCompIndex, ProfMla, ProfWo, ProfAttnSp, ProfRouter,
    ProfFitq, ProfMxfp4, ProfShared, ProfAllReduce, ProfEngram, ProfHead, ProfIngest, ProfHostGap
};
struct Output {
    int token{}, matched{}, graph_launches{};
    std::vector<float> confidence;
    std::vector<int> tokens;
    std::vector<float> logits; // row-major [rows, 129280], including all input rows for full Verify
    // Residual, index IDs and router IDs in layer order. Rank zero also
    // captures a residual digest per complete 512-row panel for chunk tests.
    std::array<uint64_t, 120> hashes{};
    std::array<uint64_t, 6 * 40> panels{};
    std::array<double, 7> milliseconds{};
    // Rank-zero main stream intervals. Shared includes only exposed wait and combine during overlap.
    std::array<double, 16> profile_ms{};
    double wall_ms{};
};
// Proposal consumes an anchor without advancing history. Verification consumes
// [anchor, draft...] and commits the anchor plus the matching draft prefix.
enum class Phase { Prefill, Target, Propose, Verify };
struct Request {
    int slot;
    std::span<const int> input;
    Sampling sampling{};
    bool reset = false;
};
class Engine {
    struct State;
    std::unique_ptr<State> state;

  public:
    explicit Engine(Options);
    ~Engine();
    // Prefill advances one causal history and returns the last row.
    // decode_batch advances up to 16 equal-length histories by one
    // token each. A reset starts a new group, discarding all previous KV.
    Output forward_raw(std::span<const int> ids, bool reset, bool logits = false, bool timing = false,
                       Sampling sampling = {}, bool decode_batch = false);
    std::vector<Output> step(Phase, std::span<const Request>, bool full = false, bool timing = false);
    void checkpoint(int slot, int length, bool restore, uint8_t *base, size_t stride);
    void seed(int slot, std::span<const int> ids);
    void placement(TableMode);
    uint64_t sequence() const;
    // Device-resident [3, options.rows, 5120], overwritten at the next step.
    const __nv_bfloat16 *taps(int rank) const;
};
inline bool model_name(std::string_view s) {
    return s == "deepseek-v4.1-flash" || s == "deepseek-v41-flash" || s == "deepseek_v41_flash" ||
           s == "deepseek-v4.1-flash-1214";
}
} // namespace hdlab::dsv41
