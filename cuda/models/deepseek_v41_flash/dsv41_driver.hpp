#pragma once
#include "dsv41_yoco.hpp"
#include "dsv41_engram.hpp"
#include "dsv41_attn_plan.hpp"
#include "dsv41_snapshot.hpp"
#include "dsv41_ram_kv.hpp"
#include "dsv41_kv_batch.hpp"
#include "dsv41_sampling.hpp"
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
#include "dsv41_ext_drafter.hpp"
#endif
#include "dsv41_routing_policy.hpp"
#include "dsv41_sharded_sample.cuh"
#include "core/green_context.hpp"
#include "core/timetable.hpp"
#include "core/decode_graph_policy.hpp"
#include <cstdlib>
#include <memory>
#include <future>
#include <string>
#include <vector>
#include <string_view>
namespace hdlab::dsv41 {
inline void append_launch_environment(std::vector<std::string> &plan) {
    for (auto key :
         {"CUDA_MODULE_LOADING", "HDLAB_MHC_FN_BF16_CACHE", "HDLAB_SM80_MID_M_BM32",
#if HDLAB_DSV41_QUANT_MXFP
          "HDLAB_MXFP8_ASYM_WAVE", "HDLAB_MXFP8_SMALL_SM_M128", "HDLAB_MXFP8_SMALL_SM_TUNE",
#endif
          "HDLAB_ROUTER_SMALL_M_MAX", "HDLAB_WOA_SPLITK", "HDLAB_DSV41_ASYM_TP3",
#if HDLAB_DSV41_QUANT_MXFP
          "HDLAB_DSV41_MXFP4_INT8", "HDLAB_DSV41_MXFP4_INT8_MIN_M",
#endif
          "HDLAB_DSV41_HOST_EMBED", "HDLAB_DSV41_REPLICATE_LM_HEAD", "HDLAB_DSV41_PANEL_PREFILL", "HDLAB_DSV41_FUSED_PATH",
          "HDLAB_DSV41_CUDA_GRAPH", "HDLAB_TP_DECODE_WIRE", "HDLAB_FITQ20_DECODE_TILES", "HDLAB_FITQ20_SPLIT_K", "HDLAB_FITQ20_SHORT_WIDE_SPLIT", "HDLAB_FITQ20_GROUPED_MOE",
          "HDLAB_DSV41_OVERLAP_SHARED",
#if HDLAB_DSV41_DRAFTER
          "HDLAB_DSV41_PROB_DRAFT",
#endif
          "HDLAB_VERIFY_EXACT",
          "HDLAB_DSV41_MQA_TC_PREFILL", "HDLAB_DSV41_EXPERT_COUNTS", "HDLAB_DSV41_ROUTER_WIDE_TILE", "HDLAB_DSV41_BATCH_COMP", "HDLAB_DSV41_3GRAPH",
          "HDLAB_DSV41_ENGRAM_LOOKUP_THREADS", "HDLAB_FITQ20_DETERMINISTIC_MOE",
          "HDLAB_FITQ20_MOE_SMEM_REUSE", "HDLAB_FITQ20_MOE_TWOSTAGE", "HDLAB_DSV41_MLA_PREFILL_V2",
          "HDLAB_W21_DENSE16", "HDLAB_W21_BF16", "HDLAB_W21_SLOTS", "HDLAB_DSV41_DP_ATTN_MIN_ROWS",
          "HDLAB_DSV41_EP_WEIGHT_R0", "HDLAB_DSV41_EP_TRAFFIC", "HDLAB_DSV41_CED_MERGE_TAIL",
          "HDLAB_PREFILL_DOWN_COL_SLICES", "HDLAB_PREFILL_MOE_SLOTS", "HDLAB_PREFILL_WO_Q8", "HDLAB_DSV41_DEFER_SHARED",
          "HDLAB_DSV41_PAGED_KV", "HDLAB_DSV41_PREFILL_PIPE"}) {
        auto value = std::getenv(key);
        plan.emplace_back(value ? std::string(key) + "=" + value : key);
    }
}
inline bool should_bind_proposal(bool prob_draft, const Sampling &draw, int count) {
    return prob_draft && draw.temperature && count;
}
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
inline constexpr char hybrid_hot_error[] = "moe_balance=hybrid_hot is not yet supported for live GPU routing (use auto, ep, sm_weighted, or column_split)";
constexpr int max_chunk_tokens = 16384;
constexpr int batch_rows = max_resident_slots;
enum class AttnModePolicy { Auto, Tp, Dp };
constexpr int width_bucket(int width) {
    return core::DecodeGraphPolicy::bucket(width, max_position);
}
#if !(HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20)
enum class DrafterKind : uint32_t { NoLearn, NativeDSpark, DFlash2, Eagle3 };
#endif
struct ExternalModel {
    enum Role { General, Korean, Batch };
    Role role;
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
    ExtDrafterCheckpoint checkpoint;
#endif
};
struct Options {
    std::string checkpoint, tables;
    TableMode mode = TableMode::Hybrid;
    uint64_t cache = 2ull << 30;
    int rows = 2048, context = 66048;
    bool debug_check_rank_determinism = false, capture_taps = false;
    std::vector<unsigned> tap_layer_ids{37, 38, 39};
    bool enable_dspark = false, target_verify = false;
    DrafterKind drafter_kind{DrafterKind::NoLearn};
    std::string drafter_path, drafter_ko, drafter_batch;
    bool external() const {
        return drafter_kind == DrafterKind::DFlash2 || drafter_kind == DrafterKind::Eagle3;
    }
    std::vector<ExternalModel> open_external() const {
        std::vector<ExternalModel> models;
        if (!external()) return models;
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
        auto add = [&](const std::string &path, ExternalModel::Role role) {
            if (path.empty()) return;
            auto cp = ExtDrafterCheckpoint::open(path);
            auto &cfg = cp.config();
            if (cfg.kind != (role == ExternalModel::Batch ? DrafterKind::Eagle3 : DrafterKind::DFlash2) ||
                cfg.hidden_size != 5120 || cfg.vocab_size != sample_vocab ||
                *std::max_element(cfg.target_layer_ids.begin(), cfg.target_layer_ids.end()) >= 40)
                throw std::invalid_argument("external drafter does not match target geometry or role");
            models.push_back({role, std::move(cp)});
        };
        bool eagle = drafter_kind == DrafterKind::Eagle3;
        add(drafter_path, eagle ? ExternalModel::Batch : ExternalModel::General);
        if (drafter_ko != drafter_path) add(drafter_ko, ExternalModel::Korean);
        if (drafter_batch != drafter_path) {
            if (eagle && !drafter_path.empty() && !drafter_batch.empty())
                throw std::invalid_argument("conflicting batch drafter paths");
            add(drafter_batch, ExternalModel::Batch);
        }
#endif
        if (models.empty()) throw std::invalid_argument("external drafter checkpoint unavailable");
        return models;
    }
    int draft_proposal_max_k{};
    unsigned draft_verify_row_budget{};
    GreenContextConfig green_cfg{};
    // Keep successful hardware probes alive through arena initialization.
    bool green_probed{};
    std::vector<std::shared_ptr<GreenContextLane>> green_lanes;
    float dead_row_tau{};
    RoutingPolicy routing{};
    RelaxVerifyConfig relax{};
    bool dbo{};
    int dbo_min_rows{32}, yoco_replay_tokens{}, cp_kv_degree{1};
    // Preserve the scheduler's logical chunk and page leases. Bound physical
    // prefill rows only for the plain FITQ2 TP2 path.
    int panel_rows(int chunk) const {
        const char *split = std::getenv("HDLAB_DSV41_PANEL_PREFILL");
        if (split && std::string_view(split) == "1" && format == CheckpointFormat::Fitq20 &&
            device_ids.size() == 2 && !enable_dspark && !external() && !capture_taps && !yoco_replay_tokens)
            return std::min(chunk, 3584);
        return chunk;
    }
    int priority_rows() const { return std::min({rows, 128, std::max(64, draft_max_k + 1)}); }
    // DCP exchanges and the selected FP4 rows overlap in time. Other
    // paths borrow the projection slab after indexing has retired.
    int stripe_rows() const {
        if (cp_kv_degree < 2 || device_ids.size() < unsigned(cp_kv_degree)) return 0;
        return rows + 192 + std::max(512, context / cp_kv_degree + 64);
    }
    GreenContextPlan worker_plan(const std::vector<int>& sms) const {
        std::vector<uint32_t> inventory(sms.begin(), sms.end());
        // Sharded weights must be identical for solo and concurrent execution.
        return GreenContextPlan::compute(device_ids, inventory, green_cfg);
    }
    int draft_max_active = 1, slots = 1;
    // Standalone engines have no coordinator leases and keep contiguous partitions.
    int pool_pages = 0;
    bool batch_comp = enabled_by_default("HDLAB_DSV41_BATCH_COMP");
    // Legacy profiles without explicit endpoints retain automatic decode capture.
    int graph_min_rows = 1, graph_max_rows = 64;
    bool three_graph = enabled_by_default("HDLAB_DSV41_3GRAPH");
    bool prefill_pipe = [] {
        const char *value = std::getenv("HDLAB_DSV41_PREFILL_PIPE");
        return value && std::string_view(value) == "1";
    }();
    bool use_prefill_pipe(int m, bool draft, bool verifying, bool graph) const {
        return prefill_pipe && !draft && !verifying && !graph && m >= 512 && m % 2 == 0;
    }
    int slot_limit(int partitions) const {
        if (pool_pages)
            return std::min(context, max_logical_pages * tokens_per_page);
        return partitions == 1 ? context : context / (128 * partitions) * 128;
    }
    size_t history_capacity() const {
        if (pool_pages > 0)
            return std::min<size_t>(size_t(pool_pages) * tokens_per_page,
                                    size_t(slots) * size_t(slot_limit(slots)));
        return size_t(context);
    }
    int batch_table_entries() const {
        return batch_rows * logical_pages();
    }
    size_t metadata_delta() const {
        size_t entries = 4 * batch_rows + batch_table_entries() + logical_pages() * (pool_pages ? slots : 1);
        return entries * sizeof(int) + (batch_comp ? comp_stage_bytes() : 0);
    }
    float confidence_threshold = 0;
    bool timetable_events = false, timetable_detail = false;
    bool trace_replica_logits{};
    std::vector<int> device_ids;
    CheckpointFormat format{CheckpointFormat::Auto};
    AttnModePolicy attn_mode{AttnModePolicy::Auto};
    MoeBalanceMode moe_balance{MoeBalanceMode::Auto};
    std::vector<int> expert_counts; // Query's exact allocation, also used as ceilings on load.
    comm::CommMode comm_mode{comm::CommMode::Auto};
    bool engram_prefetch{true}, ram_kv_offload{false};
    uint64_t ram_kv_budget_bytes{};
    bool tp_fused_ar{true};
    int draft_max_k{block_size};
    int logits_rows{};
    uint64_t available_bytes{};
    bool placement_resolved{};
    std::array<uint64_t, max_tp> rank_budget{};
    bool expert_diagnostics = std::getenv("HDLAB_DSV41_EXPERT_COUNTS") &&
                              enabled_by_default("HDLAB_DSV41_EXPERT_COUNTS");
    bool replicate_full_attn{}, replicate_lm_head{};
    bool shard_attn_weights{}; // FITQ rotations can require full tensors even in TP mode.
    CedMode ced_mode{CedMode::Off};
    CedGeometry ced_geometry{};
    CedPlan ced_plan(int end) const {
        return CedPlan::make(end, ced_geometry, external() || capture_taps ? CedMode::Off : ced_mode,
                             enable_dspark);
    }
    bool priority_prefill(int start, int length, int end, int floor) const {
        if (yoco_replay_tokens || length > priority_rows()) return false;
        if (ced_mode == CedMode::Off) return true;
        const auto plan = ced_plan(end);
        return plan.classify(start,length) == CedPlan::Full &&
               direct_window_span(start,length,floor,false);
    }
    size_t bundle_page_size() const {
        // The warehouse carries the payload. Keep a nonzero, aligned SHM
        // reference stride for the ABI v1 bundle allocator.
        return ram_kv_offload && pool_pages ? 128 : snapshot_page;
    }
    size_t bounce_bytes() const {
        return ram_kv_offload && pool_pages
            ? std::min(RamKvWarehouse::max_staging_bytes, snapshot_state(enable_dspark) + size_t(pool_pages) * snapshot_page) : 0;
    }
    bool use_fused_ring(bool host_mailbox) const {
        using comm::CommMode;
        return tp_fused_ar && device_ids.size() > 1 && !host_mailbox &&
               (comm_mode == CommMode::Auto || comm_mode == CommMode::Direct || comm_mode == CommMode::Push);
    }
    int logical_pages() const {
        return std::min(max_logical_pages_1m, (context + tokens_per_page - 1) / tokens_per_page);
    }
    int head_rows() const {
        int needed = std::max({slots, logits_rows, (target_verify || enable_dspark) ? draft_max_k + 1 : 1});
        return std::min({rows, int(sample_rows), needed});
    }
    unsigned external_batch() const {
        // A proposal panel reserves the learned depth for each slot, even
        // when routing or remaining context shortens individual blocks.
        return std::max(1, std::min({draft_max_active, slots, head_rows() / std::max(1, draft_proposal_max_k)}));
    }
    // Q8 CE owns the full prefill payload. Keep the independent control
    // lane large enough for sample, DP decode and short mHC fallbacks.
    bool compact_transport() const {
        const auto e = ExecutionOptions::environment();
        const char *wire = std::getenv("HDLAB_TP_DECODE_WIRE");
        return format == CheckpointFormat::Fitq20 && use_fused_ring(false) &&
            e.host_embed && e.fused_path && (!wire || std::string_view(wire) == "q8") &&
            !enable_dspark && !external() && cp_kv_degree <= 1;
    }
    comm::Config collective_config() const {
        constexpr Topology groups[]{Topology::Tp1Local, Topology::Tp2Selector,
                                    Topology::Tp3BlockInt8, Topology::Tp4BlockInt8};
        auto tp = device_ids.size();
        if (!tp || tp > std::size(groups)) throw std::invalid_argument("invalid TP size");
        comm::Config cc{groups[tp - 1], tp == 2 ? Tp2Mode::Bf16DirectP2P : Tp2Mode::Unset,
                        unsigned(rows), 5120};
        if (compact_transport()) cc.max_rows = std::min(cc.max_rows, unsigned(batch_rows));
        cc.comm_mode = comm_mode;
        cc.shard_degree = tp;
        cc.topk_stride = 64;
        cc.allow_bf16_override = true;
        cc.allgather_bytes_per_row = cc.max_columns * sizeof(uint16_t);
        return cc;
    }
    comm::Config slice_config() const {
        auto cc = collective_config();
        cc.max_rows = (rows + 1) / 2;
        cc.allgather_bytes_per_row = 0;
        return cc;
    }
    bool use_slices() const {
        return !compact_transport() && rows >= 64 && device_ids.size() > 1 && comm_mode != comm::CommMode::HostMailbox;
    }
    size_t comp_stage_bytes() const { return slots * (4 * sizeof(BatchCompSlot) + sizeof(int)); }
};
enum ProfileBucket {
    ProfEmbed = 0, ProfMhc, ProfQkv, ProfCompIndex, ProfMla, ProfWo, ProfAttnSp, ProfRouter,
    ProfFitq, ProfMxfp4, ProfShared, ProfAllReduce, ProfEngram, ProfHead, ProfIngest, ProfHostGap
};
struct SampleStaging {
    SampleDescriptors desc;
    SampleResults results;
    unsigned masks[max_resident_slots][sample_vocab / 32];
};
// Internal TokenResultC.flags extension. Bits 0..2 are accept, pending and proposal.
inline constexpr uint32_t token_flag_relaxed = 1u << 3;
struct Output {
    uint64_t relaxed_mask{};
    int token{}, matched{}, graph_launches{};
    std::vector<unsigned> parents; // proposal-only DDTree parent indices
    std::vector<float> confidence;
    std::vector<int> tokens;
    std::array<TokenScores, chain_rows> scores{};
    std::vector<float> logits; // row-major [rows, 129280], including all input rows for full Verify
    // Residual, index IDs and router IDs in layer order. Rank zero also
    // captures a residual digest per complete 512-row panel for chunk tests.
    std::array<uint64_t, 120> hashes{};
    std::array<uint64_t, max_chunk_tokens / 512 * 40> panels{};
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
    bool reset = false, priority = false;
    int prompt_tokens{};
    uint64_t relax_rows{};
    unsigned active_rows{UINT32_MAX};
    std::span<const int> next_input{}; // only within the same logical prefill
};
// Keep complete chains on one lane. Validate ownership across both panels
// before any rank can mutate a slot, including during multi-pass verification.
struct PanelSplit {
    std::vector<Request> priority_reqs, worker_reqs;

    bool prepare(const Options &opt, Phase phase, std::span<const Request> requests, int partitions) {
        priority_reqs.clear();
        worker_reqs.clear();
        if (requests.size() < 2) return false;
        size_t rows = 0, count = 0;
        std::array<bool, max_resident_slots> seen{};
        for (auto &q : requests) {
            if (unsigned(q.slot) >= unsigned(partitions) || seen[q.slot] ||
                q.input.empty() || q.input.size() > unsigned(opt.rows))
                throw std::invalid_argument("invalid mixed slot");
            seen[q.slot] = true;
            if (q.priority) {
                rows += phase == Phase::Propose ? opt.draft_proposal_max_k : q.input.size();
                ++count;
            }
        }
        if (!count || count == requests.size() || rows > unsigned(opt.priority_rows())) return false;
        priority_reqs.reserve(count);
        worker_reqs.reserve(requests.size() - count);
        for (auto &q : requests) (q.priority ? priority_reqs : worker_reqs).push_back(q);
        return true;
    }

    template<class Run>
    std::vector<Output> run(std::span<const Request> requests, Run run_lane) const {
        // Destruction of the async future joins on worker exceptions too.
        auto future = std::async(std::launch::async, [&] { return run_lane(true, priority_reqs); });
        auto ordinary = run_lane(false, worker_reqs);
        auto priority = future.get();
        std::vector<Output> outputs;
        outputs.reserve(requests.size());
        size_t p = 0, w = 0;
        for (auto &q : requests)
            outputs.emplace_back(std::move(q.priority ? priority.at(p++) : ordinary.at(w++)));
        return outputs;
    }
};

class Engine {
    struct State;
    std::unique_ptr<State> state;
    std::vector<RamKvCatalog> catalogs;
    static std::vector<RamKvCatalog> make_catalogs(const Options& opt) {
        std::vector<RamKvCatalog> result;
        if (opt.ram_kv_offload && opt.pool_pages)
            for (size_t i = 0; i < opt.device_ids.size(); ++i)
                result.emplace_back(opt.ram_kv_budget_bytes / opt.device_ids.size());
        return result;
    }
    void transfer_checkpoint(int slot, KvVariant key, bool restore, uint8_t* base, size_t stride);
    struct Execution;
    std::vector<Output> step_lane(Execution &, Phase, std::span<const Request>, bool, bool, int active);
    std::vector<Output> step_panel(Execution &, Phase, std::span<const Request>, bool, bool, int active, bool warm = false);

  public:
    static void prepare_green(Options &, const std::vector<int> &sms);
    bool green_ctx_active() const;
    explicit Engine(Options);
    ~Engine();
    // Prefill advances one causal history and returns the last row.
    // decode_batch advances equal-length histories by one
    // token each. A reset starts a new group, discarding all previous KV.
    Output forward_raw(std::span<const int> ids, bool reset, bool logits = false, bool timing = false,
                       Sampling sampling = {}, bool decode_batch = false);
    std::vector<Output> step(Phase, std::span<const Request>, bool full = false, bool timing = false);
    void bind_pages(int slot, int first, std::span<const int> ids);
    // Mount selected pages into the supplied idle slot's existing leases.
    // Returned page IDs are logical prefix pages in destination order.
    struct RamWindow {
        std::vector<KvInterval> intervals;
        std::vector<int> logical_pages;
    };
    RamWindow retrieve_ram_kv_window(KvVariant key, std::span<const float> query, int k,
                                     int slot, int budget = FlatPseudoIndex::max_window) {
        return retrieve_ram_kv_window(std::span(&key, 1), query, k, slot, budget);
    }
    RamWindow retrieve_ram_kv_window(std::span<const KvVariant> parts, std::span<const float> query,
                                     int k, int slot, int budget = FlatPseudoIndex::max_window) {
        if (parts.empty() || unsigned(parts.front().rank) >= catalogs.size())
            throw std::invalid_argument("invalid RAM KV archive rank");
        RamWindow result;
        auto& catalog = catalogs[parts.front().rank];
        result.intervals = catalog.retrieve_halo_window(parts, query, k, budget);
        for (auto interval : result.intervals)
            for (int p = interval.begin / 64; p <= (interval.end - 1) / 64; ++p)
                if (result.logical_pages.empty() || result.logical_pages.back() != p)
                    result.logical_pages.push_back(p);
        mount_ram_kv_window(parts, slot, result);
        return result;
    }
    // A header can survive eviction of its backing pages. Check all ranks
    // before staging any destination leases for RESTORE.
    bool has_ram_kv(KvVariant key) {
        for (size_t i = 0; i < catalogs.size(); ++i) {
            key.rank = int(i);
            if (!catalogs[i].find(key)) return false;
        }
        return true;
    }
    bool checkpoint(int slot, KvVariant key, bool restore, uint8_t* base, size_t stride) {
        // Single owner: no catalog can change between admission and dispatch.
        // Only transfer_checkpoint may set the sticky failure flag or queue DMA.
        if (!restore) {
            for (size_t i = 0; i < catalogs.size(); ++i) {
                key.rank = int(i);
                if (!catalogs[i].can_park(key, uintptr_t(base), catalogs.size() * stride)) return false;
            }
        }
        transfer_checkpoint(slot, key, restore, base, stride);
        return true;
    }
    // Replicated state is stored once. KV tail pages are copied on every rank.
    void vram_checkpoint(int slot, int length, bool restore, uint8_t *image,
                         std::span<const PageRefC> state_pages, int tail_src, int tail_dst,
                         std::span<const uint64_t> header);
    void seed(int slot, std::span<const int> ids);
    void placement(TableMode);
    uint64_t sequence() const;
    // Device-resident [3, options.rows, 5120], overwritten at the next step.
    const __nv_bfloat16 *taps(int rank) const;

  private:
    void mount_ram_kv_window(std::span<const KvVariant> parts, int slot, const RamWindow& result);
};
inline bool model_name(std::string_view s) {
    return s == "deepseek-v4.1-flash" || s == "deepseek-v41-flash" || s == "deepseek_v41_flash" ||
           s == "deepseek-v4.1-flash-1214";
}
} // namespace hdlab::dsv41
