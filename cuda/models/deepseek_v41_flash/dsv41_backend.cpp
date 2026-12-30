#include "dsv41_panels.hpp"
#include "dsv41_ops.hpp"
#include "abi/manifest.hpp"
#include "comm/topology_probe.hpp"
#include <algorithm>
#include <filesystem>
#include <cstring>
#include <cmath>
#include <bit>
#include "dsv41_weight_plan.hpp"
#include <cstdlib>
#include <limits>
namespace hdlab::dsv41 {
namespace {
using abi::record;
using abi::status;
bool supported(const abi::ManifestSpec &spec) {
    auto one_of = [](std::string_view key, std::initializer_list<std::string_view> values) {
        return std::find(values.begin(), values.end(), key) != values.end();
    };
#if !HDLAB_ENABLE_QUANT_FITQ20
    if (one_of(spec.drafter_mode, {"dflash2", "eagle3"})) return false;
#endif
    return model_name(spec.model) && !spec.vision_enabled &&
           one_of(spec.quant, {"", "auto",
#if HDLAB_DSV41_QUANT_FITQ20
                               "fitq20",
#endif
#if HDLAB_DSV41_QUANT_MXFP
                               "mxfp4_fp8", "mxfp4",
#endif
#if HDLAB_ENABLE_QUANT_FITQ10 && HDLAB_DSV41_QUANT_MXFP
                               "fitq_hybrid",
#endif
#if HDLAB_ENABLE_QUANT_FITQ10
                               "fitq10",
#endif
                              }) &&
#if HDLAB_DSV41_DRAFTER
           one_of(spec.drafter_mode, {"off", "native-dspark", "dspark", "block-tap"
#if HDLAB_DSV41_QUANT_FITQ20
                                      , "dflash2", "eagle3"
#endif
                                     }) &&
#else
           spec.drafter_mode == "off" &&
#endif
           one_of(spec.attn_mode, {"auto", "tp", "dp"}) &&
           one_of(spec.moe_balance, {"auto", "ep", "sm_weighted", "column_split"}) &&
           one_of(spec.comm_mode, {"auto", "direct", "staged", "push", "ce_ring", "host_mailbox"}) &&
           spec.draft_max_active <= max_resident_slots && spec.draft_max_k && spec.draft_max_k <= max_draft_k &&
           spec.moe_mass_threshold >= 0 && spec.moe_mass_threshold <= 1 &&
           spec.moe_relative_drop >= 0 && spec.moe_relative_drop <= 1 &&
           spec.moe_min_experts && spec.moe_min_experts <= 256 &&
           spec.dead_row_tau >= 0 && spec.dead_row_tau <= 1 &&
           spec.sere_threshold >= 0 && spec.sere_threshold <= 1 &&
           spec.relax_topk <= 64 && spec.relax_logit_delta >= 0 &&
           spec.draft_typical_eps >= 0 && spec.draft_typical_eps <= 1 &&
           spec.draft_typical_alpha >= 0 && spec.draft_typical_alpha <= 1 &&
           spec.draft_fuzzy_js >= 0 && spec.draft_fuzzy_js <= .693148f &&
           spec.priority_sm_pct >= 0 && spec.priority_sm_pct <= 100 && spec.priority_sm_count <= 1024 &&
           (!spec.green_ctx || spec.priority_sm_count || (spec.priority_sm_pct > 0 && spec.priority_sm_pct < 100)) &&
           spec.dbo_min_rows && spec.dbo_min_rows <= max_chunk_tokens && spec.yoco_replay_tokens <= max_position &&
           spec.prefill_version <= 1 && spec.prefill_ced_mode <= 2 &&
           (!spec.prefill_ced_mode || (!spec.yoco_replay_tokens && spec.prefill_version)) &&
           spec.confidence_threshold >= 0 && spec.confidence_threshold <= 1 && !spec.validate_sm80().code;
}

class Driver final : public abi::IBackendDriver {
    GroupC group{};
    Options opt;
    const bool paged = enabled_by_default("HDLAB_DSV41_PAGED_KV");
    std::vector<unsigned> occupied; // shared full prefix pages have multiple readers
    std::vector<std::vector<int>> leases;
    std::vector<uint64_t> generations;
    std::vector<RankWeightsPlan> weights;
    bool reserve_replica{}, reserve_head{};
    const bool trace_greedy = std::getenv("HDLAB_DSV41_TRACE_GREEDY") && enabled_by_default("HDLAB_DSV41_TRACE_GREEDY");
    std::vector<ExternalModel> external;
    uint64_t kv_layout{};
    uint64_t features() const {
        const bool green = engine ? engine->green_ctx_active() : !opt.green_lanes.empty();
        return kv_layout | abi::HDLAB_FEATURE_CED_V1 | (green ? abi::HDLAB_FEATURE_GREEN_CTX_ACTIVE : 0) | (opt.target_verify ? 16ull : 0) |
               (paged ? abi::HDLAB_FEATURE_VRAM_PREFIX_CACHE | abi::HDLAB_FEATURE_VRAM_STATE_RAM : 0);
    }
    static unsigned pages_for(uint64_t tokens) { return (tokens + 63) / 64; }

    void stage_pages(unsigned slot, unsigned first, const PageRefC *refs, unsigned count) {
        auto ids = leases[slot].data() + first;
        for (unsigned j = 0; j < count; ++j)
            ids[j] = refs[j].id;
        engine->bind_pages(slot, first, {ids, count});
    }
    void commit_pages(const PageRefC *refs, unsigned count) {
        for (unsigned j = 0; j < count; ++j) {
            ++occupied[refs[j].id];
            generations[refs[j].id] = refs[j].generation;
        }
    }
    void truncate_pages(unsigned slot, unsigned keep, unsigned end) {
        if (keep == end) return;
        for (unsigned j = keep; j < end; ++j)
            --occupied[leases[slot][j]];
        engine->bind_pages(slot, keep, {});
    }
    comm::ProbeTable topology{};
    ArenaConfigC config{};
    std::vector<RankCapsC> caps;
    std::unique_ptr<Engine> engine;
    uint64_t layout{};
    bool sealed{};
#if HDLAB_DSV41_DRAFTER
    const bool prob_draft = enabled_by_default("HDLAB_DSV41_PROB_DRAFT");
#else
    static constexpr bool prob_draft = false;
#endif
    uint8_t *mapping{};
    uint64_t extent{}, next_op{};
    CompletionC completion{};
    std::string table_mode;
    void unmap() {
        if (mapping)
            abi::handles::unmap(mapping, extent);
        mapping = nullptr;
        extent = 0;
    }
    struct Slot {
        uint64_t position{}, generation{}, seq{}, salt{};
        bool live{};
        uint64_t state_generation{}, epoch{}, seeded{};
        unsigned state_id{};
        uint64_t proposal_generation{};
        unsigned prefill_end{};
    };
    std::vector<Slot> slots;
    bool owns(const GroupC &g) const {
        return group.id && g.id == group.id && g.generation == group.generation;
    }
    void configure(const abi::ManifestSpec &spec) {
        opt.checkpoint = spec.checkpoint_dir;
        opt.available_bytes = spec.available_bytes;
        opt.format =
#if HDLAB_DSV41_QUANT_FITQ20
                     spec.quant == "fitq20" ? CheckpointFormat::Fitq20 :
#endif
#if HDLAB_DSV41_QUANT_MXFP
                     spec.quant.starts_with("mxfp4") ? CheckpointFormat::Mxfp4Fp8 :
#endif
#if HDLAB_ENABLE_QUANT_FITQ10 && HDLAB_DSV41_QUANT_MXFP
                     spec.quant.starts_with("fitq") ? CheckpointFormat::FitqHybrid :
#endif
                     CheckpointFormat::Auto;
        opt.attn_mode = spec.attn_mode == "tp" ? AttnModePolicy::Tp :
                        spec.attn_mode == "dp" ? AttnModePolicy::Dp : AttnModePolicy::Auto;
        opt.moe_balance = spec.moe_balance == "ep" ? MoeBalanceMode::UniformEp :
                          spec.moe_balance == "sm_weighted" ? MoeBalanceMode::SmWeightedEp :
                          spec.moe_balance == "column_split" ? MoeBalanceMode::RotatedColumnSplit :
                          MoeBalanceMode::Auto;
        opt.comm_mode = comm::parse_comm_mode(spec.comm_mode.c_str());
        opt.engram_prefetch = spec.engram_prefetch;
        opt.ram_kv_offload = spec.ram_kv_offload;
        opt.ram_kv_budget_bytes = spec.ram_kv_budget_bytes;
        if (opt.ram_kv_offload && !opt.ram_kv_budget_bytes)
            opt.ram_kv_budget_bytes = 64ull << 30;
        opt.tp_fused_ar = spec.tp_fused_ar;
        opt.draft_max_k = spec.draft_max_k;
        opt.draft_proposal_max_k = spec.draft_proposal_max_k
            ? std::min(spec.draft_max_k, spec.draft_proposal_max_k) : spec.draft_max_k;
        opt.draft_verify_row_budget = spec.draft_verify_row_budget;
        opt.drafter_kind = spec.drafter_mode == "off" ? DrafterKind::NoLearn :
                           spec.drafter_mode == "dflash2" ? DrafterKind::DFlash2 :
                           spec.drafter_mode == "eagle3" ? DrafterKind::Eagle3 : DrafterKind::NativeDSpark;
        opt.enable_dspark = opt.drafter_kind == DrafterKind::NativeDSpark;
        opt.target_verify = spec.target_verify || opt.enable_dspark || opt.external() ||
                            spec.prompt_lookup || spec.suffix_draft || spec.token_recycle || spec.copy_verify;
        opt.drafter_path = spec.drafter_path;
        opt.drafter_ko = spec.drafter_ko;
        opt.drafter_batch = spec.drafter_batch;
        opt.green_cfg = {spec.green_ctx, spec.priority_sm_pct / 100.f, spec.priority_sm_count};
        opt.dead_row_tau = spec.dead_row_tau;
        opt.routing = {nullptr, spec.moe_mass_threshold > 0 ? spec.moe_mass_threshold : 1.f,
                       int(spec.moe_min_experts), spec.moe_relative_drop, spec.moe_renorm, spec.sere_threshold};
        opt.relax = {spec.relax_topk > 1 || spec.draft_typical || spec.draft_fuzzy_js > 0,
                     spec.relax_thinking_only, int(spec.relax_topk), spec.relax_logit_delta,
                     spec.draft_typical, spec.draft_typical_eps, spec.draft_typical_alpha, spec.draft_fuzzy_js};
        // The worker applies relax_auto_backoff when it builds the per-slot row mask.
        opt.yoco_replay_tokens = spec.yoco_replay_tokens;
        opt.ced_mode = CedMode(spec.prefill_ced_mode);
        opt.cp_kv_degree = spec.cp_kv_degree;
        // The serialized page and state extents are already final. Advertise
        // the layout so the planner does not divide those extents a second time.
        kv_layout = uint64_t(std::countr_zero(spec.cp_kv_degree)) << 8;
        if (spec.attn_kv_shard_mode == "cp_kv_split" || spec.attn_kv_shard_mode == "CP_KV_SPLIT")
            kv_layout |= 1ull << 10;
        opt.dbo = spec.dbo;
        opt.dbo_min_rows = spec.dbo_min_rows;
#if HDLAB_DSV41_DRAFTER
        opt.confidence_threshold = spec.confidence_threshold;
        opt.draft_max_active = spec.draft_max_active;
        if (const char *env = std::getenv("HDLAB_DRAFT_MAX_ACTIVE"); opt.enable_dspark && env) {
            auto end = env + std::strlen(env);
            auto parsed = std::from_chars(env, end, opt.draft_max_active);
            if (parsed.ec != std::errc{} || parsed.ptr != end || opt.draft_max_active < 0 ||
                opt.draft_max_active > max_resident_slots)
                throw std::invalid_argument("invalid HDLAB_DRAFT_MAX_ACTIVE");
        }
        if (spec.dspark_skip_multi_ingest)
            opt.draft_max_active = std::min(1, opt.draft_max_active);
#endif
        table_mode = spec.table_mode;
        opt.tables = spec.ple_table_path;
        if (opt.tables.empty())
            opt.tables =
                (std::filesystem::path(opt.checkpoint).parent_path() / "DeepSeek-V4.1-Flash-1214-engram")
                    .string();
    }

  public:
    ~Driver() override { unmap(); }
    explicit Driver(const abi::ManifestSpec *spec) {
        if (spec)
            configure(*spec);
    }
    StatusC probe(const OpenC &o, GroupC &g, ProbeC &p) override {
        if (group.id || !o.generation || !o.device_ids || !o.device_count || o.device_count > max_tp)
            return status(2, "invalid TP group");
        for (unsigned i = 0; i < o.device_count; ++i)
            if (o.device_ids[i] < 0 || std::find(o.device_ids, o.device_ids + i, o.device_ids[i]) != o.device_ids + i)
                return status(1, "invalid CUDA ordinals");
        if (opt.checkpoint.empty()) {
            abi::ManifestSpec spec;
            auto rc = abi::detail::read_manifest(o, spec);
            if (rc.code)
                return rc;
            if (spec.moe_balance == "hybrid_hot") return status(2, hybrid_hot_error);
            if (!supported(spec))
                return status(2);
            configure(spec);
        }
        if (comm::probe_cuda({o.device_ids, o.device_count}, topology) != comm::ProbeStatus::Ok ||
            topology.count != o.device_count)
            return status(2, "device probe failed");
        cap_available_bytes(topology, opt.available_bytes);
        topology.host_mailbox_fallback = topology.count > 1 &&
            (opt.comm_mode == comm::CommMode::HostMailbox || comm::needs_host_mailbox(topology));
        if (comm::validate_topology_with_fallback(topology, topology.host_mailbox_fallback) != comm::ProbeStatus::Ok ||
            !comm::export_probe(topology, p))
            return status(2, "invalid topology");
        opt.device_ids.assign(o.device_ids, o.device_ids + o.device_count);
        if (topology.host_mailbox_fallback) opt.comm_mode = comm::CommMode::HostMailbox;
        caps.resize(topology.count);
        if (opt.green_cfg.enabled) {
            std::vector<int> sms;
            for (unsigned i = 0; i < topology.count; ++i) sms.push_back(topology.devices[i].sm_count);
            Engine::prepare_green(opt, sms);
        }
        auto reject = [&](StatusC error) {
            opt.green_lanes.clear();
            return error;
        };
        p.feature_bits = features();
        if (o.required_features & ~p.feature_bits)
            return reject(status(2));
        if (o.bundle_bytes) {
            auto fd = abi::handles::duplicate(o.bundle_fd, o.bundle_bytes);
            if (!abi::handles::valid(fd))
                return reject(status(1, "invalid bundle file"));
            mapping = static_cast<uint8_t *>(abi::handles::map_shared(fd, o.bundle_bytes));
            abi::handles::close_file(fd);
            if (!mapping)
                return reject(status(7, "bundle mmap"));
            extent = o.bundle_bytes;
        }
        g = record<GroupC>();
        g.id = reinterpret_cast<uintptr_t>(this);
        g.generation = o.generation;
        group = g;
        return status();
    }
    StatusC query(const GroupC &g, const ArenaConfigC &c, ModelCapsC &out) override {
        if (!owns(g) || engine)
            return status(5);
        if (!out.ranks || out.rank_capacity < topology.count || !c.n_active || uint64_t(c.n_active) + c.n_pm + c.n_transit > max_resident_slots || c.vision ||
            (c.draft_mask && (c.draft_mask != 8 || !opt.target_verify || c.max_k > unsigned(opt.draft_max_k))) || c.table_mode > 2 ||
            c.row_cache_bytes > (1ull << 39) || c.graph_count > 2 ||
            (c.graph_count && (!c.graph_rows[0] || c.graph_rows[0] > c.n_active)) ||
            (c.graph_count == 2 && (c.graph_rows[1] <= c.graph_rows[0] || c.graph_rows[1] > c.n_active)) ||
            !c.chunk_tokens || c.chunk_tokens > max_chunk_tokens ||
            c.pages > max_physical_pages || c.logits_rows > max_chunk_tokens)
            return status(2, "unsupported text arena");
        const int context = c.pages ? std::min(max_position, int(c.pages * 64))
                                    : std::max(int(c.chunk_tokens), 4096);
        opt.pool_pages = paged ? int(c.pages ? c.pages : pages_for(context)) : 0;
        if (c.chunk_tokens > unsigned(context) ||
            (c.table_mode && c.row_cache_bytes && c.row_cache_bytes < 264))
            return status(1);
        opt.context = context;
        constexpr const char *modes[]{"ram", "hybrid", "nvme-cache"};
        if (!table_mode.empty() && table_mode != modes[c.table_mode])
            return status(1, "table mode mismatch");
        opt.graph_min_rows = c.graph_count ? int(c.graph_rows[0]) : 1;
        opt.graph_max_rows = c.graph_count ? int(c.graph_rows[c.graph_count - 1]) : 64;
        opt.slots = c.n_active + c.n_pm + c.n_transit;
        opt.logits_rows = c.logits_rows;
        opt.rows = std::max({opt.panel_rows(c.chunk_tokens), opt.slots, opt.logits_rows,
                             opt.target_verify ? opt.draft_max_k + 1 : 1});
        if (context < opt.rows || (c.pages && !paged && opt.slots > 1 && context < 128 * opt.slots))
            return status(1);
        opt.mode = TableMode(c.table_mode);
        opt.cache = c.row_cache_bytes ? c.row_cache_bytes : 2ull << 30;
        config = c;
        out.generation = g.generation;
        out.layout_id = ++layout;
        out.rank_count = topology.count;
        out.feature_bits = features();
        out.vocab = 129280;
        // The zero-page query sizes scratch for a small chunk but advertises
        // the model limit so a larger minimum context can enter pool search.
        out.context_tokens = c.pages ? opt.slot_limit(opt.slots) :
            paged ? std::min(max_position, int(max_logical_pages * tokens_per_page)) : max_position;
        out.resident_table_bytes = opt.mode == TableMode::Ram
            ? 264ull * 768022850
            : opt.mode == TableMode::Hybrid ? (264ull * 384006168 + 8ull * 384016682) : 0;
        out.cache_tables =
            opt.mode == TableMode::Ram ? 0 : opt.cache * (opt.mode == TableMode::Hybrid ? 1 : 2);
        if (opt.ram_kv_offload && (!paged || opt.ram_kv_budget_bytes > (1ull << 60)))
            return status(2, "RAM KV requires paged attention and a valid budget");
        out.host_fixed_bytes = out.resident_table_bytes + out.cache_tables +
                               (opt.ram_kv_offload ? opt.ram_kv_budget_bytes : 0);
        std::vector<int> sms;
        for (unsigned i = 0; i < topology.count; ++i) sms.push_back(topology.devices[i].sm_count);
        if (weights.empty()) {
            external = opt.open_external();
            weights = plan_weights(opt, sms, external);
        }
        for (unsigned i = 0; i < topology.count; i++) {
            auto &r = caps[i];
            r = record<RankCapsC>();
            r.rank = i;
            r.page_tokens = 64;
            r.page_count = c.pages;
            out.bundle_state_bytes[i] = snapshot_state(opt.enable_dspark);
            out.bundle_page_bytes[i] = opt.bundle_page_size();
            out.bundle_align[i] = 128;
            r.kv_bytes_per_token = 1130;
            r.page_bytes = snapshot_page;
            r.page_align = 128;
            r.arena_align = r.state_align = 256;
            r.io_align = 4096;
            if (c.guard_bytes > topology.devices[i].available_bytes) return status(3, "guard exceeds memory");
        }
        if (ExecutionOptions::environment().host_embed) {
            const bool packed = opt.format == CheckpointFormat::Fitq20 && std::getenv("HDLAB_DSV41_HOST_EMBED_NUMA");
            out.host_fixed_bytes += uint64_t(sample_vocab) * (packed ? 5120 + 2 : 2 * 5120);
        }
        auto placed = weights; // Each page-count query starts from the cached checkpoint plan.
        if (!plan_placement(opt, topology, c, sms, placed, external, caps, prob_draft, c.pages && reserve_head) &&
            (opt.attn_mode == AttnModePolicy::Dp || (c.pages && reserve_head)))
            return status(3, "attention replica exceeds memory");
        // Preserve the zero-page decision throughout the max-pool search.
        // A sharded-only fit must not consume the headroom of a viable replica.
        if (!c.pages) reserve_head = opt.replicate_lm_head;
        if (!c.pages) reserve_replica = opt.format == CheckpointFormat::Fitq20 &&
            opt.attn_mode == AttnModePolicy::Auto && opt.replicate_full_attn;
        for (unsigned i = 0; i < topology.count; ++i) {
            auto &r = caps[i];
            out.host_fixed_bytes += r.pinned_bytes;
            // A smaller attention placement cannot satisfy a pool search
            // started with full attention. Let the coordinator reduce pages.
            if (c.pages && reserve_replica && !opt.replicate_full_attn)
                return status(3, "reserved attention exceeds memory");
            out.ranks[i] = r;
        }
        return status();
    }
    StatusC init(const GroupC &g, const ArenaConfigC &c, uint64_t id, ArenaLayoutC &out) override {
        if (!owns(g) || engine || !id || !c.pages || layout != id || memcmp(&config, &c, sizeof(c)) || !out.ranks ||
            out.rank_capacity < topology.count)
            return status(5);
        if (timetable::sink) {
            auto enabled = [](const char *key) {
                const char *value = std::getenv(key);
                return value && !std::strcmp(value, "1");
            };
            opt.timetable_events = !enabled("HDLAB_TIMETABLE_CUPTI");
            opt.trace_replica_logits = trace_greedy && enabled("HDLAB_DSV41_TRACE_REPLICA_LOGITS");
            opt.timetable_detail = opt.timetable_events && enabled("HDLAB_TIMETABLE_DETAIL");
        }
        slots.resize(opt.slots);
        leases.assign(opt.slots, std::vector<int>(opt.logical_pages(), -1));
        generations.assign(c.pages, 0);
        occupied.assign(c.pages, 0);
        for (unsigned i = 0; i < topology.count; ++i) {
            const auto &r = caps[i];
            if ((opt.replicate_lm_head || (opt.green_cfg.enabled && opt.format == CheckpointFormat::Fitq20)) &&
                (!opt.placement_resolved || r.G > r.usable_bytes ||
                r.init_peak_bytes > r.usable_bytes - r.G || r.serve_peak_bytes != opt.rank_budget[i]))
                return status(3, "rank arena exceeds admission budget");
            std::fprintf(stderr, "rank_budget rank=%u replica=%d W=%llu F=%llu S=%llu P=%llu init=%llu guard=%llu usable=%llu\n",
                i, int(opt.replicate_lm_head), (unsigned long long)r.W, (unsigned long long)r.F,
                (unsigned long long)r.S, (unsigned long long)r.P, (unsigned long long)r.init_peak_bytes,
                (unsigned long long)r.G, (unsigned long long)r.usable_bytes);
        }
        engine = std::make_unique<Engine>(opt);
        const bool probed_green = !opt.green_lanes.empty();
        if (engine->green_ctx_active() != probed_green) {
            engine.reset();
            return status(5, "Green Context availability changed after probe");
        }
        return stats(g, out);
    }
    StatusC stats(const GroupC &g, ArenaLayoutC &out) override {
        if (!owns(g) || !engine || !out.ranks || out.rank_capacity < topology.count)
            return status(5);
        out.generation = g.generation;
        out.layout_id = layout;
        out.collective_seq = engine->sequence();
        out.sealed = sealed;
        out.rank_count = topology.count;
        std::copy(caps.begin(), caps.end(), out.ranks);
        return status();
    }
    StatusC seal(const GroupC &g) override {
        if (!owns(g) || !engine || sealed)
            return status(5);
        sealed = true;
        return status();
    }
    StatusC step(const GroupC &g, const StepPlanC &p, StepResultC &r) override {
        StepContext context({p.step_epoch, p.num_rows});
        static constexpr const char *phases[]{"phase=control", "phase=prefill", "phase=decode",
                                               "phase=propose", "phase=verify"};
        timetable::Span total("drv_step_total", p.step_kind <= 4 ? phases[p.step_kind] : "phase=invalid");
        timetable::Span meta("drv_meta_add");
        if (!owns(g) || !sealed || p.generation != g.generation || p.layout_id != layout ||
            p.collective_seq != engine->sequence())
            return status(5);
        bool proposal = p.step_kind == 3, verify = p.step_kind == 4, control = !p.step_kind;
        if (proposal && !opt.enable_dspark && !opt.external())
            return status(2, "proposal requires a learned drafter");
        if (!p.num_slots || p.num_slots > unsigned(opt.slots) || !p.slots || p.step_kind > 4 ||
            p.num_copies || p.num_vision_spans || (p.num_grammar_masks && !p.grammar_masks) ||
            p.tap_enabled || r.capacity < p.num_slots || !r.results ||
            ((proposal || verify) && (!opt.target_verify || p.draft_strategy != 8)) ||
            p.num_rows > p.input_tokens_len || p.num_rows > (p.step_kind == 1 ? std::max(config.chunk_tokens, unsigned(opt.rows)) : unsigned(opt.rows)) ||
            (control ? p.num_rows != 0 : (!p.input_token_ids || !p.rows)))
            return status(2);
        // DSV41 exact prefill may include the scheduler's next chunk as
        // an uncommitted suffix. Descriptors, rows and page refs exclude it.
        std::span<const int> lookahead;
        if (p.input_tokens_len != p.num_rows) {
            const unsigned n = p.input_tokens_len - p.num_rows;
            if (p.step_kind != 1 || p.num_slots != 1 || opt.ced_mode != CedMode::Exact ||
                opt.enable_dspark || n > p.num_rows)
                return status(2, "unexpected prefill lookahead");
            lookahead = {p.input_token_ids+p.num_rows, n};
            for (int token : lookahead)
                if (unsigned(token) >= 129280) return status(1, "invalid lookahead token");
        }
        const char *exact_env = proposal ? std::getenv("HDLAB_VERIFY_EXACT") : nullptr;
        const bool verify_exact = exact_env && !std::strcmp(exact_env, "1");
        auto next = slots;
        std::vector<bool> seen(opt.slots), emit(p.num_slots);
        bool tree_batch = false;
        unsigned cursor = 0, needed = 0, scores = 0;
        std::vector<Request> requests;
        int limit = opt.slot_limit(opt.slots);
        for (unsigned i = 0; i < p.num_slots; i++) {
            if (!abi::header(p.slots + i))
                return status(1);
            const auto &d = p.slots[i];
            if (d.slot_id >= unsigned(opt.slots) || seen[d.slot_id] ||
                d.role != unsigned(d.slot_id >= config.n_active) || d.op > 3 || bool(d.op) != control ||
                d.row_start != cursor || d.token_offset != cursor || d.row_count > p.num_rows - cursor)
                return status(1);
            seen[d.slot_id] = true;
            auto &slot = next[d.slot_id];
            if (d.committed_pos != slot.position)
                return status(5);
            if (d.op == 1) {
                if (slot.live || d.slot_generation <= slot.generation)
                    return status(5);
                slot = {
                    0, d.slot_generation, d.seq_id, d.cache_salt, true, d.state_generation, d.namespace_epoch,
                    0, d.state_slot_id};
            } else if (!slot.live || slot.generation != d.slot_generation || slot.seq != d.seq_id ||
                       slot.salt != d.cache_salt || slot.state_id != d.state_slot_id ||
                       slot.state_generation != d.state_generation || slot.epoch != d.namespace_epoch)
                return status(5);
            if (control) {
                if (d.row_count)
                    return status(1);
                if (d.op == 3) {
                    auto &a = d.sampler;
                    if (!p.history || !a.history_count || a.history_start > p.history_len ||
                        a.history_count > p.history_len - a.history_start ||
                        a.history_count > slot.position - slot.seeded)
                        return status(1, "invalid seed");
                    for (unsigned j = 0; j < a.history_count; j++)
                        if (unsigned(p.history[a.history_start + j]) >= 129280)
                            return status(1);
                    slot.seeded += a.history_count;
                }
                if (d.op == 2) {
                    slot.live = false;
                    slot.position = 0;
                }
                continue;
            }
            if (((proposal || verify) && d.draft_k > config.max_k) ||
                (proposal && d.draft_k > unsigned(opt.draft_proposal_max_k)))
                return status(1);
            if (verify && p.active_rows && cursor >= p.active_rows)
                return status(1, "verify requires a live anchor");
            const bool tree = verify && opt.external() && d.verify_kind == 2;
            tree_batch |= tree;
            if (slot.seeded != slot.position || !d.row_count ||
                ((proposal || p.step_kind == 2) && d.row_count != 1) ||
                (verify && ((d.verify_kind != 1 && !tree) || d.row_count > chain_rows || d.draft_k > unsigned(opt.draft_max_k) || d.row_count != 1 + d.draft_k)) ||
                slot.position + d.row_count > unsigned(limit))
                return status(1);
            uint64_t paths[chain_rows];
            for (unsigned j = 0; j < d.row_count; j++) {
                auto index = cursor + j;
                auto &row = p.rows[index];
                if (tree && j && (row.parent_row < cursor || row.parent_row >= index)) return status(1);
                auto position = tree && j ? p.rows[row.parent_row].position+1 : slot.position+j;
                if (!abi::header(&row) || row.position != position || row.slot_index != i ||
                    row.token_index != index || row.write_mask != 1 || row.sample > 1 || row.reserved ||
                    row.slot_generation != slot.generation || row.cache_salt != slot.salt ||
                    unsigned(p.input_token_ids[index]) >= 129280)
                    return status(1);
                if (verify) {
                    if (!row.sample || row.stop_after || ((!tree || !j) && row.parent_row != (j ? index - 1 : HDLAB_NONE)) ||
                        !p.verify_words || row.verify_word_count != (d.row_count + 31) / 32 ||
                        row.verify_word_start > p.verify_words_len ||
                        row.verify_word_count > p.verify_words_len - row.verify_word_start)
                        return status(1);
                    auto words = p.verify_words + row.verify_word_start;
                    uint64_t mask = words[0];
                    if (row.verify_word_count == 2) mask |= uint64_t(words[1]) << 32;
                    paths[j] = (j ? paths[row.parent_row-cursor] : 0) | (uint64_t{1} << j);
                    if (mask != paths[j])
                        return status(1);
                } else if (row.sample && j + 1 < d.row_count)
                    return status(1);
            }
            auto &last = p.rows[cursor + d.row_count - 1];
            emit[i] = proposal || (last.sample && !last.stop_after);
            auto &a = d.sampler;
            // The worker supplies restored history through SEED. Normal
            // draws use the engine's committed prefix plus this step's IDs.
            if (a.history_count || a.history_start > p.history_len)
                return status(1, "unexpected history outside seed");
            Sampling sampling{};
            if (!proposal && emit[i]) {
                unsigned draws = verify ? d.row_count : 1;
                if (!std::isfinite(a.temperature) || a.temperature < 0 ||
                    !(a.top_p > 0 && a.top_p <= 1) || !(a.min_p >= 0 && a.min_p <= 1) ||
                    !std::isfinite(a.repetition_penalty) || a.repetition_penalty <= 0 ||
                    !std::isfinite(a.frequency_penalty) || !std::isfinite(a.presence_penalty) ||
                    a.top_k > sample_vocab || a.logprobs_requested > 1 || a.logprobs_k > sample_top ||
                    (a.temperature > 0 && a.rng_offset > UINT64_MAX - draws))
                    return status(1, "invalid sampler");
                sampling = {a.temperature, a.top_p, a.top_k, a.rng_seed, nullptr, a.min_p,
                            a.repetition_penalty, a.presence_penalty, a.frequency_penalty,
                            a.logprobs_k, bool(a.logprobs_requested || a.logprobs_k), a.rng_offset};
                scores += draws * a.logprobs_k;
                needed += draws;
            } else if (proposal) {
                if (prob_draft && !verify_exact) {
                    if (!std::isfinite(a.temperature) || a.temperature < 0 ||
                        !(a.top_p > 0 && a.top_p <= 1) || !(a.min_p >= 0 && a.min_p <= 1) ||
                        a.top_k > sample_vocab || (a.temperature && a.rng_offset > UINT64_MAX - opt.draft_proposal_max_k) ||
                        (a.stop_count && (!p.stop_ids || a.stop_start > p.stop_ids_len ||
                                          a.stop_count > p.stop_ids_len - a.stop_start)))
                        return status(1, "invalid draft sampler");
                    sampling = {a.temperature, a.top_p, a.top_k, a.rng_seed, nullptr, a.min_p};
                    sampling.offset = a.rng_offset;
                    sampling.draft_limit = d.draft_k;
                    if (a.temperature > 0 && a.stop_count) {
                        sampling.stops = {p.stop_ids + a.stop_start, a.stop_count};
                        if (std::any_of(sampling.stops.begin(), sampling.stops.end(),
                                        [](int t) { return unsigned(t) >= sample_vocab; }))
                            return status(1, "invalid draft stop token");
                    }
                }
                sampling.ddtree = opt.external() && d.verify_kind == (1u << 31);
                ++slot.proposal_generation;
                sampling.draft_limit = d.draft_k;
                needed += d.draft_k;
            }
            const unsigned *mask = nullptr;
            if (p.num_grammar_masks && last.grammar_index != HDLAB_NONE) {
                if (last.grammar_index >= p.num_grammar_masks)
                    return status(1);
                auto &m = p.grammar_masks[last.grammar_index];
                if (!abi::header(&m) || !m.ptr || m.bytes != 129280 / 8)
                    return status(1);
                mask = static_cast<const unsigned *>(m.ptr);
                if (std::none_of(mask, mask + 129280 / 32, [](unsigned word) { return word != 0; }))
                    return status(1);
            }
            if (verify && opt.relax.enabled && a.stop_count) {
                if (!p.stop_ids || a.stop_start > p.stop_ids_len || a.stop_count > p.stop_ids_len - a.stop_start)
                    return status(1, "invalid relaxation boundaries");
                sampling.stops = {p.stop_ids + a.stop_start, a.stop_count};
            }
            if (p.step_kind == 1 && opt.ced_mode != CedMode::Off) {
                if (!a.remaining_tokens || a.remaining_tokens > max_position ||
                    a.remaining_tokens < slot.position + d.row_count + lookahead.size() ||
                    (slot.prefill_end && slot.prefill_end != a.remaining_tokens) || emit[i])
                    return status(1, "invalid CED endpoint");
                slot.prefill_end = a.remaining_tokens;
            }
            sampling.mask = mask;
            sampling.slot_generation = slot.generation;
            sampling.proposal_generation = slot.proposal_generation;
            requests.push_back({int(d.slot_id),
                                {p.input_token_ids + cursor, d.row_count},
                                sampling,
                                !proposal && !verify && !slot.position, d.role != 0,
                                p.step_kind == 1 && a.remaining_tokens <= max_position ? int(a.remaining_tokens) : 0,
                                a.lang_guard_state,
                                p.active_rows && p.active_rows < p.num_rows
                                    ? std::min(d.row_count, p.active_rows - std::min(cursor, p.active_rows))
                                    : d.row_count, lookahead});
            cursor += d.row_count;
        }
        if (cursor != p.num_rows || needed > r.token_capacity || (needed && !r.tokens))
            return status(1);
        if (scores > r.topk_capacity || (scores && !r.topk))
            return status(3, "insufficient logprob capacity");
        if (paged) {
            // Each descriptor supplies only the newly reserved suffix. Validate the
            // whole batch before changing any slot, including cross-slot aliases.
            auto used = occupied;
            unsigned page = 0;
            if (p.flat_page_ids_len && !p.flat_page_ids)
                return status(1);
            for (unsigned i = 0; i < p.num_slots; ++i) {
                const auto &d = p.slots[i];
                unsigned first = pages_for(d.committed_pos);
                unsigned required = control || proposal ? 0 : pages_for(d.committed_pos + d.row_count) - first;
                if (d.page_start != page || d.page_count != required ||
                    required > p.flat_page_ids_len - page)
                    return status(1, "invalid page delta");
                for (unsigned j = 0; j < required; ++j) {
                    const auto &ref = p.flat_page_ids[page++];
                    if (!abi::header(&ref) || ref.id >= config.pages || used[ref.id] ||
                        !ref.generation || ref.generation <= generations[ref.id])
                        return status(1, "invalid page lease");
                    used[ref.id] = 1;
                }
            }
            if (page != p.flat_page_ids_len)
                return status(1);
        }
        std::vector<Output> outputs(p.num_slots);
        unsigned staged = 0;
        try {
            if (paged)
                for (; staged < p.num_slots; ++staged) {
                    const auto &d = p.slots[staged];
                    if (d.page_count)
                        stage_pages(d.slot_id, pages_for(d.committed_pos), p.flat_page_ids + d.page_start,
                                    d.page_count);
                }
            meta.end();
            if (tree_batch) {
                verify_tree(requests, outputs, [&](unsigned i, unsigned j) {
                    unsigned start = p.slots[i].row_start;
                    return p.rows[start+j].parent_row - start;
                }, [&](auto &batch) { return engine->step(Phase::Target,batch,false,opt.timetable_detail); });
            } else if (p.step_kind == 1 && p.num_rows > unsigned(opt.rows)) {
                prefill_panels(requests, opt.rows, outputs, [&](auto &batch) {
                    return engine->step(Phase::Prefill,batch,false,opt.timetable_detail);
                });
            } else if (!control)
                outputs = engine->step(proposal           ? Phase::Propose
                                       : verify           ? Phase::Verify
                                       : p.step_kind == 1 ? Phase::Prefill
                                                          : Phase::Target,
                                       requests, false, opt.timetable_detail);
        } catch (...) {
            for (unsigned i = 0; i < staged; ++i) {
                const auto &d = p.slots[i];
                if (d.page_count)
                    engine->bind_pages(d.slot_id, pages_for(d.committed_pos), {});
            }
            throw;
        }
        timetable::Span commit("drv_post_commit");
        r.num_tokens = r.num_topk = 0;
        for (unsigned i = 0; i < p.num_slots; i++) {
            auto &d = p.slots[i];
            auto &slot = next[d.slot_id];
            auto &out = outputs[i];
            auto &s = r.results[i];
            s = record<SlotResultC>();
            s.slot_id = d.slot_id;
            s.seq_id = d.seq_id;
            s.slot_generation = d.slot_generation;
            s.cache_salt = d.cache_salt;
            s.accepted_count = out.matched;
            if (!control && !proposal)
                slot.position += verify ? out.matched + 1 : d.row_count;
            if (paged && (d.page_count || d.op == 2)) {
                unsigned first = pages_for(d.committed_pos), keep = pages_for(slot.position);
                // Rejected Verify suffixes never consume a generation.
                if (keep > first)
                    commit_pages(p.flat_page_ids + d.page_start, keep - first);
                if (d.op == 2)
                    truncate_pages(d.slot_id, keep, first);
                else if (keep < first + d.page_count)
                    engine->bind_pages(d.slot_id, keep, {});
            }
            if (d.op == 3)
                engine->seed(d.slot_id, {p.history + d.sampler.history_start, d.sampler.history_count});
            if (!control)
                slot.seeded = slot.position;
            // ABORT retires storage but acknowledges the worker's final cursor.
            s.new_committed_pos = s.rollback_token_cursor = s.state_restore_cursor =
                d.op == 2 ? d.committed_pos : slot.position;
            s.next_rng_offset = d.sampler.rng_offset;
            s.token_start = r.num_tokens;
            s.pending_index = HDLAB_NONE;
            if (!emit[i])
                continue;
            s.token_count = proposal ? std::min(d.draft_k, unsigned(out.tokens.size())) : out.tokens.size();
            for (unsigned j = 0; j < s.token_count; j++) {
                auto &t = r.tokens[r.num_tokens++];
                t = record<TokenResultC>();
                t.token_id = out.tokens[j];
                if (trace_greedy && !proposal && !verify)
                    std::fprintf(stderr, "greedy_token slot=%u generation=%llu id=%u\n", d.slot_id,
                                 (unsigned long long)d.slot_generation, unsigned(t.token_id));
                t.source_row = d.row_start + (verify ? j : d.row_count - 1);
                t.flags = proposal ? 4 : j < s.accepted_count ? 1 : 2;
                if (j < s.accepted_count && (out.relaxed_mask & (uint64_t{1} << j)))
                    t.flags |= token_flag_relaxed;
                if (proposal)
                    t.logprob = std::log(std::max(out.confidence[j], std::numeric_limits<float>::min()));
                else if (d.sampler.temperature > 0)
                    ++s.next_rng_offset;
                t.rng_offset = proposal && j < out.parents.size() ? out.parents[j] : s.next_rng_offset;
                t.topk_offset = r.num_topk;
                if (!proposal && (d.sampler.logprobs_requested || d.sampler.logprobs_k)) {
                    const auto &score = out.scores[j];
                    t.logprob = score.chosen;
                    t.topk_count = score.count;
                    for (unsigned k = 0; k < score.count; ++k) {
                        auto &item = r.topk[r.num_topk++];
                        item = record<LogprobC>();
                        item.token_id = score.top[k].token;
                        item.logprob = score.top[k].logprob;
                    }
                }
            }
            if (!proposal)
                s.pending_index = r.num_tokens - 1;
        }
        slots = next;
        r.generation = g.generation;
        r.group_epoch = p.group_epoch;
        r.step_epoch = p.step_epoch;
        r.next_collective_seq = engine->sequence();
        r.num_results = p.num_slots;
        return status();
    }
    StatusC vram_transfer(const OffloadC &o, Slot &slot, bool restore) {
        const abi::VramLayout v(o, caps.front().page_bytes);
        const size_t bytes = snapshot_state(opt.enable_dspark);
        const bool ram = o.page_count == v.state_start;
        if (ram ? (!mapping || !v.valid_ram_state(o, bytes, 128, extent)) : !v.valid(o, bytes))
            return status(1, "bad VRAM prefix extent");
        std::vector<bool> seen(config.pages);
        auto &resident = leases[o.slot_id];
        for (unsigned j = 0; j < o.page_count; ++j) {
            auto &p = o.pages[j];
            if (!abi::header(&p) || p.id >= config.pages || !p.generation || seen[p.id])
                return status(1, "invalid VRAM page");
            seen[p.id] = true;
            const bool source = !restore && v.tail && j == 0;
            const bool shared = restore && j < v.full;
            const bool fresh = restore ? v.tail && j == v.full : !source;
            if (source && int(p.id) != resident[v.full]) return status(5);
            if ((!source && !shared && occupied[p.id]) ||
                (fresh ? p.generation <= generations[p.id] : p.generation != generations[p.id]))
                return status(5, "stale VRAM lease");
        }
        int src = -1, dst = -1;
        if (v.tail) {
            src = o.pages[v.state_start - 2].id;
            dst = o.pages[v.state_start - 1].id;
            if (restore) std::swap(src, dst);
        }
        const std::array<uint64_t, 12> header{0x4453563431560002ull, layout, o.anchor_pos, o.bundle_id,
            o.bundle_generation, o.cache_salt, o.namespace_epoch, bytes,
            v.kv_digest(o, [&](unsigned j) { return resident[j]; }), uint64_t(opt.ced_mode), o.anchor_pos, opt.enable_dspark};
        auto *image = ram ? mapping + o.shm_offset : nullptr;
        if (ram && restore && std::memcmp(image, header.data(), sizeof(header)))
            return status(5, "stale RAM state");
        auto refs = std::span(o.pages, o.page_count).subspan(v.state_start);
        engine->vram_checkpoint(o.slot_id, o.anchor_pos, restore, image, refs, src, dst, header);
        if (restore) {
            stage_pages(o.slot_id, 0, o.pages, v.k);
            commit_pages(o.pages, v.k);
            slot.position = o.anchor_pos;
            slot.proposal_generation = 0;
        } else {
            for (unsigned j = v.tail; j < o.page_count; ++j)
                generations[o.pages[j].id] = o.pages[j].generation;
        }
        return status();
    }
    StatusC enqueue(const GroupC &g, const OffloadC &o, TransferIdC &id) override {
        if (!owns(g) || !sealed || !abi::header(&o) || o.layout_id != layout)
            return status(5);
        if (opt.ced_mode == CedMode::Fast || opt.external())
            return status(5, "unshareable prefill state");
        if (completion.id.op_id)
            return status(4);
        if (o.direction > 3 || (o.direction >= 2 ? !paged : !mapping) || !o.bundle_id || !o.bundle_generation || !o.anchor_pos ||
            o.anchor_pos > uint64_t(opt.slot_limit(opt.slots)) ||
            o.slot_id >= unsigned(opt.slots) || (o.page_count && !o.pages) ||
            (o.direction < 2 && o.page_count != pages_for(o.anchor_pos)))
            return status(1);
        auto &slot = slots[o.slot_id];
        bool restore = o.direction & 1;
        if (!slot.live || slot.generation != o.slot_generation ||
            slot.state_generation != o.state_generation || slot.state_id != o.state_slot_id ||
            slot.salt != o.cache_salt || slot.epoch != o.namespace_epoch ||
            slot.position != (restore ? 0 : o.anchor_pos) || slot.seeded != slot.position)
            return status(5);
        const unsigned tp = topology.count;
        if (o.direction >= 2) {
            auto rc = vram_transfer(o, slot, restore);
            if (rc.code) return rc;
        } else {
            const auto stride = snapshot_state(opt.enable_dspark) + opt.bundle_page_size() * o.page_count;
            if (o.shm_offset % 128 || o.shm_offset > extent || o.shm_bytes != tp * stride ||
                o.shm_bytes > extent - o.shm_offset)
                return status(1, "bad prefix extent");
            std::vector<bool> seen(config.pages);
            for (unsigned j = 0; j < o.page_count; j++) {
                auto &page = o.pages[j];
                if (!abi::header(&page) || page.id >= config.pages || seen[page.id])
                    return status(1);
                if (paged && (restore ? occupied[page.id] || page.generation <= generations[page.id]
                                      : page.id != unsigned(leases[o.slot_id][j]) ||
                                        page.generation != generations[page.id]))
                    return status(5, "stale prefix lease");
                seen[page.id] = true;
            }
            auto *base = mapping + o.shm_offset;
            auto header = [&](unsigned rank) {
                return std::array<uint64_t, 12>{0x4453563431500002ull,
                                                layout,
                                                rank,
                                                o.anchor_pos,
                                                o.bundle_id,
                                                o.bundle_generation,
                                                o.cache_salt,
                                                o.namespace_epoch,
                                                stride,
                                                opt.enable_dspark, uint64_t(opt.ced_mode), o.anchor_pos};
            };
            for (unsigned i = 0; i < tp; i++) {
                auto h = header(i);
                if (restore && (memcmp(base + i * stride, h.data(), sizeof(h)) ||
                    !valid_snapshot_payload(base+i*stride,snapshot_state(opt.enable_dspark))))
                    return status(5, "stale prefix");
                if (!restore && !opt.ram_kv_offload) {
                    memset(base + i * stride, 0, snapshot_state(opt.enable_dspark));
                    memcpy(base + i * stride, h.data(), sizeof(h));
                }
            }
            KvVariant key{o.namespace_epoch, o.cache_salt, {}, o.bundle_id, o.bundle_generation, 0, int(o.anchor_pos)};
            if (restore && !engine->has_ram_kv(key))
                return status(5, "evicted RAM KV bundle");
            if (paged && restore)
                stage_pages(o.slot_id, 0, o.pages, o.page_count);
            if (!engine->checkpoint(o.slot_id, key, restore, base, stride))
                return status(3, "RAM KV warehouse budget exceeded");
            if (restore) {
                if (paged)
                    commit_pages(o.pages, o.page_count);
                slot.position = o.anchor_pos;
            } else
                for (unsigned i = 0; i < tp; i++) {
                    auto h = header(i);
                    memcpy(base + i * stride, h.data(), sizeof(h));
                    seal_snapshot_payload(base+i*stride,snapshot_state(opt.enable_dspark));
                }
        }
        id = {HDLAB_ABI_VERSION, sizeof(id), g.generation, ++next_op, o.slot_generation, o.namespace_epoch};
        completion = record<CompletionC>();
        completion.id = id;
        completion.bundle_id = o.bundle_id;
        completion.bundle_generation = o.bundle_generation;
        completion.bytes_done = o.shm_bytes;
        completion.completed_rank_mask = (1u << topology.count) - 1u;
        completion.state = 1;
        completion.result = status();
        return status();
    }
    StatusC poll(const GroupC &g, const TransferIdC &id, CompletionC &result) override {
        if (!owns(g) || !id.op_id || memcmp(&id, &completion.id, sizeof(id)))
            return status(5);
        result = completion;
        completion = {};
        return status();
    }
    StatusC cancel(const GroupC &g, const TransferIdC &id) override {
        if (!owns(g) || !id.op_id || memcmp(&id, &completion.id, sizeof(id)))
            return status(5);
        if (completion.state != 1)
            completion = {};
        return status();
    }
    StatusC shutdown(const GroupC &g) override {
        if (!owns(g))
            return status(5);
        engine.reset();
        opt.green_lanes.clear();
        unmap();
        completion = {};
        group = {};
        sealed = false;
        slots = {};
        occupied.clear();
        leases.clear();
        generations.clear();
        caps.clear();
        weights.clear();
        reserve_replica = reserve_head = false;
        topology = {};
        layout = 0;
        return status();
    }
};
} // namespace
std::unique_ptr<abi::IBackendDriver> make_driver(std::string_view name, const abi::ManifestSpec *spec) {
    if (model_name(name) && spec && spec->moe_balance == "hybrid_hot")
        throw std::invalid_argument(hybrid_hot_error);
    if (!model_name(name) || (spec && !supported(*spec)))
        return {};
    return std::make_unique<Driver>(spec);
}
} // namespace hdlab::dsv41
