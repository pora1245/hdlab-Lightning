#pragma once
#include "dsv41_scratch.hpp"
#if HDLAB_DSV41_QUANT_FITQ20
#include "dsv41_fitq20.hpp"
#endif
#if HDLAB_ENABLE_QUANT_FITQ10
#include "dsv41_fitq_loader.hpp"
#endif
#include "dsv41_index.hpp"
#include "dsv41_tp_fused.cuh"
#include "comm/topology_probe.hpp"

namespace hdlab::dsv41 {
inline void cap_available_bytes(comm::ProbeTable &probe, uint64_t limit) {
    if (!limit) return;
    for (unsigned i = 0; i < probe.count; ++i) {
        auto &bytes = probe.devices[i].available_bytes;
        bytes = std::min(bytes, limit);
    }
}

// Query can be called many times during pool search. Read the checkpoint metadata
// once per group and retain both feasible attention placements.
struct RankWeightsPlan {
    uint64_t full{}, sharded{}, transient{};
    bool shardable{true};
    unsigned head_rows{}, head_a8{};
    uint64_t expert_bytes{};
    unsigned local_experts{}, hidden{};
    unsigned inter{2304};
    uint64_t lm_extra{}, lm_charged{};
};

inline std::vector<RankWeightsPlan> plan_weights(const Options &opt, std::span<const int> sms) {
    Config c(opt.checkpoint, opt.enable_dspark, opt.format);
    const bool host = ExecutionOptions::environment().host_embed;
    auto plan = PartitionPlan::select(sms, std::getenv("HDLAB_DSV41_ASYM_TP3"),
                                      c.vocab_size, c.moe_intermediate_size);
    auto ep = ExpertPartitionPlan::build(c.num_routed_experts, c.moe_intermediate_size, sms, opt.moe_balance);
    std::vector<RankWeightsPlan> result(sms.size());
    const uint64_t h = c.hidden_size, d = c.moe_intermediate_size;
    const auto heads = DynamicAttnScheduler::plan_step(1, sms, plan.tp, false);
    const auto maps = sizeof(int) * c.num_routed_experts;
    if (c.format == CheckpointFormat::Fitq20) {
#if HDLAB_DSV41_QUANT_FITQ20
        auto cp = inspect_fitq20_checkpoint(c.root, opt.enable_dspark);
        bool shardable = true;
        for (int r = 0; r < plan.tp; ++r)
            shardable &= fitq20_attention_slice_supported(cp, {heads.ranks[r].head_begin, heads.ranks[r].head_count});
        for (int r = 0; r < plan.tp; ++r) {
            plan.attn = {};
            auto full = plan_fitq20_rank_bytes(cp, ep, r, host, opt.enable_dspark, &plan);
            plan.attn = {heads.ranks[r].head_begin, heads.ranks[r].head_count};
            auto shard = shardable ? plan_fitq20_rank_bytes(cp, ep, r, host, opt.enable_dspark, &plan) : full;
            auto overhead = maps + (opt.enable_dspark ? (h + 256 + 128) * 4 : 0) +
                            sizeof(fitq20::Fitq20ExpertSlot) * (c.num_layers * full.local_experts +
                            (opt.enable_dspark ? 3 * plan.dspark_ep[r].rows : 0));
            result[r] = {full.device_bytes + overhead, shard.device_bytes + overhead,
                         std::max(full.repack_bytes, shard.repack_bytes), shardable};
            auto &w = result[r];
            w.local_experts = ep.ranks[r].size();
            w.inter = full.inter_width;
            const auto &head = cp.container.tensor("head.weight");
            if (plan.tp == 2 && head.kind == fitq20::Kind::Packed && head.code == fitq20::Code::fq6 &&
                head.rot_in > 1 && head.rot_out && !(plan.head[r].rows % head.rot_out) &&
                fitq20::resolve_a8_block_size(h, cp.container.a8_block_size) == 128 &&
                enabled_by_default("HDLAB_DSV41_REPLICATE_LM_HEAD")) {
                plan.replicate_lm_head = true;
                plan.attn = {};
                auto replicated = plan_fitq20_rank_bytes(cp, ep, r, host, opt.enable_dspark, &plan);
                plan.replicate_lm_head = false;
                if (replicated.device_bytes < full.device_bytes)
                    throw std::logic_error("invalid replicated head size");
                w.lm_extra = replicated.device_bytes - full.device_bytes;
                w.transient = std::max(w.transient, replicated.repack_bytes);
            }
            result[r].hidden = h;
            result[r].head_rows = plan.head[r].rows;
            if (cp.container.tensor("head.weight").kind != fitq20::Kind::Exact)
                result[r].head_a8 = fitq20::resolve_a8_block_size(h, cp.container.a8_block_size);
        }
        return result;
#else
        throw std::invalid_argument("FITQ 2.0 disabled");
#endif
    }
    // Marlin expands MXFP8 scales to one byte per output row per 32 inputs.
    auto mx8 = [](uint64_t n) { return n + n / 32; };
    auto mx4 = [](uint64_t n) { return n / 2 + n / 32; };
    auto attention = [&](uint64_t groups) {
        return mx8(groups * (4096 * 1280 + 1024 * h)) + groups * 1024 * 4096 * 257 / 256;
    };
#if HDLAB_ENABLE_QUANT_FITQ10
    std::vector<fitq10::Code> codes(c.num_layers);
    for (int l = 0; l < c.num_layers; ++l) {
        if (c.mx[l]) continue;
        auto key = "layers." + std::to_string(l) + ".ffn.experts.0.w1.trellis";
        safetensors::MappedShard file;
        std::unordered_map<std::string, safetensors::TensorView> tensors;
        std::string error;
        if (!file.open(c.root + "/" + checkpoint::file_for(c.files, key), tensors, {}, &error))
            throw std::runtime_error(error);
        codes[l] = tensors.at(key).shape.at(2) == 40 ? fitq10::Code::t2p5 : fitq10::Code::t3;
    }
#endif
    for (int r = 0; r < plan.tp; ++r) {
        unsigned width = 0;
        for (auto e : ep.ranks[r]) width = std::max(width, unsigned(e.width));
        uint64_t base = maps + 2 * h * (1 + plan.head[r].rows + (host ? 0 : plan.embed[r].rows));
        if (opt.enable_dspark)
            base += mx8(3*h*h) + 4*h + 512ull*(c.vocab_size + plan.head[r].rows) + 4*(h+256+128);
        for (int l = 0; l < c.num_layers + (opt.enable_dspark ? 3 : 0); ++l) {
            bool draft = l >= c.num_layers;
            uint64_t experts = draft ? 128 : c.num_routed_experts;
            base += 2 * (4 * (24 * 4 * h + 3 + 24) + 2 * h);
            base += mx8((1280 + 512) * h) + 2 * (1280 + 512) + 4 * c.num_heads;
            base += experts * (2*h + (draft ? 4 : 8)) + mx8(3*h*plan.shared[r].rows);
            if (draft) {
                base += attention(8) + mx4(3 * h * d) * plan.dspark_ep[r].rows;
                continue;
            }
            if (c.kv[l]) base += 2 * ((l == 20 ? 1 : 2) * 512 * h + 512 + 128*512 + 128);
            if (c.index[l]) base += mx8(4096 * 1280) + 2 * 32 * h;
            if (c.engram[l]) base += mx8(25600 * 6144) + 16 * h;
            if (c.mx[l]) base += mx4(3*h*width) * ep.ranks[r].size();
#if HDLAB_ENABLE_QUANT_FITQ10
            else {
                fitq10::Sm80Weight gate{{2 * width, unsigned(h), codes[l]}, 128, 128};
                fitq10::Sm80Weight down{{unsigned(h), width, fitq10::Code::t3}, 128, 128};
                base += (gate.bytes() + down.bytes() + sizeof(fitq10::ExpertDesc)) * ep.ranks[r].size();
            }
#endif
        }
        result[r] = {base + attention(8) * c.num_layers,
                     base + attention(heads.ranks[r].head_count / 8) * c.num_layers, 0, true, unsigned(plan.head[r].rows)};
        result[r].hidden = h;
        if (c.format == CheckpointFormat::Mxfp4Fp8 && ep.mode == MoeBalanceMode::SmWeightedEp) {
            result[r].expert_bytes = mx4(3 * h * d) * c.num_layers;
            result[r].local_experts = ep.ranks[r].size();
        }
    }
    return result;
}

inline std::vector<RankWeightsPlan> plan_weights(const Options &opt, std::span<const int> sms,
                                                 [[maybe_unused]] std::span<const ExternalModel> models) {
    auto weights = plan_weights(opt, sms);
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
    for (const auto &model : models) {
        const auto bytes = model.checkpoint.plan_vram_bytes();
        for (auto &w : weights) {
            w.full += bytes;
            w.sharded += bytes;
        }
    }
#endif
    return weights;
}

inline size_t ring_bytes(const Options &opt, unsigned hidden) {
    const auto ring = TpFusedRing::plan(opt.device_ids.size(), opt.rows, hidden);
    return ring.floats_per_rank() * sizeof(float) + ring.flags_per_rank() * sizeof(uint64_t)
         + ring.q8.storage_bytes(hidden, ring.tp_size)
         + sizeof(uint32_t) + ring.capacity * (2 * ring.stripes * sizeof(float) + sizeof(unsigned));
}

// Shared by the ABI pool search and standalone engine construction.
inline void plan_workspaces(const Options &opt, const comm::ProbeTable &topology, const ArenaConfigC &c,
                            std::span<const RankWeightsPlan> weights, [[maybe_unused]] std::span<const ExternalModel> external,
                            std::span<RankCapsC> caps, bool prob_draft) {
    comm::Layout transport{};
    if (!comm::plan_collective(opt.collective_config(), transport))
        throw std::invalid_argument("invalid collective plan");
    comm::Layout slice_transport{};
    if (opt.use_slices() && !comm::plan_collective(opt.slice_config(), slice_transport))
        throw std::invalid_argument("invalid slice plan");
    const auto execution = ExecutionOptions::environment();
    const auto host_stage = execution.host_embed ? opt.rows * (weights.front().hidden * sizeof(uint16_t) + 2 * sizeof(int)) : 0;
    Options priority = opt;
    priority.rows = opt.priority_rows();
    comm::Layout priority_collective{}, priority_slices{};
    if (opt.green_cfg.enabled &&
        (!comm::plan_collective(priority.collective_config(), priority_collective) ||
         (priority.use_slices() && !comm::plan_collective(priority.slice_config(), priority_slices))))
        throw std::invalid_argument("invalid priority collective plan");
    for (unsigned i = 0; i < topology.count; i++) {
        auto &r = caps[i];
        const auto &w = weights[i];
        auto arena = [&](const Options &lane) {
            int m = lane.rows;
            if (opt.format != CheckpointFormat::Fitq20)
                return uint64_t(512ull << 20) + (uint64_t(m) << 20) + uint64_t(lane.stripe_rows()) * 1024;
#if HDLAB_DSV41_QUANT_FITQ20
            const int local = w.local_experts ? w.local_experts : 384;
            const auto projection = RankScratch::projection_bytes(m, local, w.inter);
            const auto layout = RankScratch{}.bind(nullptr, lane, local, w.head_rows, projection,
                                                    RankScratch::shared_bytes(m), true);
            const size_t engram = std::max<size_t>(32ull << 20,
                fitq20::rht_workspace_bytes(m,6144,6144) + (16ull << 20));
            // The only per-lane allocations outside the slab (excluding
            // transport, page metadata, verification and sampler below).
            const size_t aux = 3 * sizeof(uint64_t) + 64 * sizeof(int) + sample_vocab / 8 +
                (121 + max_chunk_tokens / 512 * 40) * sizeof(uint64_t) + 2 * sizeof(uint32_t);
            return uint64_t(layout + engram + aux);
#else
            throw std::invalid_argument("FITQ 2.0 disabled in this build");
#endif
        };
        r.F = arena(opt) + transport.bytes + 4ull * 64 * (384 + 68);
        if (opt.enable_dspark && opt.format == CheckpointFormat::Fitq20)
            r.F += 12 + 4ull * opt.slots * w.head_rows + opt.head_rows() * (2ull * w.hidden + 4);
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
        const auto head = opt.replicate_lm_head ? sample_vocab : w.head_rows;
        if (std::any_of(external.begin(), external.end(), [](auto &m) { return m.checkpoint.config().sparse_mla; }))
            r.F += 3ull * 512 * sizeof(int) * (opt.rows + opt.slots +
                                               (opt.green_cfg.enabled ? priority.rows : 0));
        for (auto &model : external) {
            auto &cp = model.checkpoint;
            auto &cfg = cp.config();
            unsigned k = std::min<unsigned>(opt.draft_proposal_max_k, cfg.max_block_k);
            unsigned batch = opt.external_batch();
            if (cfg.sparse_mla) r.F += batch * sizeof(ExtMlaContext);
            r.F += cp.planned_workspace(batch, k, head, weights[i].head_a8)
                 + 2ull * (opt.rows + opt.slots) * cfg.tap_width()
                 + batch * (k * (2ull * cfg.draft_hidden_size + sizeof(ExtDraftStep)) + sizeof(unsigned));
        }
#endif
        r.F += opt.rows + 2 * 4096 * sizeof(unsigned) * (1 + opt.green_cfg.enabled);
        if (opt.use_fused_ring(topology.host_mailbox_fallback)) {
            r.F += ring_bytes(opt, weights[i].hidden);
        }
        if (opt.external() && opt.relax.fuzzy_js_max > 0)
            r.F += opt.slots * opt.draft_proposal_max_k * sizeof(DraftProposal);
        if (opt.routing.sere_threshold > 0) r.F += 40ull * 384 * sere_neighbors * (sizeof(int) + sizeof(float));
        r.F += opt.metadata_delta() + slice_transport.bytes;
        r.pinned_bytes = host_stage + opt.bounce_bytes() + (opt.batch_comp ? opt.comp_stage_bytes() : 0);
        if (topology.host_mailbox_fallback)
            r.pinned_bytes += comm::host_mailbox_size(transport);
        if (opt.green_cfg.enabled) {
            // Independent projection, routing, Engram and attention workspaces.
            // Count the lane's transport and staging, never its borrowed KV,
            // weights, committed taps, slot rings, or master page tables.
            const auto m = uint64_t(priority.rows);
            const auto ring = opt.use_fused_ring(topology.host_mailbox_fallback)
                ? ring_bytes(priority, w.hidden) : 0;
            const auto metadata = (4 * batch_rows + priority.batch_table_entries()) * sizeof(int)
                 + (priority.batch_comp ? priority.comp_stage_bytes() : 0) + m;
            r.F += execution_bytes(arena(priority), priority_collective.bytes, priority_slices.bytes,
                                   ring, metadata);
            if (opt.enable_dspark && opt.format == CheckpointFormat::Fitq20)
                r.F += 12 + 4ull * opt.slots * w.head_rows + priority.head_rows() * (2ull * w.hidden + 4);
            if (opt.target_verify)
                r.F += 4ull * priority.head_rows() * (2 * 512 * sizeof(float) + 640 * sizeof(BFloat) + 2 * sizeof(int));
            r.pinned_bytes += (execution.host_embed ? m * (weights[i].hidden * sizeof(uint16_t) + 2 * sizeof(int)) : 0)
                            + (priority.batch_comp ? priority.comp_stage_bytes() : 0);
            if (topology.host_mailbox_fallback)
                r.pinned_bytes += comm::host_mailbox_size(priority_collective);
            if (opt.enable_dspark && prob_draft)
                r.F += sizeof(DraftControls) + opt.slots * topology.count * 16 * sizeof(DraftTopK);
            if (!i || opt.replicate_lm_head) {
                r.F += sampler_bytes(opt.slots, priority.history_capacity()) - (i ? sizeof(SampleWorkspace) : 0);
                r.pinned_bytes += sizeof(SampleStaging) + priority.history_capacity() * sizeof(unsigned)
                                + (topology.host_mailbox_fallback ? sizeof(SampleWorkspace::logits) : 0);
            }
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
            for (auto &model : external) {
                auto &cp = model.checkpoint;
                auto &cfg = cp.config();
                unsigned k = std::min<unsigned>(priority.draft_proposal_max_k, cfg.max_block_k);
                unsigned batch = priority.external_batch();
                if (cfg.sparse_mla) r.F += batch * sizeof(ExtMlaContext);
                r.F += cp.planned_workspace(batch, k, head, weights[i].head_a8)
                     + 2ull * m * cfg.tap_width()
                     + batch * (k * (2ull * cfg.draft_hidden_size + sizeof(ExtDraftStep)) + sizeof(unsigned));
            }
#endif
        }
        if (opt.enable_dspark && prob_draft)
            r.F += draft_bytes(opt.slots, topology.count, opt.draft_proposal_max_k);
        if (!i || opt.replicate_lm_head) {
            const size_t hist_cap = opt.history_capacity();
            r.F += sampler_bytes(opt.slots, hist_cap) - (i ? sizeof(SampleWorkspace) : 0);
            auto sampler_stage = sizeof(SampleStaging) + hist_cap * sizeof(unsigned);
            r.pinned_bytes += sampler_stage;
        }
        r.S_slot = (opt.enable_dspark ? 43 : 40) * 192 * 584 + 4 * 4096;
        r.S_slot = (r.S_slot + 255) & ~255ull;
        r.S = r.S_slot * (uint64_t(opt.slots) + std::min(c.n_verify_cap, c.n_active));
        if (opt.expert_diagnostics && opt.format == CheckpointFormat::Fitq20)
            r.F += 40 * sizeof(unsigned) * (1 + opt.green_cfg.enabled);
        r.G = (opt.replicate_lm_head || (opt.green_cfg.enabled && opt.format == CheckpointFormat::Fitq20))
            ? std::max<uint64_t>(c.guard_bytes, 512ull << 20) : c.guard_bytes;
        r.P = snapshot_page * c.pages;
        r.usable_bytes = topology.devices[i].available_bytes;
        if (opt.target_verify) {
            r.F += 4ull * opt.head_rows() * (2 * 512 * sizeof(float) + 640 * sizeof(BFloat) + 2 * sizeof(int));
        }
        if (topology.host_mailbox_fallback && !i) {
            r.pinned_bytes += sizeof(SampleWorkspace::logits);
        }
    }
}

inline uint64_t minimum_kv(const Options &opt, const RankCapsC &rank) {
    // On the zero-page probe allow 4K per resident slot, including the
    // resident KV payload. No full-context RoPE or dense KV charge.
    if (rank.P) return rank.P;
    const int tokens = opt.slots * 4096;
    return uint64_t(tokens) * 1130;
}

inline bool bound_experts(Options &opt, std::span<const int> sms, std::span<const RankCapsC> caps,
                          std::span<RankWeightsPlan> weights, bool full) {
    opt.expert_counts.clear();
    if (!weights.front().expert_bytes) return true;
    std::vector<int> ceilings;
    int experts = 0;
    for (size_t i = 0; i < sms.size(); ++i) {
        const auto &w = weights[i];
        const auto &r = caps[i];
        experts += w.local_experts;
        const auto base = (full ? w.full : w.sharded) - w.expert_bytes * w.local_experts;
        const auto fixed = base + r.F + r.S + w.transient + minimum_kv(opt, r);
        const auto budget = r.usable_bytes - std::min(r.G, r.usable_bytes);
        ceilings.push_back(int(std::min<uint64_t>(384, (budget - std::min(fixed, budget)) / w.expert_bytes)));
    }
    // A sizing query must still report the over-budget peaks for an
    // impossible pool so the planner can shrink it and retry.
    const bool feasible = std::all_of(ceilings.begin(), ceilings.end(), [](int n) { return n > 0; }) &&
                          std::accumulate(ceilings.begin(), ceilings.end(), 0) >= experts;
    // The zero-page probe sets the search upper bound from the tightest
    // rank. Do not spend that rank's future KV budget on extra experts.
    if (!caps.front().P || !feasible)
        ceilings.assign(sms.size(), (experts + sms.size() - 1) / sms.size());
    auto ep = ExpertPartitionPlan::build_bounded(experts, 2304, sms, opt.moe_balance, ceilings);
    for (size_t i = 0; i < sms.size(); ++i) {
        auto &w = weights[i];
        const auto n = ep.ranks[i].size();
        opt.expert_counts.push_back(int(n));
        w.full = w.full - w.expert_bytes * w.local_experts + w.expert_bytes * n;
        w.sharded = w.sharded - w.expert_bytes * w.local_experts + w.expert_bytes * n;
        w.local_experts = n;
    }
    return feasible;
}

// Resolve the layout once, using the same weights and workspace estimates
// for standalone loading and each ABI pool-size trial.
inline bool resolve_placement(Options &opt, std::span<const int> sms, std::span<const RankCapsC> caps,
                              std::span<RankWeightsPlan> placed) {
    // Each trial subtracts the current expert payload from both totals
    // before assigning experts, so the fallback starts with the same base.
    auto fits = [&](bool full) {
        if (!bound_experts(opt, sms, caps, placed, full)) return false;
        for (size_t i = 0; i < sms.size(); ++i) {
            const auto &r = caps[i];
            const auto &w = placed[i];
            const auto decision = AttnReplicationPlanner::decide(sms.size(), r.usable_bytes, w.sharded,
                r.F + r.S + r.G + w.transient, minimum_kv(opt, r), full ? w.full - w.sharded : 0);
            if (!decision.fits || (full && !decision.replicated)) return false;
        }
        return true;
    };
    const bool want_full = sms.size() > 1 && opt.attn_mode != AttnModePolicy::Tp;
    opt.replicate_full_attn = want_full && fits(true);
    opt.shard_attn_weights = sms.size() > 1 && !opt.replicate_full_attn && placed.front().shardable;
    opt.placement_resolved = opt.replicate_full_attn ||
        ((!want_full || opt.attn_mode != AttnModePolicy::Dp) && fits(false));
    return opt.placement_resolved;
}
// Use identical placement decisions for the ABI and standalone engines.
// Pin a successful zero-page replica throughout the coordinator's search.
inline bool plan_placement(Options &opt, const comm::ProbeTable &topology, const ArenaConfigC &c,
                           std::span<const int> sms, std::span<RankWeightsPlan> weights,
                           std::span<const ExternalModel> external, std::span<RankCapsC> caps,
                           bool prob_draft, bool reserve_head = false) {
    // Repeated probes may reuse placed weights. Replace the previous charge
    // instead of adding the same head again, including on a failed trial.
    auto trial = [&](bool replicate) {
        opt.replicate_lm_head = replicate;
        opt.rank_budget.fill(0);
        for (auto &w : weights) {
            const uint64_t charge = replicate ? w.lm_extra : 0;
            w.full = w.full - w.lm_charged + charge;
            w.sharded = w.sharded - w.lm_charged + charge;
            w.lm_charged = charge;
        }
        plan_workspaces(opt, topology, c, weights, external, caps, prob_draft);
        const bool placed = resolve_placement(opt, sms, caps, weights);
        bool fits = placed;
        for (unsigned i = 0; i < topology.count; ++i) {
            auto &r = caps[i];
            const auto &w = weights[i];
            r.W = opt.replicate_full_attn || !w.shardable ? w.full : w.sharded;
            r.serve_peak_bytes = r.W + r.F + r.S + r.P;
            r.init_peak_bytes = r.serve_peak_bytes + w.transient;
            if (replicate && (r.G > r.usable_bytes || r.init_peak_bytes > r.usable_bytes - r.G))
                fits = false;
            opt.rank_budget[i] = r.serve_peak_bytes;
        }
        opt.placement_resolved = fits;
        return fits;
    };
    const bool supported = !weights.empty() && std::all_of(weights.begin(), weights.end(),
        [](const auto &w) { return w.lm_extra != 0; });
    if (supported && trial(true)) return true;
    if (reserve_head) return false;
    return trial(false);
}
} // namespace hdlab::dsv41
