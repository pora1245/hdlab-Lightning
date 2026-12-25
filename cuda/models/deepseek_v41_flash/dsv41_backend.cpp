#include "dsv41_driver.hpp"
#include "dsv41_ops.hpp"
#include "abi/manifest.hpp"
#include "comm/topology_probe.hpp"
#include <algorithm>
#include <filesystem>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <limits>
namespace hdlab::dsv41 {
namespace {
using abi::record;
using abi::status;
bool supported(const abi::ManifestSpec &spec) {
    return model_name(spec.model) && (spec.quant.empty() || spec.quant == "fitq_hybrid") &&
           !spec.vision_enabled &&
           (spec.drafter_mode == "off" || spec.drafter_mode == "native-dspark" ||
            spec.drafter_mode == "dspark" || spec.drafter_mode == "block-tap") &&
           spec.draft_max_active <= 16 && spec.confidence_threshold >= 0 && spec.confidence_threshold <= 1 &&
           !spec.validate_sm80().code;
}

class Driver final : public abi::IBackendDriver {
    GroupC group{};
    Options opt;
    comm::ProbeTable topology{};
    ArenaConfigC config{};
    RankCapsC caps[3]{};
    std::unique_ptr<Engine> engine;
    uint64_t layout{};
    bool sealed{};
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
    };
    std::array<Slot, resident_slots> slots{};
    bool owns(const GroupC &g) const {
        return group.id && g.id == group.id && g.generation == group.generation;
    }
    void configure(const abi::ManifestSpec &spec) {
        opt.checkpoint = spec.checkpoint_dir;
        opt.enable_dspark = spec.drafter_mode != "off";
        opt.confidence_threshold = spec.confidence_threshold;
        opt.draft_max_active = spec.draft_max_active;
        if (const char *env = std::getenv("HDLAB_DRAFT_MAX_ACTIVE"); opt.enable_dspark && env) {
            auto end = env + std::strlen(env);
            auto parsed = std::from_chars(env, end, opt.draft_max_active);
            if (parsed.ec != std::errc{} || parsed.ptr != end || opt.draft_max_active < 0 ||
                opt.draft_max_active > 16)
                throw std::invalid_argument("invalid HDLAB_DRAFT_MAX_ACTIVE");
        }
        if (spec.dspark_skip_multi_ingest)
            opt.draft_max_active = std::min(1, opt.draft_max_active);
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
        if (group.id || !o.generation || o.device_count != 3 || !o.device_ids ||
            (o.required_features & ~16ull))
            return status(2, "TP3 text only");
        for (int i = 0; i < 3; i++)
            if (o.device_ids[i] != i)
                return status(1, "expected logical devices 0,1,2");
        if (opt.checkpoint.empty()) {
            abi::ManifestSpec spec;
            auto rc = abi::detail::read_manifest(o, spec);
            if (rc.code)
                return rc;
            if (!supported(spec))
                return status(2);
            configure(spec);
        }
        if (comm::probe_cuda({o.device_ids, 3}, topology) != comm::ProbeStatus::Ok ||
            !comm::export_probe(topology, p))
            return status(2, "TP3 probe failed");
        p.feature_bits = opt.enable_dspark ? 16 : 0;
        if (o.required_features & ~p.feature_bits)
            return status(2);
        if (o.bundle_bytes) {
            auto fd = abi::handles::duplicate(o.bundle_fd, o.bundle_bytes);
            if (!abi::handles::valid(fd))
                return status(1, "invalid bundle file");
            mapping = static_cast<uint8_t *>(abi::handles::map_shared(fd, o.bundle_bytes));
            abi::handles::close_file(fd);
            if (!mapping)
                return status(7, "bundle mmap");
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
        if (!out.ranks || out.rank_capacity < 3 || !c.n_active || c.n_active > 16 || c.n_pm > 1 || c.vision ||
            (c.draft_mask && (c.draft_mask != 8 || !opt.enable_dspark || c.max_k > 5)) || c.table_mode > 2 ||
            c.row_cache_bytes > (1ull << 39) || c.graph_count || !c.chunk_tokens || c.chunk_tokens > 3072 ||
            c.pages > 4096)
            return status(2, "unsupported TP3 text arena");
        const int context = c.pages ? int(c.pages * 64) : max_position;
        if (c.chunk_tokens > unsigned(context) ||
            (c.table_mode && c.row_cache_bytes && c.row_cache_bytes < 264))
            return status(1);
        opt.context = context;
        constexpr const char *modes[]{"ram", "hybrid", "nvme-cache"};
        if (!table_mode.empty() && table_mode != modes[c.table_mode])
            return status(1, "table mode mismatch");
        opt.slots = c.n_active + c.n_pm;
        opt.rows = std::max(int(c.chunk_tokens), opt.slots * (opt.enable_dspark ? 6 : 1));
        if (context < opt.rows || (opt.slots > 1 && context < 128 * opt.slots))
            return status(1);
        opt.mode = TableMode(c.table_mode);
        opt.cache = c.row_cache_bytes ? c.row_cache_bytes : 2ull << 30;
        config = c;
        out.generation = g.generation;
        out.layout_id = ++layout;
        out.rank_count = 3;
        out.feature_bits = opt.enable_dspark ? 16 : 0;
        out.vocab = 129280;
        out.context_tokens = opt.slots == 1 ? context : context / (128 * opt.slots) * 128;
        out.resident_table_bytes = 264ull * (opt.mode == TableMode::Ram      ? 768022850
                                             : opt.mode == TableMode::Hybrid ? 384006168
                                                                             : 0);
        out.cache_tables =
            opt.mode == TableMode::Ram ? 0 : opt.cache * (opt.mode == TableMode::Hybrid ? 1 : 2);
        out.host_fixed_bytes = out.resident_table_bytes + out.cache_tables;
        for (unsigned i = 0; i < 3; i++) {
            auto &r = caps[i];
            r = record<RankCapsC>();
            r.rank = i;
            r.page_tokens = 64;
            r.page_count = c.pages;
            out.bundle_state_bytes[i] = snapshot_state(opt.enable_dspark);
            out.bundle_page_bytes[i] = snapshot_page;
            out.bundle_align[i] = 128;
            r.kv_bytes_per_token = 1130;
            r.page_bytes = (64 * r.kv_bytes_per_token + 255) & ~255ull;
            r.arena_align = r.state_align = r.page_align = 256;
            r.io_align = 4096;
            // Conservative allocation bounds include driver and launch workspaces.
            r.W = (opt.enable_dspark ? 75ull : 72ull) << 30;
            r.F = (512ull << 20) + uint64_t(opt.rows) * (1ull << 20) + uint64_t(opt.context) * 1536;
            r.S_slot = (opt.enable_dspark ? 43 : 40) * 192 * 584 + 4 * 4096;
            r.S_slot = (r.S_slot + 255) & ~255ull;
            r.S = r.S_slot * (uint64_t(opt.slots) + c.n_transit + std::min(c.n_verify_cap, c.n_active));
            r.G = c.guard_bytes;
            r.P = r.page_bytes * r.page_count;
            r.init_peak_bytes = r.serve_peak_bytes = r.W + r.F + r.S + r.P;
            r.usable_bytes = topology.devices[i].available_bytes;
            out.ranks[i] = r;
        }
        return status();
    }
    StatusC init(const GroupC &g, const ArenaConfigC &c, uint64_t id, ArenaLayoutC &out) override {
        if (!owns(g) || engine || !id || layout != id || memcmp(&config, &c, sizeof(c)) || !out.ranks ||
            out.rank_capacity < 3)
            return status(5);
        if (timetable::sink) {
            auto enabled = [](const char *key) {
                const char *value = std::getenv(key);
                return value && !std::strcmp(value, "1");
            };
            opt.timetable_events = !enabled("HDLAB_TIMETABLE_CUPTI");
            opt.timetable_detail = opt.timetable_events && enabled("HDLAB_TIMETABLE_DETAIL");
        }
        engine = std::make_unique<Engine>(opt);
        return stats(g, out);
    }
    StatusC stats(const GroupC &g, ArenaLayoutC &out) override {
        if (!owns(g) || !engine || !out.ranks || out.rank_capacity < 3)
            return status(5);
        out.generation = g.generation;
        out.layout_id = layout;
        out.collective_seq = engine->sequence();
        out.sealed = sealed;
        out.rank_count = 3;
        std::copy_n(caps, 3, out.ranks);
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
        if (!p.num_slots || p.num_slots > unsigned(opt.slots) || !p.slots || p.step_kind > 4 ||
            p.num_copies || p.num_vision_spans || (p.num_grammar_masks && !p.grammar_masks) ||
            p.tap_enabled || r.capacity < p.num_slots || !r.results ||
            ((proposal || verify) && (!opt.enable_dspark || p.draft_strategy != 8)) ||
            p.num_rows != p.input_tokens_len || p.num_rows > unsigned(opt.rows) ||
            (control ? p.num_rows != 0 : (!p.input_token_ids || !p.rows)))
            return status(2);
        auto next = slots;
        bool seen[resident_slots]{}, emit[resident_slots]{};
        unsigned cursor = 0, needed = 0;
        std::vector<Request> requests;
        int limit = opt.slots == 1 ? opt.context : opt.context / (128 * opt.slots) * 128;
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
            if ((proposal || verify) && (d.role || d.draft_k > config.max_k))
                return status(1);
            if (slot.seeded != slot.position || !d.row_count ||
                ((proposal || p.step_kind == 2) && d.row_count != 1) ||
                (verify && (d.verify_kind != 1 || d.draft_k > 5 || d.row_count != 1 + d.draft_k)) ||
                slot.position + d.row_count > unsigned(limit))
                return status(1);
            for (unsigned j = 0; j < d.row_count; j++) {
                auto index = cursor + j;
                auto &row = p.rows[index];
                if (!abi::header(&row) || row.position != slot.position + j || row.slot_index != i ||
                    row.token_index != index || row.write_mask != 1 || row.sample > 1 || row.reserved ||
                    row.slot_generation != slot.generation || row.cache_salt != slot.salt ||
                    unsigned(p.input_token_ids[index]) >= 129280)
                    return status(1);
                if (verify) {
                    if (!row.sample || row.stop_after || row.parent_row != (j ? index - 1 : HDLAB_NONE) ||
                        !p.verify_words || row.verify_word_count != 1 ||
                        row.verify_word_start >= p.verify_words_len ||
                        p.verify_words[row.verify_word_start] != (2u << j) - 1)
                        return status(1);
                } else if (row.sample && j + 1 < d.row_count)
                    return status(1);
            }
            auto &last = p.rows[cursor + d.row_count - 1];
            emit[i] = proposal || (last.sample && !last.stop_after);
            auto &a = d.sampler;
            if (!proposal && emit[i] &&
                (!std::isfinite(a.temperature) || a.temperature < 0 ||
                 (a.temperature > 0 && (!(a.top_p > 0 && a.top_p <= 1) ||
                                        a.rng_offset > UINT64_MAX - (verify ? d.row_count : 1))) ||
                 a.logprobs_requested || a.logprobs_k || a.min_p || a.frequency_penalty ||
                 a.presence_penalty || a.repetition_penalty != 1))
                return status(2);
            if (emit[i])
                needed += proposal ? std::min(d.draft_k, 5u) : verify ? d.row_count : 1;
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
            requests.push_back({int(d.slot_id),
                                {p.input_token_ids + cursor, d.row_count},
                                {emit[i] && !proposal ? a.temperature : 0.f, a.top_p, a.top_k,
                                 a.rng_seed + a.rng_offset, mask},
                                !proposal && !verify && !slot.position});
            cursor += d.row_count;
        }
        if (cursor != p.num_rows || needed > r.token_capacity || (needed && !r.tokens))
            return status(1);
        std::vector<Output> outputs(p.num_slots);
        meta.end();
        if (!control)
            outputs = engine->step(proposal           ? Phase::Propose
                                   : verify           ? Phase::Verify
                                   : p.step_kind == 1 ? Phase::Prefill
                                                      : Phase::Target,
                                   requests, false, opt.timetable_detail);
        timetable::Span commit("drv_post_commit");
        r.num_tokens = 0;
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
                t.source_row = d.row_start + (verify ? j : d.row_count - 1);
                t.flags = proposal ? 4 : j < s.accepted_count ? 1 : 2;
                if (proposal)
                    t.logprob = std::log(std::max(out.confidence[j], std::numeric_limits<float>::min()));
                else if (d.sampler.temperature > 0)
                    ++s.next_rng_offset;
                t.rng_offset = s.next_rng_offset;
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
        r.num_topk = 0;
        return status();
    }
    StatusC enqueue(const GroupC &g, const OffloadC &o, TransferIdC &id) override {
        if (!owns(g) || !sealed || !abi::header(&o) || o.layout_id != layout)
            return status(5);
        if (completion.id.op_id)
            return status(4);
        if (!mapping || o.direction > 1 || !o.bundle_id || !o.bundle_generation || !o.anchor_pos ||
            o.anchor_pos > uint64_t(opt.slots == 1 ? opt.context : opt.context / (128 * opt.slots) * 128) ||
            o.slot_id >= unsigned(opt.slots) || !o.pages || o.page_count != (o.anchor_pos + 63) / 64)
            return status(1);
        auto &slot = slots[o.slot_id];
        bool restore = o.direction == 1;
        if (!slot.live || slot.generation != o.slot_generation ||
            slot.state_generation != o.state_generation || slot.state_id != o.state_slot_id ||
            slot.salt != o.cache_salt || slot.epoch != o.namespace_epoch ||
            slot.position != (restore ? 0 : o.anchor_pos) || slot.seeded != slot.position)
            return status(5);
        const auto stride = snapshot_state(opt.enable_dspark) + snapshot_page * o.page_count;
        if (o.shm_offset % 128 || o.shm_offset > extent || o.shm_bytes != 3 * stride ||
            o.shm_bytes > extent - o.shm_offset)
            return status(1, "bad prefix extent");
        // Page IDs are coordinator leases. Physical KV storage is partitioned by slot.
        std::array<bool, 4096> seen{};
        for (unsigned j = 0; j < o.page_count; j++) {
            auto &page = o.pages[j];
            if (!abi::header(&page) || page.id >= config.pages || seen[page.id])
                return status(1);
            seen[page.id] = true;
        }
        auto *base = mapping + o.shm_offset;
        auto header = [&](unsigned rank) {
            return std::array<uint64_t, 10>{0x4453563431500001ull,
                                            layout,
                                            rank,
                                            o.anchor_pos,
                                            o.bundle_id,
                                            o.bundle_generation,
                                            o.cache_salt,
                                            o.namespace_epoch,
                                            stride,
                                            opt.enable_dspark};
        };
        for (unsigned i = 0; i < 3; i++) {
            auto h = header(i);
            if (restore && memcmp(base + i * stride, h.data(), sizeof(h)))
                return status(5, "stale prefix");
            if (!restore)
                memset(base + i * stride, 0, snapshot_state(opt.enable_dspark));
        }
        engine->checkpoint(o.slot_id, o.anchor_pos, restore, base, stride);
        if (restore)
            slot.position = o.anchor_pos;
        else
            for (unsigned i = 0; i < 3; i++) {
                auto h = header(i);
                memcpy(base + i * stride, h.data(), sizeof(h));
            }
        id = {HDLAB_ABI_VERSION, sizeof(id), g.generation, ++next_op, o.slot_generation, o.namespace_epoch};
        completion = record<CompletionC>();
        completion.id = id;
        completion.bundle_id = o.bundle_id;
        completion.bundle_generation = o.bundle_generation;
        completion.bytes_done = o.shm_bytes;
        completion.completed_rank_mask = 7;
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
        CompletionC done{};
        return poll(g, id, done);
    }
    StatusC shutdown(const GroupC &g) override {
        if (!owns(g))
            return status(5);
        engine.reset();
        unmap();
        completion = {};
        group = {};
        sealed = false;
        slots = {};
        layout = 0;
        return status();
    }
};
} // namespace
std::unique_ptr<abi::IBackendDriver> make_driver(std::string_view name, const abi::ManifestSpec *spec) {
    if (!model_name(name) || (spec && !supported(*spec)))
        return {};
    return std::make_unique<Driver>(spec);
}
} // namespace hdlab::dsv41
