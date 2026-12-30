#include "dsv41_fitq_fixture.hpp"
#include "models/registry.hpp"
#include <cstdio>
#include <fstream>
#include "models/deepseek_v41_flash/dsv41_weight_plan.hpp"
#include "comm/topology_probe.hpp"
#include <cassert>
#include <barrier>
#include <stdexcept>
#include <algorithm>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include "abi/manifest.hpp"

// Exercise the actual ABI state machine using deterministic host-only engine outputs.
namespace hdlab::dsv41 {
static bool expect_stochastic, reject_step;
static MasterPageTable bindings;
static std::vector<int> device_pages;
// Synthetic handles exercise the retained-lane path without a CUDA driver.
static struct HostGreenDriver final : GreenContextLane::Driver {
    bool available{};
    unsigned live_contexts{};
    bool partition(const GreenContextRankSplit&, void*& priority, void*& worker) override {
        if (!available) return false;
        live_contexts += 2;
        priority = new int;
        worker = new int;
        return true;
    }
    void* stream(int, void*, int) override { return new int; }
    void destroy_stream(void* handle) override { delete static_cast<int*>(handle); }
    void destroy_context(void* handle) override { --live_contexts; delete static_cast<int*>(handle); }
} green_driver;
static Options opened;
static Engine* active_engine;
static unsigned checkpoint_transfers;
struct Engine::State {
    uint64_t seq{};
    bool failed{};
    std::vector<uint8_t> staging;
};
Engine::Engine(Options opt) : state(std::make_unique<State>()), catalogs(make_catalogs(opt)) {
    active_engine = this;
    checkpoint_transfers = 0;
    opened = opt;
    assert(bindings.configure(opt.slots, opt.logical_pages(), opt.pool_pages));
    device_pages.resize(bindings.entries());
    assert(bindings.initialize_device(device_pages.data(), [](int *dst, int byte, size_t size) {
        std::memset(dst, byte, size);
        return true;
    }));
}
Engine::~Engine() { active_engine = nullptr; }
void Engine::prepare_green(Options &opt, const std::vector<int> &sms) {
    opt.green_probed = true;
    auto plan = opt.worker_plan(sms);
    for (auto &split : plan.ranks) {
        auto lane = std::make_shared<GreenContextLane>();
        if (!lane->init(split, &green_driver) || !lane->active()) {
            opt.green_lanes.clear();
            return;
        }
        opt.green_lanes.push_back(std::move(lane));
    }
}
bool Engine::green_ctx_active() const {
    return !opened.green_lanes.empty() && opened.green_lanes.size() == opened.device_ids.size();
}
void Engine::bind_pages(int slot, int first, std::span<const int> ids) {
    assert(bindings.replace(slot, first, ids, opened.pool_pages));
}
void Engine::seed(int slot, std::span<const int> ids) {
    assert(slot == 1 && ids.size() == 3);
}
void Engine::vram_checkpoint(int slot, int length, bool restore, uint8_t *image,
                             std::span<const PageRefC> pages, int src, int dst,
                             std::span<const uint64_t> header) {
    static std::vector<uint64_t> device;
    assert(slot == 31 && length == 65 && (restore ? src == 7 && dst == 8 : src == 6 && dst == 7));
    if (image) {
        assert(pages.empty());
        if (restore) assert(!std::memcmp(image, header.data(), header.size_bytes()));
        else std::memcpy(image, header.data(), header.size_bytes());
    } else {
        assert(!pages.empty());
        if (restore) assert(std::equal(header.begin(), header.end(), device.begin(), device.end()));
        else device.assign(header.begin(), header.end());
    }
}
// Only replace the device side. Engine::checkpoint and window selection
// run the same admission and retrieval code as the CUDA driver.
void Engine::transfer_checkpoint(int slot, KvVariant key, bool restore, uint8_t *base, size_t stride) {
    assert(!state->failed);
    state->failed = true;
    ++checkpoint_transfers;
    if (!catalogs.empty()) {
        assert(slot == 31 && key.tokens == 65 && !restore);
        state->staging.resize(snapshot_page);
        std::vector<uint8_t> pages(2 * snapshot_page);
        void* sources[]{pages.data(), pages.data() + snapshot_page};
        auto* index = pages.data() + snapshot_page - 64 * index_stride;
        index[40 * index_payload] = 7; // peak at token 40, spanning both pages
        index[64 * index_payload + 40 * 4] = 127;
        auto copy = +[](void*, RamKvWarehouse::Direction, void* dst, const void* src, size_t n) {
            std::memcpy(dst, src, n);
            return true;
        };
        for (size_t rank = 0; rank < catalogs.size(); ++rank) {
            key.rank = int(rank);
            // Pin bundle 1 only on the last rank to catch partial multi-rank admission.
            bool protect = key.bundle_id == 1 && rank + 1 == catalogs.size();
            assert(catalogs[rank].park(key, uintptr_t(base), catalogs.size() * stride, sources,
                                       state->staging, copy, nullptr, nullptr, protect));
            assert(!catalogs[rank].find(key)->index_ready());
        }
        state->failed = false;
        return;
    }
    assert(slot == 1 && key.tokens == 3);
    for (int i = 0; i < 3; i++) {
        auto *payload = base + i * stride + snapshot_header;
        if (restore)
            assert(*payload == i + 1);
        else
            *payload = i + 1;
    }
    state->failed = false;
}
void Engine::mount_ram_kv_window(std::span<const KvVariant> parts, int slot, const RamWindow& window) {
    assert(!state->failed && slot == 0 && parts.size() == 1);
    assert((window.logical_pages == std::vector<int>{0, 1}));
    std::vector<uint8_t> out(2 * snapshot_page);
    void* dest[]{out.data(), out.data() + snapshot_page};
    auto key = parts.front();
    for (size_t rank = 0; rank < catalogs.size(); ++rank) {
        key.rank = int(rank);
        auto* pages = catalogs[rank].find(key);
        assert(pages && pages->index_ready() == (key.rank == parts.front().rank));
        assert(pages->mount(key, window.logical_pages, dest));
        assert(out[snapshot_page - 64 * index_stride + 40 * index_payload] == 7);
    }
}
uint64_t Engine::sequence() const {
    return state->seq;
}
std::vector<Output> Engine::step(Phase phase, std::span<const Request> requests, bool, bool) {
    assert(!state->failed && requests.size() == 1);
    auto &req = requests.front();
    if (req.slot == 31) {
        if (phase == Phase::Verify && req.input.size() == 64)
            assert(req.priority && opened.target_verify && !opened.enable_dspark);
        ++state->seq;
        Output out;
        if (phase == Phase::Verify) {
            out.matched = req.input.size() - 1;
            out.tokens.resize(req.input.size(), 1);
        }
        return {out};
    }
    assert(req.slot == 1);
    assert(req.priority == (opened.slots == 2));
    assert(bindings.upload(1, [](int *dst, const int *src, size_t size) {
        std::memcpy(dst, src, size);
        return true;
    }));
    if (reject_step) {
        assert(bindings.device[1][0] == 39);
        throw std::invalid_argument("injected step rejection");
    }
    ++state->seq;
    Output out;
    if (req.sampling.slot_generation == 3) {
        if (phase == Phase::Verify) {
            assert(bindings.device[1][0] == 9 && bindings.device[1][1] == 2 && bindings.device[1][2] == 51);
            out.tokens = {4, 6};
            out.matched = 1;
        } else
            out.tokens = {3};
        return {out};
    }
    if (phase == Phase::Propose) {
        const auto &draw = req.sampling;
        assert(draw.slot_generation == 2 && draw.proposal_generation == 1);
        assert(should_bind_proposal(enabled_by_default("HDLAB_DSV41_PROB_DRAFT"), draw, 2) ==
               expect_stochastic);
        if (expect_stochastic) {
            assert(draw.temperature == .8f && draw.top_p == .95f && draw.top_k == 9);
            assert(draw.seed == 100 && draw.offset == 41 && draw.draft_limit == 2);
            assert(draw.stops.size() == 1 && draw.stops.front() == 7);
        } else {
            assert(draw.temperature == 0.f && draw.stops.empty());
        }
        out.tokens = {4, 5};
        out.confidence = {.75f, .5f};
        assert(req.input.size() == 1 && req.input[0] == 3);
    } else if (phase == Phase::Verify) {
        assert(req.sampling.slot_generation == 2 && req.sampling.proposal_generation == 1);
        auto params = req.sampling.params(1);
        assert(params.rng_seed == 100 && params.rng_offset == 42 && params.min_p == .1f);
        assert(params.repetition_penalty == 1.1f && params.frequency_penalty == .5f &&
               params.presence_penalty == -.5f && params.logprobs_requested && params.logprobs_k == 2);
        out.scores[0] = {-.25f, 2, {{4, -.25f}, {6, -1.5f}}};
        out.scores[1] = {-.5f, 1, {{6, -.5f}}};
        assert(req.input.size() == 3 && req.input[2] == 5);
        assert(opened.dead_row_tau == .125f && req.active_rows == 2);
        out.relaxed_mask = 1;
        out.tokens = {4, 6};
        out.matched = 1;
    } else {
        assert(req.reset);
        out.tokens = {3};
    }
    return {out};
}
Output Engine::forward_raw(std::span<const int>, bool, bool, bool, Sampling, bool) {
    std::abort();
}
} // namespace hdlab::dsv41
namespace hdlab::comm {
ProbeStatus probe_cuda(std::span<const int32_t> ids, ProbeTable &topology) {
    topology.count = ids.size();
    topology.uva_mask = (1u << ids.size()) - 1;
    for (unsigned i = 0; i < ids.size(); ++i) {
        auto &d = topology.devices[i];
        d = abi::record<DeviceC>();
        d.rank = i;
        d.device_id = ids[i];
        d.pcie_gen = 4;
        d.pcie_width = 16;
        constexpr int sms[]{128,126,110,108};
        d.sm_count = ids.size() == 4 ? sms[i] : 108;
        d.total_bytes = 80ull << 30;
        d.available_bytes = ids.size() == 4 ? (793ull << 30) / 10 : d.total_bytes;
        d.peer_mask = ids.size() == 2 ? 0 : topology.uva_mask ^ (1u << i);
    }
    return ProbeStatus::Ok;
}
} // namespace hdlab::comm
void verify_protocol(bool prob_draft, bool exact, float draft_temperature = .8f) {
    using namespace hdlab;
    using abi::record;
    assert(!setenv("HDLAB_DSV41_PROB_DRAFT", prob_draft ? "1" : "0", 1));
    assert(!setenv("HDLAB_VERIFY_EXACT", exact ? "1" : "0", 1));
    dsv41::expect_stochastic = prob_draft && !exact && draft_temperature > 0;
    if (exact) {
        std::vector<std::string> launch;
        dsv41::append_launch_environment(launch);
        assert(std::count(launch.begin(), launch.end(), "HDLAB_VERIFY_EXACT=1") == 1);
    }
    abi::ManifestSpec spec;
    spec.raw_manifest =
        R"({"model":"deepseek-v41-flash","draft":"native-dspark","drafter":"native-dspark","engram_dir":"/tables","dspark_confidence_threshold":0.25,"dead_row_tau":0.125,"draft_max_active":1,"quant":"fitq_hybrid","table_mode":"hybrid"})";
    assert(abi::detail::ManifestReader(spec).parse() && spec.ple_table_path == "/tables" &&
           spec.confidence_threshold == 0.25f);
    spec.checkpoint_dir = std::getenv("HDLAB_DSV41_HOST_FIXTURE");
    spec.drafter_mode = "native-dspark";
    auto driver = abi::create_driver_from_manifest(spec);
    auto o = record<OpenC>();
    int32_t ids[]{0, 1, 2};
    o.device_ids = ids;
    o.device_count = 3;
    o.generation = 1;
    o.required_features = 16;
    o.bundle_fd = memfd_create("dsv41", MFD_CLOEXEC);
    o.bundle_bytes = 16 << 20;
    assert(o.bundle_fd >= 0 && !ftruncate(o.bundle_fd, o.bundle_bytes));
    auto g = record<GroupC>();
    auto probe = record<ProbeC>();
    DeviceC devices[3]{};
    probe.devices = devices;
    probe.device_capacity = 3;
    assert(driver && !driver->probe(o, g, probe).code && probe.feature_bits & 16);
    auto config = record<ArenaConfigC>();
    close(o.bundle_fd);
    config.n_active = exact ? 1 : 16;
    config.n_pm = 1;
    config.table_mode = 1;
    config.pages = 4096;
    config.chunk_tokens = 128;
    config.draft_mask = 8;
    config.max_k = 5;
    auto caps = record<ModelCapsC>();
    RankCapsC ranks[3]{};
    caps.ranks = ranks;
    caps.rank_capacity = 3;
    assert(!driver->query(g, config, caps).code && caps.feature_bits & 16);
    assert(ranks[0].F - ranks[1].F == dsv41::sampler_bytes(config.n_active + config.n_pm, 262144)); // every rank owns its abort word
    assert(ranks[1].F == ranks[2].F);
    const size_t stage = (dsv41::ExecutionOptions::environment().host_embed ? config.chunk_tokens * (5120 * sizeof(uint16_t) + 2 * sizeof(int)) : 0) +
                         (config.n_active + config.n_pm) * (4 * sizeof(dsv41::BatchCompSlot) + sizeof(int));
    assert(ranks[1].F >= stage + dsv41::logits_cap);
    assert(ranks[1].pinned_bytes == stage && ranks[2].pinned_bytes == stage);
    assert(ranks[0].pinned_bytes == stage + sizeof(dsv41::SampleStaging) + 262144 * sizeof(unsigned));
    auto layout = record<ArenaLayoutC>();
    layout.ranks = ranks;
    layout.rank_capacity = 3;
    assert(!driver->init(g, config, caps.layout_id, layout).code && !driver->seal(g).code);
    auto plan = record<StepPlanC>();
    auto d = record<SlotStepDescC>();
    d.op = 1;
    d.slot_id = 1;
    d.role = exact;
    d.slot_generation = 2;
    d.seq_id = 11;
    d.cache_salt = 9;
    d.sampler.rng_offset = 41;
    d.sampler.rng_seed = 100;
    d.sampler.top_p = .95f;
    d.sampler.temperature = .8f;
    d.sampler.repetition_penalty = 1;
    plan.generation = g.generation;
    plan.layout_id = caps.layout_id;
    plan.slots = &d;
    plan.num_slots = 1;
    auto result = record<StepResultC>();
    SlotResultC slot{};
    TokenResultC tokens[6]{};
    result.capacity = 1;
    result.results = &slot;
    result.tokens = tokens;
    result.token_capacity = 6;
    auto run = [&] {
        auto status = driver->step(g, plan, result);
        if (status.code) std::fprintf(stderr, "step %u pos %llu failed %u %s\n", plan.step_kind, (unsigned long long)d.committed_pos, status.code, status.message);
        assert(!status.code);
        assert(result.num_results == 1 && slot.slot_id == 1 && slot.seq_id == 11);
        plan.collective_seq = result.next_collective_seq;
        d.committed_pos = slot.new_committed_pos;
    };
    run();
    d.op = 0;
    int input[]{3, 4, 5};
    RowC rows[3]{};
    unsigned masks[]{1, 3, 7};
    for (unsigned j = 0; j < 3; j++) {
        auto &row = rows[j];
        row = record<RowC>();
        row.write_mask = 1;
        row.slot_generation = 2;
        row.cache_salt = 9;
        row.token_index = j;
        row.position = j + 1;
        row.parent_row = j ? j - 1 : HDLAB_NONE;
        row.verify_word_count = 1;
        row.verify_word_start = j;
    }
    plan.input_token_ids = input;
    plan.rows = rows;
    plan.num_rows = d.row_count = plan.input_tokens_len = 1;
    plan.step_kind = 1;
    rows[0].position = 0;
    auto ref = record<PageRefC>();
    ref.id = 39;
    ref.generation = 1;
    plan.flat_page_ids = &ref;
    assert(driver->step(g, plan, result).code); // missing lease
    d.page_count = plan.flat_page_ids_len = 1;
    dsv41::reject_step = true;
    try {
        driver->step(g, plan, result);
        assert(false);
    } catch (const std::invalid_argument &) {
        assert(dsv41::bindings.pages(1).empty());
    }
    dsv41::reject_step = false;
    run(); // The identical physical page and generation must still be available.
    d.page_count = plan.flat_page_ids_len = 0;
    assert(slot.new_committed_pos == 1 && !result.num_tokens);
    rows[0].position = 1;
    d.draft_k = 2;
    plan.draft_strategy = 8;
    plan.step_kind = 3;
    int stop = 7;
    d.sampler.temperature = draft_temperature;
    d.sampler.top_k = 9;
    d.sampler.stop_count = 1;
    if (dsv41::expect_stochastic)
        assert(driver->step(g, plan, result).code);
    plan.stop_ids = &stop;
    plan.stop_ids_len = 1;
    run();
    d.sampler.temperature = .8f;
    d.sampler.stop_count = plan.stop_ids_len = 0;
    assert(slot.new_committed_pos == 1 && slot.next_rng_offset == 41 && result.num_tokens == 2);
    assert(tokens[0].flags == 4 && tokens[0].token_id == 4 && tokens[1].logprob == std::log(.5f));
    for (auto &row : rows)
        row.sample = 1;
    plan.step_kind = 4;
    d.verify_kind = 1;
    plan.verify_words = masks;
    plan.num_rows = d.row_count = plan.input_tokens_len = plan.verify_words_len = 3;
    masks[2] = 5;
    assert(driver->step(g, plan, result).code);
    masks[2] = 7;
    LogprobC scores[6]{};
    result.topk = scores;
    result.topk_capacity = 6;
    d.sampler.logprobs_requested = 1;
    d.sampler.logprobs_k = 65;
    assert(driver->step(g, plan, result).code == 3); // valid dense request, insufficient result capacity
    d.sampler.logprobs_k = dsv41::sample_top + 1;
    assert(driver->step(g, plan, result).code == 1);
    d.sampler.logprobs_k = 2;
    d.sampler.repetition_penalty = 0;
    assert(driver->step(g, plan, result).code == 1);
    d.sampler.repetition_penalty = 1.1f;
    d.sampler.presence_penalty = -.5f;
    d.sampler.frequency_penalty = .5f;
    d.sampler.min_p = 1.1f;
    assert(driver->step(g, plan, result).code == 1);
    d.sampler.min_p = .1f;
    result.topk_capacity = 5;
    assert(driver->step(g, plan, result).code == 3);
    result.topk_capacity = 6;
    plan.active_rows = 2;
    run();
    plan.active_rows = 0;
    assert(result.num_topk == 3 && tokens[0].logprob == -.25f && tokens[1].logprob == -.5f);
    assert(tokens[0].topk_offset == 0 && tokens[0].topk_count == 2 &&
           tokens[1].topk_offset == 2 && tokens[1].topk_count == 1);
    assert(abi::header(scores) && scores[0].token_id == 4 && scores[1].logprob == -1.5f &&
           scores[2].token_id == 6 && scores[2].logprob == -.5f);
    assert(slot.accepted_count == 1 && result.num_tokens == 2 && slot.pending_index == 1);
    assert(slot.new_committed_pos == 3 && slot.rollback_token_cursor == 3 && slot.state_restore_cursor == 3);
    assert(tokens[0].flags == (1 | dsv41::token_flag_relaxed) && tokens[1].flags == 2 && tokens[1].source_row == 1 &&
           tokens[1].token_id == 6);
    assert(slot.next_rng_offset == 43 && tokens[0].rng_offset == 42 && tokens[1].rng_offset == 43);
    auto op = record<OffloadC>();
    op.slot_id = 1;
    op.slot_generation = 2;
    op.cache_salt = 9;
    op.layout_id = caps.layout_id;
    op.anchor_pos = 3;
    op.bundle_id = 77;
    op.bundle_generation = 8;
    op.pages = &ref;
    op.page_count = 1;
    op.shm_bytes = 3 * (caps.bundle_state_bytes[0] + caps.bundle_page_bytes[0]);
    auto transfer = [&] {
        auto id = record<TransferIdC>();
        auto c = record<CompletionC>();
        assert(!driver->enqueue(g, op, id).code);
        assert(!driver->cancel(g, id).code);
        assert(!driver->cancel(g, id).code);
        assert(!driver->poll(g, id, c).code && c.state == 1 && c.completed_rank_mask == 7 &&
               c.bytes_done == op.shm_bytes);
        assert(driver->poll(g, id, c).code);
    };
    transfer();
    plan.step_kind = plan.num_rows = d.row_count = plan.input_tokens_len = 0;
    d.op = 2;
    run();
    assert(slot.new_committed_pos == 3);
    d.committed_pos = 0;
    d.op = 1;
    d.slot_generation = 3;
    run();
    ref.id = 9;
    ref.generation = 2;
    op.direction = 1;
    op.slot_generation = 3;
    ++op.bundle_id;
    auto bad = record<TransferIdC>();
    assert(driver->enqueue(g, op, bad).code);
    --op.bundle_id;
    transfer();
    d.op = 3;
    d.committed_pos = 3;
    plan.history = input;
    d.sampler.history_count = plan.history_len = 3;
    run();
    // Extend the restored prefix to 126, then reject the first row on page 2.
    d.op = d.sampler.history_count = plan.history_len = 0;
    RowC extra[128]{};
    int more[128]{};
    for (unsigned j = 0; j < 128; ++j) {
        extra[j] = rows[0];
        extra[j].sample = 0;
        extra[j].slot_generation = 3;
        extra[j].token_index = j;
        extra[j].position = 3 + j;
    }
    plan.rows = extra;
    plan.input_token_ids = more;
    plan.step_kind = 1;
    plan.num_rows = d.row_count = plan.input_tokens_len = 123;
    d.page_count = plan.flat_page_ids_len = 1;
    ref.generation = 3;
    assert(driver->step(g, plan, result).code); // already owned
    ref.id = 2;
    run();
    plan.step_kind = 4;
    plan.rows = rows;
    plan.input_token_ids = input;
    plan.num_rows = d.row_count = plan.input_tokens_len = 3;
    for (unsigned j = 0; j < 3; ++j) {
        rows[j].slot_generation = 3;
        rows[j].position = 126 + j;
    }
    ref.id = 51;
    ref.generation = 4;
    run();
    assert(slot.new_committed_pos == 128);
    auto delta = dsv41::bindings.delta(1);
    assert(delta.first == 2 && delta.ids.size() == 1 && delta.ids[0] == -1);

    // Reuse the unpublished lease, then grow one of sixteen active slots
    // through the last logical page using two noncontiguous leases per step.
    PageRefC pair[]{ref, ref};
    plan.step_kind = 1;
    plan.rows = extra;
    plan.input_token_ids = more;
    plan.num_rows = d.row_count = plan.input_tokens_len = 128;
    plan.flat_page_ids = pair;
    d.page_count = plan.flat_page_ids_len = 2;
    std::vector<unsigned> free_ids;
    for (unsigned j = 0; j < config.pages; ++j)
        if (j != 9 && j != 2 && j != 51) free_ids.push_back(j);
    free_ids.insert(free_ids.begin(), 51);
    while (d.committed_pos < caps.context_tokens) {
        for (unsigned j = 0; j < 128; ++j)
            extra[j].position = d.committed_pos + j;
        unsigned page = d.committed_pos / 64;
        pair[0].id = free_ids[page / 2 - 1];
        pair[1].id = free_ids[free_ids.size() - page / 2];
        run();
    }
    assert(d.committed_pos == caps.context_tokens && dsv41::bindings.count[1] == int(config.pages));
    assert(dsv41::bindings.device[1][config.pages - 1] == int(pair[1].id));
    plan.num_rows = d.row_count = plan.input_tokens_len = 1;
    d.page_count = plan.flat_page_ids_len = 1;
    extra[0].position = caps.context_tokens;
    pair[0].id = 2700;
    assert(driver->step(g, plan, result).code);
    assert(!driver->shutdown(g).code);
    puts("DSpark proposal, malformed mask rejection, verify, rollback and RNG reporting passed");
}
void snapshot_roundtrip() {
    using namespace hdlab::dsv41;
    struct HostRank {
        Window windows[1][40], mtp[1][3];
        Compressor compressors[1][4];
        Pages keys[4], indices[4];
    } r{};
    std::vector<uint8_t> ring(43 * 192 * 584), kv(4 * 512 * 452);
    float carry[4][1024]{};
    for (int i = 0; i < 43; i++)
        (i < 40 ? r.windows[0][i] : r.mtp[0][i - 40]).ring = ring.data() + i * 192 * 584;
    for (int i = 0; i < 4; i++) {
        r.keys[i] = {kv.data() + i * 512 * 452, nullptr, 64, 8};
        r.indices[i] = {r.keys[i].data + 512 * 384, nullptr, 64, 8};
    }
    for (int n : {1, 127, 128, 193, 384, 385, 512}) {
        std::vector<uint8_t> image(snapshot_state(true) + snapshot_page * ((n + 63) / 64));
        for (int i = 0; i < 4; i++) {
            r.compressors[0][i] = {i == 3 ? 1 : 2, n, carry[i], carry[i] + 512};
            carry[i][1023] = float(n + i);
        }
        for (size_t i = 0; i < ring.size(); i++)
            ring[i] = 1 + i % 251;
        std::fill(kv.begin(), kv.end(), 41);
        transfer_prefix(r, 0, 1, n, true, false, image.data(),
                        [](void *h, void *d, size_t size) { memcpy(h, d, size); });
        std::fill(ring.begin(), ring.end(), 0);
        std::fill(kv.begin(), kv.end(), 0);
        memset(carry, 0, sizeof(carry));
        transfer_prefix(r, 0, 1, n, true, true, image.data(),
                        [](void *h, void *d, size_t size) { memcpy(d, h, size); });
        for (int l = 0; l < 43; l++)
            for (int j = std::max(0, n - 128); j < n; j++) {
                size_t k = (l * 192 + j % 192) * 584;
                assert(ring[k] == 1 + k % 251);
            }
        for (int i = 0; i < 4; i++) {
            if (i < 3 && n % 2)
                assert(carry[i][1023] == float(n + i));
            int rows = n / (i == 3 ? 1 : 2);
            if (rows)
                assert(r.indices[i].data[rows * 68 - 1] == 41 && r.keys[i].data[rows * 384 - 1] == 41);
        }
    }
}
void check_prefill_pipe() {
    using namespace hdlab;
    constexpr auto key = "HDLAB_DSV41_PREFILL_PIPE";
    assert(!unsetenv(key));
    assert(!dsv41::Options{}.prefill_pipe);
    uint64_t baseline[2][3]{};
    for (auto value : {"0", "1"}) {
        assert(!setenv(key, value, 1));
        std::vector<std::string> env;
        dsv41::append_launch_environment(env);
        assert(std::count(env.begin(), env.end(), std::string(key) + "=" + value) == 1);
        dsv41::Options opt;
        assert(opt.prefill_pipe == (*value == '1'));
        assert(!opt.use_prefill_pipe(510, false, false, false));
        assert(!opt.use_prefill_pipe(513, false, false, false));
        assert(!opt.use_prefill_pipe(512, true, false, false));
        assert(!opt.use_prefill_pipe(512, false, true, false));
        assert(!opt.use_prefill_pipe(512, false, false, true));

        abi::ManifestSpec spec;
        spec.model = "deepseek-v41-flash";
        spec.checkpoint_dir = std::getenv("HDLAB_DSV41_HOST_FIXTURE");
        auto driver = abi::create_driver_from_manifest(spec);
        auto open = abi::record<OpenC>();
        int32_t ids[]{0, 1, 2};
        open.device_ids = ids;
        open.device_count = 3;
        open.generation = 1;
        auto group = abi::record<GroupC>();
        auto probe = abi::record<ProbeC>();
        DeviceC devices[3]{};
        probe.devices = devices;
        probe.device_capacity = 3;
        assert(driver && !driver->probe(open, group, probe).code);
        auto config = abi::record<ArenaConfigC>();
        config.n_active = 1;
        auto caps = abi::record<ModelCapsC>();
        RankCapsC ranks[3]{};
        caps.ranks = ranks;
        caps.rank_capacity = 3;
        for (int i = 0; i < 2; ++i) {
            config.chunk_tokens = 512 << i;
            assert(opt.use_prefill_pipe(config.chunk_tokens, false, false, false) == opt.prefill_pipe);
            assert(!driver->query(group, config, caps).code && caps.rank_count == 3);
            for (int r = 0; r < 3; ++r) {
                if (opt.prefill_pipe)
                    assert(ranks[r].F == baseline[i][r]);
                else
                    baseline[i][r] = ranks[r].F;
            }
        }
    }
    assert(!unsetenv(key));
}
void check_toggles() {
    using namespace hdlab::dsv41;
    constexpr const char *keys[]{"HDLAB_DSV41_BATCH_COMP", "HDLAB_DSV41_3GRAPH", "HDLAB_DSV41_PAGED_KV"};
    for (auto key : keys)
        unsetenv(key);
    assert(Options{}.three_graph && Options{}.batch_comp && enabled_by_default(keys[2]));
    for (auto value : {"0", "1"}) {
        for (auto key : keys)
            setenv(key, value, 1);
        std::vector<std::string> env;
        append_launch_environment(env);
        for (auto key : keys)
            assert(std::count(env.begin(), env.end(), std::string(key) + "=" + value) == 1);
        Options opt;
        assert(opt.batch_comp == (*value == '1') && opt.three_graph == opt.batch_comp);
        assert(enabled_by_default(keys[2]) == opt.batch_comp);
        opt.context = 262144;
        opt.pool_pages = opt.batch_comp ? 4096 : 0;
        assert(opt.slot_limit(17) == (opt.batch_comp ? 262144 : 15360));
        assert(opt.metadata_delta() >= opt.batch_table_entries() * sizeof(int));
    }
    int previous = 0;
    for (int bound : {0, 256, 1024, 4096, 16384, 65536, 131072, 262144, 524288, max_position}) {
        assert(width_bucket(bound) == bound);
        for (int n = previous + 1; n <= bound; ++n)
            assert(width_bucket(n) == bound);
        previous = bound;
    }
    assert(width_bucket(max_position + 1) < 0);
}
enum class RamTest { Normal, Protected, Eviction };
void check_group(unsigned tp, unsigned depth, bool ram, RamTest test = RamTest::Normal) {
    const bool tight = test != RamTest::Normal;
    using namespace hdlab;
    using abi::record;
    namespace fs = std::filesystem;
    auto root = fs::path(std::getenv("HDLAB_DSV41_HOST_FIXTURE"));
    auto dir = root / ("tp" + std::to_string(tp));
    fs::create_directories(dir);
    auto quant = tp == 2 ? "fitq20" : "mxfp4_fp8";
    if (depth == 15) {
        dir = root;
        quant = "fitq_hybrid";
    } else if (tp == 2) {
        std::ofstream(dir/"config.json") << R"({"text_config":{"num_hidden_layers":1,"n_routed_experts":4,
            "moe_intermediate_size":512,"hidden_size":128,"vocab_size":512,"num_attention_heads":64}})";
        dsv41::test::Fixture f;
        f.add("embed.weight","int8row",512,128);
        f.add("head.weight","plain8",512,128);
        f.add("down.signs","signs",512,1);
        f.add("layers.0.ffn.experts.gate_up_proj.weight","packed",4096,128);
        f.add("layers.0.ffn.experts.down_proj.weight","packed",512,512);
        f.save(dir);
    } else {
        std::ofstream(dir/"config.json") << R"({"text_config":{"num_hidden_layers":40,"n_routed_experts":384,
            "moe_intermediate_size":2304,"hidden_size":5120,"vocab_size":129280,"num_attention_heads":64},
            "quantization_config":{"quant_method":"fp8","expert_dtype":"fp4"}})";
        std::ofstream(dir/"model.safetensors.index.json") << R"({"weight_map":{"head.weight":"x.safetensors"}})";
    }
    abi::ManifestSpec spec;
    std::string draft = depth == 15 ? "native-dspark" : "off";
    spec.raw_manifest = R"({"model":"deepseek-v4.1-flash","engram_dir":"tables","table_mode":"hybrid",
        "attn_mode":"auto","moe_balance":"sm_weighted","comm_mode":"auto","engram_prefetch":false,
        "ram_kv_offload":true,"ram_kv_budget_bytes":8589934592,"tp_fused_ar":false,"draft_max_active":32,
        )" + std::string(depth == 63 ? R"("target_verify":true,"copy_verify":true,"draft_proposal_max_k":15,
        "green_ctx":true,"priority_sm_pct":1.0,"moe_mass_threshold":0.98,"sere_threshold":0.9,
        "yoco_replay_tokens":2560,"dbo":true,"cp_kv_degree":2,
        )" : "") + R"("draft_max_k":)" + std::to_string(depth ? depth : 5) + ",\"quant\":\"" + quant +
        "\",\"draft\":\"" + draft + "\",\"drafter\":\"" + draft + "\",\"checkpoint_dir\":\"" + dir.string() + "\"}";
    assert(abi::detail::ManifestReader(spec).parse());
    assert(spec.ram_kv_budget_bytes == (8ull << 30));
    if (tight) spec.ram_kv_budget_bytes = tp * dsv41::RamKvCatalog::bundle_bytes(2);
    if (tp == 4) {
        spec.comm_mode = "ce_ring";
        spec.tp_fused_ar = spec.engram_prefetch = true;
    }
    auto driver = abi::create_driver_from_manifest(spec);
    auto open = record<OpenC>();
    auto g = record<GroupC>();
    auto probe = record<ProbeC>();
    int32_t ids[]{1,2,4,0};
    DeviceC devices[4]{};
    open.device_ids = ids;
    open.device_count = tp;
    open.generation = 3;
    open.bundle_fd = memfd_create("prefix", MFD_CLOEXEC);
    open.bundle_bytes = tight ? 16 << 20 : 8 << 20;
    assert(open.bundle_fd >= 0 && !ftruncate(open.bundle_fd, open.bundle_bytes));
    probe.devices = devices;
    probe.device_capacity = 4;
    const bool retained = spec.green_ctx && tp == 3;
    dsv41::green_driver.available = retained;
    if (retained) {
        auto &live = dsv41::green_driver.live_contexts;
        const unsigned before = live;
        open.required_features = 1ull << 63;
        assert(driver->probe(open, g, probe).code && live == before);
        open.required_features = 0;
        auto invalid = open;
        invalid.bundle_fd = -1;
        assert(driver->probe(invalid, g, probe).code && live == before);
    }
    assert(driver && !driver->probe(open, g, probe).code);
    dsv41::green_driver.available = false;
    int inspect_fd = tight ? dup(open.bundle_fd) : -1;
    close(open.bundle_fd);
    for (unsigned i=0; i<tp; ++i) assert(devices[i].device_id == unsigned(ids[i]));
    if (tp == 4) assert(devices[0].sm_count == 128 && devices[1].sm_count == 126 &&
                        devices[2].sm_count == 110 && devices[3].sm_count == 108);
    auto c = record<ArenaConfigC>();
    c.n_active = depth == 63 ? 31 : 32;
    c.n_pm = 1;
    c.n_transit = depth == 63 ? 3 : 2;
    c.pages = dsv41::max_logical_pages;
    c.chunk_tokens = depth == 63 ? 8 : 4096;
    c.table_mode = 1;
    c.draft_mask = depth ? 8 : 0;
    c.max_k = depth;
    auto caps = record<ModelCapsC>();
    auto layout = record<ArenaLayoutC>();
    RankCapsC ranks[4]{};
    caps.ranks = layout.ranks = ranks;
    caps.rank_capacity = layout.rank_capacity = 4;
    assert(!driver->query(g, c, caps).code && caps.rank_count == tp && ranks[0].W);
    uint64_t host = caps.resident_table_bytes + caps.cache_tables + spec.ram_kv_budget_bytes;
    if (dsv41::ExecutionOptions::environment().host_embed) host += 2ull * 129280 * 5120;
    for (unsigned r = 0; r < tp; ++r) {
        assert(ranks[r].pinned_bytes >= dsv41::RamKvWarehouse::max_staging_bytes);
        host += ranks[r].pinned_bytes;
        assert(caps.bundle_page_bytes[r] == 128);
    }
    assert(caps.host_fixed_bytes == host);
    assert(caps.context_tokens == 1048576);
    static_assert(abi::HDLAB_FEATURE_VRAM_STATE_RAM == (1ull << 12));
    static_assert(abi::HDLAB_FEATURE_GREEN_CTX_ACTIVE == (1ull << 13));
    for (auto bits : {probe.feature_bits, caps.feature_bits}) {
        assert(bits & abi::HDLAB_FEATURE_VRAM_PREFIX_CACHE);
        assert(bits & abi::HDLAB_FEATURE_VRAM_STATE_RAM);
        assert(bool(bits & abi::HDLAB_FEATURE_GREEN_CTX_ACTIVE) == retained);
    }
    if (tp == 4) assert(ranks[0].W > ranks[3].W);
    if (depth == 63) {
        assert(caps.bundle_state_bytes[0] == dsv41::snapshot_state(false));
        assert(ranks[0].S_slot == 40 * 192 * 584 + 4 * 4096);
        assert((caps.feature_bits & (16 | (7 << 8))) == (16 | (1 << 8)));
    }
    assert(!driver->init(g,c,caps.layout_id,layout).code && !driver->seal(g).code);
    auto &opt = dsv41::opened;
    assert(opt.target_verify == bool(depth));
    if (depth == 63) assert(opt.green_cfg.enabled && opt.green_cfg.priority_sm_pct == .01f &&
           opt.routing.mass_threshold == .98f && opt.routing.sere_threshold == .9f &&
           opt.yoco_replay_tokens == 2560 && opt.dbo && opt.cp_kv_degree == 2);
    if (depth == 63) assert(opt.draft_proposal_max_k == 15 && opt.head_rows() == 64 && opt.rows == 64);
    assert(opt.slots == 35 && opt.device_ids.size() == tp && opt.logical_pages() == 16384);
    assert(opt.tp_fused_ar == (tp == 4) && opt.engram_prefetch == (tp == 4));
    if (tp == 4) assert(opt.comm_mode == comm::CommMode::CeRing && !opt.use_fused_ring(false));
    assert(opt.ram_kv_offload &&
           opt.ram_kv_budget_bytes == spec.ram_kv_budget_bytes && opt.draft_max_k == int(spec.draft_max_k));
    auto plan = record<StepPlanC>();
    auto d = record<SlotStepDescC>();
    auto result = record<StepResultC>();
    SlotResultC slot{};
    TokenResultC tokens[64]{};
    result.capacity = 1;
    result.results = &slot;
    result.tokens = tokens;
    result.token_capacity = 64;
    plan.layout_id = caps.layout_id;
    plan.generation = g.generation;
    plan.slots = &d;
    plan.num_slots = 1;
    d.slot_id = 31;
    d.role = depth == 63;
    d.slot_generation = 1;
    d.op = 1;
    auto run = [&] {
        assert(!driver->step(g, plan, result).code);
        plan.collective_seq = result.next_collective_seq;
        d.committed_pos = slot.new_committed_pos;
    };
    run();
    d.op = 0;
    RowC rows[65]{};
    int input[65]{};
    unsigned masks[128]{};
    unsigned n = depth ? depth + 1 : 65;
    unsigned words = (n + 31) / 32;
    for (unsigned j = 0; j < n; ++j) {
        auto &row = rows[j];
        row = record<RowC>();
        row.write_mask = row.slot_generation = 1;
        row.token_index = row.position = j;
        if (depth) {
            row.sample = 1;
            row.parent_row = j ? j - 1 : HDLAB_NONE;
            row.verify_word_count = words;
            row.verify_word_start = words * j;
            uint64_t mask = UINT64_MAX >> (63-j);
            std::memcpy(masks + words * j, &mask, words * 4);
        }
    }
    auto page = record<PageRefC>();
    page.generation = 1;
    std::vector<PageRefC> refs(2,page);
    refs[0].id = 5;
    refs[1].id = 6;
    plan.flat_page_ids = refs.data();
    plan.flat_page_ids_len = d.page_count = depth ? 1 : 2;
    plan.num_rows = d.row_count = plan.input_tokens_len = n;
    plan.input_token_ids = input;
    plan.rows = rows;
    if (depth == 63) {
        plan.step_kind = 3;
        auto rc = driver->step(g, plan, result);
        assert(rc.code == 2 && std::strstr(rc.message, "learned drafter"));
    }
    plan.step_kind = depth ? 4 : 1;
    if (depth) {
        d.sampler.top_p = d.sampler.repetition_penalty = 1;
        plan.draft_strategy = 8;
        plan.verify_words = masks;
        plan.verify_words_len = n * words;
        d.verify_kind = 1;
        d.draft_k = depth;
    }
    run();
    assert(d.committed_pos == n);
    if (depth) assert(slot.accepted_count == depth);
    else {
        auto op = record<OffloadC>();
        op.slot_id = d.slot_id;
        op.slot_generation = 1;
        op.anchor_pos = n;
        op.bundle_id = op.bundle_generation = 1;
        op.layout_id = caps.layout_id;
        op.shm_bytes = caps.bundle_state_bytes[0];
        op.direction = 2;
        auto transfer = [&] {
            op.pages = refs.data();
            op.page_count = refs.size();
            auto id = record<TransferIdC>();
            auto done = record<CompletionC>();
            assert(!driver->enqueue(g,op,id).code && !driver->poll(g,id,done).code);
            assert(done.state == 1 && done.completed_rank_mask == (1u << tp)-1);
        };
        auto rebind = [&] {
            plan.flat_page_ids_len = d.page_count = 0;
            plan.step_kind = plan.input_tokens_len = plan.num_rows = d.row_count = 0;
            d.op = 2;
            run();
            d.committed_pos = 0;
            d.op = 1;
            d.slot_generation = op.slot_generation = 2;
            run();
        };
        if (tight) {
            op.direction = 0;
            op.shm_bytes = tp * (caps.bundle_state_bytes[0] + 2 * caps.bundle_page_bytes[0]);
            if (test == RamTest::Eviction) {
                // Two distinct SHM images, but only one bundle fits in the catalog.
                op.bundle_id = 2;
                transfer();
                op.bundle_id = 3;
                op.shm_offset = 8 << 20;
                transfer();
                rebind();
                op.direction = 1;
                op.bundle_id = 2;
                op.shm_offset = 0;
                for (auto &ref : refs) ++ref.generation;
                auto id = record<TransferIdC>();
                auto rc = driver->enqueue(g, op, id);
                assert(rc.code == 5 && rc.status_class == HDLAB_RECOVERABLE_REJECTED && !id.op_id);
                assert(!std::strcmp(rc.message, "evicted RAM KV bundle"));
                assert(dsv41::checkpoint_transfers == 2 && dsv41::bindings.pages(d.slot_id).empty());
                // Cold prefill must be able to take the exact same page leases.
                d.op = 0;
                plan.step_kind = 1;
                plan.flat_page_ids_len = d.page_count = refs.size();
                plan.num_rows = d.row_count = plan.input_tokens_len = n;
                for (auto &row : rows) row.slot_generation = d.slot_generation;
                run();
                assert(d.committed_pos == n);
                close(inspect_fd);
                assert(!driver->shutdown(g).code);
                puts("LRU-evicted RAM KV RESTORE rejected before staging, cold prefill passed");
                return;
            }
            transfer();
            dsv41::KvVariant key{0, 0, {}, 1, 1, 0, int(n)};
            std::array<float, 128> query{1.f};
            auto window = dsv41::active_engine->retrieve_ram_kv_window(key, query, 1, 0);
            assert(window.intervals.size() == 1 && window.intervals[0].begin == 8 && window.intervals[0].end == 65);

            auto reject_save = [&] {
                op.anchor_pos = d.committed_pos;
                op.pages = refs.data();
                op.page_count = refs.size();
                op.shm_bytes = tp * (caps.bundle_state_bytes[0] + refs.size() * caps.bundle_page_bytes[0]);
                auto id = record<TransferIdC>();
                auto rc = driver->enqueue(g, op, id);
                assert(rc.code == 3 && rc.status_class == HDLAB_RECOVERABLE_REJECTED && !id.op_id);
                assert(!std::strcmp(rc.message, "RAM KV warehouse budget exceeded"));
                assert(dsv41::checkpoint_transfers == 1 && dsv41::active_engine->has_ram_kv(key));
                uint64_t magic = 1;
                assert(pread(inspect_fd, &magic, sizeof(magic), op.shm_offset) == sizeof(magic) && !magic);
            };
            op.bundle_id = 2;
            op.shm_offset = 8 << 20;
            reject_save(); // pinned on rank one
            plan.num_rows = d.row_count = plan.input_tokens_len = 64;
            for (unsigned j = 0; j < 64; ++j) rows[j].position = n + j;
            page.id = 7;
            plan.flat_page_ids = &page;
            plan.flat_page_ids_len = d.page_count = 1;
            run();
            assert(d.committed_pos == 129);
            refs.push_back(page);
            reject_save(); // three pages exceed the entire per-rank budget
            rows[0].position = d.committed_pos;
            plan.num_rows = d.row_count = plan.input_tokens_len = 1;
            plan.flat_page_ids_len = d.page_count = 0;
            run();
            assert(d.committed_pos == 130);
            close(inspect_fd);
            assert(!driver->shutdown(g).code);
            puts("RAM KV protected and oversized SAVE rejections, continued step and engine Halo-32 passed");
            return;
        }
        refs[0].id = 6;
        refs[1].id = 7;
        if (!ram) {
            op.shm_offset = 1;
            for (unsigned i=0; i<abi::VramLayout(op,ranks[0].page_bytes).state_count; ++i) {
                page.id = 10 + i;
                refs.push_back(page);
            }
        }
        transfer();
        rebind();
        op.direction = 3;
        if (!ram) op.shm_offset = 2;
        refs.insert(refs.begin(), page);
        refs[0].id = 5;
        refs[1].id = 8;
        transfer();
        assert(dsv41::bindings.pages(31)[1] == 8);
    }
    assert(!driver->shutdown(g).code);
}
void check_original_capacity() {
    using namespace hdlab;
    using namespace dsv41;
    constexpr int sms[]{128, 126, 110, 108};
    for (int tp : {2, 4}) {
        for (auto policy : {MoeBalanceMode::Auto, MoeBalanceMode::UniformEp}) {
            auto ep = ExpertPartitionPlan::build(384, 2304, std::span(sms).first(tp), policy);
            assert(ep.mode == MoeBalanceMode::UniformEp);
            for (int r = 0; r < tp; ++r)
                assert(ep.ranks[r].size() == 384u / tp);
            // TP2 balances traffic at equal capacity. The 0.50 override
            // retains the original contiguous partition for comparison.
            for (int e = 0; e < 384; ++e) {
                const int owner = ep.owner_for_token(e, 0);
                assert(owner >= 0 && owner < tp && ep.local_for_token(owner, e, 0) >= 0);
            }
            assert(!setenv("HDLAB_DSV41_EP_WEIGHT_R0", "0.50", 1));
            auto contiguous = ExpertPartitionPlan::build(384, 2304, std::span(sms).first(tp), policy);
            assert(!unsetenv("HDLAB_DSV41_EP_WEIGHT_R0"));
            for (int e = 0; e < 384; ++e)
                assert(contiguous.owner_for_token(e, 0) == e / (384 / tp));
        }
    }
    constexpr int tight[]{96, 96, 96, 96}, asymmetric[]{99, 98, 110, 110};
    constexpr auto mode = MoeBalanceMode::SmWeightedEp;
    assert(ExpertPartitionPlan::build(384, 2304, sms, mode).ranks[0].size() == 104);
    constexpr int empty_rank[]{0, 128, 128, 128};
    try {
        ExpertPartitionPlan::build_bounded(384, 2304, sms, mode, empty_rank);
        assert(false);
    } catch (const std::invalid_argument &) {}
    auto even = ExpertPartitionPlan::build_bounded(384, 2304, sms, mode, tight);
    auto bounded = ExpertPartitionPlan::build_bounded(384, 2304, sms, mode, asymmetric);
    for (int i = 0; i < 4; ++i) assert(even.ranks[i].size() == 96);
    assert(bounded.ranks[0].size() == 99 && bounded.ranks[1].size() == 98 &&
           bounded.ranks[2].size() == 94 && bounded.ranks[3].size() == 93);
    auto dir = std::filesystem::path(std::getenv("HDLAB_DSV41_HOST_FIXTURE")) / "original";
    std::filesystem::create_directories(dir);
    std::ofstream(dir/"config.json") << R"({"text_config":{"num_hidden_layers":40,"n_routed_experts":384,
        "moe_intermediate_size":2304,"hidden_size":5120,"vocab_size":129280,"num_attention_heads":64,
        "kv_source_layer_ids":[2,8,14,20],"engram_layer_ids":[1,14],"index_source_layer_ids":[2,8,14,20,24,28,32,36]},
        "quantization_config":{"quant_method":"fp8","expert_dtype":"fp4"}})";
    std::ofstream(dir/"model.safetensors.index.json") << R"({"weight_map":{"head.weight":"x.safetensors"}})";
    abi::ManifestSpec spec;
    spec.model = "deepseek-v4.1-flash";
    spec.quant = "mxfp4_fp8";
    spec.checkpoint_dir = dir;
    spec.moe_balance = "sm_weighted";
    spec.dead_row_tau = .125f;
    auto driver = abi::create_driver_from_manifest(spec);
    int32_t ids[]{0,1,2,3};
    DeviceC devices[4]{};
    auto open = abi::record<OpenC>();
    auto g = abi::record<GroupC>();
    auto probe = abi::record<ProbeC>();
    open.device_ids = ids;
    probe.devices = devices;
    open.generation = 1;
    open.device_count = probe.device_capacity = 4;
    assert(driver && !driver->probe(open, g, probe).code);
    auto c = abi::record<ArenaConfigC>();
    c.n_active = 32;
    c.n_pm = 1;
    c.n_transit = 2;
    c.guard_bytes = 512ull << 20;
    c.chunk_tokens = 2048;
    c.table_mode = 1;
    auto caps = abi::record<ModelCapsC>();
    auto layout = abi::record<ArenaLayoutC>();
    RankCapsC ranks[4]{};
    caps.ranks = layout.ranks = ranks;
    caps.rank_capacity = layout.rank_capacity = 4;
    constexpr uint64_t available = (793ull << 30) / 10;
    for (unsigned pages : {0u, 16384u, 4096u}) {
        c.pages = pages;
        assert(!driver->query(g, c, caps).code);
        assert(caps.context_tokens == (pages ? pages * 64 : 1048576));
        for (const auto &r : ranks) {
            assert(r.usable_bytes == available && r.init_peak_bytes + r.G < available);
            if (!pages) {
                const auto page_limit = (available - r.W - r.F - r.S - r.G) / r.page_bytes;
                assert(page_limit >= 15596);
                assert(r.F < (4ull << 30));
            }
        }
        printf("Original TP4 rank 0, %u pages, peak with guard %.3f GiB, headroom %.3f GiB\n",
               pages, double(ranks[0].init_peak_bytes + ranks[0].G) / (1ull << 30),
               double(available - ranks[0].init_peak_bytes - ranks[0].G) / (1ull << 30));
    }
    assert(!driver->init(g, c, caps.layout_id, layout).code);
    assert(opened.moe_balance == MoeBalanceMode::SmWeightedEp && opened.placement_resolved);
    assert(opened.dead_row_tau == .125f && opened.expert_counts.size() == 4);
    assert(std::accumulate(opened.expert_counts.begin(), opened.expert_counts.end(), 0) == 384);
    assert(opened.expert_counts[0] > 96 && opened.expert_counts[0] < 104);
    const auto weighted_peak = ranks[0].init_peak_bytes;
    assert(!driver->shutdown(g).code);

    auto weights = plan_weights(opened, sms);
    ranks[0].usable_bytes = 0; // aggregate capacity can still exceed 384
    for (unsigned i = 1; i < 4; ++i) ranks[i].usable_bytes = 120ull << 30;
    Options impossible = opened;
    assert(!bound_experts(impossible, sms, ranks, weights, false));
    assert(std::all_of(impossible.expert_counts.begin(), impossible.expert_counts.end(),
                       [](int n) { return n > 0; }));
    // A checkpoint with indivisible rotations still runs TP over full weights.
    RankWeightsPlan fixed[4]{};
    for (auto &w : fixed) w = {1024, 1024, 0, false};
    impossible.attn_mode = AttnModePolicy::Tp;
    assert(!resolve_placement(impossible, sms, ranks, fixed));
    ranks[0].usable_bytes = available;
    assert(resolve_placement(impossible, sms, ranks, fixed));
    assert(!impossible.replicate_full_attn && !impossible.shard_attn_weights);

    // Only the sharded choice fits when every rank has exactly one
    // balanced share of the routed experts left after fixed costs.
    weights = plan_weights(opened, sms);
    for (int i = 0; i < 4; ++i) {
        const auto &w = weights[i];
        auto &r = ranks[i];
        r.usable_bytes = r.G + r.S + r.F + r.P + w.transient +
                         w.sharded - w.local_experts * w.expert_bytes + 96 * w.expert_bytes;
    }
    Options fallback = opened;
    assert(resolve_placement(fallback, sms, ranks, weights));
    assert(!fallback.replicate_full_attn && fallback.shard_attn_weights);
    assert(fallback.expert_counts == std::vector<int>(4, 96));

    // Auto and explicit EP must leave the same headroom on each rank.
    std::array<uint64_t, 4> uniform_bytes{};
    for (auto balance : {"ep", "auto", "column_split"}) {
        auto fixed_spec = spec;
        fixed_spec.moe_balance = balance;
        driver = abi::create_driver_from_manifest(fixed_spec);
        assert(driver && !driver->probe(open, g, probe).code);
        auto arena = c;
        const bool split = fixed_spec.moe_balance == "column_split";
        if (split) {
            // Padded 640-wide slices exceed the EP budget. Retry a smaller
            // arena with the same VRAM and guard, as in a pool sizing query.
            assert(!driver->query(g, arena, caps).code);
            assert(ranks[0].init_peak_bytes + ranks[0].G > available);
            arena.n_active = 8;
            arena.chunk_tokens = 128;
            arena.pages = 1024;
        }
        assert(!driver->query(g, arena, caps).code);
        for (int r = 0; r < 4; ++r) {
            assert(ranks[r].usable_bytes == available && ranks[r].init_peak_bytes + ranks[r].G < available);
            if (fixed_spec.moe_balance == "ep") uniform_bytes[r] = ranks[r].init_peak_bytes;
            if (fixed_spec.moe_balance == "auto") assert(ranks[r].init_peak_bytes == uniform_bytes[r]);
        }
        printf("TP4 %s rank 0, %u pages, peak with guard %.3f GiB\n", balance, unsigned(arena.pages),
               double(ranks[0].init_peak_bytes + ranks[0].G) / (1ull << 30));
        assert(!driver->init(g, arena, caps.layout_id, layout).code);
        assert(opened.placement_resolved && opened.expert_counts.empty());
        auto ep = ExpertPartitionPlan::build(384, 2304, sms, opened.moe_balance);
        if (split) {
            assert(ep.mode == MoeBalanceMode::RotatedColumnSplit);
            for (int e = 0; e < 384; ++e) {
                int offset = 0;
                for (int r = 0; r < 4; ++r) {
                    auto slice = ep.ranks[r].at(e);
                    assert(slice.global_expert == e && slice.offset == offset);
                    assert(slice.width == ((e + r) % 4 < 2 ? 640 : 512));
                    offset += slice.width;
                }
                assert(offset == 2304);
            }
        } else {
            assert(ranks[0].init_peak_bytes < weighted_peak);
            assert(ep.mode == MoeBalanceMode::UniformEp);
            for (int r = 0; r < 4; ++r) assert(ep.ranks[r].size() == 96);
        }
        assert(!driver->shutdown(g).code);
    }

    // Use the same materialized pool and guard for the standalone byte plan.
    c.chunk_tokens = 128;
    c.pages = 1024;
    spec.available_bytes = 79ull << 30;
    for (auto policy : {AttnModePolicy::Auto, AttnModePolicy::Tp, AttnModePolicy::Dp}) {
        spec.attn_mode = policy == AttnModePolicy::Tp ? "tp" : policy == AttnModePolicy::Dp ? "dp" : "auto";
        driver = abi::create_driver_from_manifest(spec);
        assert(driver && !driver->probe(open, g, probe).code);
        for (const auto &device : devices) assert(device.available_bytes == spec.available_bytes);
        assert(!driver->query(g, c, caps).code);
        assert(!driver->init(g, c, caps.layout_id, layout).code);
        assert(opened.available_bytes == spec.available_bytes && opened.placement_resolved);
        Options standalone = opened;
        standalone.expert_counts.clear();
        standalone.replicate_full_attn = policy == AttnModePolicy::Tp;
        standalone.pool_pages = 0;
        comm::ProbeTable topology{};
        assert(comm::probe_cuda(ids, topology) == comm::ProbeStatus::Ok);
        cap_available_bytes(topology, standalone.available_bytes);
        RankCapsC planned[4]{};
        weights = plan_weights(standalone, sms);
        plan_workspaces(standalone, topology, c, weights, {}, planned, true);
        assert(resolve_placement(standalone, sms, planned, weights));
        assert(opened.replicate_full_attn == (policy != AttnModePolicy::Tp));
        assert(opened.shard_attn_weights == (policy == AttnModePolicy::Tp));
        assert(opened.replicate_full_attn == standalone.replicate_full_attn);
        assert(opened.expert_counts == standalone.expert_counts);
        for (int i = 0; i < 4; ++i) {
            assert(planned[i].usable_bytes == spec.available_bytes && ranks[i].usable_bytes == spec.available_bytes);
            assert(ranks[i].W == (opened.replicate_full_attn ? weights[i].full : weights[i].sharded));
        }
        assert(!driver->shutdown(g).code);
    }
    assert(!setenv("HDLAB_DSV41_PAGED_KV", "0", 1));
    spec.attn_mode = "auto";
    driver = abi::create_driver_from_manifest(spec);
    assert(!driver->probe(open, g, probe).code);
    c.pages = 0;
    assert(!driver->query(g, c, caps).code && caps.context_tokens == max_position);
    assert(!driver->shutdown(g).code);
    assert(!unsetenv("HDLAB_DSV41_PAGED_KV"));

    c.pages = 1024;
    spec.attn_mode = "dp";
    spec.available_bytes = 1ull << 30;
    driver = abi::create_driver_from_manifest(spec);
    assert(!driver->probe(open, g, probe).code);
    assert(driver->query(g, c, caps).code == 3);
    assert(!driver->shutdown(g).code);
}

void check_external() {
    using namespace hdlab;
    auto root = std::filesystem::path(std::getenv("HDLAB_DSV41_HOST_FIXTURE"));
    auto query = [&](std::string fields, unsigned active = 1) {
        abi::ManifestSpec spec;
        spec.raw_manifest = R"({"model":"deepseek-v4.1-flash","attn_mode":"tp",)" + fields + "}";
        assert(abi::detail::ManifestReader(spec).parse());
        spec.checkpoint_dir = root;
        spec.draft_max_active = active;
        for (auto path : {&spec.drafter_path, &spec.drafter_ko, &spec.drafter_batch})
            if (!path->empty()) *path = (root / *path).string();
        auto driver = abi::create_driver_from_manifest(spec);
        auto o = abi::record<OpenC>();
        auto g = abi::record<GroupC>();
        auto p = abi::record<ProbeC>();
        int32_t ids[]{0, 1};
        DeviceC devices[2]{};
        p.devices = devices;
        p.device_capacity = o.device_count = 2;
        o.device_ids = ids;
        o.generation = 1;
        assert(driver && !driver->probe(o, g, p).code);
        auto c = abi::record<ArenaConfigC>();
        c.n_active = 2;
        c.logits_rows = 16;
        c.chunk_tokens = 64;
        c.pages = 512;
        c.draft_mask = 8;
        c.max_k = 5;
        auto caps = abi::record<ModelCapsC>();
        RankCapsC ranks[2]{};
        caps.ranks = ranks;
        caps.rank_capacity = 2;
        assert(!driver->query(g, c, caps).code);
        assert(caps.bundle_state_bytes[0] == dsv41::snapshot_state(false));
        assert(!driver->shutdown(g).code);
        return ranks[0];
    };
    auto base = query(R"("drafter":"off","target_verify":true)");
    auto batch = query(R"("drafter":"eagle3","drafter_path":"batch","drafter_batch":"batch")");
    auto dual = query(R"("drafter":"dflash2","drafter_path":"en","drafter_ko":"ko","drafter_batch":"batch")");
    auto bytes = [&](auto name) { return dsv41::ExtDrafterCheckpoint::open((root / name).string()).plan_vram_bytes(); };
    auto pair = query(R"("drafter":"eagle3","drafter_path":"batch")", 2);
    assert(pair.W == batch.W && pair.F > batch.F);
    assert(batch.W == base.W + bytes("batch") && batch.F > base.F);
    assert(dual.W == batch.W + bytes("en") + bytes("ko") && dual.F > batch.F);
    auto green = query(R"("drafter":"dflash2","drafter_path":"en","drafter_ko":"ko","drafter_batch":"batch","green_ctx":true)");
    assert(green.W == dual.W && green.P == dual.P && green.S == dual.S);
    assert(green.F > dual.F && green.pinned_bytes > dual.pinned_bytes);
}
static void check_ced_priority() {
    using namespace hdlab::dsv41;
    Options opt;
    opt.pool_pages = 1024;
    opt.ced_mode = CedMode::Exact;
    const int end = 8192;
    const auto plan = opt.ced_plan(end);
    assert(plan.split == 5632);
    std::array<Window,40> windows{};
    for (int n : {1, 32, 63, 64, 65}) {
        const int start = end-n;
        CedProgress progress{};
        progress.commit(plan,0,plan.split);
        assert(!opt.priority_prefill(0,n,end,0));
        assert(!opt.priority_prefill(plan.split, n, end, progress.floor));
        assert(!opt.priority_prefill(plan.split+126,n,end,progress.floor));
        progress.commit(plan,plan.split,start-plan.split);
        assert(progress.floor == plan.split);
        // 65 rows fit the direct window, even when only 64 fit the priority lane.
        assert(direct_window_span(start,n,progress.floor,false));
        assert(opt.priority_prefill(start,n,end,progress.floor) == (n <= opt.priority_rows()));
        for (auto &w : windows) w.len = start;
        assert(direct_windows_ready(windows,start));
        windows[20].len = plan.split;
        assert(!direct_windows_ready(windows,start));
        assert(!windows.front().pending && windows[20].len == plan.split);
        windows[20].len = start;
        windows[39].pending = 1;
        assert(!direct_windows_ready(windows,start));
        windows[39].pending = 0;
        progress.commit(plan,start,n);
        assert(!progress.floor);
    }
    assert(!direct_window_span(8192,66,0,false));
    assert(!direct_window_span(8192,1,0,true));
    assert(direct_window_span(127,65,0,false));
    assert(direct_window_span(plan.split+127,65,plan.split,false));
    opt.ced_mode = CedMode::Off;
    opt.yoco_replay_tokens = 2560;
    assert(!opt.priority_prefill(end-1,1,end,0));
}

static void check_dispatch() {
    using namespace hdlab::dsv41;
    Options opt;
    opt.draft_proposal_max_k = 33;
    const int ids[2048]{};
    std::array<Request, 4> q{};
    for (int i = 0; i < 4; ++i) {
        q[i].slot = i;
        q[i].input = std::span(ids, 1);
    }
    PanelSplit split;
    assert(opt.priority_rows() == 64);
    assert(!split.prepare(opt, Phase::Target, q, 4));
    for (auto &r : q) r.priority = true;
    assert(!split.prepare(opt, Phase::Target, q, 4));
    q[0].priority = q[2].priority = false;
    assert(!split.prepare(opt, Phase::Propose, q, 4)); // 66 scratch rows
    q[1].input = ids;
    assert(!split.prepare(opt, Phase::Prefill, q, 4));
    q[1].input = std::span(ids, 63);
    assert(split.prepare(opt, Phase::Verify, q, 4));
    std::barrier together(2);
    auto out = split.run(q, [&](bool high, std::span<const Request> panel) {
        together.arrive_and_wait();
        assert(panel.size() == 2);
        std::vector<Output> result(panel.size());
        for (unsigned i = 0; i < panel.size(); ++i) {
            assert(panel[i].priority == high);
            result[i].token = panel[i].slot;
        }
        return result;
    });
    for (int i = 0; i < 4; ++i) assert(out[i].token == i);
    for (bool fail_high : {false, true}) {
        bool finished = false;
        try {
            split.run(q, [&](bool high, auto &panel) {
                together.arrive_and_wait();
                if (high == fail_high) throw std::runtime_error("lane failure");
                finished = true;
                return std::vector<Output>(panel.size());
            });
            assert(false);
        } catch (const std::runtime_error &) {
            assert(finished);
        }
    }
    q[1].slot = 0;
    try {
        split.prepare(opt, Phase::Verify, q, 4);
        assert(false);
    } catch (const std::invalid_argument &) {}
    puts("Mixed dispatch, concurrent join, output order, slot isolation and capacity fallback passed");
}

int main() {
    check_ced_priority();
    check_dispatch();
    check_original_capacity();
    auto configs = std::filesystem::path(std::getenv("HDLAB_DSV41_CONFIG_DIR"));
    for (auto file : {"dsv41_launch.json", "dsv41_fitq20_tp2.json", "dsv41_mxfp4_tp4.json"}) {
        std::ifstream launch(configs.parent_path() / "tests/models" / file);
        assert(launch);
        hdlab::abi::ManifestSpec parsed;
        parsed.raw_manifest.assign(std::istreambuf_iterator<char>(launch), {});
        assert(hdlab::abi::detail::ManifestReader(parsed).parse());
        assert(!parsed.validate_sm80().code && hdlab::abi::create_driver_from_manifest(parsed));
        if (parsed.quant == "fitq20") {
            assert(!parsed.target_verify && parsed.dead_row_tau == 0.f);
            assert(parsed.moe_balance == "column_split" && parsed.drafter_mode == "off");
            assert(parsed.tp_fused_ar && parsed.engram_prefetch && parsed.ram_kv_offload);
            assert(!parsed.prompt_lookup && !parsed.suffix_draft && !parsed.token_recycle &&
                   !parsed.varlen_verify_budget);
            continue;
        }
        assert(parsed.target_verify && parsed.dead_row_tau == .05f);
        if (parsed.quant == "fitq_hybrid") {
            assert(parsed.moe_balance == "auto");
            assert(parsed.draft_proposal_max_k == 5 && parsed.draft_verify_row_budget == 48);
        } else {
            assert(parsed.moe_balance == "ep");
            assert(parsed.tp_fused_ar && parsed.engram_prefetch && parsed.ram_kv_offload);
            assert(parsed.drafter_mode == "off" && parsed.prompt_lookup && parsed.suffix_draft &&
                   parsed.token_recycle && parsed.varlen_verify_budget);
        }
    }
    check_external();
    check_toggles();
    check_prefill_pipe();
    check_group(2,0,true);
    check_group(2,0,true,RamTest::Protected);
    check_group(2,0,true,RamTest::Eviction);
    check_group(2,0,false);
    check_group(4,0,false);
    check_group(1,15,true);
    check_group(2,63,true);
    check_group(3,63,true);
    snapshot_roundtrip();
    verify_protocol(false, false);
    verify_protocol(true, true);
    verify_protocol(true, false, 0.f);
    verify_protocol(true, false);
    using namespace hdlab;
    for (const char *name :
         {"deepseek-v4.1-flash", "deepseek-v41-flash", "deepseek_v41_flash", "deepseek-v4.1-flash-1214"}) {
        abi::ManifestSpec spec;
        spec.model = name;
        assert(spec.tp_fused_ar && spec.engram_prefetch && !spec.ram_kv_offload);
        spec.moe_balance = "hybrid_hot";
        try {
            abi::create_driver_from_manifest(spec);
            assert(false);
        } catch (const std::invalid_argument& e) {
            assert(std::string_view(e.what()) == dsv41::hybrid_hot_error);
        }
        spec.moe_balance = "auto";
        dsv41::Options options;
        options.device_ids = {1, 2};
        assert(options.use_fused_ring(false) && !options.use_fused_ring(true));
        for (auto mode : {"staged", "ce_ring", "host_mailbox"}) {
            options.comm_mode = comm::parse_comm_mode(mode);
            assert(!options.use_fused_ring(false));
        }
        auto driver = models::make_driver(name);
        if (!driver || !abi::create_driver_from_manifest(spec))
            return 1;
        auto o = abi::record<OpenC>();
        auto p = abi::record<ProbeC>();
        auto g = abi::record<GroupC>();
        o.generation = 1;
        o.device_count = 2;
        if (driver->probe(o, g, p).status_class != HDLAB_RECOVERABLE_REJECTED)
            return 2;
        spec.checkpoint_dir = std::getenv("HDLAB_DSV41_HOST_FIXTURE");
        driver = abi::create_driver_from_manifest(spec);
        int32_t ids[] = {0, 1, 1};
        o.device_ids = ids;
        o.device_count = 3;
        DeviceC devices[3]{};
        p.devices = devices;
        p.device_capacity = 3;
        assert(driver && driver->probe(o, g, p).code);
        ids[2] = 2;
        assert(!driver->probe(o, g, p).code && p.device_count == 3);
        auto c = abi::record<ArenaConfigC>();
        auto caps = abi::record<ModelCapsC>();
        RankCapsC ranks[3]{};
        caps.ranks = ranks;
        caps.rank_capacity = 3;
        c.chunk_tokens = 3072;
        c.n_active = 1;
        for (unsigned mode = 0; mode < 3; ++mode) {
            c.table_mode = mode;
            assert(!driver->query(g, c, caps).code && caps.rank_count == 3 && caps.vocab == 129280);
            for (unsigned r = 0; r < 3; ++r)
                assert(ranks[r].rank == r && ranks[r].usable_bytes == devices[r].available_bytes);
        }
        c.n_active = 16;
        c.graph_count = 2;
        c.graph_rows[0] = 1;
        c.graph_rows[1] = c.n_active;
        assert(!driver->query(g, c, caps).code);
        ++c.graph_rows[1];
        assert(driver->query(g, c, caps).code);
        c.graph_rows[1] = 1;
        assert(driver->query(g, c, caps).code);
        c.graph_rows[1] = 0;
        c.graph_count = 1;
        assert(!driver->query(g, c, caps).code);
        c.graph_count = c.graph_rows[0] = 0;
        c.n_pm = 1;
        c.pages = 4096;
        assert(!driver->query(g, c, caps).code && caps.context_tokens == 262144);
        c.pages = 8192;
        assert(!driver->query(g, c, caps).code && caps.context_tokens == 524288);
        constexpr size_t history = 8192 * 64;
        assert(ranks[0].F == ranks[1].F + dsv41::sampler_bytes(c.n_active + c.n_pm, history));
        assert(ranks[0].pinned_bytes == ranks[1].pinned_bytes + sizeof(dsv41::SampleStaging) +
                                            history * sizeof(unsigned));
        c.pages = 32768;
        assert(!driver->query(g, c, caps).code && caps.context_tokens == 1048576);
        assert(ranks[1].page_count == 32768);
        c.chunk_tokens = 8192;
        assert(!driver->query(g, c, caps).code);
        c.chunk_tokens = 16384;
        assert(!driver->query(g, c, caps).code);
        c.chunk_tokens = 16385;
        assert(driver->query(g, c, caps).code);
        assert(!driver->shutdown(g).code);
        spec.vision_enabled = true;
        if (abi::create_driver_from_manifest(spec))
            return 3;
    }
    puts("TP2 FITQ20 VRAM prefix, TP3 aliases, synthetic probe, placement and configuration checks passed");
}
