#include "models/registry.hpp"
#include <cstdio>
#include "models/deepseek_v41_flash/dsv41_driver.hpp"
#include "comm/topology_probe.hpp"
#include <cassert>
#include <algorithm>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include "abi/manifest.hpp"

// Exercise the actual ABI state machine using deterministic host-only engine outputs.
namespace hdlab::dsv41 {
struct Engine::State {
    uint64_t seq{};
};
Engine::Engine(Options opt) : state(std::make_unique<State>()) {
    assert(opt.enable_dspark && opt.slots == 2);
}
Engine::~Engine() = default;
void Engine::seed(int slot, std::span<const int> ids) {
    assert(slot == 1 && ids.size() == 3);
}
void Engine::checkpoint(int slot, int length, bool restore, uint8_t *base, size_t stride) {
    assert(slot == 1 && length == 3);
    for (int i = 0; i < 3; i++) {
        auto *payload = base + i * stride + snapshot_header;
        if (restore)
            assert(*payload == i + 1);
        else
            *payload = i + 1;
    }
}
uint64_t Engine::sequence() const {
    return state->seq;
}
std::vector<Output> Engine::step(Phase phase, std::span<const Request> requests, bool, bool) {
    ++state->seq;
    assert(requests.size() == 1);
    auto &req = requests.front();
    assert(req.slot == 1);
    Output out;
    if (phase == Phase::Propose) {
        out.tokens = {4, 5};
        out.confidence = {.75f, .5f};
        assert(req.input.size() == 1 && req.input[0] == 3);
    } else if (phase == Phase::Verify) {
        assert(req.sampling.seed == 141 && req.input.size() == 3 && req.input[2] == 5);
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
    assert(ids.size() == 3);
    topology.count = 3;
    for (unsigned i = 0; i < 3; ++i) {
        assert(ids[i] == int(i));
        auto &d = topology.devices[i];
        d = abi::record<DeviceC>();
        d.rank = d.device_id = i;
        d.sm_count = 108;
        d.available_bytes = d.total_bytes = 80ull << 30;
        d.peer_mask = 7 ^ (1u << i);
    }
    return ProbeStatus::Ok;
}
bool export_probe(const ProbeTable &topology, ProbeC &out) {
    if (!out.devices || out.device_capacity < topology.count)
        return false;
    out.device_count = topology.count;
    std::copy_n(topology.devices, topology.count, out.devices);
    return true;
}
} // namespace hdlab::comm
void verify_protocol() {
    using namespace hdlab;
    using abi::record;
    abi::ManifestSpec spec;
    spec.raw_manifest =
        R"({"model":"deepseek-v41-flash","draft":"native-dspark","drafter":"native-dspark","engram_dir":"/tables","dspark_confidence_threshold":0.25,"draft_max_active":1,"quant":"fitq_hybrid","table_mode":"hybrid"})";
    assert(abi::detail::ManifestReader(spec).parse() && spec.ple_table_path == "/tables" &&
           spec.confidence_threshold == 0.25f);
    spec.checkpoint_dir = "fixture";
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
    assert(driver && !driver->probe(o, g, probe).code && probe.feature_bits == 16);
    auto config = record<ArenaConfigC>();
    close(o.bundle_fd);
    config.n_active = 2;
    config.table_mode = 1;
    config.pages = 64;
    config.chunk_tokens = 128;
    config.draft_mask = 8;
    config.max_k = 5;
    auto caps = record<ModelCapsC>();
    RankCapsC ranks[3]{};
    caps.ranks = ranks;
    caps.rank_capacity = 3;
    assert(!driver->query(g, config, caps).code && caps.feature_bits == 16);
    auto layout = record<ArenaLayoutC>();
    layout.ranks = ranks;
    layout.rank_capacity = 3;
    assert(!driver->init(g, config, caps.layout_id, layout).code && !driver->seal(g).code);
    auto plan = record<StepPlanC>();
    auto d = record<SlotStepDescC>();
    d.op = 1;
    d.slot_id = 1;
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
        assert(!driver->step(g, plan, result).code);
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
    run();
    assert(slot.new_committed_pos == 1 && !result.num_tokens);
    rows[0].position = 1;
    d.draft_k = 2;
    plan.draft_strategy = 8;
    plan.step_kind = 3;
    run();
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
    const auto defaults = d.sampler;
    auto unsupported = [&](auto &field, auto value) {
        field = value;
        assert(driver->step(g, plan, result).code == 2);
        d.sampler = defaults;
    };
    unsupported(d.sampler.logprobs_requested, 1);
    unsupported(d.sampler.logprobs_k, 1);
    unsupported(d.sampler.min_p, .1f);
    unsupported(d.sampler.presence_penalty, -.5f);
    unsupported(d.sampler.frequency_penalty, .5f);
    unsupported(d.sampler.repetition_penalty, 0.f);
    unsupported(d.sampler.repetition_penalty, 1.1f);
    run();
    assert(slot.accepted_count == 1 && result.num_tokens == 2 && slot.pending_index == 1);
    assert(slot.new_committed_pos == 3 && slot.rollback_token_cursor == 3 && slot.state_restore_cursor == 3);
    assert(tokens[0].flags == 1 && tokens[1].flags == 2 && tokens[1].source_row == 1 &&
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
    auto ref = record<PageRefC>();
    op.pages = &ref;
    op.page_count = 1;
    op.shm_bytes = 3 * (caps.bundle_state_bytes[0] + caps.bundle_page_bytes[0]);
    auto transfer = [&] {
        auto id = record<TransferIdC>();
        auto c = record<CompletionC>();
        assert(!driver->enqueue(g, op, id).code);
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
int main() {
    snapshot_roundtrip();
    verify_protocol();
    using namespace hdlab;
    for (const char *name :
         {"deepseek-v4.1-flash", "deepseek-v41-flash", "deepseek_v41_flash", "deepseek-v4.1-flash-1214"}) {
        abi::ManifestSpec spec;
        spec.model = name;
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
        spec.checkpoint_dir = "fixture";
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
        c.chunk_tokens = 3073;
        assert(driver->query(g, c, caps).code);
        assert(!driver->shutdown(g).code);
        spec.vision_enabled = true;
        if (abi::create_driver_from_manifest(spec))
            return 3;
    }
    puts("TP3 aliases, synthetic three-rank probe, placement and configuration checks passed");
}
