#include "dsv41_forward.hpp"
#include "dsv41_plan.hpp"
#include <thread>
#include <chrono>
#include <barrier>
#include <numeric>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <sched.h>
#include <unistd.h>

namespace hdlab::dsv41 {
namespace {
// Rank-local CUDA state can differ even when all workers inherit the same
// environment. Check the actual device and both collective crossovers here.
std::vector<std::string> launch_plan(int rank, const comm::Config &cfg, int &sms) {
    check(cudaSetDevice(rank));
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, rank));
    sms = device.multiProcessorCount;
    if (device.major != 8 || device.minor != 0 || device.multiProcessorCount < min_sm_count)
        throw std::runtime_error("TP3 requires SM80 and at least 108 SMs per rank");
    std::vector<std::string> plan{std::to_string(min_sm_count)};
    for (auto key :
         {"CUDA_MODULE_LOADING", "HDLAB_MHC_FN_BF16_CACHE", "HDLAB_SM80_MID_M_BM32", "HDLAB_MXFP8_ASYM_WAVE",
          "HDLAB_MXFP8_SMALL_SM_M128", "HDLAB_MXFP8_SMALL_SM_TUNE", "HDLAB_ROUTER_SMALL_M_MAX",
          "HDLAB_WOA_SPLITK", "HDLAB_DSV41_ASYM_TP3", "HDLAB_DSV41_MXFP4_INT8",
          "HDLAB_DSV41_MXFP4_INT8_MIN_M", "HDLAB_DSV41_HOST_EMBED", "HDLAB_DSV41_FUSED_PATH",
          "HDLAB_DSV41_CUDA_GRAPH", "HDLAB_DSV41_ATTN_SP", "HDLAB_DSV41_ATTN_SP_MIN_M",
          "HDLAB_DSV41_OVERLAP_SHARED"}) {
        auto value = std::getenv(key);
        plan.emplace_back(value ? std::string(key) + "=" + value : key);
    }
    for (unsigned n = 1; n <= cfg.max_rows; ++n) {
        Collective op{1, 0, 1, n, 5120, n > 8, CollectivePrecision::Bf16};
        auto expected = n < comm::bf16_staged_min_rows ? comm::Path::Bf16 : comm::Path::Bf16Staged;
        if (comm::path_for(cfg, op) != expected)
            throw std::runtime_error("BF16 crossover");
        op.precision = CollectivePrecision::BlockInt8;
        if (comm::path_for(cfg, op) != comm::Path::BlockInt8)
            throw std::runtime_error("INT8 plan");
        plan.emplace_back(std::to_string(woa_splitk(n)));
    }
    return plan;
}
struct Workers {
    std::barrier<> gate{4};
    std::thread threads[3];
    std::exception_ptr errors[3];
    std::function<void(int)> job;
    Workers() {
        try {
            for (int i = 0; i < 3; i++)
                threads[i] = std::thread([this, i] {
                    for (;;) {
                        gate.arrive_and_wait();
                        if (!job)
                            return;
                        try {
                            job(i);
                        } catch (const std::exception &e) {
                            fprintf(stderr, "rank %d: %s\n", i, e.what());
                            errors[i] = std::current_exception();
                        } catch (...) {
                            errors[i] = std::current_exception();
                        }
                        gate.arrive_and_wait();
                    }
                });
        } catch (...) {
            for (auto &t : threads)
                if (!t.joinable())
                    gate.arrive_and_drop();
            gate.arrive_and_wait();
            for (auto &t : threads)
                if (t.joinable())
                    t.join();
            throw;
        }
    }
    ~Workers() {
        job = {};
        gate.arrive_and_wait();
        for (auto &t : threads)
            t.join();
    }
    void finish() {
        gate.arrive_and_wait();
        job = {};
        for (auto &e : errors)
            if (e)
                std::rethrow_exception(e);
    }
    void run(std::function<void(int)> f) {
        job = std::move(f);
        gate.arrive_and_wait();
        finish();
    }
};
void pin(int rank) {
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus))
        return;
    std::vector<int> allowed, local;
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, &cpus))
            continue;
        allowed.push_back(cpu);
        auto path = "/sys/devices/system/node/node1/cpu" + std::to_string(cpu);
        if (!access(path.c_str(), F_OK))
            local.push_back(cpu);
    }
    auto &pool = local.empty() ? allowed : local;
    if (pool.empty())
        return;
    CPU_ZERO(&cpus);
    CPU_SET(pool[rank % pool.size()], &cpus);
    // Affinity is a hint. A container may narrow the mask during startup.
    (void)sched_setaffinity(0, sizeof(cpus), &cpus);
}
} // namespace
struct Engine::State {
    Options opt;
    HashTables hashes;
    std::unique_ptr<EngramTables> tables;
    std::vector<int> history[resident_slots];
    DraftState draft[resident_slots];
    int partitions = 1;
    uint64_t generation{};
    std::vector<uint16_t> host_embed;
    Rank ranks[3]{};
    Workers workers;
    bool failed = false;
    explicit State(Options o) : opt(o), hashes(o.tables) {
        partitions = o.slots;
        if (o.slots < 1 || o.slots > resident_slots || o.draft_max_active < 0 || o.draft_max_active > 16 ||
            !(o.confidence_threshold >= 0 && o.confidence_threshold <= 1) || (o.enable_dspark && o.rows < 6))
            throw std::invalid_argument("invalid DSpark configuration");
        if (o.rows < 1 || o.rows > 3072 || o.context < o.rows || o.context > max_position)
            throw std::invalid_argument("invalid capacity");
        int devices[]{0, 1, 2};
        comm::ProbeTable probe{};
        if (comm::probe_cuda(devices, probe) != comm::ProbeStatus::Ok ||
            comm::enable_cuda_peers(probe) != comm::ProbeStatus::Ok)
            throw std::runtime_error("TP3 peer topology");
        if (!getenv("CUDA_MODULE_LOADING") || std::string_view(getenv("CUDA_MODULE_LOADING")) != "EAGER")
            throw std::runtime_error("EAGER CUDA loading required");
        Config cfg(o.checkpoint, o.enable_dspark);
        std::array<float, 5376> confidence{};
        if (o.enable_dspark)
            confidence = validate_mtp(cfg);
        comm::Config cc{Topology::Tp3BlockInt8, Tp2Mode::Unset, unsigned(o.rows), 5120};
        cc.allow_bf16_override = true;
        cc.allgather_bytes_per_row = 10240;
        comm::RankBuffers buffers[3]{};
        std::vector<std::string> plans[3];
        std::array<int, 3> sms{};
        workers.run([&](int i) {
            pin(i);
            plans[i] = launch_plan(i, cc, sms[i]);
        });
        if (plans[0] != plans[1] || plans[0] != plans[2])
            throw std::runtime_error("replica launch plans disagree");
        timetable::Span weights("cb_dsv41_weights_load");
        auto options = ExecutionOptions::environment();
        if (options.host_embed)
            host_embed = load_embedding(cfg);
        auto plan = PartitionPlan::select(sms, std::getenv("HDLAB_DSV41_ASYM_TP3"));
        workers.run([&](int i) {
            ranks[i].options = options;
            ranks[i].sms = sms;
            ranks[i].host_embed = host_embed;
            ranks[i].init(i, opt, cfg, plan, sms[i], cc, buffers[i],
                          o.enable_dspark ? confidence.data() : nullptr);
        });
        weights.end();
        // Warm unlocked mappings after streaming the checkpoint, so file I/O
        // cannot evict the just-admitted table during initialization.
        {
            timetable::Span warm("cb_dsv41_engram_warm");
            tables = std::make_unique<EngramTables>(o.tables, o.rows, o.mode, o.cache);
        }
        workers.run([&](int i) {
            if (!ranks[i].comm.bind(cc, probe, i, buffers))
                throw std::runtime_error("collective bind");
        });
    }
    void broadcast(int layer, const std::vector<HashRow> &rows) {
        Destination dst[3];
        for (int i = 0; i < 3; i++)
            dst[i] = {i, ranks[i].rows[layer == 14], ranks[i].dma};
        timetable::Span lookup(layer == 1 ? "drv_engram_l1" : "drv_engram_l14");
        tables->broadcast(layer, rows, generation, dst);
    }
};
Engine::Engine(Options o) {
    timetable::Span init("cb_dsv41_init_total");
    state = std::make_unique<State>(o);
}
Engine::~Engine() = default;
void Engine::seed(int slot, std::span<const int> ids) {
    auto &h = state->history[slot];
    h.insert(h.end(), ids.begin(), ids.end());
}
void Engine::checkpoint(int slot, int length, bool restore, uint8_t *base, size_t stride) {
    auto &s = *state;
    if (s.failed || (!restore && (s.history[slot].size() != size_t(length) ||
                                  (s.opt.enable_dspark && s.draft[slot].desynced))))
        throw std::runtime_error("incomplete prefix");
    s.failed = true;
    s.workers.run([&](int i) {
        auto &r = s.ranks[i];
        check(cudaSetDevice(i));
        transfer_prefix(r, slot, s.partitions, length, s.opt.enable_dspark, restore, base + i * stride,
                        [&](uint8_t *host, void *device, size_t bytes) {
                            if (restore)
                                check(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, r.st));
                            else
                                check(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, r.st));
                        });
        check(cudaStreamSynchronize(r.st));
    });
    if (restore) {
        s.history[slot].clear(); // worker follows RESTORE with chunked SEED
        s.draft[slot] = {};
    }
    s.failed = false;
}
void Engine::placement(TableMode mode) {
    auto &s = *state;
    s.tables.reset();
    s.tables = std::make_unique<EngramTables>(s.opt.tables, s.opt.rows, mode, s.opt.cache);
    s.opt.mode = mode;
}
uint64_t Engine::sequence() const {
    return state->ranks[0].seq;
}
const BFloat *Engine::taps(int rank) const {
    return rank >= 0 && rank < 3 ? state->ranks[rank].taps : nullptr;
}
Output Engine::forward_raw(std::span<const int> input, bool reset, bool full, bool timing, Sampling sampling,
                           bool batch) {
    auto &s = *state;
    int count = batch ? int(input.size()) : 1;
    if (count < 1 || count > 16 || (!reset && count != s.partitions))
        throw std::invalid_argument("invalid decode batch");
    if (reset)
        s.partitions = count;
    std::vector<Request> requests;
    for (int i = 0; i < count; i++)
        requests.push_back({i, batch ? input.subspan(i, 1) : input, sampling, reset});
    auto results = step(Phase::Target, requests, full, timing);
    for (int i = 1; i < count; i++) {
        results[0].tokens.push_back(results[i].token);
        results[0].logits.insert(results[0].logits.end(), results[i].logits.begin(), results[i].logits.end());
    }
    return std::move(results[0]);
}
std::vector<Output> Engine::step(Phase phase, std::span<const Request> requests, bool full, bool timing) {
    auto &s = *state;
    const auto ctx = timetable::sink ? timetable::current : timetable::Context{};
    using Clock = std::chrono::steady_clock;
    auto started = timing ? Clock::now() : Clock::time_point{};
    bool proposing = phase == Phase::Propose, verifying = phase == Phase::Verify;
    if (s.failed || !s.tables || requests.empty() || requests.size() > unsigned(s.partitions) ||
        ((proposing || verifying) && !s.opt.enable_dspark) || (full && phase != Phase::Target && !verifying))
        throw std::invalid_argument("invalid step");
    int limit = s.partitions == 1 ? s.opt.context : s.opt.context / (128 * s.partitions) * 128;
    std::vector<Output> outputs(requests.size());
    std::vector<Segment> segments;
    std::vector<HashRow> hashes;
    std::vector<int> input;
    std::vector<int> indices;
    bool seen[resident_slots]{};
    timetable::Span prep("drv_hash_prep", "", proposing ? timetable::Context{} : ctx);
    for (unsigned i = 0; i < requests.size(); i++) {
        auto [slot, ids, sampling, reset] = requests[i];
        if (slot < 0 || slot >= s.partitions || seen[slot] || ids.empty() ||
            ids.size() > unsigned(s.opt.rows) || (proposing && ids.size() != 1) ||
            (verifying && ids.size() > 6) || (reset && (proposing || verifying)) ||
            std::any_of(ids.begin(), ids.end(), [](int t) { return unsigned(t) >= 129280; }) ||
            !std::isfinite(sampling.temperature) || sampling.temperature < 0 ||
            (sampling.temperature > 0 && !(sampling.top_p > 0 && sampling.top_p <= 1)))
            throw std::invalid_argument("invalid slot");
        seen[slot] = true;
        auto &history = s.history[slot];
        int start = reset ? 0 : history.size();
        auto state = reset ? DraftState{} : s.draft[slot];
        // Always build the reusable prefill state, even when the decode gate is closed.
        bool ingest = s.opt.enable_dspark && (phase == Phase::Prefill ||
                                              state.enabled(int(requests.size()), s.opt.draft_max_active));
        if (proposing && !ingest) {
            s.draft[slot] = state;
            continue;
        }
        if (proposing && (!start || start + block_size > limit))
            continue;
        int length = proposing ? block_size : ids.size();
        if (start + length > limit || input.size() + length > unsigned(s.opt.rows))
            throw std::invalid_argument("slot capacity");
        indices.push_back(i);
        segments.push_back({slot, int(input.size()), start, length, sampling, ingest});
        input.insert(input.end(), ids.begin(), ids.end());
        if (proposing)
            input.insert(input.end(), block_size - 1, noise_token);
        else {
            // Four-gram hashes depend on at most three committed predecessors.
            int tail = std::min(3, start);
            std::vector<int> suffix(history.end() - tail, history.end());
            suffix.insert(suffix.end(), ids.begin(), ids.end());
            auto rows = s.hashes.suffix(suffix, tail);
            hashes.insert(hashes.end(), rows.begin(), rows.end());
        }
    }
    prep.end();
    auto finish_timing = [&] {
        if (!timing)
            return;
        double wall = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
        for (auto &output : outputs) {
            output.wall_ms = wall;
            auto &ms = output.profile_ms;
            ms[ProfHostGap] = std::max(0.0, wall - std::accumulate(ms.begin(), ms.begin() + ProfHostGap, 0.0));
        }
    };
    if (segments.empty()) {
        finish_timing();
        return outputs;
    }
    s.failed = true;
    std::array<std::promise<void>, 2> done;
    const std::array ready{done[0].get_future().share(), done[1].get_future().share()};
    if (!proposing)
        ++s.generation;
    // Publish each event before workers enqueue its stream dependency.
    int pending = 0;
    if (!s.ranks[0].options.async_engram_l1) {
        if (!proposing)
            s.broadcast(1, hashes);
        done[0].set_value();
        pending = 1;
    }
    s.workers.job = [&](int i) {
        StepContext context(ctx);
        s.ranks[i].run(input, segments, phase, s.partitions, s.opt, *s.tables, ready, full, timing);
    };
    s.workers.gate.arrive_and_wait();
    try {
        for (; pending < 2; ++pending) {
            if (!proposing)
                s.broadcast(pending ? 14 : 1, hashes);
            done[pending].set_value();
        }
    } catch (...) {
        for (; pending < 2; ++pending)
            done[pending].set_exception(std::current_exception());
    }
    timetable::Span join("drv_rank_join");
    s.workers.finish();
    const auto &result = s.ranks[0].out;
    for (int i = 1; i < 3; i++) {
        const auto &other = s.ranks[i].out;
        if (result.tokens != other.tokens || result.confidence != other.confidence)
            throw std::runtime_error("argmax mismatch");
        for (int j = 0; j < 120; j++)
            if (result.hashes[j] != other.hashes[j])
                throw std::runtime_error("rank mismatch layer " + std::to_string(j / 3) + " component " +
                                         std::to_string(j % 3));
    }
    join.end();
    for (unsigned j = 0; j < segments.size(); j++) {
        auto seg = segments[j];
        auto &output = outputs[indices[j]];
        output.graph_launches = result.graph_launches;
        output.hashes = result.hashes;
        output.panels = result.panels;
        output.milliseconds = result.milliseconds;
        output.profile_ms = result.profile_ms;
        if (full) {
            int first_row = verifying ? seg.row : int(j);
            int count = verifying ? seg.length : 1;
            output.logits.reserve(count * 129280);
            for (int row = first_row; row < first_row + count; ++row) {
                for (auto &rank : s.ranks) {
                    int width = rank.plan.head[rank.id].rows;
                    auto first = rank.out.logits.begin() + row * width;
                    output.logits.insert(output.logits.end(), first, first + width);
                }
            }
        }
        if (proposing) {
            auto p = result.confidence.begin() + seg.row;
            int k = cutoff({&*p, 5}, s.opt.confidence_threshold);
            output.confidence.assign(p, p + k);
            output.tokens.assign(result.tokens.begin() + seg.row, result.tokens.begin() + seg.row + k);
            continue;
        }
        auto ids = std::span(input).subspan(seg.row, seg.length);
        auto target = std::span(result.tokens).subspan(verifying ? seg.row : j, verifying ? seg.length : 1);
        if (verifying)
            output.matched = accepted(ids.subspan(1), target);
        int keep = verifying ? output.matched + 1 : seg.length;
        auto &h = s.history[seg.slot];
        h.resize(seg.start);
        h.insert(h.end(), ids.begin(), ids.begin() + keep);
        s.draft[seg.slot].desynced = !seg.ingest;
        output.tokens.assign(target.begin(), target.begin() + output.matched + 1);
        output.token = output.tokens.back();
    }
    s.failed = false;
    finish_timing();
    if (s.opt.timetable_detail) {
        // Host gap is available only after the join. Pack sums backwards
        // from the same rank-zero fence used by the chronological stages.
        static constexpr const char *names[]{
            "gpu_embed", "gpu_mhc", "gpu_qkv", "gpu_comp_index", "gpu_mla", "gpu_wo",
            "gpu_attn_sp", "gpu_router", "gpu_fitq", "gpu_mxfp4", "gpu_shared", "gpu_allreduce",
            "gpu_engram", "gpu_head", "gpu_ingest", "gpu_host_gap"};
        static_assert(std::size(names) == ProfHostGap + 1);
        auto end = s.ranks[0].end_ns;
        for (int i = ProfHostGap; i >= 0; --i) {
            auto ns = uint64_t(outputs.front().profile_ms[i] * 1e6);
            if (ns) {
                timetable::sink(names[i], end - ns, end, ctx.step, ctx.rows, "bucket=sum");
                end -= ns;
            }
        }
    }
    return outputs;
}
} // namespace hdlab::dsv41
