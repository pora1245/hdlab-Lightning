#include "dsv41_forward.hpp"
#include "dsv41_plan.hpp"
#include "dsv41_weight_plan.hpp"
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
#include "quant/fitq20/fitq20_json.hpp"
#endif
#include "dsv41_ram_kv.hpp"
#include <thread>
#include <deque>
#include <mutex>
#include <fstream>
#include <cctype>
#include <chrono>
#include <barrier>
#include <numeric>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <sched.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/mempolicy.h>
#include <charconv>
#include <cstring>

namespace hdlab::dsv41 {
namespace {
// Rank-local CUDA state can differ even when all workers inherit the same
// environment. Check the actual device and both collective crossovers here.
std::vector<std::string> launch_plan(int rank, const comm::Config &cfg, int &sms) {
    check(cudaSetDevice(rank));
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, rank));
    sms = device.multiProcessorCount;
    if (device.major < 8 || device.multiProcessorCount <= 0)
        throw std::runtime_error("DeepSeek requires NVIDIA Ampere (SM 8.0) or newer");
    std::vector<std::string> plan{std::to_string(runtime_group_min_sm())};
    append_launch_environment(plan);
    for (unsigned n = 1; n <= cfg.max_rows; ++n) {
        Collective op{1, 0, 1, n, 5120, n > 8, CollectivePrecision::Bf16};
        op.precision = CollectivePrecision::Default;
        auto path = comm::transfer_path_for(cfg, op);
        if (path == comm::Path::Invalid) throw std::runtime_error("collective plan");
        plan.emplace_back(std::to_string(unsigned(path)));
        plan.emplace_back(std::to_string(woa_splitk(n)));
    }
    return plan;
}
struct Workers {
    std::barrier<> gate;
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors;
    std::function<void(int)> job;
    explicit Workers(int n) : gate(n + 1), threads(n), errors(n) {
        try {
            for (int i = 0; i < n; i++)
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
void pin(int rank, int device, int ranks, std::vector<int>& helpers) {
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus))
        return;
    std::vector<int> allowed, local;
    char bus[32]{};
    int node = -1;
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), device) == cudaSuccess) {
        for (char &c : bus) c = std::tolower(static_cast<unsigned char>(c));
        std::ifstream(std::string("/sys/bus/pci/devices/") + bus + "/numa_node") >> node;
    }
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, &cpus))
            continue;
        allowed.push_back(cpu);
        auto path = "/sys/devices/system/node/node" + std::to_string(node) + "/cpu" + std::to_string(cpu);
        if (!access(path.c_str(), F_OK))
            local.push_back(cpu);
    }
    auto &pool = local.empty() ? allowed : local;
    if (pool.empty())
        return;
    // Capture rank-disjoint NUMA-local CPUs before narrowing this thread.
    // Otherwise all child memcpy threads inherit a single-core affinity.
    for (size_t i = ranks + rank; i < pool.size(); i += ranks)
        helpers.push_back(pool[i]);
    CPU_ZERO(&cpus);
    CPU_SET(pool[rank % pool.size()], &cpus);
    // Affinity is a hint. A container may narrow the mask during startup.
    (void)sched_setaffinity(0, sizeof(cpus), &cpus);
}
} // namespace
// A physical page is striped over the four compressed KV/index planes.
template<class Copy>
void visit_page(Rank &rank, int page, Copy copy) {
    size_t offset = 0;
    for (int j = 0; j < 4; ++j) {
        auto plane = [&](Pages p, int stride) {
            size_t n = size_t(p.size) * stride;
            copy(offset, p.data + page_byte_offset(page, p.size, stride), n);
            offset += n;
        };
        plane(rank.keys[j], key_stride);
        plane(rank.indices[j], index_stride);
    }
}

// One bounded pinned staging lease shared by all bundles of a rank.
// Each DMA callback enqueues the eight planes. Only drain waits for them.
struct ParkedPrefix {
    uint8_t* pinned{};
    ~ParkedPrefix() { if (pinned) cudaFreeHost(pinned); }

    static void begin(Rank &rank) {
        check(cudaEventRecord(rank.kv_fence, rank.st));
        check(cudaStreamWaitEvent(rank.dma, rank.kv_fence, 0));
    }
    static bool transfer(void* context, RamKvWarehouse::Direction dir, void* dst, const void* src, size_t) {
        auto& rank = *static_cast<Rank*>(context);
        const bool save = dir == RamKvWarehouse::Direction::D2H;
        const int page = *static_cast<const int*>(save ? src : dst);
        visit_page(rank, page, [&](size_t offset, void* ptr, size_t n) {
            if (save)
                check(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + offset, ptr, n, cudaMemcpyDeviceToHost, rank.dma));
            else
                check(cudaMemcpyAsync(ptr, static_cast<const uint8_t*>(src) + offset, n, cudaMemcpyHostToDevice, rank.dma));
        });
        return true;
    }
    static bool drain(void* context) {
        auto &rank = *static_cast<Rank*>(context);
        // The host may reuse the pinned bounce buffer after this event.
        check(cudaEventRecord(rank.kv_fence, rank.dma));
        check(cudaEventSynchronize(rank.kv_fence));
        return true;
    }
    static std::vector<void*> handles(std::span<int> pages) {
        std::vector<void*> ptrs;
        ptrs.reserve(pages.size());
        for (int& page : pages) ptrs.push_back(&page);
        return ptrs;
    }
    void mount(RamKvCatalog& catalog, const KvVariant& key, std::span<const int> logical, std::span<const int> pages) {
        auto* warehouse = catalog.find(key);
        std::vector<int> ids(pages.begin(), pages.end());
        if (!warehouse || !warehouse->mount(key, logical, handles(ids)))
            throw std::runtime_error("missing or stale RAM KV bundle");
    }
    void exchange(RamKvCatalog& catalog, Rank& rank, KvVariant key, std::span<const int> pages,
                  bool restore, uint8_t* base, size_t extent, bool draft, size_t bounce) {
        key.rank = rank.id;
        if (restore) {
            std::vector<int> logical(pages.size());
            std::iota(logical.begin(), logical.end(), 0);
            mount(catalog, key, logical, pages);
        } else {
            std::vector<int> ids(pages.begin(), pages.end());
            const auto state_bytes = snapshot_state(draft);
            const bool stored = catalog.park(key, uintptr_t(base), extent, handles(ids),
                                             {pinned + state_bytes, bounce - state_bytes}, transfer, &rank, drain);
            if (!stored) throw std::runtime_error("RAM KV transfer failed");
        }
    }
};

// Each execution owns its transport, sampling exchange, host threads and all
// transient buffers. Priority ranks borrow persistent state from the primary.
struct Engine::Execution {
    Options opt;
    SampleExchange exchange;
    TpFusedRing fused_ring{};
    std::deque<Rank> ranks;
    Workers workers;
    std::unique_ptr<EngramTables> tables;
    uint64_t generation{};
    std::vector<HashRow> prefill_hashes;
    bool failed = false;
    explicit Execution(const Options &o, Execution *primary = nullptr)
        : opt(o), workers(o.device_ids.size()) {
        if (primary) opt.rows = o.priority_rows();
        prefill_hashes.resize(opt.rows);
        exchange.ready.resize(o.device_ids.size());
        for (size_t i = 0; i < o.device_ids.size(); ++i)
            ranks.emplace_back(primary ? &primary->ranks[i] : nullptr);
    }

    void bind(const comm::ProbeTable &probe, std::span<comm::RankBuffers> buffers) {
        std::vector<comm::RankBuffers> slices;
        if (opt.use_slices())
            for (auto &rank : ranks) slices.push_back(rank.slice_buffers);
        workers.run([&](int i) {
            auto &rank = ranks[i];
            if (!slices.empty()) {
                if (!rank.slice_comm.bind(opt.slice_config(), probe, i, slices))
                    throw std::runtime_error("slice bind");
                rank.comm.set_slice_lane(rank.slice_comm);
            }
            if (!rank.comm.bind(opt.collective_config(), probe, i, buffers))
                throw std::runtime_error("collective bind");
        });
    }
};

void Engine::prepare_green(Options &opt, const std::vector<int> &sms) {
    opt.green_probed = true;
    opt.green_lanes.clear();
    auto plan = opt.worker_plan(sms);
    if (!plan.active) return;
    int previous;
    check(cudaGetDevice(&previous));
    struct RestoreDevice {
        int device;
        ~RestoreDevice() { cudaSetDevice(device); }
    } restore{previous};
    std::vector<std::shared_ptr<GreenContextLane>> lanes;
    for (const auto &split : plan.ranks) {
        check(cudaSetDevice(split.device_id));
        auto lane = std::make_shared<GreenContextLane>();
        if (!lane->init(split) || !lane->active()) return;
        lanes.push_back(std::move(lane));
    }
    opt.green_lanes = std::move(lanes);
}

struct Engine::State : Execution {
    HashTables hashes;
    std::vector<std::vector<int>> history;
    std::vector<CedProgress> ced;
    std::vector<DraftState> draft;
    std::vector<ProposalBinding> proposals;
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
    std::vector<DomainDrafterSwitcher> domains;
    std::vector<std::string> pieces;
    std::shared_ptr<ExtDrafterRank> general, korean, eagle;
    void observe(int slot, std::span<const int> ids, bool reset) {
        if (!korean) return;
        if (reset) domains[slot] = DomainDrafterSwitcher(general, korean);
        for (int id : ids) domains[slot].update(pieces.at(id));
    }
    static bool byte_level(const fitq20::detail::Json &decoder) {
        if (!decoder.is_object()) return false;
        auto type = decoder.find("type");
        if (!type) return false;
        if (type->str == "ByteLevel") return true;
        auto children = decoder.find("decoders");
        return type->str == "Sequence" && children &&
               std::any_of(children->items.begin(), children->items.end(), byte_level);
    }
    void init_domains() {
        for (auto &r : ranks.front().external) {
            if (r.role == ExternalModel::General) general = r.model;
            if (r.role == ExternalModel::Korean) korean = r.model;
            if (r.role == ExternalModel::Batch) eagle = r.model;
        }
        for (int i = 0; i < opt.slots; ++i) domains.emplace_back(general, korean);
        if (!korean) return;
        pieces.resize(sample_vocab);
        std::ifstream file(opt.checkpoint + "/tokenizer.json");
        if (!file) throw std::runtime_error("dual domain routing requires target tokenizer.json");
        std::string data((std::istreambuf_iterator<char>(file)), {});
        auto json = fitq20::detail::RelaxedJsonParser(data).parse_header();
        const auto *decoder = json.find("decoder");
        const bool decode = decoder && byte_level(*decoder);
        for (auto &[piece, id] : json.at("model").at("vocab").object)
            if (id.as_u64() < pieces.size())
                pieces[id.as_u64()] = decode ? decode_byte_level_bpe(piece) : piece;
        if (const auto *added = json.find("added_tokens"))
            for (const auto &token : added->items) {
                auto id = token.at("id").as_u64();
                if (id < pieces.size()) pieces[id] = token.at("content").str;
            }
    }
    void propose(Execution &exec, std::span<const Request> requests, int active, std::span<Output> outputs) {
        auto &ranks = exec.ranks;
        auto &workers = exec.workers;
        if (active > opt.draft_max_active) return;
        // Group compatible blocks without changing the coordinator's slot order.
        std::map<std::tuple<int, unsigned, int>, std::vector<ExternalSlot>> groups;
        auto &primary = ranks.front().owner ? *ranks.front().owner : ranks.front();
        const bool dp = opt.replicate_full_attn && opt.attn_mode != AttnModePolicy::Tp && tp_size > 1;
        auto &models = ranks.front().external;
        for (unsigned i = 0; i < requests.size(); ++i) {
            const auto &q = requests[i];
            int slot = q.slot, start = history[slot].size();
            if (!start || draft[slot].desynced || start >= opt.slot_limit(partitions)) continue;
            auto route = DualDrafterRouter::route(active, q.priority, dp, domains[slot], eagle.get(), false);
            if (!route.rank) continue;
            int model = std::find_if(models.begin(), models.end(), [&](auto &r) {
                return r.model.get() == route.rank;
            }) - models.begin();
            unsigned k = std::min({route.k, unsigned(opt.draft_proposal_max_k), q.sampling.draft_limit,
                                   unsigned(opt.slot_limit(partitions) - start)});
            int owner = route.rank->config.sparse_mla ? primary.selection_owner[slot] : 0;
            if (k) groups[{model, k, owner}].push_back({slot, q.input.front(), start, i});
        }
        for (const auto &[key, slots] : groups) {
            auto [model, k, owner] = key;
            unsigned rows = k * slots.size();
            const int producers = models[model].model->config.shares_target_lm_head && !opt.replicate_lm_head ? tp_size : 1;
            std::vector<ExtDraftStep> steps(producers * rows);
            std::vector<DraftProposal> distributions(opt.relax.fuzzy_js_max > 0 ? rows : 0);
            workers.run([&](int i) {
                auto &r = ranks[i];
                check(cudaSetDevice(r.device));
                auto result = std::span(steps);
                if (producers > 1) result = result.subspan(i * rows, rows);
                else if (i != owner) result = {};
                r.propose_external(model, slots, k, opt.confidence_threshold, result);
            });
            for (unsigned b = 0; b < slots.size(); ++b) {
                auto &out = outputs[slots[b].output_index];
                for (unsigned j = b * k; j < (b + 1) * k; ++j) {
                    const auto *best = &steps[j];
                    for (int i = 1; i < producers; ++i) {
                        auto &item = steps[i * rows + j];
                        if (item.logits[0] > best->logits[0] ||
                            (item.logits[0] == best->logits[0] && item.tokens[0] < best->tokens[0])) best = &item;
                    }
                    if (!(best->confidence >= opt.confidence_threshold) || unsigned(best->tokens[0]) >= sample_vocab)
                        break;
                    if (!distributions.empty()) {
                        auto &q = distributions[j];
                        q = external_distribution(std::span(steps).subspan(j), rows, sample_vocab);
                        if (!q.count || q.chosen_id != best->tokens[0]) break;
                    }
                    out.tokens.push_back(best->tokens[0]);
                    out.confidence.push_back(best->confidence);
                }
                if (requests[slots[b].output_index].sampling.ddtree && !out.tokens.empty()) {
                    for (unsigned j = 0; j < out.tokens.size(); ++j) out.parents.push_back(j);
                    // Reserve the last node for the best alternate root.
                    // The remaining nodes preserve the trained primary chain.
                    if (out.tokens.size() >= 2) {
                        auto alt = external_distribution(std::span(steps).subspan(b*k),rows,sample_vocab);
                        if (alt.count >= 2) {
                            out.tokens.back() = alt.ids[1];
                            out.confidence.back() = alt.probs[1];
                            out.parents.back() = 0;
                        }
                    }
                    continue;
                }
                if (!distributions.empty() && !out.tokens.empty()) {
                    const auto &slot = slots[b];
                    const auto &draw = requests[slot.output_index].sampling;
                    auto &binding = proposals[slot.slot];
                    binding = {slot.slot, slot.start, slot.anchor, int(out.tokens.size()),
                               draw.slot_generation, draw.proposal_generation};
                    std::copy(out.tokens.begin(), out.tokens.end(), binding.tokens);
                }
            }
            // The coordinator broadcasts the returned IDs as Verify inputs.
            // Fuzzy JS additionally needs identical sparse support on each GPU.
            if (!distributions.empty()) workers.run([&](int i) {
                auto &rank = ranks[i];
                check(cudaSetDevice(rank.device));
                for (unsigned b = 0; b < slots.size(); ++b) {
                    auto count = outputs[slots[b].output_index].tokens.size();
                    if (count) check(cudaMemcpyAsync(rank.slot_proposals + slots[b].slot * rank.controls.k,
                        distributions.data() + b * k, count * sizeof(DraftProposal), cudaMemcpyHostToDevice, rank.st));
                }
                check(cudaStreamSynchronize(rank.st));
            });
        }
    }
#endif
    int partitions = 1;
    std::vector<uint16_t> host_embed;
    struct LockedEmbedding {
        void* data{};
        size_t bytes{};
        ~LockedEmbedding() { if (data) munmap(data, bytes); }
        std::span<const uint16_t> scales;
        const uint8_t* codes{};
#if HDLAB_ENABLE_QUANT_FITQ20
        void load(const Config& cfg, std::string_view node) {
            unsigned id{};
            auto [end, ec] = std::from_chars(node.data(), node.data()+node.size(), id);
            if (ec != std::errc{} || end != node.data()+node.size() || id >= sizeof(unsigned long)*8)
                throw std::invalid_argument("invalid host embedding NUMA node");
            auto ws = fitq20::Container::open(cfg.root, {.verify = fitq20::VerifyMode::Streamed});
            const auto& t = ws.tensor("embed.weight");
            ws.verify_tensor(t.name);
            if (t.kind != fitq20::Kind::Int8Row ||
                t.shape != std::vector<uint64_t>{uint64_t(cfg.vocab_size), uint64_t(cfg.hidden_size)})
                throw std::runtime_error("locked host embedding requires Int8Row");
            auto& values = t.part("u8");
            auto& scale = t.part("scale");
            bytes = (values.nbytes + scale.nbytes + 4095) & ~4095ull;
            void* base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (base == MAP_FAILED) throw std::bad_alloc();
            data = base;
            unsigned long mask = 1ul << id;
            if (syscall(SYS_mbind, data, bytes, MPOL_BIND, &mask, id+2ul, 0ul) || mlock(data, bytes))
                throw std::system_error(errno, std::generic_category(), "mbind/mlock host embedding");
            auto* dst = static_cast<uint8_t*>(data);
            std::memcpy(dst, values.ptr, values.nbytes);
            std::memcpy(dst + values.nbytes, scale.ptr, scale.nbytes);
            ws.discard_tensor(t);
            codes = dst;
            scales = {reinterpret_cast<const uint16_t*>(dst + values.nbytes), size_t(cfg.vocab_size)};
            std::fprintf(stderr, "host_embed int8row numa=%u locked_bytes=%zu\n", id, bytes);
        }
#endif
    } locked;
    void bind_embedding(Rank& rank) {
        rank.host_embed = locked.codes ? locked.scales : std::span<const uint16_t>(host_embed);
        rank.embed_codes = locked.codes;
    }
    int tp_size;
    std::vector<ParkedPrefix> parked;
    GreenContextPlan green_plan;
    std::unique_ptr<Execution> priority_exec;
    std::ofstream replica_trace;
    std::mutex trace_mutex;
    explicit State(Options o) : Execution(o), hashes(o.tables), history(o.slots), ced(o.slots), draft(o.slots),
            proposals(o.slots), tp_size(o.device_ids.size()), parked(tp_size) {
        if (o.trace_replica_logits) {
            replica_trace.exceptions(std::ios::badbit | std::ios::failbit);
            replica_trace.open("/ram/tmp/replica.f32", std::ios::binary);
        }
        partitions = o.slots;
        comm::ProbeTable probe{};
        if (comm::probe_cuda(o.device_ids, probe) != comm::ProbeStatus::Ok)
            throw std::runtime_error("CUDA topology probe");
        cap_available_bytes(probe, opt.available_bytes);
        probe.host_mailbox_fallback = tp_size > 1 &&
            (comm::needs_host_mailbox(probe) || o.comm_mode == comm::CommMode::HostMailbox);
        if (comm::validate_topology_with_fallback(probe, probe.host_mailbox_fallback) != comm::ProbeStatus::Ok ||
            (tp_size > 1 && comm::enable_cuda_peers(probe) != comm::ProbeStatus::Ok))
            throw std::runtime_error("invalid peer topology");
        if (probe.host_mailbox_fallback) opt.comm_mode = comm::CommMode::HostMailbox;
        set_runtime_group_min_sm(comm::min_sm_count(probe));
        if (!getenv("CUDA_MODULE_LOADING") || std::string_view(getenv("CUDA_MODULE_LOADING")) != "EAGER")
            throw std::runtime_error("EAGER CUDA loading required");
        Config cfg(o.checkpoint, o.enable_dspark, o.format);
        opt.ced_geometry = cfg.ced;
        if (cfg.num_layers != 40 || cfg.hidden_size != 5120 || cfg.num_heads != 64 ||
            cfg.num_routed_experts != 384 || cfg.moe_intermediate_size != 2304 ||
            cfg.vocab_size != int(sample_vocab) || cfg.top_k != 6 ||
            std::count(cfg.kv.begin(), cfg.kv.end(), true) != 4)
            throw std::invalid_argument("unsupported forward geometry");
        std::array<float, 5376> confidence{};
#if HDLAB_DSV41_DRAFTER
        if (o.enable_dspark)
            confidence = validate_mtp(cfg);
#endif
        auto cc = opt.collective_config();
        std::vector<comm::RankBuffers> buffers(tp_size);
        std::vector<std::vector<std::string>> plans(tp_size);
        std::vector<int> sms(tp_size);
        workers.run([&](int i) {
            pin(i, o.device_ids[i], tp_size, ranks[i].embed_cpus);
            plans[i] = launch_plan(o.device_ids[i], cc, sms[i]);
            std::fprintf(stderr, "device_topology rank=%d device=%d sms=%d\n", i, o.device_ids[i], sms[i]);
        });
        if (!std::all_of(plans.begin(), plans.end(), [&](const auto &p) { return p == plans.front(); }))
            throw std::runtime_error("replica launch plans disagree");
        timetable::Span weights("cb_dsv41_weights_load");
        auto options = ExecutionOptions::environment();
        if (options.host_embed) {
#if HDLAB_ENABLE_QUANT_FITQ20
            const char* node = std::getenv("HDLAB_DSV41_HOST_EMBED_NUMA");
            if (node && cfg.format == CheckpointFormat::Fitq20) locked.load(cfg, node);
            else
#endif
                host_embed = load_embedding(cfg);
        }
        auto models = opt.open_external();
        if (opt.green_cfg.enabled && !opt.green_probed) Engine::prepare_green(opt, sms);
        green_plan = opt.worker_plan(sms);
        green_plan.active = green_plan.active && opt.green_lanes.size() == sms.size() &&
            std::all_of(opt.green_lanes.begin(), opt.green_lanes.end(), [](auto &lane) { return lane->active(); });
        if (opt.green_cfg.enabled && !green_plan.active) {
            std::fprintf(stderr, "warning: Green Context SM partition unavailable on one or more ranks, "
                                 "using full GPUs for all requests\n");
            green_plan = GreenContextPlan::compute(opt.device_ids,
                std::vector<uint32_t>(sms.begin(), sms.end()), {});
        }
        auto plan = PartitionPlan::select(sms, std::getenv("HDLAB_DSV41_ASYM_TP3"),
                                          cfg.vocab_size, cfg.moe_intermediate_size);
        if (!opt.placement_resolved) {
            // Standalone runs have no prior ABI query. Use the same byte model
            // with the requested context and a 512 MiB guard.
            auto placement = plan_weights(opt, sms, models);
            ArenaConfigC arena{};
            arena.pages = opt.pool_pages ? opt.pool_pages : (opt.context + 63) / 64;
            arena.guard_bytes = 512ull << 20;
            std::vector<RankCapsC> caps(tp_size);
            if (!plan_placement(opt, probe, arena, sms, placement, models, caps,
                                enabled_by_default("HDLAB_DSV41_PROB_DRAFT")))
                throw std::runtime_error("insufficient VRAM for attention and routed experts");
        }
        plan.replicate_lm_head = opt.replicate_lm_head;
        auto ep = opt.expert_counts.empty()
            ? ExpertPartitionPlan::build(cfg.num_routed_experts, cfg.moe_intermediate_size, sms, opt.moe_balance)
            : ExpertPartitionPlan::build_bounded(cfg.num_routed_experts, cfg.moe_intermediate_size,
                                                 sms, opt.moe_balance, opt.expert_counts);
        std::vector<int> worker_sms;
        for (const auto &split : green_plan.ranks) worker_sms.push_back(split.worker_sms);
        if (opt.use_fused_ring(probe.host_mailbox_fallback))
            fused_ring = TpFusedRing::plan(tp_size, o.rows, cfg.hidden_size);
        workers.run([&](int i) {
            ranks[i].exchange = &exchange;
            ranks[i].options = options;
            ranks[i].sms = sms;
            ranks[i].worker_sms = worker_sms;
            if (green_plan.active) ranks[i].lane = opt.green_lanes[i].get();
            bind_embedding(ranks[i]);
            ranks[i].replicate_full_attn = opt.replicate_full_attn;
            if (fused_ring.tp_size) ranks[i].fused_ring = &fused_ring;
            auto local_plan = plan;
            if (opt.shard_attn_weights) {
                auto heads = DynamicAttnScheduler::plan_step(1, sms, tp_size, false).ranks[i];
                local_plan.attn = {heads.head_begin, heads.head_count};
            }
            ranks[i].worker_sm = green_plan.ranks[i].worker_sms;
            ranks[i].init(i, opt, cfg, local_plan, ep, sms[i], cc, buffers[i],
                          o.enable_dspark ? confidence.data() : nullptr);
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
            ranks[i].init_external(opt, models);
#endif
#if HDLAB_ENABLE_QUANT_FITQ20
            if (opt.replicate_lm_head)
                std::fprintf(stderr, "rank_loaded rank=%d allocated=%zu budget=%zu\n",
                             i, ranks[i].mem.allocated, ranks[i].mem.limit);
#endif
            if (opt.bounce_bytes())
                check(cudaHostAlloc(&parked[i].pinned, opt.bounce_bytes(), cudaHostAllocDefault));
        });
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
        if (!models.empty()) init_domains();
#endif
        weights.end();
        // Warm unlocked mappings after streaming the checkpoint, so file I/O
        // cannot evict the just-admitted table during initialization.
        {
            timetable::Span warm("cb_dsv41_engram_warm");
            tables = std::make_unique<EngramTables>(o.tables, o.rows, o.device_ids, o.mode, o.cache);
        }
        bind(probe, buffers);
        if (green_plan.active) {
            priority_exec = std::make_unique<Execution>(opt, this);
            auto &high = *priority_exec;
            high.tables = std::make_unique<EngramTables>(o.tables, high.opt.rows, o.device_ids, o.mode,
                                                         o.cache, false, tables.get());
            if (opt.use_fused_ring(probe.host_mailbox_fallback))
                high.fused_ring = TpFusedRing::plan(tp_size, high.opt.rows, cfg.hidden_size);
            std::vector<comm::RankBuffers> priority_collective(tp_size);
            high.workers.run([&](int i) {
                pin(i + tp_size, opt.device_ids[i], tp_size, high.ranks[i].embed_cpus);
                auto &rank = high.ranks[i];
                rank.exchange = &high.exchange;
                rank.worker_sms = worker_sms;
                if (high.fused_ring.tp_size) rank.fused_ring = &high.fused_ring;
                rank.options = options;
                rank.sms = sms; // Static TP head ranges match the borrowed shards.
                bind_embedding(rank);
                rank.replicate_full_attn = opt.replicate_full_attn;
                // Borrowed allocations are charged to the primary. Enforce
                // the combined budget before allocating a second workspace.
                const auto budget = opt.rank_budget.at(i);
                const auto primary = ranks[i].mem.allocated;
                if (opt.format == CheckpointFormat::Fitq20) {
                    if (primary >= budget) throw std::runtime_error("no priority arena headroom");
                    rank.mem.limit = budget-primary;
                }
                rank.init(i, high.opt, cfg, ranks[i].plan, ep, green_plan.ranks[i].priority_sms,
                          high.opt.collective_config(), priority_collective[i], nullptr);
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
                rank.init_external(high.opt, models);
#endif
                std::fprintf(stderr,"green_loaded rank=%d rows=%d priority_sms=%d worker_sms=%d "
                             "primary=%zu priority=%zu budget=%zu\n",i,high.opt.rows,rank.local_sm,
                             worker_sms[i],primary,rank.mem.allocated,size_t(budget));
            });
            high.bind(probe, priority_collective);
        }
    }
    ~State() noexcept {
        // A failed step can leave consumers of the mapped Engram gates in flight.
        // Rank::drain selects its device. Drain both lanes before tables is freed.
        if (priority_exec)
            for (auto &rank : priority_exec->ranks) rank.drain();
        for (auto &rank : ranks) rank.drain();
    }
    void broadcast(Execution &exec, int layer, std::span<const HashRow> rows, bool prefill) {
        // Each execution owns staging, generation words and a lookup pool.
        const int j = layer == 14;
        const bool early = opt.engram_prefetch && !rows.empty();
        auto* tables = exec.tables.get();
        const auto generation = exec.generation;
        const bool captured = exec.ranks.front().step_generation != 0;
        std::vector<Destination> dst(tp_size);
        for (auto &rank : exec.ranks)
            dst[rank.id] = {rank.device, rank.rows[j], rank.dma,
                            captured ? nullptr : (early ? rank.engram_stream : rank.aux)};
        timetable::Span lookup(j ? "drv_engram_l14" : "drv_engram_l1");
        // Submit L1 immediately. Only large prefill can reuse its output for L14.
        const bool worker_wkv = prefill && early && rows.size() > batch_rows && !exec.ranks.front().partitioned;
        if (worker_wkv && j)
            for (auto& d : dst) d.gate_stream = d.stream;
        tables->broadcast(layer, rows, generation, dst);
        if (captured) return;
        for (auto &rank : exec.ranks) {
            if (j) rank.l14_generation = worker_wkv ? generation : 0;
            check(cudaSetDevice(rank.device));
            auto stream = dst[rank.id].gate_stream;
            if (rank.engram_begin[j] && !(j && worker_wkv))
                check(cudaEventRecord(rank.engram_begin[j],stream));
            // broadcast queued the DMA wait and gate release on the selected stream.
            // The event includes the projection, not only the DMA.
            if (!opt.engram_prefetch || (j && rows.size() > batch_rows))
                tables->wait(j, rank.id, stream);
            else if (engram_prefetch_wkv(tables->gate(j, rank.id), generation, rank.rows[j],
                                         rank.layer_views[layer].engram, rank.engram_e, rank.engram_kv[j],
                                         rows.size(), stream))
                throw std::runtime_error("Engram projection");
            check(cudaEventRecord(rank.engram_ready[j], stream));
        }
    }
};
Engine::Engine(Options o) : catalogs(make_catalogs(o)) {
    timetable::Span init("cb_dsv41_init_total");
    if (o.moe_balance == MoeBalanceMode::HybridHotReplica) throw std::invalid_argument(hybrid_hot_error);
#if !HDLAB_DSV41_EXPERIMENTAL
    if (o.cp_kv_degree > 1) throw std::invalid_argument("DCP requires HDLAB_DSV41_EXPERIMENTAL");
#endif
#if !HDLAB_DSV41_DRAFTER
    if (o.enable_dspark || o.external()) throw std::invalid_argument("drafter requires HDLAB_DSV41_DRAFTER");
#endif
    o.target_verify |= o.enable_dspark || o.external();
    if (!o.draft_proposal_max_k) o.draft_proposal_max_k = o.draft_max_k;
    o.draft_proposal_max_k = std::min(o.draft_proposal_max_k, o.draft_max_k);
    engram_devices(o.device_ids);
    if (o.slots < 1 || o.slots > max_resident_slots || o.draft_max_active < 0 ||
        o.draft_max_active > max_resident_slots || o.draft_max_k < 1 || o.draft_max_k > max_draft_k ||
        !(o.confidence_threshold >= 0 && o.confidence_threshold <= 1) ||
        o.draft_proposal_max_k < 1 || (o.target_verify && o.rows <= o.draft_max_k) ||
        o.rows < 1 || o.rows > max_chunk_tokens ||
        o.context < o.rows || o.context > max_position)
        throw std::invalid_argument("invalid engine capacity");
    state = std::make_unique<State>(o);
    // Capture the initial context bucket before seal. No leases, synthetic
    // history or real KV writes are required. Wider contexts remain lazy.
    const auto& r = state->ranks.front();
    if (r.options.cuda_graph && r.options.fast_mla && r.options.batch_index && o.batch_comp &&
        o.three_graph && !o.debug_check_rank_determinism && !o.timetable_detail &&
        !o.enable_dspark && !o.external() && o.cp_kv_degree == 1) {
        auto prewarm = [&](Execution& lane, int low, int high) {
            for (int n : core::DecodeGraphPolicy::rows) {
                if (n < low || n > high || !core::DecodeGraphPolicy::eligible(true, n, o.graph_min_rows,
                        std::min({o.graph_max_rows, o.head_rows(), o.slots, batch_rows}))) continue;
                std::vector<Request> dummy(n);
                for (int pass = 0; pass < 2; ++pass)
                    step_panel(lane, Phase::Target, dummy, false, false, n, true);
            }
        };
        prewarm(*state, 1, batch_rows);
        if (state->priority_exec) {
            for (auto& rank : state->ranks) rank.select_worker(true);
            for (int width : {256,1024,4096}) {
                if (width > 256 && width_bucket(o.context) < width) continue;
                for (auto& rank : state->priority_exec->ranks) rank.warm_capacity = width;
                for (auto& rank : state->ranks) rank.warm_capacity = width;
                prewarm(*state->priority_exec, 1, 4);
                prewarm(*state, 8, 32);
            }
            for (auto& rank : state->ranks) rank.select_worker(false);
        }
        std::fprintf(stderr, "decode_prewarm complete\n");
    }
}
Engine::~Engine() = default;
bool Engine::green_ctx_active() const { return state->green_plan.active; }
void Engine::seed(int slot, std::span<const int> ids) {
    state->proposals[slot] = {};
    auto &h = state->history[slot];
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
    state->observe(slot, ids, h.empty());
    if (state->opt.external()) state->draft[slot].desynced = true;
#endif
    h.insert(h.end(), ids.begin(), ids.end());
}
void Engine::bind_pages(int slot, int first, std::span<const int> ids) {
    auto &s = *state;
    for (auto &rank : s.ranks)
        if (!rank.page_tables.replace(slot, first, ids, s.opt.pool_pages))
            throw std::invalid_argument("invalid KV lease range");
}
void Engine::transfer_checkpoint(int slot, KvVariant key, bool restore, uint8_t *base, size_t stride) {
    const int length = key.tokens;
    auto &s = *state;
    if (s.failed || s.opt.ced_mode == CedMode::Fast || s.opt.external() ||
        (!restore && (s.ced[slot].floor || s.history[slot].size() != size_t(length) ||
                                  (s.opt.enable_dspark && s.draft[slot].desynced))))
        throw std::runtime_error("incomplete prefix");
    s.failed = true;
    s.workers.run([&](int i) {
        auto &r = s.ranks[i];
        check(cudaSetDevice(r.device));
        const bool parked = s.opt.pool_pages && s.opt.ram_kv_offload;
        auto stream = parked ? r.dma : r.st;
        if (parked) ParkedPrefix::begin(r);
        auto copy = [&](uint8_t *host, void *device, size_t bytes) {
            if (restore)
                check(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
            else
                check(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream));
        };
        auto image = base + i * stride;
        if (s.opt.pool_pages) {
            auto pages = r.page_tables.pages(slot);
            if (s.opt.ram_kv_offload) {
                const size_t count = (length + 63) / 64;
                if (pages.size() < count) throw std::runtime_error("missing RAM KV leases");
                // Keep state in the front of the pinned lease. Its async
                // transfers share the first page chunk's completion fence.
                auto* state_image = s.parked[i].pinned;
                const size_t state_bytes = snapshot_state(s.opt.enable_dspark);
                if (restore) std::memcpy(state_image, image, state_bytes);
                else std::memset(state_image, 0, state_bytes);
                transfer_prefix_impl(r, slot, 0, length, s.opt.enable_dspark, restore, state_image, copy, pages, true);
                s.parked[i].exchange(catalogs[i], r, key, pages.first(count), restore, base, s.tp_size * stride,
                                     s.opt.enable_dspark, s.opt.bounce_bytes());
                if (!restore) std::memcpy(image, state_image, state_bytes);
                return;
            }
            if (!transfer_prefix(r, slot, pages, length, s.opt.enable_dspark, restore, image, copy))
                throw std::runtime_error("invalid paged prefix");
        } else
            transfer_prefix(r, slot, s.partitions, length, s.opt.enable_dspark, restore, image, copy);
        check(cudaStreamSynchronize(r.st));
    });
    if (restore) {
        s.ced[slot] = {};
        s.history[slot].clear(); // worker follows RESTORE with chunked SEED
        s.draft[slot] = {};
        s.proposals[slot] = {};
    }
    s.failed = false;
}
void Engine::mount_ram_kv_window(std::span<const KvVariant> parts, int slot, const RamWindow& result) {
    auto& s = *state;
    if (s.failed || slot < 0 || slot >= s.opt.slots || !s.history[slot].empty())
        throw std::invalid_argument("invalid RAM KV mount target");
    const auto n = result.logical_pages.size();
    for (int i = 0; i < s.tp_size; ++i) {
        if (s.ranks[i].page_tables.pages(slot).size() < n)
            throw std::runtime_error("missing RAM KV destination leases");
        for (auto key : parts) {
            key.rank = i;
            if (!catalogs[i].find(key)) throw std::runtime_error("missing RAM KV bundle");
        }
    }
    s.workers.run([&](int i) {
        auto& r = s.ranks[i];
        check(cudaSetDevice(r.device));
        ParkedPrefix::begin(r);
        size_t first = 0;
        int offset = 0;
        for (auto key : parts) {
            key.rank = i;
            int end = offset + (key.tokens + 63) / 64;
            std::vector<int> local;
            while (first + local.size() < n && result.logical_pages[first + local.size()] < end)
                local.push_back(result.logical_pages[first + local.size()] - offset);
            if (!local.empty())
                s.parked[i].mount(catalogs[i], key, local, r.page_tables.pages(slot).subspan(first, local.size()));
            first += local.size();
            offset = end;
        }
    });
}

void Engine::vram_checkpoint(int slot, int length, bool restore, uint8_t *image,
                             std::span<const PageRefC> state_pages, int tail_src, int tail_dst,
                             std::span<const uint64_t> header) {
    auto &s = *state;
    if (s.failed || s.opt.ced_mode == CedMode::Fast || s.opt.external() ||
        (!restore && (s.ced[slot].floor || s.history[slot].size() != size_t(length) ||
                                  (s.opt.enable_dspark && s.draft[slot].desynced))))
        throw std::runtime_error("incomplete prefix");
    // Attention KV and window state are replicated. The worker reserves one
    // state image, in SHM or striped across its dedicated rank-zero pages.
    std::vector<uint8_t> packed;
    auto bytes = snapshot_state(s.opt.enable_dspark);
    if (!image) {
        packed.resize(bytes);
        image = packed.data();
    }
    auto &first = s.ranks.front();
    auto state_io = [&] {
        check(cudaSetDevice(first.device));
        size_t cursor = 0;
        for (auto ref : state_pages) {
            visit_page(first, ref.id, [&](size_t, void *plane, size_t n) {
                n = std::min(n, bytes - cursor);
                if (!n) return;
                if (restore) check(cudaMemcpyAsync(image + cursor, plane, n, cudaMemcpyDeviceToHost, first.st));
                else check(cudaMemcpyAsync(plane, image + cursor, n, cudaMemcpyHostToDevice, first.st));
                cursor += n;
            });
        }
        check(cudaStreamSynchronize(first.st));
    };
    if (restore) {
        if (!state_pages.empty()) state_io();
        if (std::memcmp(image, header.data(), header.size_bytes()) || !valid_snapshot_payload(image,bytes))
            throw std::invalid_argument("stale VRAM prefix");
    } else {
        std::memset(image, 0, bytes);
        std::memcpy(image, header.data(), header.size_bytes());
    }
    s.failed = true;
    s.workers.run([&](int i) {
        auto &r = s.ranks[i];
        if (tail_src >= 0)
            visit_page(r, tail_src, [&](size_t, uint8_t *src, size_t n) {
                auto *dst = src + (int64_t(tail_dst) - tail_src) * int64_t(n);
                check(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, r.st));
            });
        if (!i || restore) {
            auto copy = [&](uint8_t *host, void *device, size_t n) {
                if (restore) check(cudaMemcpyAsync(device, host, n, cudaMemcpyHostToDevice, r.st));
                else check(cudaMemcpyAsync(host, device, n, cudaMemcpyDeviceToHost, r.st));
            };
            transfer_prefix_impl(r, slot, 0, length, s.opt.enable_dspark, restore, image, copy, {}, true);
        }
        check(cudaStreamSynchronize(r.st));
    });
    if (!restore) seal_snapshot_payload(image,bytes);
    if (!restore && !state_pages.empty()) state_io();
    if (restore) {
        s.ced[slot] = {};
        s.history[slot].clear();
        s.draft[slot] = {};
        s.proposals[slot] = {};
    }
    s.failed = false;
}
void Engine::placement(TableMode mode) {
    auto &s = *state;
    // Captures embed mapped gate addresses. Retire them before remapping.
    for (auto* lane : {static_cast<Execution*>(&s), s.priority_exec.get()}) {
        if (!lane) continue;
        for (auto& rank : lane->ranks) rank.clear_decode_graphs();
    }
    if (s.priority_exec) s.priority_exec->tables.reset();
    s.tables.reset();
    s.tables = std::make_unique<EngramTables>(s.opt.tables, s.opt.rows, s.opt.device_ids, mode, s.opt.cache);
    if (s.priority_exec)
        s.priority_exec->tables = std::make_unique<EngramTables>(s.opt.tables, s.priority_exec->opt.rows,
            s.opt.device_ids, mode, s.opt.cache, false, s.tables.get());
    s.opt.mode = mode;
}
uint64_t Engine::sequence() const {
    return state->ranks[0].seq + (state->priority_exec ? state->priority_exec->ranks[0].seq : 0);
}
const BFloat *Engine::taps(int rank) const {
    return rank >= 0 && rank < state->tp_size ? state->ranks[rank].taps : nullptr;
}
Output Engine::forward_raw(std::span<const int> input, bool reset, bool full, bool timing, Sampling sampling,
                           bool batch) {
    auto &s = *state;
    int count = batch ? int(input.size()) : 1;
    if (count < 1 || count > s.opt.slots || (!reset && count != s.partitions))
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
    if (s.failed || requests.empty() || requests.size() > unsigned(s.partitions))
        throw std::invalid_argument("invalid step");
    PanelSplit split;
    bool concurrent = s.green_plan.active && split.prepare(s.opt, phase, requests, s.partitions);
    if (concurrent && phase == Phase::Prefill) {
        // Shared window cursors are advanced only by the owning request.
        // Keep cuts, L20 writes and clamped SWA on the full-scratch lane.
        for (auto &q : split.priority_reqs) {
            const int start = q.reset ? 0 : int(s.history[q.slot].size());
            const int floor = q.reset ? 0 : s.ced[q.slot].floor;
            if (!s.opt.priority_prefill(start,int(q.input.size()),q.prompt_tokens,floor)) {
                concurrent = false;
                break;
            }
        }
    }
    if (!concurrent) {
        try {
            return step_lane(s, phase, requests, full, timing, requests.size());
        } catch (...) {
            if (phase == Phase::Prefill && s.failed)
                for (auto &rank : s.ranks) rank.drain();
            throw;
        }
    }
    const auto ctx = timetable::sink ? timetable::current : timetable::Context{};
    for (auto &rank : s.ranks) rank.select_worker(true);
    try {
        auto outputs = split.run(requests, [&](bool high, std::span<const Request> panel) {
            StepContext context(ctx);
            Execution &exec = high ? *s.priority_exec : static_cast<Execution &>(s);
            return step_lane(exec, phase, panel, full, timing, requests.size());
        });
        for (auto &rank : s.ranks) rank.select_worker(false);
        return outputs;
    } catch (...) {
        s.failed = true;
        for (auto &rank : s.priority_exec->ranks) rank.drain();
        for (auto &rank : s.ranks) {
            rank.drain();
            rank.select_worker(false);
        }
        throw;
    }
}

std::vector<Output> Engine::step_lane(Execution &exec, Phase phase, std::span<const Request> requests,
                                      bool full, bool timing, int active) {
    auto &s = *state;
    if (phase == Phase::Prefill && exec.opt.ced_mode != CedMode::Off) {
        std::vector<Output> result;
        std::vector<bool> seen(s.partitions);
        bool solo = false;
        for (const auto &req : requests) {
            if (req.slot < 0 || req.slot >= s.partitions || seen[req.slot] || req.input.empty() ||
                req.input.size() > unsigned(exec.opt.rows))
                throw std::invalid_argument("invalid CED request");
            seen[req.slot] = true;
            const int start = req.reset ? 0 : int(s.history[req.slot].size());
            auto plan = exec.opt.ced_plan(req.prompt_tokens);
            plan.classify(start, int(req.input.size()));
            if (!req.reset) s.ced[req.slot].check(start, plan);
            solo |= plan.split > 0;
        }
        if (!solo) return step_panel(exec, phase, requests, full, timing, active);
        for (auto req : requests) {
            const int start = req.reset ? 0 : int(s.history[req.slot].size());
            const auto plan = exec.opt.ced_plan(req.prompt_tokens);
            Output first{};
            const auto prefix_rows=plan.crossing_prefix(start,int(req.input.size()));
            // Decoder taps and direct short-window replay require their own panel.
            const bool merge = exec.opt.ced_mode == CedMode::Exact && !exec.opt.enable_dspark &&
                req.input.size() - prefix_rows > 65 && enabled_by_default("HDLAB_DSV41_CED_MERGE_TAIL");
            if (prefix_rows && !merge) {
                const unsigned count = plan.split - start;
                auto prefix = req;
                prefix.input = req.input.first(count);
                prefix.next_input = req.input.subspan(count);
                first = std::move(step_panel(exec,phase,{&prefix,1},full,timing,active).front());
                req.input = req.input.subspan(count);
                req.reset = false;
                req.active_rows -= std::min(req.active_rows, count);
            }
            auto out = std::move(step_panel(exec,phase,{&req,1},full,timing,active).front());
            out.wall_ms += first.wall_ms;
            for (size_t i=0; i<std::size(out.profile_ms); ++i) out.profile_ms[i] += first.profile_ms[i];
            for (size_t i=0; i<std::size(out.milliseconds); ++i) out.milliseconds[i] += first.milliseconds[i];
            result.push_back(std::move(out));
        }
        return result;
    }
    // Different prompts have independent replay boundaries. Keep each decoder
    // suffix contiguous, including across scheduler cuts.
    if (phase == Phase::Prefill && exec.opt.yoco_replay_tokens && requests.size() > 1) {
        std::vector<Output> result;
        for (auto &req : requests)
            result.push_back(std::move(step_panel(exec, phase, {&req, 1}, full, timing, active).front()));
        return result;
    }
    if (phase != Phase::Propose && phase != Phase::Verify)
        return step_panel(exec, phase, requests, full, timing, active);
    // Split only between complete chains. The gate uses original concurrency
    // even when a batch takes multiple passes over the sampling workspace.
    std::vector<bool> seen(exec.opt.slots);
    std::vector<size_t> ends;
    int rows = 0;
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto &q = requests[i];
        if (q.slot < 0 || q.slot >= s.partitions || seen[q.slot] || q.input.empty() ||
            q.input.size() > unsigned(exec.opt.draft_max_k + 1))
            throw std::invalid_argument("invalid draft request");
        seen[q.slot] = true;
        int count = phase == Phase::Propose ? exec.opt.draft_proposal_max_k : int(q.input.size());
        unsigned budget = phase == Phase::Verify ? exec.opt.draft_verify_row_budget : 0;
        if (rows + count > exec.opt.head_rows() || (rows && budget && unsigned(rows + count) > budget)) {
            ends.push_back(i);
            rows = 0;
        }
        rows += count;
    }
    ends.push_back(requests.size());
    std::vector<Output> result;
    result.reserve(requests.size());
    for (auto end : ends) {
        auto panel = requests.subspan(result.size(), end - result.size());
        auto outputs = step_panel(exec, phase, panel, full, timing, active);
        for (auto &output : outputs) result.emplace_back(std::move(output));
    }
    return result;
}

std::vector<Output> Engine::step_panel(Execution &exec, Phase phase, std::span<const Request> requests,
                                       bool full, bool timing, int active, bool warm) {
    auto &s = *state;
    const auto ctx = timetable::sink ? timetable::current : timetable::Context{};
    using Clock = std::chrono::steady_clock;
    auto started = timing ? Clock::now() : Clock::time_point{};
    bool proposing = phase == Phase::Propose, verifying = phase == Phase::Verify;
    if (exec.failed || !exec.tables || requests.empty() || requests.size() > unsigned(s.partitions) ||
        (proposing && !exec.opt.enable_dspark && !exec.opt.external()) || (verifying && !exec.opt.target_verify) || (full && phase != Phase::Target && !verifying))
        throw std::invalid_argument("invalid step");
    // Replay and head-budget cuts can change the roles in each solo panel.
    if (!exec.ranks.front().partitioned) {
        const bool high = std::any_of(requests.begin(), requests.end(), [](auto &q) { return q.priority; });
        for (auto &rank : exec.ranks) rank.select_worker(false, high);
    }
    const int block_size = exec.opt.draft_proposal_max_k;
    int limit = exec.opt.slot_limit(s.partitions);
    std::vector<Output> outputs(requests.size());
    std::vector<Segment> segments;
    std::vector<HashRow> hashes;
    std::vector<int> input;
    std::vector<int> indices;
    std::vector<bool> seen(exec.opt.slots);
    timetable::Span prep("drv_hash_prep", "", proposing ? timetable::Context{} : ctx);
    for (unsigned i = 0; !warm && i < requests.size(); i++) {
        auto [slot, ids, sampling, reset, high, prompt, relax_rows, live_rows, next_input] = requests[i];
        size_t draws = verifying ? ids.size() : proposing ? block_size : 1;
        if (slot < 0 || slot >= s.partitions || seen[slot] || ids.empty() || (verifying && !live_rows) ||
            ids.size() > unsigned(exec.opt.rows) || (proposing && ids.size() != 1) ||
            (verifying && ids.size() > unsigned(exec.opt.draft_max_k + 1)) || (reset && (proposing || verifying)) ||
            std::any_of(ids.begin(), ids.end(), [](int t) { return unsigned(t) >= 129280; }) ||
            sampling.logprobs_k > sample_top || sampling.top_k > sample_vocab ||
            !(sampling.min_p >= 0 && sampling.min_p <= 1) ||
            !std::isfinite(sampling.repetition_penalty) || sampling.repetition_penalty <= 0 ||
            !std::isfinite(sampling.presence_penalty) || !std::isfinite(sampling.frequency_penalty) ||
            !std::isfinite(sampling.temperature) || sampling.temperature < 0 ||
            (sampling.temperature > 0 && (!(sampling.top_p > 0 && sampling.top_p <= 1) ||
                                          sampling.offset > UINT64_MAX - draws)))
            throw std::invalid_argument("invalid slot");
        seen[slot] = true;
        auto &history = s.history[slot];
        int start = reset ? 0 : history.size();
        if (!reset && phase != Phase::Prefill && s.ced[slot].floor)
            throw std::invalid_argument("unfinished CED tail");
        auto &binding = s.proposals[slot];
        bool use_proposal = verifying && !exec.opt.external() && binding.matches(slot, start, ids, sampling);
        bool external_proposal = verifying && exec.opt.external() && binding.matches_chain(slot, start, ids, sampling);
        binding = {}; // Consume once, including skipped Propose and fallback Target.
        auto state = reset ? DraftState{} : s.draft[slot];
        // Always build the reusable prefill state, even when the decode gate is closed.
        bool ingest = exec.opt.enable_dspark && (phase == Phase::Prefill ||
                                              state.enabled(active, exec.opt.draft_max_active));
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
        if (proposing && exec.opt.external()) continue;
#endif
        if (proposing && !ingest) {
            s.draft[slot] = state;
            continue;
        }
        // Oversized stop lists use ordinary target sampling without truncating EOS metadata.
        if (proposing && (!start || start + block_size > limit || sampling.stops.size() > stop_capacity))
            continue;
        int length = proposing ? block_size : ids.size();
        if (start + length > limit || input.size() + length > unsigned(exec.opt.rows))
            throw std::invalid_argument("slot capacity");
        if ((verifying || proposing) && input.size() + length > unsigned(exec.opt.head_rows()))
            throw std::invalid_argument("verify head capacity");
        indices.push_back(i);
        segments.push_back({slot, int(input.size()), start, length, sampling, ingest,
                            std::span(history).first(start), use_proposal, prompt, relax_rows,
                            proposing ? unsigned(length) : std::min(live_rows, unsigned(length)), external_proposal});
        if (phase == Phase::Prefill && exec.opt.ced_mode != CedMode::Off) {
            auto &seg = segments.back();
            seg.kv_only = exec.opt.ced_plan(prompt).classify(start,length) == CedPlan::EncoderOnly;
            seg.ced_prefix = exec.opt.ced_plan(prompt).crossing_prefix(start,length);
            seg.swa_floor = reset ? 0 : s.ced[slot].floor;
            if (seg.kv_only) seg.ingest = false;
        }
        input.insert(input.end(), ids.begin(), ids.end());
        if (proposing)
            input.insert(input.end(), block_size - 1, noise_token);
    }
    const auto live = segments.size();
    const auto& rank = exec.ranks.front();
    const auto* mask0 = live ? segments.front().sampling.mask : nullptr;
    const int limit_rows = std::min({exec.opt.graph_max_rows, exec.opt.head_rows(), exec.opt.slots, batch_rows});
    if (warm || (core::DecodeGraphPolicy::eligible(phase == Phase::Target && live == input.size(),
            int(live), exec.opt.graph_min_rows, limit_rows) && !full && !timing &&
            !exec.opt.debug_check_rank_determinism && rank.options.cuda_graph && rank.options.fast_mla &&
            rank.options.batch_index && exec.opt.batch_comp && exec.opt.three_graph &&
            !exec.opt.enable_dspark && !exec.opt.external() && exec.opt.cp_kv_degree == 1 &&
            can_pad_decode(segments))) {
        const unsigned padded = core::DecodeGraphPolicy::pick_bucket(requests.size(), limit_rows);
        while (input.size() < padded) {
            // The row participates in dense math only. The device slot sentinel
            // suppresses every persistent write, even on a previously full graph.
            segments.push_back({-1, int(input.size()), 0, 1, {}, false, {}, false, 0, 0, 1});
            segments.back().sampling.mask = mask0;
            input.push_back(0);
        }
    }
    // The caller is the Engram producer. Run large batches concurrently
    // with the existing rank workers, without adding a thread or a fence.
    // Segment history spans are read-only until after workers.finish().
    const bool split_hash = !proposing && input.size() > 64;
    auto broadcast_layer = [&](int pending) {
        if (proposing) return;
        if (!pending && !split_hash) {
            hashes.reserve(input.size());
            for (const auto& seg : segments)
                s.hashes.append_suffix(hashes, seg.history, std::span(input).subspan(seg.row, seg.length));
        }
        std::span<HashRow> rows(hashes);
        if (split_hash) {
            rows = std::span(exec.prefill_hashes).first(input.size());
            timetable::Span hash(pending ? "drv_hash_l14" : "drv_hash_overlap", "", ctx);
            for (const auto& seg : segments)
                s.hashes.layer_suffix(exec.tables->lookup_pool(), rows.subspan(seg.row, seg.length),
                                      pending, seg.history, std::span(input).subspan(seg.row, seg.length));
        }
        s.broadcast(exec, pending ? 14 : 1, rows, phase == Phase::Prefill);
    };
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
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
        if (proposing && exec.opt.external()) {
            exec.failed = true;
            s.propose(exec, requests, active, outputs);
            exec.failed = false;
        }
#endif
        finish_timing();
        return outputs;
    }
    exec.failed = true;
    std::array<std::promise<void>, 2> done;
    const std::array ready{done[0].get_future().share(), done[1].get_future().share()};
    // For prefill, publish L1 projection and L14 DMA separately. Single-graph
    // decode waits for the generation on device and uses neither future.
    int pending = 0;
    ++exec.generation;
    // Announce the DMA ticket before waking workers, including eager warmup.
    const bool single = phase == Phase::Target && !timing && !full && exec.opt.engram_prefetch &&
        exec.opt.three_graph && input.size() == segments.size() && input.size() <= batch_rows &&
        rank.options.cuda_graph && !exec.opt.timetable_detail && enabled_by_default("HDLAB_DSV41_SINGLE_GRAPH");
    for (auto& worker : exec.ranks) worker.step_generation = single ? exec.generation : 0;
    if (!single && !exec.ranks[0].options.async_engram_l1) {
        broadcast_layer(0);
        done[0].set_value();
        pending = 1;
    }
    exec.exchange.flags.store(0);
    exec.workers.job = [&](int i) {
        StepContext context(ctx);
        try {
            exec.ranks[i].run(input, segments, phase, s.partitions, exec.opt, *exec.tables, ready, full, timing);
        } catch (...) {
            exec.exchange.publish(SampleExchange::failed);
            throw;
        }
    };
    exec.workers.gate.arrive_and_wait();
    try {
        for (; pending < 2; ++pending) {
            broadcast_layer(pending);
            done[pending].set_value();
        }
        // Lookup may reuse pinned staging after DMA, while rank workers
        // still read device rows. Never publish the next generation here.
        if (phase==Phase::Prefill && requests.size()==1 && input.size()>=3 && !rank.partitioned &&
            requests[0].next_input.size()>batch_rows && requests[0].next_input.size()<=unsigned(exec.opt.rows)) {
            auto next=requests[0].next_input;
            // Four-gram keys only read the preceding three ids.
            const auto history = std::span<const int>(input).last(3);
            auto rows=std::span(exec.prefill_hashes).first(next.size());
            for (int j=0;j<2;++j) {
                s.hashes.layer_suffix(exec.tables->lookup_pool(),rows,j,history,next);
                exec.tables->stage_next(j, rows, exec.generation + 1);
            }
        }
    } catch (...) {
        if (pending==2) {
            auto error=std::current_exception();
            exec.workers.finish();
            std::rethrow_exception(error);
        }
        exec.tables->abort();
        for (; pending < 2; ++pending)
            done[pending].set_exception(std::current_exception());
    }
    timetable::Span join("drv_rank_join");
    exec.workers.finish();
    if (exec.tables->aborted()) throw std::runtime_error("Engram DMA aborted");
    if (exec.fused_ring.tp_size) {
        uint32_t aborted;
        check(cudaSetDevice(exec.opt.device_ids.front()));
        check(cudaMemcpy(&aborted, exec.fused_ring.abort, sizeof(aborted), cudaMemcpyDeviceToHost));
        if (aborted) throw std::runtime_error("fused collective aborted");
    }
    auto &result = exec.ranks[0].out;
    // DP producers have already read back their own chosen IDs. Join disjoint
    // host intervals here, without any peer logits, top-k or token transfer.
    const bool local = std::any_of(exec.ranks.begin(), exec.ranks.end(),
                                    [](const Rank &r) { return r.sample_count > 0; });
    if (local) {
        int end = 0;
        for (auto &rank : exec.ranks) {
            if (rank.sample_begin != end) throw std::logic_error("non-contiguous DP sample");
            if (rank.id && rank.sample_count) {
                std::copy_n(rank.out.tokens.begin() + end, rank.sample_count, result.tokens.begin() + end);
                auto &src = rank.local_sampler.host->results;
                auto &dst = exec.exchange.host->results;
                for (int j = 0; j < rank.sample_count; ++j) {
                    dst.outputs[end+j] = src.outputs[j];
                    std::copy_n(src.top[j], src.outputs[j].top_count, dst.top[end+j]);
                }
            }
            end += rank.sample_count;
        }
        if (end != int(live)) throw std::logic_error("incomplete DP sample");
    }
    for (int i = 1; i < s.tp_size; i++) {
        const auto &other = exec.ranks[i].out;
        if (phase == Phase::Prefill && exec.ranks[i].fused_epoch != exec.ranks.front().fused_epoch)
            throw std::runtime_error("prefill CE epoch mismatch");
        if ((!local && result.tokens != other.tokens) || result.confidence != other.confidence)
            throw std::runtime_error("argmax mismatch");
        for (int j = 0; j < 120; j++)
            if (result.hashes[j] != other.hashes[j])
                throw std::runtime_error("rank mismatch layer " + std::to_string(j / 3) + " component " +
                                         std::to_string(j % 3));
    }
    join.end();
    segments.resize(live);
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
                for (auto &rank : exec.ranks) {
                    int width = rank.plan.head[rank.id].rows;
                    auto first = rank.out.logits.begin() + row * width;
                    output.logits.insert(output.logits.end(), first, first + width);
                }
            }
        }
        if (proposing) {
            auto p = result.confidence.begin() + seg.row;
            auto limit = std::min<unsigned>(block_size, seg.sampling.draft_limit);
            int k = cutoff({&*p, limit}, exec.opt.confidence_threshold);
            output.confidence.assign(p, p + k);
            output.tokens.assign(result.tokens.begin() + seg.row, result.tokens.begin() + seg.row + k);
            const auto &draw = seg.sampling;
            if (should_bind_proposal(exec.ranks[0].prob_draft, draw, k)) {
                auto &binding = s.proposals[seg.slot];
                binding = {seg.slot, seg.start, input[seg.row], k, draw.slot_generation,
                           draw.proposal_generation, draw.seed, draw.offset};
                std::copy_n(output.tokens.begin(), k, binding.tokens);
            }
            continue;
        }
        auto ids = std::span(input).subspan(seg.row, seg.length);
        std::span<const int> target;
        if (phase != Phase::Prefill)
            target = std::span(result.tokens).subspan(verifying ? seg.row : j, verifying ? seg.length : 1);
        if (verifying) {
            output.matched = accepted(ids.subspan(1, seg.verifiable()), target);
            output.relaxed_mask = exec.ranks[0].relaxed_masks[seg.slot];
        }
        int keep = verifying ? output.matched + 1 : seg.length;
        auto &h = s.history[seg.slot];
        h.resize(seg.start);
        h.insert(h.end(), ids.begin(), ids.begin() + keep);
        if (exec.opt.trace_replica_logits && phase == Phase::Target && !full) {
            // Key each vector by its actual input sequence, independent of
            // scheduler slot assignment or interleaving between requests.
            std::lock_guard lock(s.trace_mutex);
            const uint32_t header[]{uint32_t(h.size()), uint32_t(target.front())};
            auto write = [&](const void* data, size_t bytes) {
                s.replica_trace.write(static_cast<const char*>(data), bytes);
            };
            write(header, sizeof(header));
            write(h.data(), h.size() * sizeof(int));
            size_t written = 0;
            for (auto& rank : exec.ranks) {
                const int row = int(j) - (local ? rank.sample_begin : 0);
                if (local && (row < 0 || row >= rank.sample_count)) continue;
                const size_t width = local ? int(sample_vocab) : rank.plan.head[rank.id].rows;
                auto logits = std::span(rank.out.logits);
                if (size_t(row + 1) * width > logits.size()) throw std::logic_error("missing replica logits");
                // TP argmax already masked its logits in place. The DP
                // sampler applies the same mask separately during selection.
                auto values = logits.subspan(row * width, width);
                if (local && seg.sampling.mask && !seg.sampling.parallel()) {
                    for (size_t i = 0; i < width; ++i)
                        if (!(seg.sampling.mask[i / 32] & (1u << (i % 32))))
                            values[i] = -INFINITY;
                }
                write(values.data(), values.size_bytes());
                written += width;
            }
            if (written != sample_vocab) throw std::logic_error("incomplete replica logits");
            s.replica_trace.flush();
        }
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
        s.observe(seg.slot, ids.first(keep), !seg.start);
#endif
        if (phase == Phase::Prefill && exec.opt.ced_mode != CedMode::Off) {
            auto valid = [&](const auto& state) { return !state.pending && state.len == seg.start+keep; };
            for (const auto &rank : exec.ranks) {
                auto &w = rank.windows[seg.slot];
                auto &c = rank.compressors[seg.slot];
                if (!std::all_of(w.begin(),w.end(),valid) || !std::all_of(c.begin(),c.end(),valid))
                    throw std::runtime_error("incomplete CED state");
                if (seg.ingest) {
                    auto &draft = rank.mtp[seg.slot];
                    if (!std::all_of(draft.begin(),draft.end(),valid))
                        throw std::runtime_error("incomplete CED taps");
                }
            }
        }
        if (!seg.start) s.ced[seg.slot] = {};
        if (phase == Phase::Prefill && exec.opt.ced_mode != CedMode::Off)
            s.ced[seg.slot].commit(exec.opt.ced_plan(seg.prompt_tokens),seg.start,keep);
        s.draft[seg.slot].desynced = !seg.ingest && !exec.opt.external();
        if (phase == Phase::Prefill) continue;
        output.tokens.assign(target.begin(), target.begin() + output.matched + 1);
        output.token = output.tokens.back();
        if (seg.sampling.logprobs_requested || seg.sampling.logprobs_k) {
            const auto &r = exec.exchange.host->results;
            for (int k = 0; k <= output.matched; ++k) {
                unsigned row = (verifying ? seg.row : j) + k;
                auto &scores = output.scores[k];
                scores.chosen = r.outputs[row].chosen.logprob;
                scores.count = r.outputs[row].top_count;
                std::copy_n(r.top[row], scores.count, scores.top);
            }
        }
    }
    exec.failed = false;
    finish_timing();
    if (exec.opt.timetable_detail) {
        // Host gap is available only after the join. Pack sums backwards
        // from the same rank-zero fence used by the chronological stages.
        static constexpr const char *names[]{
            "gpu_embed", "gpu_mhc", "gpu_qkv", "gpu_comp_index", "gpu_mla", "gpu_wo",
            "gpu_attn_sp", "gpu_router", "gpu_fitq",
#if HDLAB_DSV41_QUANT_MXFP
            "gpu_mxfp4",
#else
            "",
#endif
            "gpu_shared", "gpu_allreduce",
            "gpu_engram", "gpu_head", "gpu_ingest", "gpu_host_gap"};
        static_assert(std::size(names) == ProfHostGap + 1);
        auto end = exec.ranks[0].end_ns;
        for (int i = ProfHostGap; i >= 0; --i) {
            auto ns = uint64_t(outputs[indices.front()].profile_ms[i] * 1e6);
            if (ns) {
                timetable::sink(names[i], end - ns, end, ctx.step, ctx.rows, "bucket=sum");
                end -= ns;
            }
        }
    }
    return outputs;
}
} // namespace hdlab::dsv41
