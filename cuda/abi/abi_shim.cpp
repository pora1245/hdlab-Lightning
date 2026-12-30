#include "abi_shim.hpp"
#include <cstddef>
#include <exception>
#include <stdexcept>
#ifdef HDLAB_MOCK_DRIVER
#include "mock_driver.hpp"
#else
#include "manifest.hpp"
#include <map>
#include <mutex>
#endif

namespace hdlab::abi {
static thread_local IBackendDriver* installed;
void install_driver(IBackendDriver* driver) noexcept { installed = driver; }

StatusC status(uint32_t code, const char* message) noexcept {
    auto s = record<StatusC>();
    s.rank = s.slot_id = HDLAB_NONE;
    s.code = code;
    s.status_class = code >= 10 ? HDLAB_FATAL_STICKY_CUDA :
                     code ? HDLAB_RECOVERABLE_REJECTED : HDLAB_OK;
    for (size_t i = 0; message && i + 1 < sizeof(s.message) && message[i]; ++i)
        s.message[i] = message[i];
    return s;
}

StatusC ManifestSpec::validate_sm80() const noexcept {
    if (hw_fp8) return status(2, "sm_80 does not support hw_fp8");
    if (linear_state_dtype != "fp32" && linear_state_dtype != "bf16")
        return status(2, "linear_state_dtype must be fp32 or bf16");
    if (router_precision != "fp32_fma") return status(2, "sm_80 requires router_precision=fp32_fma");
    return status();
}

template<class F, class... Args>
StatusC protect(F call, const Args*... args) noexcept {
    if (!(header(args) && ...)) return status(1, "invalid record header");
    try {
        return call();
    } catch (const std::exception& e) {
        return status(13, e.what());
    } catch (...) {
        return status(13, "uncontained driver exception");
    }
}

#ifndef HDLAB_MOCK_DRIVER
#ifndef HDLAB_LINK_REGISTRY
#if !defined(_MSC_VER)
// Standalone TLS-only consumers can link the shim without a model registry.
std::unique_ptr<IBackendDriver> create_driver_from_manifest(const ManifestSpec&) __attribute__((weak));
#else
inline std::unique_ptr<IBackendDriver> create_driver_from_manifest(const ManifestSpec&) {
    return nullptr;
}
#endif
#endif

namespace {
struct GroupDriver {
    uint64_t id{};
    std::unique_ptr<IBackendDriver> driver;
};
std::mutex groups_mutex;
std::map<uint64_t, GroupDriver> groups;

// A null driver reserves the generation during probe or an in-flight call.
// Map iterators stay valid across other generations' inserts and erases.
// Neither driver calls nor driver destruction hold the registry lock.
struct DriverCall {
    decltype(groups)::iterator entry;
    GroupDriver owned;
    bool retire;
    ~DriverCall() {
        std::lock_guard lock(groups_mutex);
        if (retire) groups.erase(entry);
        else entry->second = std::move(owned);
    }
};

StatusC open_group(const OpenC& o, GroupC& g, ProbeC& p) {
#if !defined(HDLAB_LINK_REGISTRY) && !defined(_MSC_VER)
    if (!create_driver_from_manifest) return status(2, "no manifest registry linked");
#endif
    std::unique_lock lock(groups_mutex);
    auto [entry, inserted] = groups.try_emplace(o.generation);
    if (!inserted) return status(5, "duplicate group generation");
    lock.unlock();

    DriverCall call{entry, {}, true};
    ManifestSpec spec;
    auto s = detail::read_manifest(o, spec);
    if (s.code) return s;
    auto& driver = call.owned.driver;
    try {
        driver = create_driver_from_manifest(spec);
    } catch (const std::invalid_argument& e) {
        return status(2, e.what());
    }
    if (!driver) return status(2, "unsupported deployment manifest");
    s = driver->probe(o, g, p);
    if (s.code || s.status_class != HDLAB_OK) return s;
    if (!header(&g) || g.generation != o.generation)
        return status(5, "driver returned an invalid group generation");
    call.owned.id = g.id;
    call.retire = false;
    return s;
}

template<class F>
StatusC dispatch(const GroupC& group, F call, bool shutdown) {
    std::unique_lock lock(groups_mutex);
    auto entry = groups.find(group.generation);
    if (entry == groups.end()) return status(2, "no active backend driver");
    if (!entry->second.driver) return status(4, "group busy");
    if (entry->second.id != group.id) return status(5, "stale group id");
    DriverCall active{entry, std::move(entry->second), shutdown};
    lock.unlock();
    return call(*active.owned.driver);
}
} // namespace
#endif

template<bool shutdown = false, class F, class... Args>
StatusC submit(const GroupC* group, F call, const Args*... args) noexcept {
    auto s = protect([&] {
        if (installed) return call(*installed);
#ifdef HDLAB_MOCK_DRIVER
        return call(mock_driver());
#else
        return dispatch(*group, call, shutdown);
#endif
    }, group, args...);
    if (header(group)) s.generation = group->generation;
    return s;
}
} // namespace hdlab::abi

using namespace hdlab::abi;
extern "C" {
uint32_t hdlab_abi_version() { return HDLAB_ABI_VERSION; }
StatusC hdlab_backend_probe(const OpenC* o, GroupC* g, ProbeC* p) {
    auto s = protect([&] {
        constexpr uint64_t known = uint64_t{255} | HDLAB_FEATURE_VRAM_PREFIX_CACHE |
                                   HDLAB_FEATURE_VRAM_STATE_RAM | HDLAB_FEATURE_GREEN_CTX_ACTIVE | HDLAB_FEATURE_CED_V1;
        if (o->reserved0 || o->required_features & ~known) return status(1);
        if (installed) return installed->probe(*o, *g, *p);
#ifdef HDLAB_MOCK_DRIVER
        return mock_driver().probe(*o, *g, *p);
#else
        return open_group(*o, *g, *p);
#endif
    }, o, g, p);
    if (header(o)) s.generation = o->generation;
    return s;
}
StatusC hdlab_query_model_caps(const GroupC* g, const ArenaConfigC* a, ModelCapsC* c) {
    return submit(g, [&](auto& d) {
        return a->reserved0 ? status(1) : d.query(*g, *a, *c);
    }, a, c);
}
StatusC hdlab_arena_init(const GroupC* g, const ArenaConfigC* a, uint64_t id, ArenaLayoutC* l) {
    return submit(g, [&](auto& d) {
        return (a->reserved0 || l->reserved0) ? status(1) : d.init(*g, *a, id, *l);
    }, a, l);
}
StatusC hdlab_arena_seal(const GroupC* g) {
    return submit(g, [&](auto& d) { return d.seal(*g); });
}
StatusC hdlab_arena_stats(const GroupC* g, ArenaLayoutC* l) {
    return submit(g, [&](auto& d) { return l->reserved0 ? status(1) : d.stats(*g, *l); }, l);
}
StatusC hdlab_run_step(const GroupC* g, const StepPlanC* p, StepResultC* r) {
    auto s = submit(g, [&](auto& d) {
        if (p->reserved0 || p->reserved1 || p->reserved2 || p->reserved3 ||
            p->reserved4 || p->reserved5 || p->reserved6 || p->reserved7 ||
            p->reserved8 || p->reserved9 || p->reserved10 || p->reserved11)
            return status(1);
        return d.step(*g, *p, *r);
    }, p, r);
    if (header(p)) s.step_epoch = p->step_epoch;
    return s;
}
StatusC hdlab_offload_enqueue(const GroupC* g, const OffloadC* o, TransferIdC* id) {
    return submit(g, [&](auto& d) { return d.enqueue(*g, *o, *id); }, o, id);
}
StatusC hdlab_offload_poll(const GroupC* g, const TransferIdC* id, CompletionC* c) {
    auto s = submit(g, [&](auto& d) {
        if (!header(&c->id) || !header(&c->result) || c->result.reserved0) return status(1);
        return d.poll(*g, *id, *c);
    }, id, c);
    if (header(id)) s.op_id = id->op_id;
    return s;
}
StatusC hdlab_offload_cancel(const GroupC* g, const TransferIdC* id) {
    auto s = submit(g, [&](auto& d) { return d.cancel(*g, *id); }, id);
    if (header(id)) s.op_id = id->op_id;
    return s;
}
StatusC hdlab_backend_shutdown(const GroupC* g) {
    return submit<true>(g, [&](auto& d) { return d.shutdown(*g); });
}
}
