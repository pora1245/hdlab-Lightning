#include "abi_shim.hpp"

#include <cassert>
#include <latch>
#include <stdexcept>

namespace hdlab::abi {
// Linked into the host-only shared library in place of the plugin registry.
ManifestSpec parsed;
unsigned factories, live;
std::latch entered{1}, resume{1};

class TestDriver final : public IBackendDriver {
    std::string model;
    uint64_t generation{};

    StatusC check(const GroupC& g) const {
        assert(g.generation == generation && g.id == generation + 100);
        return status();
    }
public:
    explicit TestDriver(const ManifestSpec& spec) : model(spec.model) { ++live; }
    ~TestDriver() override { --live; }

    StatusC probe(const OpenC& o, GroupC& g, ProbeC&) override {
        assert(o.manifest_fd >= 0 && o.manifest_bytes == parsed.raw_manifest.size());
        generation = o.generation;
        g.generation = generation;
        g.id = generation + 100;
        if (model == "reject") return status(3);
        if (model == "throw") throw std::runtime_error("probe exception");
        if (model == "mismatch") ++g.generation;
        return status();
    }
    StatusC query(const GroupC& g, const ArenaConfigC&, ModelCapsC& caps) override {
        caps.layout_id = generation;
        return check(g);
    }
    StatusC init(const GroupC& g, const ArenaConfigC&, uint64_t id, ArenaLayoutC& out) override {
        out.layout_id = id;
        return check(g);
    }
    StatusC seal(const GroupC& g) override {
        if (model == "wait") {
            model.clear();
            entered.count_down();
            resume.wait();
        }
        return check(g);
    }
    StatusC stats(const GroupC& g, ArenaLayoutC& out) override {
        out.generation = generation;
        return check(g);
    }
    StatusC step(const GroupC& g, const StepPlanC&, StepResultC& out) override {
        out.generation = generation;
        return check(g);
    }
    StatusC enqueue(const GroupC& g, const OffloadC&, TransferIdC& id) override {
        id.op_id = generation;
        return check(g);
    }
    StatusC poll(const GroupC& g, const TransferIdC& id, CompletionC& out) override {
        out.id = id;
        return check(g);
    }
    StatusC cancel(const GroupC& g, const TransferIdC&) override { return check(g); }
    StatusC shutdown(const GroupC& g) override {
        if (model == "shutdown-throw") throw 42;
        return check(g);
    }
};

std::unique_ptr<IBackendDriver> create_driver_from_manifest(const ManifestSpec& spec) {
    // Unsupported precision must never reach a model factory.
    assert(!spec.hw_fp8 && spec.linear_state_dtype == "fp32" && spec.router_precision == "fp32_fma");
    ++factories;
    parsed = spec;
    if (spec.model == "unsupported") return {};
    if (spec.model == "factory-throw") throw 42;
    return std::make_unique<TestDriver>(spec);
}
} // namespace hdlab::abi
