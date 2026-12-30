#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace hdlab {

struct GreenContextConfig {
    bool enabled{false};
    float priority_sm_pct{0.28f};
    uint32_t priority_sm_count{0};
    uint32_t sm_granularity{8};
    uint32_t min_worker_sms{8};
};

struct GreenContextRankSplit {
    int device_id{};
    uint32_t total_sms{};
    uint32_t priority_sms{};
    uint32_t worker_sms{};
    bool active{};
};

struct GreenContextPlan {
    std::vector<GreenContextRankSplit> ranks;
    uint32_t min_sm{};
    uint32_t priority_sms{};
    bool active{};

    // Invalid inventories yield an empty plan. Disabled or infeasible splits
    // retain the inventory and give every SM to the worker.
    static GreenContextPlan compute(std::span<const int> device_ids,
                                    std::span<const uint32_t> sm_counts,
                                    const GreenContextConfig& cfg);
};

class GreenContextLane {
public:
    // A driver may return partial handles on failure. The lane owns each
    // non-null handle and releases streams before their contexts.
    struct Driver {
        virtual ~Driver() = default;
        virtual bool partition(const GreenContextRankSplit&, void*& priority, void*& worker) = 0;
        // A null context requests an ordinary nonblocking stream.
        virtual void* stream(int device_id, void* context, int priority) = 0;
        virtual void destroy_stream(void*) = 0;
        virtual void destroy_context(void*) = 0;
    };

    GreenContextLane() = default;
    GreenContextLane(const GreenContextLane&) = delete;
    GreenContextLane& operator=(const GreenContextLane&) = delete;
    ~GreenContextLane() { destroy(); }

    // Call on the rank thread with its CUDA context current. An injected
    // driver must outlive the lane. False leaves the caller's streams in use.
    bool init(const GreenContextRankSplit&, Driver* driver = nullptr);
    // Drain all streams before destruction or reinitialization.
    void destroy();
    bool active() const { return priority_ctx_ != nullptr; }
    void* priority_stream() const { return priority_; }
    void* worker_stream() const { return worker_; }
    void* priority_aux_stream() const { return priority_aux_; }
    void* worker_aux_stream() const { return worker_aux_; }

private:
    void release();
    std::unique_ptr<Driver> native_;
    Driver* driver_{};
    void *priority_ctx_{}, *worker_ctx_{}, *priority_{}, *worker_{};
    void *priority_aux_{}, *worker_aux_{};
};

} // namespace hdlab
