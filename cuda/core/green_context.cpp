#include "green_context.hpp"

#include <algorithm>
#include <cmath>
#include <new>

#if defined(HDLAB_HAS_CUDA) && defined(__linux__)
#include <cuda.h>
#include <dlfcn.h>
#endif

namespace hdlab {

GreenContextPlan GreenContextPlan::compute(std::span<const int> ids,
                                           std::span<const uint32_t> counts,
                                           const GreenContextConfig& cfg) {
    GreenContextPlan plan;
    if (ids.empty() || ids.size() != counts.size()) return plan;
    plan.min_sm = *std::min_element(counts.begin(), counts.end());
    if (!plan.min_sm) return {};
    const auto gran = cfg.sm_granularity;
    const auto reserve = std::max(gran, cfg.min_worker_sms);
    const auto pct = cfg.priority_sm_pct;
    if (cfg.enabled && gran && plan.min_sm >= reserve && plan.min_sm - reserve >= gran &&
        (cfg.priority_sm_count || (pct > 0.f && pct < 1.f))) {
        // A percentage targets the closest whole partition. An explicit
        // count is a budget, so drop any fractional partition.
        const auto steps = cfg.priority_sm_count ? cfg.priority_sm_count / gran
            : static_cast<uint32_t>(std::round(double(plan.min_sm) * pct / gran));
        plan.priority_sms = std::clamp(steps, 1u, (plan.min_sm - reserve) / gran) * gran;
        plan.active = true;
    }
    plan.ranks.reserve(ids.size());
    for (size_t r = 0; r < ids.size(); ++r) {
        const auto prior = ids.first(r);
        if (ids[r] < 0 || std::find(prior.begin(), prior.end(), ids[r]) != prior.end()) return {};
        plan.ranks.push_back({ids[r], counts[r], plan.priority_sms,
                              counts[r] - plan.priority_sms, plan.active});
    }
    return plan;
}

#if defined(HDLAB_HAS_CUDA) && defined(__linux__)
namespace {
class CudaDriver final : public GreenContextLane::Driver {
    void* library_ = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);

    template<class Fn> Fn symbol(const char* name) const {
        auto* p = dlsym(RTLD_DEFAULT, name);
        if (!p && library_) p = dlsym(library_, name);
        return reinterpret_cast<Fn>(p);
    }

    using StreamDestroy = decltype(&cuStreamDestroy);
    StreamDestroy free_stream_ = symbol<StreamDestroy>("cuStreamDestroy_v2");
#if CUDA_VERSION >= 12040
    decltype(&cuGreenCtxDestroy) free_ctx_ = symbol<decltype(&cuGreenCtxDestroy)>("cuGreenCtxDestroy");
    // Some early toolkits expose green contexts without this entry point.
    using CreateStream = CUresult (CUDAAPI *)(CUstream*, CUgreenCtx, unsigned, int);
    CreateStream green_stream_ = symbol<CreateStream>("cuGreenCtxStreamCreate");
#endif

public:
    CudaDriver() {
        if (!free_stream_) free_stream_ = symbol<StreamDestroy>("cuStreamDestroy");
    }
    ~CudaDriver() override { if (library_) dlclose(library_); }

    bool partition(const GreenContextRankSplit& s, void*& priority, void*& worker) override {
#if CUDA_VERSION >= 12040
        auto device = symbol<decltype(&cuDeviceGet)>("cuDeviceGet");
        auto resource = symbol<decltype(&cuDeviceGetDevResource)>("cuDeviceGetDevResource");
        auto split = symbol<decltype(&cuDevSmResourceSplitByCount)>("cuDevSmResourceSplitByCount");
        auto describe = symbol<decltype(&cuDevResourceGenerateDesc)>("cuDevResourceGenerateDesc");
        auto create = symbol<decltype(&cuGreenCtxCreate)>("cuGreenCtxCreate");
        if (!device || !resource || !split || !describe || !create ||
            !green_stream_ || !free_ctx_ || !free_stream_) return false;
        CUdevice dev{};
        CUdevResource all{}, first{}, rest{};
        unsigned groups = 1;
        if (device(&dev, s.device_id) != CUDA_SUCCESS ||
            resource(dev, &all, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS ||
            all.sm.smCount != s.total_sms ||
            split(&first, &groups, &all, &rest, 0, s.priority_sms) != CUDA_SUCCESS ||
            groups != 1 || first.sm.smCount != s.priority_sms || rest.sm.smCount != s.worker_sms)
            return false;
        auto make = [&](CUdevResource& part, void*& out) {
            CUdevResourceDesc desc{};
            CUgreenCtx ctx{};
            if (describe(&desc, &part, 1) != CUDA_SUCCESS ||
                create(&ctx, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) return false;
            out = ctx;
            return true;
        };
        return make(first, priority) && make(rest, worker);
#else
        (void)s; (void)priority; (void)worker;
        return false;
#endif
    }

    void* stream(int id, void* context, int priority) override {
        if (!free_stream_) return nullptr;
        CUstream out{};
        if (context) {
#if CUDA_VERSION >= 12040
            if (green_stream_(&out, static_cast<CUgreenCtx>(context),
                              CU_STREAM_NON_BLOCKING, priority) == CUDA_SUCCESS) return out;
#endif
            return nullptr;
        }
        auto current = symbol<decltype(&cuCtxGetDevice)>("cuCtxGetDevice");
        auto create = symbol<decltype(&cuStreamCreateWithPriority)>("cuStreamCreateWithPriority");
        CUdevice dev{};
        if (!current || !create || current(&dev) != CUDA_SUCCESS || dev != id ||
            create(&out, CU_STREAM_NON_BLOCKING, priority) != CUDA_SUCCESS) return nullptr;
        return out;
    }

    void destroy_stream(void* stream) override { free_stream_(static_cast<CUstream>(stream)); }
    void destroy_context(void* ctx) override {
#if CUDA_VERSION >= 12040
        free_ctx_(static_cast<CUgreenCtx>(ctx));
#else
        (void)ctx;
#endif
    }
};
} // namespace
#endif

bool GreenContextLane::init(const GreenContextRankSplit& s, Driver* driver) {
    destroy();
    if (s.device_id < 0 || !s.worker_sms || s.active != (s.priority_sms != 0) ||
        uint64_t(s.priority_sms) + s.worker_sms != s.total_sms) return false;
#if defined(HDLAB_HAS_CUDA) && defined(__linux__)
    if (!driver) {
        native_.reset(new (std::nothrow) CudaDriver);
        driver = native_.get();
    }
#endif
    if (!driver) return false;
    driver_ = driver;
    auto open = [&] {
        priority_ = driver_->stream(s.device_id, priority_ctx_, -1);
        if (priority_) worker_ = driver_->stream(s.device_id, worker_ctx_, 0);
        if (!worker_ || priority_ == worker_) return false;
        if (!priority_ctx_) return true;
        priority_aux_ = driver_->stream(s.device_id, priority_ctx_, -1);
        if (!priority_aux_ || priority_aux_ == priority_ || priority_aux_ == worker_) return false;
        worker_aux_ = driver_->stream(s.device_id, worker_ctx_, 0);
        return worker_aux_ && worker_aux_ != priority_aux_ &&
               worker_aux_ != priority_ && worker_aux_ != worker_;
    };
    if (s.active) {
        if (driver_->partition(s, priority_ctx_, worker_ctx_) &&
            priority_ctx_ && worker_ctx_ && priority_ctx_ != worker_ctx_ && open()) return true;
        release();
    }
    if (open()) return true;
    destroy();
    return false;
}

void GreenContextLane::release() {
    void* streams[]{priority_, worker_, priority_aux_, worker_aux_};
    for (int i = 3; i >= 0; --i)
        if (streams[i] && std::find(streams, streams + i, streams[i]) == streams + i)
            driver_->destroy_stream(streams[i]);
    priority_aux_ = worker_aux_ = nullptr;
    if (worker_ctx_ && worker_ctx_ != priority_ctx_) driver_->destroy_context(worker_ctx_);
    if (priority_ctx_) driver_->destroy_context(priority_ctx_);
    priority_ = worker_ = priority_ctx_ = worker_ctx_ = nullptr;
}

void GreenContextLane::destroy() {
    release();
    driver_ = nullptr;
    native_.reset();
}

} // namespace hdlab
