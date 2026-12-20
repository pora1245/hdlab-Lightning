#pragma once
#include "core/timetable.hpp"
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

namespace timetable {
inline bool use_events() {
    if (!sink) return false;
    const char* cupti = std::getenv("HDLAB_TIMETABLE_CUPTI");
    return !cupti || std::strcmp(cupti,"1") != 0;
}

// The coordinator runs one synchronous step at a time. Reuse event pairs
// only after their end fence, including the mapped-ticket sampler.
struct Events {
    struct Pair { cudaEvent_t first{}, last{}; } pairs[64];
    unsigned next{};
    Pair* active{};
    bool recorded{};
    bool init() {
        for (auto& p : pairs)
            if (cudaEventCreate(&p.first) != cudaSuccess ||
                cudaEventCreate(&p.last) != cudaSuccess) return false;
        return true;
    }
    ~Events() {
        for (auto& p : pairs) {
            if (p.first) cudaEventDestroy(p.first);
            if (p.last) cudaEventDestroy(p.last);
        }
    }
    void begin(cudaStream_t stream) {
        if (active) return;
        auto& p = pairs[next++ % 64];
        if (cudaEventRecord(p.first,stream) == cudaSuccess) active = &p;
    }
    void mark(cudaStream_t stream) {
        if (active && !recorded)
            recorded = cudaEventRecord(active->last,stream) == cudaSuccess;
    }
    void complete(uint64_t end) {
        if (!active || !recorded) return;
        float ms{};
        if (cudaEventElapsedTime(&ms,active->first,active->last) == cudaSuccess)
            sink("gpu_step_busy",end-uint64_t(ms*1e6),end,current.step,current.rows,"mode=event");
        active = nullptr;
        recorded = false;
    }
};
inline thread_local Events* events{};
inline void begin(cudaStream_t stream) { if (sink && events) events->begin(stream); }
inline void mark(cudaStream_t stream) { if (sink && events) events->mark(stream); }

inline cudaError_t sync(cudaStream_t stream) {
    Span wait("drv_sync_wait","kind=stream");
    const auto rc = cudaStreamSynchronize(stream);
    const auto end = wait.end();
    if (end && events && rc == cudaSuccess) events->complete(end);
    return rc;
}
} // namespace timetable
#endif
