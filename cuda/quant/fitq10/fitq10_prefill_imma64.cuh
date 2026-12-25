#pragma once
#include "quant/fitq10/fitq10_sm80.cuh"

#ifdef __CUDACC__
#include <cuda_bf16.h>
namespace hdlab::fitq10::prefill {
__device__ __forceinline__ uint2 pack_down(float4 v) {
    const __nv_bfloat162_raw xy = __floats2bfloat162_rn(v.x,v.y);
    const __nv_bfloat162_raw zw = __floats2bfloat162_rn(v.z,v.w);
    return {unsigned(xy.x) | (unsigned(xy.y)<<16), unsigned(zw.x) | (unsigned(zw.y)<<16)};
}

struct Job { unsigned expert, first, count; };
struct Bucket {
    const uint16_t* count;
    const uint16_t* ids;
    const Job* jobs;
    const unsigned* slots;
    unsigned fanout;
    bool fast_fwht = true; // A bucket may opt out of the process-wide Fast setting.
    unsigned local_experts = UINT32_MAX;
};
bool configure();
bool eligible(const SegTab& table);
DispatchStatus dense(MatrixView input,const SegTab& table,sm80::RhtRows rows,cudaStream_t stream);
void routed(const ExpertDesc* experts,Bucket bucket,unsigned cap,sm80::RhtRows rows,
            MatrixView output,bool gate,Code code,bool wide,cudaStream_t stream);
} // namespace hdlab::fitq10::prefill

#if HDLAB_FAST_FMAD
namespace hdlab::fitq10::prefill {
struct BucketLaunch { Bucket bucket; Code code; };
struct BucketSync {
    cudaStream_t aux[3]{};
    cudaEvent_t fork{};
    cudaEvent_t join[3]{};
};

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
inline bool enabled_by_default(const char* name) {
    const char* v = std::getenv(name);
    return !v || std::strcmp(v, "0") != 0;
}

inline bool moe_sched_v2() {
    static const bool enabled = enabled_by_default("HDLAB_MOE_SCHED_V2");
    return enabled;
}

inline bool gate128_t4_interleave() {
    static const bool enabled = enabled_by_default("HDLAB_GATE128_T4_INTERLEAVE");
    return enabled;
}

inline bool gate128_fast() {
    static const bool enabled = enabled_by_default("HDLAB_GATE128_FAST");
    return enabled;
}

inline bool plain8_atomic_evict() {
    static const bool enabled = enabled_by_default("HDLAB_PLAIN8_ATOMIC_EVICT");
    return enabled;
}

inline bool prefill_high_only() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_PF_HI");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}
#endif

inline int moe_multi_stream_mode() {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    static const int mode = [] {
        const char* v = std::getenv("HDLAB_MOE_MULTI_STREAM");
        if (!v || std::strcmp(v, "1") == 0) return 1;
        return std::strcmp(v, "0") == 0 ? 0 : 2;
    }();
    return mode;
#else
    const char* mode = std::getenv("HDLAB_MOE_MULTI_STREAM");
    if (mode && std::strcmp(mode,"0") == 0) return 0;
    return mode && std::strcmp(mode,"1") == 0 ? 1 : 2;
#endif
}

// Buckets own disjoint output rows. The caller supplies the largest first.
template<class TailFn>
inline bool routed_overlap(const ExpertDesc* experts,const BucketLaunch* buckets,unsigned count,
                           unsigned cap,sm80::RhtRows rows,MatrixView output,bool gate,bool wide,
                           cudaStream_t main,const BucketSync* sync,TailFn&& launch_tail) {
    const int mode = moe_multi_stream_mode();
    auto launch = [&](unsigned i,cudaStream_t stream) {
        routed(experts,buckets[i].bucket,cap,rows,output,gate,buckets[i].code,wide,stream);
    };
    if (!mode || !count || count > 3 || !sync || !sync->fork || !sync->aux[0] || !sync->join[0]) {
        launch_tail(main);
        for (unsigned i = 0; i < count; ++i) launch(i,main);
        return true;
    }
    if (mode == 1) {
        launch_tail(main);
        if (count == 1) {
            launch(0,main);
            return true;
        }
    }
    const unsigned tail = sync->aux[2] ? 2 : count-1;
    auto active = [&](unsigned k) { return k < count-1 || (mode == 2 && k == tail); };
    for (unsigned k = 0; k < 3; ++k)
        if (active(k) && (!sync->aux[k] || !sync->join[k])) return false;
    if (cudaEventRecord(sync->fork,main) != cudaSuccess) return false;
    for (unsigned k = 0; k < 3; ++k)
        if (active(k) && cudaStreamWaitEvent(sync->aux[k],sync->fork,0) != cudaSuccess) return false;
    launch(0,main);
    for (unsigned i = 1; i < count; ++i) launch(i,sync->aux[i-1]);
    if (mode == 2) launch_tail(sync->aux[tail]);
    for (unsigned k = 0; k < 3; ++k)
        if (active(k) && (cudaEventRecord(sync->join[k],sync->aux[k]) != cudaSuccess ||
                          cudaStreamWaitEvent(main,sync->join[k],0) != cudaSuccess)) return false;
    return true;
}
} // namespace hdlab::fitq10::prefill
#endif
#endif
