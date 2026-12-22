#pragma once
#include "qwen38_prefill_layout.hpp"
#include "qwen38_sm80.cuh"
#include "quant/fitq10/fitq10_routed_projection.cuh"
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
#include "core/router_topk.cuh"
#endif
#include <algorithm>
#include <cstdlib>
#include <type_traits>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#endif

namespace hdlab::qwen38 {
inline MatrixView matrix(float* p,unsigned rows,unsigned width) {
    return {p,4ULL*rows*width,4ULL*width,rows,width,4,Dtype::F32};
}

#ifdef __CUDACC__
namespace routed {
using namespace fitq10::sm80;
using fitq10::Code;
using fitq10::ExpertDesc;
using namespace fitq10::routed;
using fitq10::routed::Task;
using fitq10::routed::moe_combine;
using Shape = MoeShape<hidden,expert_width,top_k>;

template<bool Stream = false,bool Bf16 = false>
__device__ __forceinline__ float4 combine4(const float* dbuf,const Route* routes,unsigned row,unsigned j) {
    return fitq10::routed::combine4<Shape,Stream,Bf16>(dbuf,routes,row,j);
}
// Use the same job width in both the queue builder and its consumers,
// including a partially drained decode batch (small_moe owns rows 1..8).
inline bool mask_decode(unsigned slots) {
    return slots > 8*top_k && slots <= 32*top_k;
}

inline bool count_in_queue(unsigned n) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    return mask_decode(n*top_k);
#else
    (void)n;
    return false;
#endif
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
inline bool active_counted_in_moe(unsigned n) {
    return n == 1 || count_in_queue(n) || n >= 128;
}
#endif

template<unsigned T>
inline void build_queue(const Route* routes,unsigned slots,Queue* queue,
                        const ExpertDesc* table,cudaStream_t stream,[[maybe_unused]] unsigned* active = nullptr) {
    if constexpr (T == 16 || T == 32) {
        if (slots > 1024) {
            const unsigned chunks = route_chunks<top_k>(slots);
            route_counts<experts,top_k><<<chunks,experts,0,stream>>>(routes,slots,queue);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            // prefill_span<top_k>(slots) == 128 always takes the multi-block route_counts path.
            static_assert(128 * top_k > 1024);
            const bool schedule = T != 32 || !table || prefill_span<top_k>(slots) != 128 ||
                                  fitq10::prefill::moe_sched_v2();
            group_routes<experts,top_k,T,true><<<1,experts,0,stream>>>(routes,slots,queue,table,active,
                                                        schedule);
#else
            group_routes<experts,top_k,T,true><<<1,experts,0,stream>>>(routes,slots,queue,table);
#endif
            route_scatter<experts,top_k><<<(slots+127)/128,128,0,stream>>>(routes,slots,queue);
            return;
        }
    }
    if constexpr (T == 8 || T == 16) {
        if (table && mask_decode(slots)) {
#if HDLAB_FAST_FMAD
            group_decode_routes<experts,top_k,T,Shape::gu_chunks><<<1,experts,0,stream>>>(routes,slots,queue,table,active);
#else
            group_decode_routes<experts,top_k,T,Shape::gu_chunks><<<1,experts,0,stream>>>(routes,slots,queue,table);
#endif
            return;
        }
    }
    group_routes<experts,top_k,T><<<1,experts,0,stream>>>(routes,slots,queue,table);
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
inline bool rht_1warp_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_RHT_1WARP");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}
#endif

inline void launch_rht_down(MatrixView mid,const ExpertDesc* table,const Route* routes,
                            RhtRows h,cudaStream_t st) {
    // The arena provides aligned packed rows. valid_sm80 bounds the down
    // rotation by the largest power-of-two divisor of expert_width.
    const unsigned slots = h.rows;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    if (mid.dtype == Dtype::Bf16) {
        if (slots >= 1024u && rht_1warp_fast())
            rht_down_1warp_kernel<expert_width,true,hidden,true><<<ceil_div(slots,8u),256,0,st>>>(mid,table,routes,h);
        else rht_hq<Shape,true,true><<<slots,rht_hq_threads<Shape,true>(),0,st>>>(mid,table,routes,h);
        return;
    }
    // Keep the five-warp CTA for short batches with fewer than 128 eight-row CTAs.
    if (slots >= 1024u && rht_1warp_fast()) {
        rht_down_1warp_kernel<expert_width,false,hidden,true><<<ceil_div(slots,8u),256,0,st>>>(mid,table,routes,h);
        return;
    }
#endif
    rht_hq<Shape,true><<<slots,rht_hq_threads<Shape,true>(),0,st>>>(mid,table,routes,h);
}

inline bool moe_option(const char* name) {
    const char* value = std::getenv(name);
    return !value || std::strcmp(value,"0") != 0;
}

#if HDLAB_FAST_FMAD
struct DecodeOptions {
    bool one_pass = moe_option("HDLAB_RS_GU_1PASS");
    bool pipe_t5 = moe_option("HDLAB_RS_T5_PIPE");
    bool bf16_down = moe_option("HDLAB_MOE_BF16_DBUF");
};

inline const DecodeOptions& decode_options() {
    static const DecodeOptions options;
    return options;
}

inline bool rs_down_direct() {
    static const bool enabled = moe_option("HDLAB_RS_DOWN_DIRECT");
    return enabled;
}

inline bool prefill_moe_tail_fast() {
    static const bool enabled = moe_option("HDLAB_PREFILL_MOE_TAIL");
    return enabled;
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
inline bool prefill_tail_opt() {
    static const bool enabled = moe_option("HDLAB_PREFILL_TAIL_OPT");
    return enabled;
}
#endif

inline bool prefill_tail_down_direct() {
    static const bool enabled = moe_option("HDLAB_PREFILL_TAIL_DOWN_DIRECT");
    return enabled;
}
#endif

inline bool rs_fast() {
#if HDLAB_FAST_FMAD
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_RS_FAST");
        return !value || value[0] != '0';
    }();
    return enabled;
#else
    return false;
#endif
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
static_assert(decode_waves == 2);
inline bool rs_wave_split() {
    static const bool enabled = moe_option("HDLAB_RS_WAVE_SPLIT");
    return enabled;
}
#endif

// Only compact the Down view. GU partials still own the full FP32 allocation.
// Single-token post_moe retains FP32. Multi-token inject can only retain
// BF16. If compaction is unavailable, combine immediately into block.
inline MatrixView down_view(float* dbuf,unsigned slots,bool fast,bool retain) {
    if (fast && (!retain || slots > top_k) && hidden%4 == 0 && uintptr_t(dbuf)%8 == 0) {
#if HDLAB_FAST_FMAD
        const bool enabled = decode_options().bf16_down;
#else
        static const bool enabled = [] {
            const char* value = std::getenv("HDLAB_MOE_BF16_DBUF");
            return !value || value[0] != '0' || value[1] != '\0';
        }();
#endif
        if (enabled) return {dbuf,2ULL*slots*hidden,2ULL*hidden,slots,hidden,8,Dtype::Bf16};
    }
    return matrix(dbuf,slots,hidden);
}

inline bool retain_down(float** down,MatrixView dst) {
    if (!down || (dst.rows > top_k && dst.dtype != Dtype::Bf16)) return false;
    *down = static_cast<float*>(dst.data);
    return true;
}

inline void combine_down(MatrixView dst,const Route* routes,float* out,cudaStream_t stream,unsigned threads = 128) {
    const dim3 grid((hidden/4+threads-1)/threads,dst.rows/top_k);
    auto* data = static_cast<const float*>(dst.data);
    if (dst.dtype == Dtype::Bf16) moe_combine<Shape,true><<<grid,threads,0,stream>>>(data,routes,out);
    else moe_combine<Shape,false><<<grid,threads,0,stream>>>(data,routes,out);
}
#ifdef HDLAB_QWEN38_FIXED_TILES
#include "qwen38_small_moe.cuh"
#endif

#ifdef HDLAB_MODEL_QWEN4_35B
#include "qwen4_bf16_moe.cuh"
#endif

// The first qualifying job costs MinRows slots per expert. Each
// additional qualifying job requires another full T slots.
template<unsigned T,unsigned MinRows = 1>
inline unsigned job_cap(unsigned slots) {
    const unsigned active = std::min(slots/MinRows,experts);
    return active+(slots-active*MinRows)/T;
}

// configure_small_decode caches the device geometry before capture. The
// queue length and K partition remain device decisions on every replay.
inline unsigned wave_rows(unsigned chunks) {
    unsigned sms = 1; // A minimal striding grid also works before configuration.
#ifdef HDLAB_QWEN38_FIXED_TILES
    sms = std::max(sms,small_decode_sms_cache());
#endif
    return 4*((sms+chunks-1)/chunks);
}

template<unsigned T,bool Gu>
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
inline auto launch_projection(const ExpertDesc* table,const Route* routes,Queue* queue,
                              unsigned slots,RhtRows rows,MatrixView dst,bool all_t4,
                              bool fast,cudaStream_t stream,[[maybe_unused]] bool enable_rs = rs_fast(),
                              const fitq10::prefill::BucketSync* bkt_sync = nullptr) {
#else
inline void launch_projection(const ExpertDesc* table,const Route* routes,Queue* queue,
                              unsigned slots,RhtRows rows,MatrixView dst,bool all_t4,
                              bool fast,cudaStream_t stream,[[maybe_unused]] bool enable_rs = rs_fast()) {
#endif
    constexpr unsigned width = Gu ? expert_width : hidden;
    auto run = [&]<unsigned Tile,Code C,bool Bucketed = false,bool Vector = Bucketed>(unsigned cap) {
        routed_kernel<Shape,Tile,C,Bucketed,Vector><<<dim3((width+M_CTA-1)/M_CTA,cap),
            Stage<Tile>::threads,sizeof(Stage<Tile>),stream>>>(table,routes,queue,slots,rows,dst,Gu);
    };
    constexpr bool aligned = expert_width%M_CTA == 0 && hidden%M_CTA == 0;
    if constexpr (aligned) {
        if constexpr (T == 32) {
            if (fast && queue) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                auto tail_fn = [&](cudaStream_t stream) {
#endif
                const unsigned cap_y = std::min(std::min(slots,experts),wave_rows(width/M_CTA));
#if HDLAB_FAST_FMAD
                auto launch_tail = [&]<Code C,bool FastRs,bool FastSwiglu = false>() {
#else
                auto launch_tail = [&]<Code C,bool FastRs>() {
#endif
#if HDLAB_FAST_FMAD
                    unsigned jobs = FastRs && C == Code::invalid && (Gu || prefill_tail_down_direct())
                        ? std::min(slots,experts) : cap_y;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                    // Mixed GU indexes one job directly. Down strides over count[0],
                    // so retain four waves for load balance across different codecs.
                    if constexpr (!Gu && FastRs && C == Code::invalid)
                        if (prefill_tail_opt()) jobs = std::min(jobs,4u*cap_y);
#endif
#else
                    const unsigned jobs = cap_y;
#endif
#if HDLAB_FAST_FMAD
                    routed_kernel<Shape,16,C,true,Gu,FastRs,FastSwiglu><<<dim3(width/M_CTA,jobs),
#else
                    routed_kernel<Shape,16,C,true,Gu,FastRs><<<dim3(width/M_CTA,jobs),
#endif
                        256,sizeof(RoutedStreamSmem<16,Gu,FastRs>),stream>>>(table,routes,queue,slots,rows,dst,Gu
#if HDLAB_FAST_FMAD
                        ,FastRs && prefill_moe_tail_fast()
#endif
                        );
                };
                auto tail = [&]<Code C>() {
#if HDLAB_FAST_FMAD
                    if (enable_rs) {
                        if constexpr (Gu)
                            if (fast_swiglu()) return launch_tail.template operator()<C,true,true>();
                        return launch_tail.template operator()<C,true>();
                    }
#endif
                    launch_tail.template operator()<C,false>();
                };
                if (all_t4) tail.template operator()<Code::t4>();
                else tail.template operator()<Code::invalid>();
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                };
#endif
                const bool wide = prefill_span<top_k>(slots) == 128u;
                const auto cap = wide ? job_cap<128,17>(slots) : job_cap<64,17>(slots);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                using fitq10::prefill::BucketLaunch;
                BucketLaunch buckets[3];
                unsigned count = 0;
                auto large = [&](Code code) {
                    const unsigned b = bucket(code,Gu,Population::large);
                    const auto* indices = reinterpret_cast<const unsigned*>(queue+1);
                    const auto* tasks = reinterpret_cast<const Task*>(indices+slots);
                    const auto* ids = reinterpret_cast<const uint16_t*>(tasks+slots)+b*slots;
                    buckets[count++] = {{queue->count+b,ids,tasks,indices,Gu ? top_k : 1},code};
                };
                large(all_t4 || Gu ? Code::t4 : Code::t5);
                if (!all_t4) {
                    large(Gu ? Code::t5 : Code::t4);
                    large(Code::invalid);
                }
                return fitq10::prefill::routed_overlap(table,buckets,count,cap,rows,dst,Gu,wide,
                                                        stream,bkt_sync,tail_fn);
#else
                auto large = [&](Code code) {
                    const unsigned b = bucket(code,Gu,Population::large);
                    // Queue lives on device. Compute addresses without reading
                    // counts or synchronizing the host with the route scan.
                    const auto* indices = reinterpret_cast<const unsigned*>(queue+1);
                    const auto* tasks = reinterpret_cast<const Task*>(indices+slots);
                    const auto* ids = reinterpret_cast<const uint16_t*>(tasks+slots)+b*slots;
                    fitq10::prefill::routed(table,{queue->count+b,ids,tasks,indices,Gu ? top_k : 1},
                                            cap,rows,dst,Gu,code,wide,stream);
                };
                large(Code::t4);
                if (!all_t4) {
                    large(Code::t5);
                    large(Code::invalid);
                }
                return;
#endif
            }
        }
        if constexpr (T == 8 || T == 16) {
            if (fast) {
                const unsigned jobs = queue ? std::min(slots,experts+slots/T) : slots;
#if HDLAB_FAST_FMAD
                const bool fast_decode = decode_options().one_pass;
                const bool pipe_t5 = decode_options().pipe_t5;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                const bool wave_split = rs_wave_split();
#else
                const char* split = std::getenv("HDLAB_RS_WAVE_SPLIT");
                const bool wave_split = !split || *split != '0';
#endif
#endif
                auto run_stream = [&]<unsigned Tile,bool Decode>() {
                    constexpr unsigned chunks = width/M_CTA;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                    const unsigned wave = Decode && Gu && wave_split && gate_wave_rows()
                        ? gate_wave_rows() : Decode ? wave_rows(chunks) : 0;
#else
                    const unsigned wave = Decode ? wave_rows(chunks) : 0;
#endif
                    const dim3 grid(chunks,
#if HDLAB_FAST_FMAD
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                        Decode && Gu && wave_split
                            ? std::max(decode_waves*wave,std::max(slots,std::min(2u*slots,4u*wave)))
                            :
#endif
                        Decode && !Gu && Tile == 16 && enable_rs && rs_down_direct()
                            ? std::max(decode_waves*wave,queue ? std::min(slots,experts+slots/Tile) : slots)
                            :
#endif
                        Decode ? std::max(decode_waves*wave,Gu ? slots : 0u) : jobs);
#if HDLAB_FAST_FMAD
                    auto kernel = [&]<Code C,bool FastRs,bool FastSwiglu = false>() {
#else
                    auto kernel = [&]<Code C,bool FastRs>() {
#endif
#if HDLAB_FAST_FMAD
                        routed_stream_kernel<Shape,Tile,C,Gu,Decode,FastRs,FastSwiglu><<<grid,256,sizeof(RoutedStreamSmem<Tile,Gu,FastRs>),stream>>>(
#else
                        routed_stream_kernel<Shape,Tile,C,Gu,Decode,FastRs><<<grid,256,sizeof(RoutedStreamSmem<Tile,Gu,FastRs>),stream>>>(
#endif
                            table,routes,queue,slots,rows,dst,wave
#if HDLAB_FAST_FMAD
                            ,FastRs && Decode && pipe_t5,FastRs && Decode && fast_decode,wave_split
#endif
                            );
                    };
                    auto launch = [&]<Code C>() {
#if HDLAB_FAST_FMAD
                        if constexpr (Tile == 16)
                            if (enable_rs) {
                                if constexpr (Gu)
                                    if (fast_swiglu()) return kernel.template operator()<C,true,true>();
                                return kernel.template operator()<C,true>();
                            }
#endif
                        kernel.template operator()<C,false>();
                    };
                    if (all_t4) return launch.template operator()<Code::t4>();
                    return launch.template operator()<Code::invalid>();
                };
                if (queue && mask_decode(slots)) {
                    return run_stream.template operator()<16,true>();
                }
                return run_stream.template operator()<T,false>();
            }
        }
    }
    const unsigned jobs = queue ? std::min(slots,experts+slots/T) : slots;
    if constexpr (T == 8 || T == 16) {
        if (fast) {
            if (all_t4) return run.template operator()<T,Code::t4,false,true>(jobs);
            return run.template operator()<T,Code::invalid,false,true>(jobs);
        }
    }
    if constexpr (T >= 8) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (all_t4) run.template operator()<T,Code::t4>(jobs);
        else run.template operator()<T,Code::invalid>(jobs);
        if constexpr (T == 32) return true;
#else
        if (all_t4) return run.template operator()<T,Code::t4>(jobs);
        run.template operator()<T,Code::invalid>(jobs);
#endif
    } else {
        static_assert(T >= 8, "Smaller tiles use grouped_gemv");
    }
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
inline bool moe_mid_bf16_fast() {
    static const bool enabled = moe_option("HDLAB_MOE_MID_BF16");
    return enabled;
}

inline MatrixView mid_view(float* tmp,unsigned slots,bool allow_bf16) {
    if (allow_bf16 && moe_mid_bf16_fast())
        return {tmp,2ULL*slots*expert_width,2ULL*expert_width,slots,expert_width,8,Dtype::Bf16};
    return matrix(tmp,slots,expert_width);
}
#endif

template<unsigned T>
inline bool launch_tile(unsigned n,float* input,float* out,const ExpertDesc* table,const Route* routes,
                   Workspace queues,Workspace work,bool all_t4,fitq10::Mode mode,
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                   float** down,bool enable_rs = rs_fast(),unsigned* active = nullptr,
                   bool allow_bf16 = true) {
#else
                   float** down,bool enable_rs = rs_fast(),unsigned* active = nullptr) {
#endif
    static_assert(hidden % 4 == 0 && expert_width % 4 == 0);
    if (n > 1 && !queues.data) return false;
    const unsigned slots = n*top_k;
    const auto stream = static_cast<cudaStream_t>(work.stream);
    auto* queue = n > 1 ? static_cast<Queue*>(queues.data) : nullptr;
    constexpr bool aligned = expert_width%M_CTA == 0 && hidden%M_CTA == 0;
    constexpr bool gemv = aligned && hidden >= 2*expert_width;
    const bool fast = aligned && mode == fitq10::Mode::Fast;
    const bool bucketed = T == 32 && fast;
    const bool lpt_table = bucketed || (fast && (T == 8 || T == 16));
    if (queue) build_queue<T>(routes,slots,queue,lpt_table ? table : nullptr,stream,active);
    constexpr unsigned dx = (hidden+63)/64*64, dh = (expert_width+63)/64*64;
    auto* xq = static_cast<int8_t*>(work.data);
    auto* hq = xq+n*dx;
    auto* dbuf = reinterpret_cast<float*>(hq+slots*dh);
    // Keep both float4 destinations aligned even when n is odd.
    auto* tmp = dbuf+slots*hidden;
    auto* stats = tmp+slots*expert_width;
    RhtRows x{xq,stats,reinterpret_cast<int*>(stats+n),dx,n};
    stats += 2*n;
    RhtRows h{hq,stats,reinterpret_cast<int*>(stats+slots),dh,slots};
    if (fast) rht_hq<Shape,false><<<n,rht_hq_threads<Shape,false>(),0,stream>>>(matrix(input,n,hidden),table,routes,x);
    else rht_reference<Shape><<<n,128,0,stream>>>(matrix(input,n,hidden),table,routes,x,false);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    // finish_gemv writes FP32 directly. Keep the split projection scratch before tmp intact.
    const auto mid = mid_view(tmp,slots,allow_bf16 && fast && !(gemv && T <= 4) && (T != 32 || queue));
#else
    const auto mid = matrix(tmp,slots,expert_width);
#endif
    auto project = [&]<bool Gu>(RhtRows rows,MatrixView dst) {
        if constexpr (gemv && T <= 4) {
            constexpr unsigned width = Gu ? expert_width : hidden;
            grouped_gemv<Shape,T><<<dim3((Gu ? 2 : 1)*width/16,slots),256,0,stream>>>(
                table,routes,queue,slots,rows,dbuf,Gu);
            finish_gemv<Shape,Gu><<<dim3(width/M_CTA,slots),128,0,stream>>>(
                table,routes,dbuf,static_cast<float*>(dst.data));
        } else {
            launch_projection<T,Gu>(table,routes,queue,slots,rows,dst,all_t4,
                                    mode == fitq10::Mode::Fast,stream,enable_rs);
        }
    };
    project.template operator()<true>(x,mid);
    if (fast) launch_rht_down(mid,table,routes,h,stream);
    else rht_reference<Shape><<<slots,128,0,stream>>>(mid,table,routes,h,true);
    // GEMV and unbucketed T=32 use the FP32 fallback epilogue.
    const auto dst = down_view(dbuf,slots,fast && T >= 8 && (T != 32 || queue),down != nullptr);
    project.template operator()<false>(h,dst);
    if (!retain_down(down,dst)) combine_down(dst,routes,out,stream);
    return cudaGetLastError() == cudaSuccess;
}
inline bool launch(unsigned n,float* input,float* out,const ExpertDesc* table,const Route* routes,
                   Workspace queues,Workspace work,bool all_t4,fitq10::Mode mode,
                   float** down = nullptr,unsigned* active = nullptr) {
#ifdef HDLAB_QWEN38_FIXED_TILES
    if (mode == fitq10::Mode::Fast && n <= 8)
        return small_moe(n,input,out,table,routes,queues,work,down,
                         static_cast<cudaStream_t>(work.stream),static_cast<cudaStream_t>(work.stream),
                         [] { return true; }
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                         ,active
#endif
                         );
#endif
    if constexpr (expert_width%M_CTA == 0 && hidden%M_CTA == 0 && hidden >= 2*expert_width) {
        if (n == 1) return launch_tile<1>(n,input,out,table,routes,queues,work,all_t4,mode,down);
        if (n <= 4) return launch_tile<4>(n,input,out,table,routes,queues,work,all_t4,mode,down);
    }
    if (mode == fitq10::Mode::Fast && (n >= 32 || count_in_queue(n))) {
        const auto need = fitq10::routed_bytes(n,top_k,hidden,expert_width);
        if (!need.queues || !queues.data || queues.bytes < need.queues || !work.data ||
            work.bytes < need.scratch || uintptr_t(work.data)%16 || uintptr_t(queues.data)%alignof(Queue))
            return false;
        if (count_in_queue(n))
            return launch_tile<16>(n,input,out,table,routes,queues,work,all_t4,mode,down,rs_fast(),active);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        return launch_tile<32>(n,input,out,table,routes,queues,work,all_t4,mode,down,rs_fast(),n >= 128 ? active : nullptr);
#else
        return launch_tile<32>(n,input,out,table,routes,queues,work,all_t4,mode,down);
#endif
    }
    if (n >= 128) return launch_tile<32>(n,input,out,table,routes,queues,work,all_t4,mode,down);
    if (n >= 32) return launch_tile<16>(n,input,out,table,routes,queues,work,all_t4,mode,down);
    return launch_tile<8>(n,input,out,table,routes,queues,work,all_t4,mode,down);
}
} // namespace routed
#endif
} // namespace hdlab::qwen38
