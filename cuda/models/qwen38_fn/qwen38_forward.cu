#include "qwen38_timing.hpp"
#include "qwen38_live.hpp"
#if HDLAB_ENABLE_VISION && defined(HDLAB_QWEN38_FIXED_TILES) && defined(__CUDACC__)
#include "qwen38_vision.cuh"
#include "qwen38_sha256.hpp"
#endif
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
#include "qwen38_lora.cuh"
#endif
#include "quant/fitq10/plain8_rows.hpp"
#include "qwen38_decode_graph.hpp"
#include "quant/fitq10/fitq10_gpu_loader.cuh"
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES) && defined(__CUDACC__)
#include "quant/fitq10/fitq10_prequant.cuh"
#include "qwen38_qsa_epilogue.cuh"
#endif
#include "qwen38_dsampler.cuh"
#include "qwen38_dspark.cuh"
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES) && defined(__CUDACC__)
namespace hdlab::qwen38 {
namespace {
__device__ __forceinline__ void shared_down_row(const uint4*,const float*,float*,unsigned);
}
}
#endif
#include "qwen38_moe.cuh"
#include "core/bf16_gemv.cuh"
#include "core/int8_mma.cuh"
#include "core/plain8_tc.cuh"
#include "core/router_topk.cuh"
#include "quant/rht_kv/rht_kv.cuh"
#ifdef __CUDACC__
#include <cuda_bf16.h>
#include "core/bf16_tc_gemm.cuh"
#include <iterator>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#endif
#include <algorithm>
#include <atomic>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hdlab::qwen38 {
namespace {
struct ProfAccum {
    double emb, ple_w, ple_p, ple_g;
    double hc_n, hc_e, hc_m;
    double gdn_f, gdn_e, gdn_c, gdn_s, gdn_no;
    double qsa_f, qsa_e, qsa_r, qsa_a, qsa_o;
    double rte, rtk, moe, sh_e, sh_a, head;
    double ple_gather, gpu;
};

// Graph capture and ordinary execution instantiate a body with no timing branches.
struct Untimed {
    bool operator()(double ProfAccum::*,auto op) const { return op(); }
};

#ifdef __CUDACC__
// Queue jobs can split an expert and small batches bypass Queue entirely.
// Count from the actual route IDs after both MoE streams have rejoined.
__global__ void count_active_experts(const Route* routes,unsigned slots,unsigned* result) {
#ifdef HDLAB_MODEL_QWEN4_35B
    static_assert(experts == 256 && top_k == 8);
#else
    static_assert(experts == 512);
#endif
    __shared__ unsigned bits[16];
    const unsigned t = threadIdx.x;
    if (t < 16) bits[t] = 0;
    __syncthreads();
    for (unsigned j = blockIdx.x*blockDim.x+t; j < slots; j += blockDim.x*gridDim.x) {
        const unsigned id = routes[j].expert;
        if (id < experts) atomicOr(bits+(id>>5),1u<<(id&31));
    }
    __syncthreads();
    if (gridDim.x > 1) {
        if (t < 16) result[blockIdx.x*16+t] = bits[t];
    } else if (t < 32) {
        const unsigned count = __reduce_add_sync(0xffffffffu,t < 16 ? __popc(bits[t]) : 0);
        if (!t) *result = count;
    }
}

__global__ void merge_expert_masks(const unsigned* masks,unsigned blocks,unsigned* result) {
    const unsigned t = threadIdx.x;
    unsigned bits = 0;
    for (unsigned b = t/16; b < blocks; b += 2) bits |= masks[b*16+t%16];
    bits |= __shfl_xor_sync(0xffffffffu,bits,16);
    const unsigned total = __reduce_add_sync(0xffffffffu,t < 16 ? __popc(bits) : 0);
    if (!t) *result = total;
}

bool launch_expert_count(const Route* routes,unsigned n,unsigned* result,float* scores,cudaStream_t st) {
    // Router logits are dead after the MoE join. Store one bitmap per CTA
    // there, keeping the mapped host destination single-writer.
    const unsigned blocks = std::min(64u,unsigned(ceil_div(n,64)));
    static_assert(64*16 <= 65*experts);
    auto* masks = reinterpret_cast<unsigned*>(scores);
    count_active_experts<<<blocks,n <= 32 ? 32 : 256,0,st>>>(routes,n*top_k,blocks > 1 ? masks : result);
    if (blocks > 1) {
        if (cudaGetLastError() != cudaSuccess) return false;
        merge_expert_masks<<<1,32,0,st>>>(masks,blocks,result);
    }
    return cudaGetLastError() == cudaSuccess;
}

#ifndef HDLAB_MODEL_QWEN4_35B
// Keep the shared router's 16 group sums, normalized FP32 keys and
// integer REDUX tie-break. Merge its four sorted lists in parallel: each
// warp compares its ten winners with the other thirty in a single ballot
// per winner. No truncation of score bits, including subnormals.
__global__ __launch_bounds__(128,12)
void router_topk_prefill_kernel(const float* input,Route* output) {
    static_assert(experts == 512 && top_k == 10);
    using hdlab::detail::RouterWinner;
    __shared__ float maxima[4], sums[16];
    __shared__ RouterWinner lists[4][10], best[10];
    const unsigned row = blockIdx.x, tid = threadIdx.x, warp = tid/32, lane = tid%32;
    float p[4], peak = -INFINITY;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        p[i] = __ldcs(input+row*512+tid+128*i);
        peak = fmaxf(peak,p[i]);
    }
    peak = warp_reduce<true>(peak);
    if (!lane) maxima[warp] = peak;
    __syncthreads();
    peak = warp_reduce<true,4>(maxima[lane%4]);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        p[i] = ::expf(p[i]-peak);
        const float s = warp_reduce(p[i]);
        if (!lane) sums[warp+4*i] = s;
    }
    __syncthreads();
    const float sum = warp_reduce<false,16>(sums[lane%16]);
    RouterWinner a[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const float pr = p[i]/sum;
        a[i] = {pr >= 0.f ? pr : 0.f,tid+128*i};
    }
    hdlab::detail::router_sort_desc(a);
#pragma unroll 2
    for (unsigned i = 0; i < 10; ++i) {
        const auto winner = hdlab::detail::router_warp_best<true>(a[0]);
        if (!lane) lists[warp][i] = winner;
        if (winner.id == a[0].id) {
            a[0] = a[1]; a[1] = a[2]; a[2] = a[3]; a[3] = {-1.f,UINT32_MAX};
        }
    }
    __syncthreads();
    const auto other = lists[(warp+1+lane/10)%4][lane%10];
#pragma unroll
    for (unsigned i = 0; i < 10; ++i) {
        const auto w = lists[warp][i];
        const bool ahead = other.score > w.score || (other.score == w.score && other.id < w.id);
        const unsigned rank = i+__popc(__ballot_sync(0xffffffffu,lane < 30 && ahead));
        if (!lane && rank < 10) best[rank] = w;
    }
    __syncthreads();
    if (tid < 10) {
        float mass = 0.f;
#pragma unroll
        for (unsigned i = 0; i < 10; ++i) mass += best[i].score;
        const unsigned ord = row*10+tid;
        const float weight = mass > 0.f ? best[tid].score/mass : 0.f;
        output[ord] = {row,best[tid].id,weight,ord};
    }
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
struct PackedDecodeFlags {
    bool router, router_sk, shared, down;
};

const PackedDecodeFlags& packed_decode_flags() {
    auto enabled = [](const char* name) {
        const char* value = std::getenv(name);
        return !value || std::strcmp(value,"0") != 0;
    };
    static const char* router = std::getenv("HDLAB_DECODE_ROUTER_BF16TC");
    static const char* sk = std::getenv("HDLAB_DECODE_ROUTER_BF16TC_SK");
    static const PackedDecodeFlags flags{router && std::strcmp(router,"1") == 0,
        sk && std::strcmp(sk,"1") == 0,enabled("HDLAB_DECODE_SHARED_BF16TC"),enabled("HDLAB_DECODE_SHARED_DOWN_BF16TC")};
    return flags;
}

bool route_small_input_fuse() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_ROUTE_SMALL_INPUT_FUSE");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

bool router_redux_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_ROUTER_REDUX");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

__device__ __forceinline__ unsigned f2ord(float x) {
    if (!(x == x)) return 0u;
    const unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ord2f(unsigned u) {
    return __uint_as_float((u & 0x80000000u) ? (u ^ 0x80000000u) : ~u);
}

__global__ __launch_bounds__(256,6)
void router_topk_prefill_redux_kernel(const float* __restrict__ input,Route* __restrict__ output,unsigned rows) {
    static_assert(experts == 512 && top_k == 10);
    const unsigned row = blockIdx.x*(blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const unsigned lane = threadIdx.x & 31u;
    const auto* src4 = reinterpret_cast<const float4*>(input+row*experts);
    unsigned m0 = 0, m1 = 0, m2 = 0, i0 = UINT32_MAX, i1 = UINT32_MAX, i2 = UINT32_MAX;
    // Visit IDs in ascending order so equal scores keep the earlier ID.
#pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
        const unsigned q = c*32u+lane;
        const float4 v = __ldcs(src4+q);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned m = f2ord(j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w);
            const unsigned id = q*4+j;
            if (m > m0 || i0 == UINT32_MAX) {
                m2 = m1; i2 = i1; m1 = m0; i1 = i0; m0 = m; i0 = id;
            } else if (m > m1 || i1 == UINT32_MAX) {
                m2 = m1; i2 = i1; m1 = m; i1 = id;
            } else if (m > m2 || i2 == UINT32_MAX) {
                m2 = m; i2 = id;
            }
        }
    }
    constexpr unsigned mask = 0xffffffffu;
    unsigned popped = 0, peak_ord = 0, win_ord_lane = 0, win_id_lane = 0;
#pragma unroll
    for (unsigned k = 0; k < 10; ++k) {
        const unsigned w_ord = __reduce_max_sync(mask,m0);
        if (!k) peak_ord = w_ord;
        const unsigned eq = __ballot_sync(mask,m0 == w_ord);
        const unsigned w_id = __popc(eq) == 1 ? __shfl_sync(mask,i0,__ffs(eq)-1)
                                              : __reduce_min_sync(mask,m0 == w_ord ? i0 : UINT32_MAX);
        if (lane == k) { win_ord_lane = w_ord; win_id_lane = w_id; }
        if (i0 == w_id && k < 9) {
            popped |= 1u << (((i0 >> 2)/32u)*4u + (i0 & 3u));
            const int count = __popc(popped);
            if (count == 1) { m0 = m1; i0 = i1; }
            else if (count == 2) { m0 = m2; i0 = i2; }
            else {
                m0 = 0; i0 = UINT32_MAX;
#pragma unroll 1
                for (unsigned c = 0; c < 4; ++c) {
                    const unsigned q = c*32u+lane;
                    const float4 v = __ldcs(src4+q);
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j) {
                        const unsigned m = f2ord(j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w);
                        if (!(popped & (1u << (4*c+j))) && (m > m0 || i0 == UINT32_MAX)) {
                            m0 = m; i0 = q*4+j;
                        }
                    }
                }
            }
        }
    }
    float e = 0.f;
    if (lane < 10 && win_ord_lane > 0x007fffffu && peak_ord > 0x007fffffu)
        e = ::expf(ord2f(win_ord_lane)-ord2f(peak_ord));
    float mass = e;
#pragma unroll
    for (unsigned d = 1; d <= 8; d *= 2) mass += __shfl_xor_sync(mask,mass,d);
    if (lane < 10) {
        const unsigned ord = row*10+lane;
        output[ord] = {row,win_id_lane,mass > 0.f ? e/mass : 0.f,ord};
    }
}
#endif

#endif
// Use the same integer warp reductions as wide decode for small rows.
// Softmax, lower-ID ties and top-k mass retain the original order.
cudaError_t forward_route(const float* scores,Route* routes,unsigned n,cudaStream_t st,const BatchRow* decode = nullptr) {
    if (decode) {
        if (n >= 16) router_topk_decode_kernel<experts,top_k,true,BatchRow><<<n,128,0,st>>>(scores,routes,decode);
        else router_topk_decode_kernel<experts,top_k,false,BatchRow><<<n,128,0,st>>>(scores,routes,decode);
        return cudaGetLastError();
    }
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    if (n >= 256 && !(uintptr_t(scores) & 15u) && router_redux_fast()) {
        router_topk_prefill_redux_kernel<<<ceil_div(n,8u),256,0,st>>>(scores,routes,n);
        return cudaGetLastError();
    }
#endif
#ifdef HDLAB_MODEL_QWEN4_35B
    return launch_route(scores,routes,n,st);
#else
    if (n >= 256) {
        router_topk_prefill_kernel<<<n,128,0,st>>>(scores,routes);
        return cudaGetLastError();
    }
    if (n != 1) return launch_route(scores,routes,n,st);
    router_topk_kernel<experts,top_k,true><<<1,128,0,st>>>(scores,routes);
    return cudaGetLastError();
#endif
}

struct Counted : Untimed {};
// Driver::step fences forward before drv_post_commit. Its total span ends
// after the timetable context resets. The sink retains the strings, so intern
// every possible detail once before seal, never format into a reusable buffer.
struct ExpertDetails {
    char text[layers*experts+1][80];
    ExpertDetails() {
        for (unsigned n = 0; n <= layers*experts; ++n)
            std::snprintf(text[n],sizeof(text[n]),",unique_experts=%u,unique_experts_per_layer=%.6f",
                          n,double(n)/layers);
    }
};
std::unique_ptr<ExpertDetails> expert_details;
timetable::Sink downstream{};
thread_local const unsigned* active_counts{};
thread_local bool committed{};
void expert_sink(const char* name,uint64_t start,uint64_t end,uint64_t step,uint32_t rows,const char* detail) {
    if (active_counts && !std::strcmp(name,"drv_post_commit")) committed = true;
    if (active_counts && !std::strcmp(name,"drv_step_total")) {
        if (committed) {
            unsigned total = 0;
            for (unsigned i = 0; i < layers; ++i) total += active_counts[i];
            if (total <= layers*experts) detail = expert_details->text[total];
        }
        active_counts = nullptr;
        committed = false;
    }
    downstream(name,start,end,step,rows,detail);
}

// Installed during single-worker bind before loader and gather threads start.
bool enable_expert_counts() {
    const char* env = std::getenv("HDLAB_TIMETABLE");
    if (!timetable::sink || !env || std::strcmp(env,"1")) return false;
    if (!expert_details) expert_details = std::make_unique<ExpertDetails>();
    if (timetable::sink != expert_sink) {
        downstream = timetable::sink;
        timetable::sink = expert_sink;
    }
    return true;
}
unsigned* count_tail(PinnedStage& stage) {
    return reinterpret_cast<unsigned*>(static_cast<uint8_t*>(stage.data)+PinnedStage::capacity);
}
void begin_forward(cudaStream_t st,PinnedStage& stage) {
    if (timetable::sink) {
        if (timetable::sink == expert_sink && timetable::current.step) active_counts = count_tail(stage);
        timetable::begin(st);
    }
}
#endif

// Thread-safe abort signal with wake hook so asynchronous PLE errors immediately
// wake any waiting reader/dispatcher condition variables (prevents P1-D deadlocks).
struct AbortSignal {
    std::atomic<bool> flag{false};
    std::mutex mu;
    std::function<void()> hook;

    void set_hook(std::function<void()> fn) {
        std::lock_guard lock(mu);
        hook = std::move(fn);
        if (flag.load(std::memory_order_acquire) && hook) hook();
    }
    void clear_hook() {
        std::lock_guard lock(mu);
        hook = nullptr;
    }
    void trigger() {
        flag.store(true, std::memory_order_release);
        std::lock_guard lock(mu);
        if (hook) hook();
    }
    bool load() const noexcept { return flag.load(std::memory_order_acquire); }
};

#ifdef __CUDACC__
// Workers own a private repack strip. Batch many small tensors in each pinned
// slab, handing ownership back only after the last DMA from it has completed.
struct WeightUpload {
    static constexpr unsigned max_workers = 16;
    static constexpr unsigned max_slabs = 24;
    static constexpr size_t capacity = fitq10::min_strip_bytes;
    const unsigned worker_count = std::clamp(std::thread::hardware_concurrency() / 4, 8u, max_workers);
    const unsigned slab_count = std::min(max_slabs, worker_count + 8u);
    struct Transfer {
        uint8_t* dst;
        size_t bytes;
    };
    struct Slab {
        uint8_t* data{};
        cudaEvent_t done{};
        size_t used{};
        std::vector<Transfer> transfers;
        ~Slab() {
            if (done) cudaEventDestroy(done);
            if (data) cudaFreeHost(data);
        }
    } slabs[max_slabs];

    std::mutex mutex;
    std::condition_variable available, pending;
    std::deque<Slab*> free_slabs, ready;
    std::exception_ptr error;
    unsigned running = worker_count;

    void publish(Slab* slab) {
        std::lock_guard lock(mutex);
        ready.push_back(slab);
        pending.notify_one();
    }

    template<class Work>
    void produce(const Work& work) {
        try {
            std::vector<uint8_t> strip(capacity);
            Slab* slab = nullptr;
            work(strip,[&](uint8_t* dst,fitq10::Bytes bytes) {
                while (!bytes.empty()) {
                    if (!slab) {
                        std::unique_lock lock(mutex);
                        available.wait(lock,[&]{ return error || !free_slabs.empty(); });
                        if (error) std::rethrow_exception(error);
                        slab = free_slabs.front();
                        free_slabs.pop_front();
                    }
                    const auto n = std::min(bytes.size(),capacity-slab->used);
                    std::memcpy(slab->data+slab->used,bytes.data(),n);
                    if (!slab->transfers.empty() &&
                        slab->transfers.back().dst+slab->transfers.back().bytes == dst)
                        slab->transfers.back().bytes += n;
                    else
                        slab->transfers.push_back({dst,n});
                    slab->used += n;
                    dst += n;
                    bytes = bytes.subspan(n);
                    if (slab->used == capacity) {
                        publish(slab);
                        slab = nullptr;
                    }
                }
            });
            if (slab) publish(slab);
        } catch (...) {
            std::lock_guard lock(mutex);
            if (!error) error = std::current_exception();
        }
        std::lock_guard lock(mutex);
        --running;
        pending.notify_one();
    }

    template<class Work, class OnAllocDone>
    void run(cudaStream_t stream,const Work& work,const OnAllocDone& on_alloc_done) {
        for (unsigned i = 0; i < slab_count; ++i) {
            auto& slab = slabs[i];
            if (cudaHostAlloc(reinterpret_cast<void**>(&slab.data),capacity,cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&slab.done,cudaEventDisableTiming) != cudaSuccess)
                throw std::runtime_error("FITQ staging setup failed");
            free_slabs.push_back(&slab);
        }
        on_alloc_done();
        std::vector<std::jthread> workers(worker_count);
        std::deque<Slab*> in_flight;
        try {
            for (auto& worker : workers)
                worker = std::jthread([&]{ produce(work); });
            auto recycle = [&](Slab* slab) {
                slab->transfers.clear();
                slab->used = 0;
                std::lock_guard lock(mutex);
                free_slabs.push_back(slab);
                available.notify_one();
            };
            // Keep all CUDA calls on the binding thread, including for default streams.
            for (;;) {
                while (!in_flight.empty()) {
                    const auto status = cudaEventQuery(in_flight.front()->done);
                    if (status == cudaErrorNotReady) break;
                    if (status != cudaSuccess) throw std::runtime_error("FITQ slab query failed");
                    auto* slab = in_flight.front();
                    in_flight.pop_front();
                    recycle(slab);
                }
                std::unique_lock lock(mutex);
                pending.wait(lock,[&]{
                    return error || !running || !ready.empty() ||
                           (free_slabs.empty() && !in_flight.empty());
                });
                if (error) std::rethrow_exception(error);
                if (!ready.empty()) {
                    auto* slab = ready.front();
                    ready.pop_front();
                    lock.unlock();
                    auto* src = slab->data;
                    timetable::Span dma("cb_h2d_dma","kind=slab_submit");
                    for (auto [dst,n] : slab->transfers) {
                        if (cudaMemcpyAsync(dst,src,n,cudaMemcpyHostToDevice,stream) != cudaSuccess)
                            throw std::runtime_error("FITQ W upload failed");
                        src += n;
                    }
                    if (cudaEventRecord(slab->done,stream) != cudaSuccess)
                        throw std::runtime_error("FITQ upload event failed");
                    in_flight.push_back(slab);
                } else if (!running) {
                    break;
                } else {
                    auto* slab = in_flight.front();
                    in_flight.pop_front();
                    lock.unlock();
                    if (cudaEventSynchronize(slab->done) != cudaSuccess)
                        throw std::runtime_error("FITQ slab reuse failed");
                    recycle(slab);
                }
            }
        } catch (...) {
            {
                std::lock_guard lock(mutex);
                if (!error) error = std::current_exception();
            }
            available.notify_all();
        }
        for (auto& worker : workers)
            if (worker.joinable()) worker.join();
        const auto status = cudaStreamSynchronize(stream);
        if (error) std::rethrow_exception(error);
        if (status != cudaSuccess) throw std::runtime_error("FITQ upload synchronization failed");
    }
};

// Direct-to-GPU 1-pass NVMe O_DIRECT -> pinned slab -> H2D in parallel with CPU SHA-256
// -> GPU SM80 repack / weight_row_sums / validation -> final W VRAM pipeline.
// All temporary device/host buffers, streams, and events are released via RAII before
// states_/pages_/scratch_ allocation and long before Driver::seal() (F unchanged, 0 post-seal calls).
struct GpuSubRead {
    const fitq10::Container* file{};
    uint64_t copy_lo{};
    uint64_t copy_bytes{};
    uint64_t slot_off{};
    bool warm{};
    size_t first_desc{}, desc_count{};
};

struct GpuMacroBatch {
    std::vector<GpuSubRead> subreads;
    std::vector<fitq10::gpu_loader::GpuTensorDesc> descs;
    std::vector<std::pair<const fitq10::Container*, uint32_t>> entries;
};

struct GpuDirectUpload {
    // Leave room for O_DIRECT alignment and both pinned descriptor arrays.
    static constexpr unsigned kSlabs = 15;
    static constexpr unsigned kReaders = 8;
    static constexpr size_t kMaxSubReadBytes = 24ULL << 20;
    static constexpr size_t kSlabBytes = kMaxSubReadBytes + (64u << 10);
    static constexpr size_t kMaxDescsPerBatch = 4096;
    static_assert(kSlabs * kSlabBytes +
                  2 * kMaxDescsPerBatch * sizeof(fitq10::gpu_loader::GpuTensorDesc) <= (384ULL << 20));

    uint8_t* d_raw[2]{};
    fitq10::gpu_loader::GpuTensorDesc* d_desc[2]{};
    fitq10::gpu_loader::GpuTensorDesc* h_desc[2]{};
    uint8_t* d_all_signs{};
    uint32_t* d_err{};
    uint8_t* h_slabs[kSlabs]{};
    cudaStream_t h2d_stream{}, comp_stream{};
    cudaEvent_t comp_done[2]{}, batch_h2d_done[2]{}, slab_h2d_done[kSlabs]{};
    // Map device intervals to a single RAW clock anchor, without serializing
    // SHA, repack, or DMA on each iteration of the two-slot loader.
    cudaEvent_t anchor{}, stamps[2][4]{};
    uint64_t origin{};
    void report(unsigned slot) {
        if (!origin) return;
        uint64_t ns[4];
        for (unsigned i = 0; i < 4; ++i) {
            float ms{};
            if (cudaEventElapsedTime(&ms,anchor,stamps[slot][i]) != cudaSuccess) return;
            ns[i] = origin + uint64_t(ms*1e6);
        }
        timetable::sink("cb_h2d_dma",ns[0],ns[1],0,0,"kind=batch");
        timetable::sink("cb_sm80_repack",ns[2],ns[3],0,0,"kind=device");
    }

    GpuDirectUpload() = default;
    GpuDirectUpload(const GpuDirectUpload&) = delete;
    GpuDirectUpload& operator=(const GpuDirectUpload&) = delete;

    ~GpuDirectUpload() {
        if (h2d_stream) (void)cudaStreamSynchronize(h2d_stream);
        if (comp_stream) (void)cudaStreamSynchronize(comp_stream);
        if (anchor) cudaEventDestroy(anchor);
        for (auto& group : stamps) for (auto e : group) if (e) cudaEventDestroy(e);
        for (auto& e : slab_h2d_done) if (e) (void)cudaEventDestroy(e);
        for (auto& e : batch_h2d_done) if (e) (void)cudaEventDestroy(e);
        for (auto& e : comp_done) if (e) (void)cudaEventDestroy(e);
        if (comp_stream) (void)cudaStreamDestroy(comp_stream);
        if (h2d_stream) (void)cudaStreamDestroy(h2d_stream);
        for (auto& p : h_slabs) if (p) (void)cudaFreeHost(p);
        for (auto& p : h_desc) if (p) (void)cudaFreeHost(p);
        if (d_err) (void)cudaFree(d_err);
        if (d_all_signs) (void)cudaFree(d_all_signs);
        for (auto& p : d_desc) if (p) (void)cudaFree(p);
        for (auto& p : d_raw) if (p) (void)cudaFree(p);
    }

    template<class OnReady>
    void run(size_t slot_bytes, size_t max_descs,
             const std::vector<uint8_t>& h_all_signs,
             const std::vector<GpuMacroBatch>& batches,
             AbortSignal& abort_sig,
             const OnReady& on_alloc_done) {
        using namespace fitq10::gpu_loader;
        auto chk = [](cudaError_t e, const char* msg) {
            if (e != cudaSuccess) throw std::runtime_error(msg);
        };
        const size_t desc_bytes = std::max<size_t>(1, max_descs) * sizeof(GpuTensorDesc);
        for (int i = 0; i < 2; ++i) {
            chk(cudaMalloc(&d_raw[i], slot_bytes), "FITQ GPU raw ring alloc failed");
            chk(cudaMalloc(&d_desc[i], desc_bytes), "FITQ GPU desc alloc failed");
            chk(cudaHostAlloc(reinterpret_cast<void**>(&h_desc[i]), desc_bytes, cudaHostAllocDefault),
                "FITQ host desc alloc failed");
            chk(cudaEventCreateWithFlags(&comp_done[i], cudaEventDisableTiming), "FITQ event alloc failed");
            chk(cudaEventCreateWithFlags(&batch_h2d_done[i], cudaEventDisableTiming), "FITQ event alloc failed");
        }
        chk(cudaMalloc(&d_all_signs, std::max<size_t>(16, h_all_signs.size())), "FITQ GPU signs alloc failed");
        chk(cudaMalloc(&d_err, sizeof(uint32_t)), "FITQ GPU err alloc failed");
        chk(cudaMemset(d_err, 0, sizeof(uint32_t)), "FITQ GPU err zero failed");
        for (unsigned i = 0; i < kSlabs; ++i) {
            chk(cudaHostAlloc(reinterpret_cast<void**>(&h_slabs[i]), kSlabBytes, cudaHostAllocDefault),
                "FITQ pinned O_DIRECT slab alloc failed");
            chk(cudaEventCreateWithFlags(&slab_h2d_done[i], cudaEventDisableTiming), "FITQ slab event alloc failed");
        }
        chk(cudaStreamCreateWithFlags(&h2d_stream, cudaStreamNonBlocking), "FITQ h2d stream failed");
        chk(cudaStreamCreateWithFlags(&comp_stream, cudaStreamNonBlocking), "FITQ compute stream failed");
        if (timetable::use_events()) {
            chk(cudaEventCreate(&anchor),"FITQ timing anchor");
            for (auto& group : stamps) for (auto& e : group) chk(cudaEventCreate(&e),"FITQ timing event");
            chk(cudaEventRecord(anchor,comp_stream),"FITQ timing record");
            chk(cudaEventSynchronize(anchor),"FITQ timing sync");
            origin = timetable::now();
        }
        if (!h_all_signs.empty()) {
            chk(cudaMemcpyAsync(d_all_signs, h_all_signs.data(), h_all_signs.size(),
                                cudaMemcpyHostToDevice, h2d_stream), "FITQ signs H2D failed");
            chk(cudaStreamSynchronize(h2d_stream), "FITQ signs H2D sync failed");
        }

        struct ReadySlab {
            unsigned slab_idx{};
            size_t delta{};
            const GpuSubRead* sub{};
        };
        struct HashJob {
            ReadySlab slab;
            const GpuTensorDesc* desc;
        };
        std::mutex mu;
        std::condition_variable cv_free, cv_ready, cv_work, cv_epoch_done, cv_hash;
        std::deque<HashJob> hash_jobs;
        // One reference per tensor plus one for DMA. Only the last consumer
        // can return a slab to O_DIRECT, regardless of completion order.
        size_t consumers[kSlabs]{};
        std::vector<unsigned> free_slabs;
        for (unsigned i = 0; i < kSlabs; ++i) free_slabs.push_back(i);
        std::deque<ReadySlab> ready_slabs;
        const std::vector<GpuSubRead>* cur_subs = nullptr;
        std::atomic<size_t> cur_next{0};
        uint64_t cur_epoch = 0;
        unsigned active_readers = 0;
        bool stop_pool = false;
        std::exception_ptr io_error;

        // Register abort wake hook BEFORE starting PLE mlock so any async PLE error
        // immediately wakes readers/dispatcher waiting on cv_free/cv_ready/cv_work.
        struct HookGuard {
            AbortSignal& sig;
            ~HookGuard() { sig.clear_hook(); }
        } hook_guard{abort_sig};
        abort_sig.set_hook([&] {
            { std::lock_guard lock(mu); }
            cv_work.notify_all();
            cv_free.notify_all();
            cv_ready.notify_all();
        });

        // All CUDA/pinned allocations are complete; safe to start concurrent PLE mlock without mmap_lock clash.
        on_alloc_done();

        auto reader_fn = [&] {
            uint64_t seen_epoch = 0;
            for (;;) {
                const std::vector<GpuSubRead>* subs = nullptr;
                {
                    std::unique_lock lock(mu);
                    cv_work.wait(lock, [&] { return stop_pool || cur_epoch != seen_epoch; });
                    if (stop_pool) return;
                    seen_epoch = cur_epoch;
                    subs = cur_subs;
                }
                if (subs) {
                    try {
                        for (;;) {
                            if (abort_sig.load()) break;
                            const size_t si = cur_next.fetch_add(1, std::memory_order_relaxed);
                            if (si >= subs->size()) break;
                            const auto& sub = (*subs)[si];
                            unsigned slab_idx = 0;
                            {
                                std::unique_lock lock(mu);
                                cv_free.wait(lock, [&] {
                                    return stop_pool || io_error || abort_sig.load() || !free_slabs.empty();
                                });
                                if (stop_pool || io_error || abort_sig.load()) break;
                                slab_idx = free_slabs.back();
                                free_slabs.pop_back();
                            }
                            const size_t delta = sub.file->pread_raw_into(
                                h_slabs[slab_idx], kSlabBytes, sub.copy_lo, sub.copy_bytes, sub.warm);
                            {
                                std::lock_guard lock(mu);
                                ready_slabs.push_back({slab_idx, delta, &sub});
                            }
                            cv_ready.notify_one();
                        }
                    } catch (...) {
                        {
                            std::lock_guard lock(mu);
                            if (!io_error) io_error = std::current_exception();
                        }
                        abort_sig.trigger();
                    }
                }
                {
                    std::lock_guard lock(mu);
                    if (active_readers > 0 && --active_readers == 0) {
                        cv_epoch_done.notify_one();
                        cv_ready.notify_all();
                    }
                }
            }
        };

        auto release_slab = [&](unsigned idx) {
            std::lock_guard lock(mu);
            if (--consumers[idx] == 0) {
                free_slabs.push_back(idx);
                cv_free.notify_one();
            }
        };
        auto hash_fn = [&] {
            try {
                for (;;) {
                    HashJob job;
                    {
                        std::unique_lock lock(mu);
                        cv_hash.wait(lock, [&] { return stop_pool || !hash_jobs.empty(); });
                        // Normal shutdown drains even the last batch before publishing verification.
                        if (hash_jobs.empty() || abort_sig.load()) return;
                        job = hash_jobs.front();
                        hash_jobs.pop_front();
                    }
                    const auto& item = job.slab;
                    timetable::Span sha("cb_cpu_sha256","kind=tensor");
                    const auto err = fitq10::gpu_loader::detail::verify_gaps_and_sha256_one(
                        *job.desc, {h_slabs[item.slab_idx] + item.delta, item.sub->copy_bytes},
                        item.sub->slot_off);
                    sha.end();
                    if (err == GPU_ERR_NONZERO_GAP) throw std::runtime_error("nonzero FITQ gap");
                    if (err != GPU_ERR_OK) throw std::runtime_error("FITQ tensor digest mismatch");
                    release_slab(item.slab_idx);
                }
            } catch (...) {
                {
                    std::lock_guard lock(mu);
                    if (!io_error) io_error = std::current_exception();
                }
                abort_sig.trigger();
            }
        };

        const unsigned hashers = std::clamp(std::thread::hardware_concurrency() / 4, 4u, 24u);
        std::vector<std::jthread> workers;
        workers.reserve(kReaders + hashers);
        auto shutdown_pool = [&] {
            {
                std::lock_guard lock(mu);
                stop_pool = true;
            }
            cv_work.notify_all();
            cv_free.notify_all();
            cv_ready.notify_all();
            cv_hash.notify_all();
            for (auto& t : workers) if (t.joinable()) t.join();
        };
        // Destroyed BEFORE `workers` even if emplace_back throws partway through thread creation.
        struct PoolGuard {
            decltype(shutdown_pool)& fn;
            ~PoolGuard() { fn(); }
        } pool_guard{shutdown_pool};
        for (unsigned r = 0; r < kReaders; ++r) workers.emplace_back(reader_fn);
        for (unsigned i = 0; i < hashers; ++i) workers.emplace_back(hash_fn);

        try {
            bool slot_in_use[2]{false, false};
            std::deque<unsigned> inflight_slabs;
            auto drain_completed_slabs = [&] {
                while (!inflight_slabs.empty()) {
                    const unsigned idx = inflight_slabs.front();
                    const auto st = cudaEventQuery(slab_h2d_done[idx]);
                    if (st == cudaErrorNotReady) break;
                    chk(st, "FITQ slab H2D query failed");
                    inflight_slabs.pop_front();
                    release_slab(idx);
                }
            };

            for (size_t bi = 0; bi < batches.size(); ++bi) {
                if (abort_sig.load()) break;
                const unsigned slot = static_cast<unsigned>(bi & 1u);
                const auto& batch = batches[bi];
                if (slot_in_use[slot]) {
                    chk(cudaEventSynchronize(comp_done[slot]), "FITQ GPU compute sync failed");
                    report(slot);
                    slot_in_use[slot] = false;
                }
                {
                    std::lock_guard lock(mu);
                    cur_subs = &batch.subreads;
                    cur_next.store(0, std::memory_order_relaxed);
                    active_readers = kReaders;
                    ++cur_epoch;
                }
                cv_work.notify_all();

                size_t dispatched = 0;
                const size_t total_subs = batch.subreads.size();
                while (dispatched < total_subs) {
                    drain_completed_slabs();
                    ReadySlab item{};
                    bool have_item = false;
                    {
                        std::unique_lock lock(mu);
                        cv_ready.wait(lock, [&] {
                            return io_error || abort_sig.load() ||
                                   active_readers == 0 || !ready_slabs.empty() ||
                                   (free_slabs.empty() && !inflight_slabs.empty());
                        });
                        if (io_error) break;
                        if (!ready_slabs.empty()) {
                            item = ready_slabs.front();
                            ready_slabs.pop_front();
                            have_item = true;
                        } else if (abort_sig.load() || active_readers == 0) {
                            break;
                        }
                    }
                    if (!have_item) {
                        const unsigned idx = inflight_slabs.front();
                        inflight_slabs.pop_front();
                        chk(cudaEventSynchronize(slab_h2d_done[idx]), "FITQ slab H2D wait failed");
                        release_slab(idx);
                        continue;
                    }
                    timetable::Span copy_span("cb_h2d_dma","kind=submit");
                    if (origin && !dispatched) chk(cudaEventRecord(stamps[slot][0],h2d_stream),"DMA start");
                    const auto& sub = *item.sub;
                    chk(cudaMemcpyAsync(d_raw[slot] + sub.slot_off,
                                        h_slabs[item.slab_idx] + item.delta,
                                        sub.copy_bytes, cudaMemcpyHostToDevice, h2d_stream),
                        "FITQ raw slab H2D failed");
                    chk(cudaEventRecord(slab_h2d_done[item.slab_idx], h2d_stream), "FITQ slab event record failed");
                    copy_span.end();
                    inflight_slabs.push_back(item.slab_idx);
                    {
                        std::lock_guard lock(mu);
                        consumers[item.slab_idx] = 1 + sub.desc_count;
                        for (size_t i = 0; i < sub.desc_count; ++i)
                            hash_jobs.push_back({item, &batch.descs[sub.first_desc + i]});
                    }
                    if (sub.desc_count == 1) cv_hash.notify_one();
                    else cv_hash.notify_all();
                    ++dispatched;
                }
                {
                    std::unique_lock lock(mu);
                    cv_epoch_done.wait(lock, [&] { return active_readers == 0; });
                    if (io_error) std::rethrow_exception(io_error);
                }
                if (abort_sig.load()) break;

                const uint32_t n_descs = static_cast<uint32_t>(batch.descs.size());
                if (n_descs) {
                    std::memcpy(h_desc[slot], batch.descs.data(), n_descs * sizeof(GpuTensorDesc));
                    chk(cudaMemcpyAsync(d_desc[slot], h_desc[slot], n_descs * sizeof(GpuTensorDesc),
                                        cudaMemcpyHostToDevice, h2d_stream), "FITQ desc H2D failed");
                    if (origin) chk(cudaEventRecord(stamps[slot][1],h2d_stream),"DMA end");
                    chk(cudaEventRecord(batch_h2d_done[slot], h2d_stream), "FITQ batch H2D event failed");
                    chk(cudaStreamWaitEvent(comp_stream, batch_h2d_done[slot], 0), "FITQ stream wait failed");
                    if (origin) chk(cudaEventRecord(stamps[slot][2],comp_stream),"repack start");
                    timetable::Span repack_span("cb_sm80_repack","kind=submit");
                    gpu_repack_sm80_and_validate_kernel<<<n_descs, 256u, 0, comp_stream>>>(
                        d_raw[slot], d_all_signs, d_desc[slot], n_descs, d_err);
                    chk(cudaGetLastError(), "FITQ GPU repack launch failed");
                    repack_span.end();
                    if (origin) chk(cudaEventRecord(stamps[slot][3],comp_stream),"repack end");
                    chk(cudaEventRecord(comp_done[slot], comp_stream), "FITQ comp event record failed");
                    slot_in_use[slot] = true;
                }
            }
            chk(cudaStreamSynchronize(h2d_stream), "FITQ H2D final sync failed");
            chk(cudaStreamSynchronize(comp_stream), "FITQ GPU verify final sync failed");
            for (unsigned i = 0; i < 2; ++i) if (slot_in_use[i]) report(i);
        } catch (...) {
            abort_sig.trigger();
            shutdown_pool();
            throw;
        }
        shutdown_pool();
        if (io_error) std::rethrow_exception(io_error);
        if (abort_sig.load()) return;

        uint32_t h_err = 0;
        chk(cudaMemcpy(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost), "FITQ GPU err D2H failed");
        if (h_err != GPU_ERR_OK) {
            switch (static_cast<GpuVerifyErr>(h_err)) {
            case GPU_ERR_INVALID_SCALE:   throw std::runtime_error("invalid row scale");
            case GPU_ERR_SIGN_PAD:        throw std::runtime_error("nonzero sign pad");
            case GPU_ERR_NONFINITE:       throw std::runtime_error("nonfinite exact weight");
            default:                      throw std::runtime_error("FITQ GPU verification failed");
            }
        }
        for (const auto& batch : batches)
            for (const auto& [file_ptr, eidx] : batch.entries)
                file_ptr->mark_streamed_entry_verified(eidx);
    }
};

uint64_t prof_now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
#endif

constexpr unsigned Q = q_heads*head_dim, K = kv_heads*head_dim;
constexpr unsigned G = gdn_heads*state_dim, D = key_heads*state_dim;
constexpr unsigned H4 = 4*hidden, max_pages = context/page_tokens;
#ifdef HDLAB_QWEN38_SCALED_TEST
constexpr unsigned hc_rank = 320;
#else
constexpr unsigned hc_rank = hidden/8;
#endif
constexpr unsigned blocks = context/pool_ratio, score_rows = 16;
struct MtpHidden {
    uint16_t values[hidden];
    uint64_t cut, valid;
};
static_assert(sizeof(MtpHidden) == 2*hidden+16);
struct Companion {
    float conv[gdn_layers][channels], ple[H4], index[qsa_layers+1][index_dim];
};
struct Gdn {
    float *qkv, *a, *b;
    HDLAB_HD Gdn layer(unsigned g,unsigned cap) const {
        return {qkv+g*cap*channels,a+g*cap*gdn_heads,b+g*cap*gdn_heads};
    }
};

// Query and bind share one aligned layout. No per-step resize, and no
// allocation proportional to context for the hidden layers or vocabulary.
struct Layout {
    uint8_t* base;
    uint64_t bytes{};
    template<class T> T* take(uint64_t n) {
        auto offset = bytes;
        uint64_t size;
        if (!checked_mul(n,sizeof(T),size) || !checked_add(bytes,size,bytes) ||
            !align_up(bytes,16,bytes)) throw std::overflow_error("Qwen scratch extent");
        return base && n ? reinterpret_cast<T*>(base+offset) : nullptr;
    }
};
constexpr unsigned exact_counters = 1024;
struct ExactSplit {
    unsigned* counters{};
    unsigned sms{};
#ifdef __CUDACC__
    bool initialize(cudaStream_t stream) {
        int device{}, count{};
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&count,cudaDevAttrMultiProcessorCount,device) != cudaSuccess || count <= 0)
            return false;
        sms = unsigned(count);
        return cudaMemsetAsync(counters,0,exact_counters*sizeof(unsigned),stream) == cudaSuccess;
    }
#endif
};
struct Scratch {
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
    lora::Rows adapters;
#endif
    ExactSplit split, router_split{};
    Workspace router_work{};
    BatchRow* meta;
    uint8_t **pages, *branches, *draft_state;
    DSparkScratch draft{};
    uint16_t *images, *capture;
    uint16_t *vision_work{}, *vision_result{};
    unsigned vision_tokens{};
    float *hyper, *normalized, *mix, *low, *inject, *x, *block, *z, *recur;
    float *qg, *q, *gate, *k, *v, *index, *attn, *pooled;
    float *previous, *scores, *shared_gate, *up, *shared, *shared_scale;
    float *ple, *ple_key, *ple_val, *selected, *logits, *tree, *index_scores;
    Gdn ordinary, journal;
    Companion* companion;
    MtpHidden* saved;
    Route* routes;
    Selection* groups;
    fitq10::ExpertDesc* experts_device;
    Workspace work, queues;
    unsigned capacity, verifying, logits_cap, score_capacity, group_limit;
    uint64_t bytes;
    Scratch(uint8_t* base,const ArenaConfigC& c,const Descriptor& d,void* stream) {
        Layout a{base};
        capacity = std::max(c.bucket_rows,c.chunk_tokens);
        logits_cap = c.logits_rows ? c.logits_rows : capacity;
        const auto slots = uint64_t(c.n_active)+c.n_pm;
        verifying = std::min<uint64_t>(c.bucket_rows,d.plan.shadows*verify_rows);
        const auto n = uint64_t(capacity);
        const auto need = fitq10::routed_bytes(capacity,top_k,hidden,expert_width);
        if (!need.queues) throw std::overflow_error("unsupported FITQ row capacity");
        work = {a.take<uint8_t>(need.scratch),need.scratch,stream};
        queues = {a.take<uint8_t>(need.queues),need.queues,stream};
        routes = a.take<Route>(n*top_k);
        experts_device = a.take<fitq10::ExpertDesc>((layers+d.loader.mtp)*experts);
        meta = a.take<BatchRow>(n);
        pages = a.take<uint8_t*>(slots*max_pages);
        branches = a.take<uint8_t>(d.plan.shadows*d.plan.page_bytes);
        draft_state = a.take<uint8_t>(d.loader.mtp ? ring_bytes+sizeof(MtpHidden) : 0);
        images = a.take<uint16_t>(c.vision ? n*hidden : 0);
#if HDLAB_ENABLE_VISION && defined(HDLAB_QWEN38_FIXED_TILES) && defined(__CUDACC__)
        if (c.vision) {
            vision_tokens=std::min({vit::max_tokens,c.max_image_tiles,c.max_vision_pixels/1024});
            vision_result=a.take<uint16_t>(uint64_t(vision_tokens)*vit::output);
        }
#endif
        capture = a.take<uint16_t>(c.draft_mask == 8 ? (d.dspark ? dspark::packed : hidden)*n : 0);
        if (c.draft_mask == 8 && d.dspark) {
            const auto bytes = dspark_scratch_bytes();
            auto* ptr = a.take<uint8_t>(bytes);
            if (base && !draft.bind({ptr,bytes,stream})) throw std::runtime_error("DSpark scratch");
        }
        auto rows = [&](unsigned width) { return a.take<float>(n*width); };
        hyper = rows(H4);
        inject = rows(4); x = rows(hidden); block = rows(hidden);
        ple = rows(hidden);
        logits = a.take<float>(uint64_t(logits_cap)*vocab);
        const auto entries = uint64_t(verifying)*gdn_layers;
        journal = {a.take<float>(entries*channels),a.take<float>(entries*gdn_heads),
                   a.take<float>(entries*gdn_heads)};
        companion = a.take<Companion>(verifying);
        saved = a.take<MtpHidden>(d.loader.mtp ? n : 0);
        tree = a.take<float>(d.tree_bytes/4);
        // Production MiB at 4096 rows (16 KiB per float column). Persistent:
        // work 535.34375 (RHT 35, stats .34375, down 400, mid 100), queues
        // 1.71875, routes .625, expert descriptors 3.375 (+.0703125 MTP),
        // meta 2.3125, pages .03125/slot, branches page_bytes/shadow,
        // hyper 160, inject .0625, x/block/ple 40 each, logits 993280 B/logit.
        // Optional images 20, capture 20 or 100, DSpark's own scratch,
        // draft_state 7184 B, saved 20.0625, tree 24, journal and companion
        // per verifying row (36*(10240+96) and 36*10240+10240+13*128 floats).
        // Keep work independent even during projections, scans and DSpark ingest.
        // PLE input, taps, logits and rollback data can outlive a layer.
        const uint64_t phase_base = a.bytes;
        // PLE needs both HC planes (160 each) alongside key/value (160/40).
        // mix consumes normalized before GDN/QSA. Inject regenerates it after
        // their last trace read. Shared output survives through fused inject.
        normalized = rows(H4);
        const auto after_norm = a.bytes;
        mix = rows(H4);
        const auto after_mix = a.bytes;
        ple_key = rows(H4); ple_val = rows(hidden);
        uint64_t max_end = a.bytes;

        a.bytes = after_mix;
        low = rows(hidden); previous = rows(hidden); // 40 each, simultaneous in MTP
        max_end = std::max(max_end,a.bytes);
        a.bytes = phase_base;
        selected = a.take<float>(uint64_t(logits_cap)*hidden); // head only
        max_end = std::max(max_end,a.bytes);

        a.bytes = phase_base;
        z = rows(G); recur = rows(G); // 96 each, ordinary 160 + .75 + .75
        ordinary = {rows(channels),rows(gdn_heads),rows(gdn_heads)};
        max_end = std::max(max_end,a.bytes);

        a.bytes = phase_base;
        q = rows(Q); gate = rows(Q); k = rows(K); v = rows(K); // 96,96,8,8
        index = rows(5*index_dim); pooled = rows(index_dim); // 10,2
        group_limit = d.exec_mode == ExecMode::Fast ? index_top_k : strict_index_top_k;
        groups = a.take<Selection>(n*group_limit);
        // RoPE consumes qg (192), then selection consumes each score batch
        // (formerly 1024), then attention writes attn (96). Keep q/k/index
        // and pooled intact through trace. Prefill may pack score rows tighter.
        // Preserve the original 16-row tile boundaries for mixed page maps.
        score_capacity = std::max<uint64_t>(std::min(capacity,score_rows),
                                            n*2*Q/blocks/score_rows*score_rows);
        qg = a.take<float>(std::max(n*2*Q,uint64_t(score_capacity)*blocks));
        index_scores = attn = qg;
        max_end = std::max(max_end,a.bytes);

        a.bytes = after_norm; // scores 8, gate/up 10 each, shared 40, scale .015625
        scores = rows(experts);
        shared_gate = rows(shared_width); up = rows(shared_width);
        shared = rows(hidden); shared_scale = rows(1);
        // Router exact partials overlay retired attention storage. Preserve
        // the serial split limit (at most 16x16 floats per counter).
        if (d.exec_mode == ExecMode::Fast) {
            const auto bytes = std::min<uint64_t>(work.bytes,exact_counters*256*sizeof(float));
            router_work = {a.take<uint8_t>(bytes),bytes,stream};
        }
        max_end = std::max(max_end,a.bytes);
        // Encoding completes on the forward stream before layer work.
        // Only the last merged result persists across prefill chunks.
        if (vision_tokens) {
            a.bytes = phase_base;
            vision_work = a.take<uint16_t>(vit::scratch_bytes(vision_tokens)/2);
            max_end = std::max(max_end,a.bytes);
        }
        a.bytes = max_end;
        // Outside both routed work and the overlaid layer phases. Query and
        // bind reserve the same stream-private counters before sealing.
        split.counters = a.take<unsigned>(exact_counters);
        if (d.exec_mode == ExecMode::Fast) router_split.counters = a.take<unsigned>(exact_counters);
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
        if (d.adapters.slots) {
            adapters.pitch = (d.adapters.max_rank + 3u) & ~3u;
            adapters.slots = a.take<uint16_t>(n);
            adapters.scales = a.take<float>(n);
            adapters.tmp = a.take<float>(uint64_t(lora::Group::capacity)*n*adapters.pitch);
        }
#endif
        bytes = a.bytes;
    }
};
bool clear(void* dst,size_t bytes,[[maybe_unused]] void* stream) {
#ifdef __CUDACC__
    return cudaMemsetAsync(dst,0,bytes,static_cast<cudaStream_t>(stream)) == cudaSuccess;
#else
    std::memset(dst,0,bytes);
    return true;
#endif
}
#ifdef __CUDACC__
template<class Op>
__global__ void apply(unsigned n,const __grid_constant__ Op op) {
    const unsigned j = blockIdx.x*blockDim.x+threadIdx.x;
    if constexpr (requires { op.vectorized(); }) {
        if (gridDim.y > 32 && op.vectorized()) {
            if (4*j < n) op.apply4(blockIdx.y,4*j);
            return;
        }
    }
    if (j < n) op(blockIdx.y,j);
}
#endif
template<class Op>
bool run([[maybe_unused]] void* stream,unsigned rows,unsigned n,Op op) {
#ifdef __CUDACC__
    unsigned threads = n;
    if constexpr (requires { op.vectorized(); })
        if (rows > 32 && op.vectorized()) threads /= 4;
    apply<<<dim3((threads+127)/128,rows),128,0,static_cast<cudaStream_t>(stream)>>>(n,op);
    return cudaGetLastError() == cudaSuccess;
#else
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned j = 0; j < n; ++j) op(r,j);
    return true;
#endif
}

// The arena retains FP32 capacity. Only the target forward pass uses
// the packed view. DSpark ingest later borrows the whole buffer as scratch.
struct HcStorage {
    float* data;
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    bool bf16;
    HcStorage(float* p,bool packed = false) : data(p), bf16(packed) {}
#else
    static constexpr bool bf16 = false;
    HcStorage(float* p,bool = false) : data(p) {}
#endif
    HDLAB_HD float load(unsigned i) const {
        return bf16 ? quant::from_bf16(reinterpret_cast<const uint16_t*>(data)[i]) : data[i];
    }
    HDLAB_HD void store(unsigned i,float v) const {
        if (bf16) reinterpret_cast<uint16_t*>(data)[i] = quant::to_bf16(v);
        else data[i] = v;
    }
};

struct Embed {
    const BatchRow* meta;
    const uint8_t* bytes;
    const uint16_t* images;
    HcStorage out;
    unsigned stride{H4};
    bool bf16{};
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        // Only sequence heads carry a count. Continuation tokens still have state.
        if (!meta[r].count && !meta[r].state) {
            out.store(r*stride+j,0.f);
            return;
        }
        auto token = meta[r].token;
#ifdef HDLAB_MODEL_QWEN4_35B
        if (bf16) {
            out.store(r*stride+j,quant::from_bf16(quant::load16(bytes+2*(token*hidden+j%hidden))));
            return;
        }
#endif
        auto s = quant::from_fp16(quant::load16(bytes+2*token));
        out.store(r*stride+j,meta[r].image ? quant::from_bf16(images[meta[r].input*hidden+j%hidden]) :
            s*(int(bytes[2*vocab+token*hidden+j%hidden])-128));
    }
};
struct Gather {
    const BatchRow* meta;
    const float* x;
    float* y;
    bool logits;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        if (!logits) y[r*hidden+j] = x[meta[r].input*hidden+j];
        else if (meta[r].sample) y[meta[r].logit*hidden+j] = x[r*hidden+j];
    }
};
struct Capture {
    const float* x;
    uint16_t* out;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        out[r*hidden+j] = quant::to_bf16(x[r*hidden+j]);
    }
};
struct SaveHidden {
    BatchRow* meta;
    float *x,*previous;
    MtpHidden* saved;
    uint64_t offset;
    bool propose;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        const auto& m = meta[r];
        auto* old = reinterpret_cast<MtpHidden*>(m.state+offset);
        const auto parent = m.branches && r != m.first ? m.ancestor(m.pos-1) : r-1;
        const auto prev = r == m.first ? (m.pos ? old->values[j] : uint16_t(0)) :
            quant::to_bf16(x[parent*hidden+j]);
        previous[r*hidden+j] = quant::from_bf16(prev);
        if (propose) return;
        auto* dst = m.shadow ? saved+r : old;
        // Normal writes are published by the sequence owner below.
        if (m.shadow) {
            dst->values[j] = quant::to_bf16(x[r*hidden+j]);
            if (!j) { dst->cut = m.pos+1; dst->valid = 1; }
        } else if (r == m.first) {
            dst->values[j] = quant::to_bf16(x[(r+m.count-1)*hidden+j]);
            if (!j) { dst->cut = m.pos+m.count; dst->valid = 1; }
        }
    }
};
struct MergeInput {
    HcStorage hyper;
    float *x,*y;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        auto i = r*hidden+j%hidden;
        hyper.store(r*H4+j,x[i]+y[i]);
    }
};
struct Exact {
    Tensor w;
    const float* x;
    float* y;
    bool precise = false;
#ifndef __CUDACC__
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        y[uint64_t(r)*w.rows+j] = w.dot(x+uint64_t(r)*w.cols,j);
    }
#endif
};
#ifdef __CUDACC__
HDLAB_HD bool packed_bf16(const Tensor& w) {
    return w.type == Dtype::Bf16 && !(uintptr_t(w.raw)&15) && !(w.cols&7);
}

__device__ __forceinline__ float dot4(float sum,float4 x,unsigned lo,unsigned hi) {
    sum = ::fmaf(x.x,quant::from_bf16(uint16_t(lo)),sum);
    sum = ::fmaf(x.y,quant::from_bf16(lo>>16),sum);
    sum = ::fmaf(x.z,quant::from_bf16(uint16_t(hi)),sum);
    return ::fmaf(x.w,quant::from_bf16(hi>>16),sum);
}

__global__ void exact_gemv_small_m_kernel(const __grid_constant__ Exact op,unsigned count) {
    __shared__ float partial[8];
    const unsigned j = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    if (r >= count) return;
    const auto cols = op.w.cols;
    const auto base = uint64_t(j)*cols;
    const float* x = op.x+uint64_t(r)*cols;
    float sum = 0;
    if (packed_bf16(op.w) && !(uintptr_t(x)&15)) {
        for (unsigned c = tid*8; c < cols; c += 256*8) {
            const uint4 w = *reinterpret_cast<const uint4*>(op.w.raw+2*(base+c));
            const auto* v = reinterpret_cast<const float4*>(x+c);
            sum = dot4(sum,v[0],w.x,w.y);
            sum = dot4(sum,v[1],w.z,w.w);
        }
    } else {
        for (unsigned c = tid; c < cols; c += 256)
            sum = ::fmaf(x[c],op.w.projection_value(base+c),sum);
    }
    sum = block_reduce(sum,partial);
    if (!tid) op.y[uint64_t(r)*op.w.rows+j] = sum;
}

// Split K over 256 threads per token. Share each input vector pair across all
// four injection rows, retaining the small-M kernel's lane and reduction order.
__global__ void inject4_kernel(const __grid_constant__ Exact op) {
    __shared__ float partial[4][8];
    const unsigned r = blockIdx.x, tid = threadIdx.x;
    float sum[4]{};
    #pragma unroll 1
    for (unsigned c = tid*8; c < H4; c += 256*8) {
        const auto* x = reinterpret_cast<const float4*>(op.x+r*H4+c);
        const float4 a = x[0], b = x[1];
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const uint4 w = *reinterpret_cast<const uint4*>(op.w.raw+2*(j*H4+c));
            sum[j] = dot4(dot4(sum[j],a,w.x,w.y),b,w.z,w.w);
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const float v = warp_reduce(sum[j]);
        if (!(tid%32)) partial[j][tid/32] = v;
    }
    __syncthreads();
    const unsigned warp = tid/32;
    if (warp < 4) {
        const float v = warp_reduce<false,8>(partial[warp][tid%8]);
        if (!(tid%32)) op.y[r*4+warp] = v;
    }
}

// Keep the same lane assignment and FMA order for every count through 64 in Strict mode.
__device__ __forceinline__ float exact_dot8(float sum,const float* x,uint4 w,bool aligned) {
    if (aligned) {
        const auto* v = reinterpret_cast<const float4*>(x);
        sum = dot4(sum,v[0],w.x,w.y);
        return dot4(sum,v[1],w.z,w.w);
    }
    sum = dot4(sum,make_float4(x[0],x[1],x[2],x[3]),w.x,w.y);
    return dot4(sum,make_float4(x[4],x[5],x[6],x[7]),w.z,w.w);
}

__global__ void exact_gemv_warp1_kernel(const __grid_constant__ Exact op) {
    const unsigned lane = threadIdx.x%32, cols = op.w.cols;
    const bool aligned = !(uintptr_t(op.x)&15);
    for (unsigned j = blockIdx.y*8+threadIdx.x/32; j < op.w.rows; j += gridDim.y*8) {
        const auto base = uint64_t(j)*cols;
        float a0 = 0;
        if (packed_bf16(op.w)) {
            for (unsigned c = lane*8; c < cols; c += 256) {
                const uint4 w = *reinterpret_cast<const uint4*>(op.w.raw+2*(base+c));
                a0 = exact_dot8(a0,op.x+c,w,aligned);
            }
        } else {
            for (unsigned c = lane; c < cols; c += 32)
                a0 = ::fmaf(op.x[c],op.w.projection_value(base+c),a0);
        }
        a0 = warp_reduce(a0);
        if (!lane) op.y[j] = a0;
    }
}

__global__ void exact_gemv_warp8_kernel(const __grid_constant__ Exact op,unsigned count) {
    const unsigned lane = threadIdx.x%32, cols = op.w.cols, r0 = blockIdx.x*8;
    const bool aligned = !(uintptr_t(op.x)&15);
    for (unsigned j = blockIdx.y*8+threadIdx.x/32; j < op.w.rows; j += gridDim.y*8) {
        const auto base = uint64_t(j)*cols;
        float a[8]{};
        if (packed_bf16(op.w)) {
            for (unsigned c = lane*8; c < cols; c += 256) {
                const uint4 w = *reinterpret_cast<const uint4*>(op.w.raw+2*(base+c));
                #pragma unroll
                for (unsigned k = 0; k < 8; ++k)
                    if (r0+k < count)
                        a[k] = exact_dot8(a[k],op.x+uint64_t(r0+k)*cols+c,w,aligned);
            }
        } else {
            for (unsigned c = lane; c < cols; c += 32) {
                const float w = op.w.projection_value(base+c);
                #pragma unroll
                for (unsigned k = 0; k < 8; ++k)
                    if (r0+k < count)
                        a[k] = ::fmaf(op.x[uint64_t(r0+k)*cols+c],w,a[k]);
            }
        }
        #pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
            if (r0+k < count) {
                a[k] = warp_reduce(a[k]);
                if (!lane) op.y[uint64_t(r0+k)*op.w.rows+j] = a[k];
            }
        }
    }
}

__global__ void exact_gemm_tiled_kernel(const __grid_constant__ Exact op,unsigned count) {
    __shared__ float xs[64][17], ws[32][17];
    const unsigned tid = threadIdx.x, m = tid/16, n = tid%16;
    const unsigned r0 = blockIdx.y*64, j0 = blockIdx.x*32;
    const unsigned rows = op.w.rows, cols = op.w.cols;
    const bool packed = packed_bf16(op.w);
    float a[4][2]{};
    for (unsigned k0 = 0; k0 < cols; k0 += 16) {
        const unsigned valid = min(16u,cols-k0);
        #pragma unroll
        for (unsigned tm = 0; tm < 4; ++tm) {
            const unsigned i = m+16*tm;
            xs[i][n] = r0+i < count && n < valid ? op.x[uint64_t(r0+i)*cols+k0+n] : 0.f;
        }
        if (packed && valid == 16) {
            if (tid < 64) {
                const unsigned i = tid/2, c = (tid%2)*8;
                const auto offset = uint64_t(j0+i)*cols+k0+c;
                const uint4 v = j0+i < rows ?
                    *reinterpret_cast<const uint4*>(op.w.raw+2*offset) : uint4{};
                auto store = [&](unsigned k,unsigned pair) {
                    ws[i][k] = quant::from_bf16(uint16_t(pair));
                    ws[i][k+1] = quant::from_bf16(pair>>16);
                };
                store(c,v.x);
                store(c+2,v.y);
                store(c+4,v.z);
                store(c+6,v.w);
            }
        } else {
            #pragma unroll
            for (unsigned tn = 0; tn < 2; ++tn) {
                const unsigned i = m+16*tn;
                ws[i][n] = j0+i < rows && n < valid ?
                    op.w.projection_value(uint64_t(j0+i)*cols+k0+n) : 0.f;
            }
        }
        __syncthreads();
        for (unsigned k = 0; k < valid; ++k) {
            #pragma unroll
            for (unsigned tm = 0; tm < 4; ++tm) {
                #pragma unroll
                for (unsigned tn = 0; tn < 2; ++tn)
                    a[tm][tn] = ::fmaf(xs[m+16*tm][k],ws[n+16*tn][k],a[tm][tn]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned tm = 0; tm < 4; ++tm) {
        #pragma unroll
        for (unsigned tn = 0; tn < 2; ++tn) {
            const unsigned r = r0+m+16*tm, j = j0+n+16*tn;
            if (r < count && j < rows) op.y[uint64_t(r)*rows+j] = a[tm][tn];
        }
    }
}

__device__ __forceinline__ void f32x2_to_bf16x2_hilo(float x0,float x1,uint32_t& hi,uint32_t& lo) {
    const __nv_bfloat162_raw h2 = __floats2bfloat162_rn(x0,x1);
    hi = uint32_t(h2.x) | (uint32_t(h2.y)<<16);
    const float r0 = x0-__uint_as_float(uint32_t(h2.x)<<16);
    const float r1 = x1-__uint_as_float(uint32_t(h2.y)<<16);
    const __nv_bfloat162_raw l2 = __floats2bfloat162_rn(r0,r1);
    lo = uint32_t(l2.x) | (uint32_t(l2.y)<<16);
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0,float& d1,float& d2,float& d3,
    uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Each warp produces one row. For injection use one warp per CTA so even
// four output rows can distribute K across the device.
__global__ void exact_split_gemv_kernel(const __grid_constant__ Exact op,float* ws,unsigned* cnt) {
    const unsigned lane = threadIdx.x&31, warp = threadIdx.x>>5, warps = blockDim.x>>5;
    const unsigned row = blockIdx.x*warps+warp, token = blockIdx.z;
    const unsigned tile = token*gridDim.x+blockIdx.x, S = gridDim.y, cols = op.w.cols;
    const unsigned base = tile*S*warps;
    if (row < op.w.rows) {
        const float* x = op.x+uint64_t(token)*cols;
        float sum = 0;
        for (unsigned c = blockIdx.y*256+lane*8; c < cols; c += S*256) {
            const auto w = *reinterpret_cast<const uint4*>(op.w.raw+2*(uint64_t(row)*cols+c));
            sum = exact_dot8(sum,x+c,w,!(uintptr_t(x)&15));
        }
        sum = warp_reduce(sum);
        if (!lane) ws[base+blockIdx.y*warps+warp] = sum;
    }
    __threadfence();
    __syncthreads();
    __shared__ unsigned last;
    if (!threadIdx.x) last = atomicAdd(cnt+tile,1u) == S-1;
    __syncthreads();
    if (!last) return;
    if (row < op.w.rows) {
        float sum = 0;
        for (unsigned sp = lane; sp < S; sp += 32) sum += __ldcg(ws+base+sp*warps+warp);
        sum = warp_reduce(sum);
        if (!lane) op.y[uint64_t(token)*op.w.rows+row] = sum;
    }
    __syncthreads();
    if (!threadIdx.x) cnt[tile] = 0;
}

__device__ __forceinline__ uint32_t exact_pair(float2 x) {
    const __nv_bfloat162_raw h = __floats2bfloat162_rn(x.x,x.y);
    return uint32_t(h.x) | (uint32_t(h.y)<<16);
}

__device__ __forceinline__ void exact_copy16(void* dst,const void* src,unsigned bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src), "r"(bytes) : "memory");
}

template<unsigned R_CAP,bool SinglePass = false>
__global__ __launch_bounds__(128,4) void exact_bf16_tc_kernel(
    const __grid_constant__ Exact op,unsigned count,float* ws,unsigned* cnt) {
    static_assert(R_CAP == 16 || R_CAP == 8 || R_CAP == 4);
    constexpr unsigned NP = R_CAP == 16 ? 2 : 1;
    __shared__ float sm_red[4][16][R_CAP+1];
    __shared__ unsigned s_last;
    const unsigned tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    const unsigned g_id = lane>>2, t4 = lane&3;
    const unsigned tile_m = blockIdx.x, split_id = blockIdx.y, S = gridDim.y;
    const unsigned tok_base = blockIdx.z*R_CAP;
    const unsigned rows = op.w.rows, cols = op.w.cols;
    const unsigned r_lo = min(tile_m*16+g_id,rows-1);
    const unsigned r_hi = min(tile_m*16+g_id+8,rows-1);
    const auto* w_lo = reinterpret_cast<const uint32_t*>(op.w.raw+uint64_t(r_lo)*cols*2);
    const auto* w_hi = reinterpret_cast<const uint32_t*>(op.w.raw+uint64_t(r_hi)*cols*2);
    const unsigned total_k64 = cols>>6;
    const unsigned k_beg = (total_k64*split_id/S)*64+warp*16;
    const unsigned k_end = (total_k64*(split_id+1)/S)*64;

    const float* xb[NP];
    float d_hi[NP][4]{}, d_lo[NP][4]{};
    #pragma unroll
    for (unsigned p = 0; p < NP; ++p) {
        const unsigned tok = R_CAP == 4 ? (g_id&3) : tok_base+p*8+g_id;
        xb[p] = op.x+uint64_t(tok < count ? tok : 0)*cols;
    }
    if constexpr (SinglePass) {
        // One 16-byte copy per thread, four K16 warps per K64 stage.
        // Swizzle consecutive rows across all eight groups of four banks.
        __shared__ __align__(16) uint32_t w[2][16][32];
        auto stage = [&](unsigned k) {
            const unsigned r = tid/8, c = tid%8;
            const unsigned row = min(tile_m*16+r,rows-1);
            exact_copy16(&w[(k/64)&1][r][4*(c^(r&7))],
                         op.w.raw+2*(uint64_t(row)*cols+k+8*c));
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        const unsigned begin = k_beg-warp*16;
        stage(begin);
        for (unsigned k = begin; k < k_end; k += 64) {
            if (k+64 < k_end) {
                stage(k+64);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();
            const auto& a = w[(k/64)&1];
            const unsigned j = (warp*8+t4)^(g_id*4);
            const uint32_t a0 = a[g_id][j], a1 = a[g_id+8][j];
            const uint32_t a2 = a[g_id][j^4], a3 = a[g_id+8][j^4];
            #pragma unroll
            for (unsigned p = 0; p < NP; ++p) {
                const auto* x = reinterpret_cast<const float2*>(xb[p]+k+warp*16);
                auto& h = d_hi[p];
                mma_m16n8k16_f32_bf16(h[0],h[1],h[2],h[3],a0,a1,a2,a3,
                                      exact_pair(x[t4]),exact_pair(x[t4+4]));
            }
            __syncthreads();
        }
    } else {
        for (unsigned k = k_beg; k < k_end; k += 64) {
            const unsigned j = k/2+t4;
            const uint32_t a0 = w_lo[j], a1 = w_hi[j], a2 = w_lo[j+4], a3 = w_hi[j+4];
            #pragma unroll
            for (unsigned p = 0; p < NP; ++p) {
                const auto* x = reinterpret_cast<const float2*>(xb[p]+k);
                const float2 v0 = x[t4], v1 = x[t4+4];
                uint32_t h0,h1,l0,l1;
                f32x2_to_bf16x2_hilo(v0.x,v0.y,h0,l0);
                f32x2_to_bf16x2_hilo(v1.x,v1.y,h1,l1);
                // Four tokens fit both limbs in one MMA, in columns 0..3 and 4..7.
                if constexpr (R_CAP == 4) {
                    if (g_id >= 4) { h0 = l0; h1 = l1; }
                }
                auto& h = d_hi[p];
                mma_m16n8k16_f32_bf16(h[0],h[1],h[2],h[3],a0,a1,a2,a3,h0,h1);
                if constexpr (R_CAP != 4) {
                    auto& l = d_lo[p];
                    mma_m16n8k16_f32_bf16(l[0],l[1],l[2],l[3],a0,a1,a2,a3,l0,l1);
                }
            }
        }
    }

    // Combine limbs once after K, preserving the same addition order at both widths.
    #pragma unroll
    for (unsigned p = 0; p < NP; ++p) {
        auto& d = d_hi[p];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            if constexpr (R_CAP == 4 && !SinglePass) d[i] += __shfl_xor_sync(0xffffffffu,d[i],2);
            else if constexpr (!SinglePass) d[i] += d_lo[p][i];
        }
        if (R_CAP != 4 || t4 < 2) {
            const unsigned t = p*8+2*t4;
            sm_red[warp][g_id][t] = d[0];
            sm_red[warp][g_id][t+1] = d[1];
            sm_red[warp][g_id+8][t] = d[2];
            sm_red[warp][g_id+8][t+1] = d[3];
        }
    }
    __syncthreads();

    constexpr unsigned tile_size = 16*R_CAP;
    const unsigned tile_id = blockIdx.z*gridDim.x+tile_m;
    const uint64_t base = uint64_t(tile_id)*S*tile_size;
    for (unsigned idx = tid; idx < tile_size; idx += 128) {
        const unsigned m = idx/R_CAP, t = idx%R_CAP;
        const float val = sm_red[0][m][t]+sm_red[1][m][t]+sm_red[2][m][t]+sm_red[3][m][t];
        if (S > 1) ws[base+split_id*tile_size+idx] = val;
        else if (tok_base+t < count && tile_m*16+m < rows)
            op.y[uint64_t(tok_base+t)*rows+tile_m*16+m] = val;
    }
    if (S == 1) return;

    // Publish every partial before electing the last block. Sum by split ID.
    __threadfence();
    __syncthreads();
    if (!tid) s_last = atomicAdd(cnt+tile_id,1u) == S-1;
    __syncthreads();
    if (!s_last) return;
    for (unsigned idx = tid; idx < tile_size; idx += 128) {
        const unsigned m = tile_m*16+idx/R_CAP, t = tok_base+idx%R_CAP;
        if (t < count && m < rows) {
            float sum = 0;
            for (unsigned sp = 0; sp < S; ++sp)
                sum += __ldcg(ws+base+sp*tile_size+idx);
            op.y[uint64_t(t)*rows+m] = sum;
        }
    }
    __syncthreads();
    if (!tid) cnt[tile_id] = 0;
}

// 16-byte chunk XOR swizzle for [Rows][16] uint32_t (64 bytes/row = 4 chunks).
// Eight consecutive rows map to all 32 distinct SMEM banks for ldmatrix.x4.
__device__ __forceinline__ unsigned exact_chunk_swz(unsigned r,unsigned c) {
    return prefill_layout::chunk(r,c);
}

__device__ __forceinline__ void exact_ldmatrix_x4(uint32_t& r0,uint32_t& r1,uint32_t& r2,uint32_t& r3,
                                                  const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(unsigned(__cvta_generic_to_shared(ptr))) : "memory");
}

template<unsigned BM,unsigned BN,bool SinglePass = false>
__global__ __launch_bounds__(128,4) void exact_bf16_tc_smem_kernel(
    const __grid_constant__ Exact op,unsigned count) {
    static_assert(BM == 16 && (BN == 32 || BN == 64));
    constexpr unsigned per_warp = BN/4;
    __shared__ alignas(16) union {
        uint32_t w[2][BM][16];
        float y[4][per_warp][20];
    } sm;
    const unsigned tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    const unsigned g_id = lane>>2, t4 = lane&3;
    const unsigned rows = op.w.rows, cols = op.w.cols;
    const unsigned m_block = blockIdx.x*BM, n_block = blockIdx.y*BN;
    const unsigned n_warp = n_block+warp*per_warp;
    const float* xb[2];
    float d_hi[2][4]{}, d_lo[2][4]{};
    #pragma unroll
    for (unsigned p = 0; p < per_warp/8; ++p) {
        const unsigned tok = n_warp+p*8+g_id;
        xb[p] = op.x+uint64_t(tok < count ? tok : 0)*cols;
    }
    const unsigned r_cp = tid>>2, c_cp = tid&3;
    const unsigned swz_cp = 4u*exact_chunk_swz(r_cp,c_cp);
    const unsigned row_cp = m_block+r_cp;
    const bool valid_cp = r_cp < BM && row_cp < rows;
    auto stage_w = [&](unsigned slot,unsigned k) {
        if (r_cp < BM) {
            const bool v = valid_cp && k+8u*c_cp < cols;
            exact_copy16(&sm.w[slot][r_cp][swz_cp],
                         v ? op.w.raw+2*(uint64_t(row_cp)*cols+k+8u*c_cp) : op.w.raw,v ? 16u : 0u);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const unsigned r_a = lane&15, c_a0 = 4u*exact_chunk_swz(r_a,lane>>4);
    const unsigned c_a1 = 4u*exact_chunk_swz(r_a,2u+(lane>>4));
    const unsigned n_steps = (cols+31u)>>5;
    if (n_steps) stage_w(0,0);
    unsigned cur = 0;
    for (unsigned step = 0; step < n_steps; ++step) {
        const unsigned k = step<<5;
        if (step+1 < n_steps) {
            stage_w(cur^1,k+32);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        #pragma unroll
        for (unsigned s = 0; s < 2; ++s) {
            uint32_t a0,a1,a2,a3;
            exact_ldmatrix_x4(a0,a1,a2,a3,&sm.w[cur][r_a][s == 0 ? c_a0 : c_a1]);
            #pragma unroll
            for (unsigned p = 0; p < per_warp/8; ++p) {
                const auto* x = reinterpret_cast<const float2*>(xb[p]+k+s*16);
                const float2 v0 = k+s*16+2*t4 < cols ? x[t4] : make_float2(0.f,0.f);
                const float2 v1 = k+s*16+8+2*t4 < cols ? x[t4+4] : make_float2(0.f,0.f);
                auto& h = d_hi[p];
                if constexpr (SinglePass) {
                    mma_m16n8k16_f32_bf16(h[0],h[1],h[2],h[3],a0,a1,a2,a3,
                                          exact_pair(v0),exact_pair(v1));
                } else {
                    uint32_t h0,h1,l0,l1;
                    f32x2_to_bf16x2_hilo(v0.x,v0.y,h0,l0);
                    f32x2_to_bf16x2_hilo(v1.x,v1.y,h1,l1);
                    auto& l = d_lo[p];
                    mma_m16n8k16_f32_bf16(h[0],h[1],h[2],h[3],a0,a1,a2,a3,h0,h1);
                    mma_m16n8k16_f32_bf16(l[0],l[1],l[2],l[3],a0,a1,a2,a3,l0,l1);
                }
            }
        }
        cur ^= 1;
        __syncthreads();
    }
    #pragma unroll
    for (unsigned p = 0; p < per_warp/8; ++p) {
        const unsigned t = p*8+2*t4;
        const float v0 = SinglePass ? d_hi[p][0] : d_hi[p][0]+d_lo[p][0];
        const float v1 = SinglePass ? d_hi[p][1] : d_hi[p][1]+d_lo[p][1];
        const float v2 = SinglePass ? d_hi[p][2] : d_hi[p][2]+d_lo[p][2];
        const float v3 = SinglePass ? d_hi[p][3] : d_hi[p][3]+d_lo[p][3];
        sm.y[warp][t][g_id] = v0;
        sm.y[warp][t+1][g_id] = v1;
        sm.y[warp][t][g_id+8] = v2;
        sm.y[warp][t+1][g_id+8] = v3;
    }
    __syncwarp();
    const bool vec_y = !(uintptr_t(op.y)&15) && !(rows&3);
    const unsigned tok_l = lane>>2, row4 = lane&3;
    #pragma unroll
    for (unsigned tb = 0; tb < per_warp; tb += 8) {
        const unsigned tok = n_warp+tb+tok_l, row = m_block+4u*row4;
        if (tok < count) {
            if (vec_y && row+3u < rows) {
                *reinterpret_cast<float4*>(op.y+uint64_t(tok)*rows+row) =
                    *reinterpret_cast<const float4*>(&sm.y[warp][tb+tok_l][4u*row4]);
            } else {
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c)
                    if (row+c < rows) op.y[uint64_t(tok)*rows+row+c] = sm.y[warp][tb+tok_l][4u*row4+c];
            }
        }
    }
}

// 3-stage cp.async W + 2-stage register-pipelined float4 X + ldmatrix.x4 + single-barrier
// 64x64 BF16 TC GEMM (both SinglePass and two-limb precise router mode).
template<bool SinglePass>
__global__ __launch_bounds__(256,3) void exact_bf16_tc_64x64_kernel(
    const __grid_constant__ Exact op,unsigned count) {
    struct alignas(16) Single { uint32_t w[3][64][16], hi[2][64][16]; };
    struct alignas(16) Precise { uint32_t w[3][64][16], hi[2][64][16], lo[2][64][16]; };
    __shared__ alignas(16) union {
        std::conditional_t<SinglePass,Single,Precise> in;
        float y[8][16*40];
    } sm;
    static_assert(sizeof(sm) <= (SinglePass ? 24*1024 : 32*1024));
    const unsigned tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    const unsigned g = lane>>2, t = lane&3;
    const unsigned rows = op.w.rows, cols = op.w.cols;
    const auto tile = prefill_layout::grouped_tile(blockIdx.x,blockIdx.y,gridDim.x,gridDim.y);
    const unsigned m = tile.col*64, n = tile.row*64;
    const unsigned wm = (warp>>1)*16, wn = (warp&1)*32;
    auto& sm_w = sm.in.w;
    auto& sm_hi = sm.in.hi;

    const unsigned r_w = tid>>2, c_w = tid&3;
    const unsigned swz_w = 4u*exact_chunk_swz(r_w,c_w);
    const unsigned row_w = m+r_w;
    const bool valid_row_w = row_w < rows;
    const uint8_t* w_row = valid_row_w ? op.w.raw+2*(uint64_t(row_w)*cols+8u*c_w) : op.w.raw;
    auto stage_w = [&](unsigned slot,unsigned k) {
        const bool v = valid_row_w && k+8u*c_w < cols;
        exact_copy16(&sm_w[slot][r_w][swz_w],v ? w_row+2u*k : op.w.raw,v ? 16u : 0u);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const unsigned b0_x = tid>>3, b1_x = b0_x+32u, j8_x = tid&7;
    const unsigned dst_x0 = 4u*exact_chunk_swz(b0_x,j8_x>>1)+2u*(j8_x&1);
    const unsigned dst_x1 = 4u*exact_chunk_swz(b1_x,j8_x>>1)+2u*(j8_x&1);
    const float* x_ptr0 = n+b0_x < count ? op.x+uint64_t(n+b0_x)*cols+4u*j8_x : nullptr;
    const float* x_ptr1 = n+b1_x < count ? op.x+uint64_t(n+b1_x)*cols+4u*j8_x : nullptr;
    auto load_x = [&](unsigned k,float4& x0,float4& x1) {
        const bool ok = k+4u*j8_x < cols;
        x0 = (ok && x_ptr0) ? *reinterpret_cast<const float4*>(x_ptr0+k) : make_float4(0.f,0.f,0.f,0.f);
        x1 = (ok && x_ptr1) ? *reinterpret_cast<const float4*>(x_ptr1+k) : make_float4(0.f,0.f,0.f,0.f);
    };
    auto store_x = [&](unsigned slot,const float4& x0,const float4& x1) {
        if constexpr (SinglePass) {
            *reinterpret_cast<uint2*>(&sm_hi[slot][b0_x][dst_x0]) =
                make_uint2(exact_pair(make_float2(x0.x,x0.y)),exact_pair(make_float2(x0.z,x0.w)));
            *reinterpret_cast<uint2*>(&sm_hi[slot][b1_x][dst_x1]) =
                make_uint2(exact_pair(make_float2(x1.x,x1.y)),exact_pair(make_float2(x1.z,x1.w)));
        } else {
            uint32_t h0,l0,h1,l1,h2,l2,h3,l3;
            f32x2_to_bf16x2_hilo(x0.x,x0.y,h0,l0);
            f32x2_to_bf16x2_hilo(x0.z,x0.w,h1,l1);
            f32x2_to_bf16x2_hilo(x1.x,x1.y,h2,l2);
            f32x2_to_bf16x2_hilo(x1.z,x1.w,h3,l3);
            *reinterpret_cast<uint2*>(&sm.in.hi[slot][b0_x][dst_x0]) = make_uint2(h0,h1);
            *reinterpret_cast<uint2*>(&sm.in.lo[slot][b0_x][dst_x0]) = make_uint2(l0,l1);
            *reinterpret_cast<uint2*>(&sm.in.hi[slot][b1_x][dst_x1]) = make_uint2(h2,h3);
            *reinterpret_cast<uint2*>(&sm.in.lo[slot][b1_x][dst_x1]) = make_uint2(l2,l3);
        }
    };

    const unsigned r_a = wm+(lane&15);
    const unsigned c_a0 = 4u*exact_chunk_swz(r_a,lane>>4);
    const unsigned c_a1 = 4u*exact_chunk_swz(r_a,2u+(lane>>4));
    const unsigned r_b0 = wn+(lane&15), r_b1 = wn+16u+(lane&15);
    const unsigned c_b00 = 4u*exact_chunk_swz(r_b0,lane>>4);
    const unsigned c_b01 = 4u*exact_chunk_swz(r_b0,2u+(lane>>4));
    const unsigned c_b10 = 4u*exact_chunk_swz(r_b1,lane>>4);
    const unsigned c_b11 = 4u*exact_chunk_swz(r_b1,2u+(lane>>4));

    float d_hi[4][4]{}, d_lo[4][4]{};
    const unsigned n_steps = (cols+31u)>>5;
    float4 x0,x1;
    if (n_steps) {
        stage_w(0,0);
        load_x(0,x0,x1);
        if (n_steps > 1) stage_w(1,32);
        store_x(0,x0,x1);
        if (n_steps > 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    unsigned cur_w = 0, cur_x = 0;
#pragma unroll 1
    for (unsigned step = 0; step < n_steps; ++step) {
        const unsigned next2_w = cur_w == 0 ? 2u : cur_w-1u;
        if (step+2 < n_steps) stage_w(next2_w,(step+2)<<5);
        if (step+1 < n_steps) load_x((step+1)<<5,x0,x1);

        #pragma unroll
        for (unsigned s = 0; s < 2; ++s) {
            uint32_t a0,a1,a2,a3,b0,b1,b2,b3,b4,b5,b6,b7;
            exact_ldmatrix_x4(a0,a1,a2,a3,&sm_w[cur_w][r_a][s == 0 ? c_a0 : c_a1]);
            exact_ldmatrix_x4(b0,b1,b2,b3,&sm_hi[cur_x][r_b0][s == 0 ? c_b00 : c_b01]);
            exact_ldmatrix_x4(b4,b5,b6,b7,&sm_hi[cur_x][r_b1][s == 0 ? c_b10 : c_b11]);
            mma_m16n8k16_f32_bf16(d_hi[0][0],d_hi[0][1],d_hi[0][2],d_hi[0][3],a0,a1,a2,a3,b0,b2);
            mma_m16n8k16_f32_bf16(d_hi[1][0],d_hi[1][1],d_hi[1][2],d_hi[1][3],a0,a1,a2,a3,b1,b3);
            mma_m16n8k16_f32_bf16(d_hi[2][0],d_hi[2][1],d_hi[2][2],d_hi[2][3],a0,a1,a2,a3,b4,b6);
            mma_m16n8k16_f32_bf16(d_hi[3][0],d_hi[3][1],d_hi[3][2],d_hi[3][3],a0,a1,a2,a3,b5,b7);
            if constexpr (!SinglePass) {
                exact_ldmatrix_x4(b0,b1,b2,b3,&sm.in.lo[cur_x][r_b0][s == 0 ? c_b00 : c_b01]);
                exact_ldmatrix_x4(b4,b5,b6,b7,&sm.in.lo[cur_x][r_b1][s == 0 ? c_b10 : c_b11]);
                mma_m16n8k16_f32_bf16(d_lo[0][0],d_lo[0][1],d_lo[0][2],d_lo[0][3],a0,a1,a2,a3,b0,b2);
                mma_m16n8k16_f32_bf16(d_lo[1][0],d_lo[1][1],d_lo[1][2],d_lo[1][3],a0,a1,a2,a3,b1,b3);
                mma_m16n8k16_f32_bf16(d_lo[2][0],d_lo[2][1],d_lo[2][2],d_lo[2][3],a0,a1,a2,a3,b4,b6);
                mma_m16n8k16_f32_bf16(d_lo[3][0],d_lo[3][1],d_lo[3][2],d_lo[3][3],a0,a1,a2,a3,b5,b7);
            }
        }
        if (step+1 < n_steps) {
            store_x(cur_x^1,x0,x1);
            if (step+2 < n_steps) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        cur_w = cur_w == 2u ? 0u : cur_w+1u;
        cur_x ^= 1u;
    }
    __syncthreads();
    #pragma unroll
    for (unsigned p = 0; p < 4; ++p) {
        const unsigned pair = prefill_layout::pair_offset(p*8u+2u*t);
        const float v0 = SinglePass ? d_hi[p][0] : d_hi[p][0]+d_lo[p][0];
        const float v1 = SinglePass ? d_hi[p][1] : d_hi[p][1]+d_lo[p][1];
        const float v2 = SinglePass ? d_hi[p][2] : d_hi[p][2]+d_lo[p][2];
        const float v3 = SinglePass ? d_hi[p][3] : d_hi[p][3]+d_lo[p][3];
        sm.y[warp][pair+g] = v0;
        sm.y[warp][pair+16u+g] = v1;
        sm.y[warp][pair+g+8u] = v2;
        sm.y[warp][pair+16u+g+8u] = v3;
    }
    __syncwarp();
    const bool vec_y = !(uintptr_t(op.y)&15) && !(rows&3);
    const unsigned tok_l = lane>>2, row4 = lane&3;
    #pragma unroll
    for (unsigned tb = 0; tb < 32; tb += 8) {
        const unsigned src = prefill_layout::pair_offset(tb+tok_l)+4u*row4;
        const unsigned tok = n+wn+tb+tok_l, row = m+wm+4u*row4;
        if (tok < count) {
            if (vec_y && row+3u < rows) {
                __stcs(reinterpret_cast<float4*>(op.y+uint64_t(tok)*rows+row),
                       *reinterpret_cast<const float4*>(&sm.y[warp][src]));
            } else {
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c)
                    if (row+c < rows) op.y[uint64_t(tok)*rows+row+c] = sm.y[warp][src+c];
            }
        }
    }
}

// Keep the lane swizzle outside the K loop. Otherwise ptxas can
// rematerialize both row and column from threadIdx on every step.
__device__ __forceinline__ unsigned exact_matrix_offset(unsigned row,unsigned chunk) {
    unsigned words = 16*row+4*exact_chunk_swz(row,chunk);
    asm volatile("mov.u32 %0, %1;" : "=r"(words) : "r"(words));
    return words;
}

// Full 128x64 tiles share a converted X fragment across twice as many
// weight rows as the 64x64 fallback. The router keeps separate high and
// residual accumulators through the last K16. Shared down uses 128 tokens.
// FixedK also guarantees complete, aligned input and output tiles.
template<unsigned Tokens = 128, unsigned FixedK = 0, bool Precise = false,
         bool Packed = false, unsigned Stages = 3>
__global__ __launch_bounds__(256,2) void exact_bf16_tc_128_kernel(
    const __grid_constant__ Exact op,unsigned count) {
    static_assert(!Packed || (Precise && Tokens == 64 && FixedK == 2560));
    static_assert(Tokens == 64 || Tokens == 128);
    static_assert(FixedK%32 == 0 && (Stages == 2 || Stages == 3));
    constexpr unsigned loads = Tokens/32, fragments = Tokens/16;
    struct alignas(16) Pipe {
        uint32_t w[Stages][128][16], x[Precise ? 2 : 1][Packed ? Stages : 2][Tokens][16];
    };
    __shared__ alignas(16) union {
        Pipe p;
        float y[8][16*40];
    } sm;
    static_assert(sizeof(sm) <= 48*1024);
    const unsigned tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    const unsigned g = lane>>2, t = lane&3;
    const unsigned rows = op.w.rows, cols = FixedK ? FixedK : op.w.cols;
    const auto tile = prefill_layout::grouped_tile(blockIdx.x,blockIdx.y,gridDim.x,gridDim.y);
    const unsigned m = tile.col*128u, n = tile.row*Tokens;
    const unsigned wm = (warp>>1)*32u, wn = (warp&1)*(Tokens/2);

    const unsigned r_w0 = tid>>2, r_w1 = r_w0+64u, c_w = tid&3;
    const unsigned swz_w0 = 4u*exact_chunk_swz(r_w0,c_w);
    const unsigned swz_w1 = 4u*exact_chunk_swz(r_w1,c_w);
    const bool vw0 = FixedK || m+r_w0 < rows, vw1 = FixedK || m+r_w1 < rows;
    const uint8_t* w_ptr0 = vw0 ? op.w.raw+2*(uint64_t(m+r_w0)*cols+8u*c_w) : op.w.raw;
    const uint8_t* w_ptr1 = vw1 ? op.w.raw+2*(uint64_t(m+r_w1)*cols+8u*c_w) : op.w.raw;
    // Packed tiles have full, aligned rows in both X planes. Keep the
    // four base addresses invariant and advance them by the same K offset.
    auto packed_base = [](const void* ptr) {
        uintptr_t addr = uintptr_t(ptr);
        asm volatile("mov.u64 %0, %1;" : "=l"(addr) : "l"(addr));
        return reinterpret_cast<const uint8_t*>(addr);
    };
    const uint8_t *w0 = w_ptr0, *w1 = w_ptr1, *hi = nullptr, *lo = nullptr;
    if constexpr (Packed) {
        w0 = packed_base(w_ptr0);
        w1 = packed_base(w_ptr1);
        const auto* x = reinterpret_cast<const uint16_t*>(op.x)+uint64_t(n+r_w0)*cols+8*c_w;
        hi = packed_base(x);
        lo = packed_base(x+uint64_t(count)*cols);
    }
    auto stage_w = [&](unsigned slot,unsigned k) {
        exact_copy16(&sm.p.w[slot][r_w0][swz_w0],vw0 ? w0+2u*k : op.w.raw,vw0 ? 16u : 0u);
        exact_copy16(&sm.p.w[slot][r_w1][swz_w1],vw1 ? w1+2u*k : op.w.raw,vw1 ? 16u : 0u);
        if constexpr (Packed) {
            exact_copy16(&sm.p.x[0][slot][r_w0][swz_w0],hi+2u*k);
            exact_copy16(&sm.p.x[1][slot][r_w0][swz_w0],lo+2u*k);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const unsigned b_x = tid>>3, j8_x = tid&7;
    const unsigned dst_x = 4u*exact_chunk_swz(b_x,j8_x>>1)+2u*(j8_x&1);
    const float* x_ptr[loads];
    #pragma unroll
    for (unsigned i = 0; i < loads; ++i)
        x_ptr[i] = (FixedK || n+b_x+i*32u < count) ? op.x+uint64_t(n+b_x+i*32u)*cols+4u*j8_x : nullptr;
    auto load_x = [&](unsigned k,float4 xv[loads]) {
        #pragma unroll
        for (unsigned i = 0; i < loads; ++i)
            xv[i] = (FixedK || x_ptr[i]) ? *reinterpret_cast<const float4*>(x_ptr[i]+k) : make_float4(0.f,0.f,0.f,0.f);
    };
    auto store_x = [&](unsigned slot,const float4 xv[loads]) {
        #pragma unroll
        for (unsigned i = 0; i < loads; ++i) {
            const auto v = xv[i];
            uint32_t h0,h1;
            if constexpr (Precise) {
                uint32_t l0,l1;
                f32x2_to_bf16x2_hilo(v.x,v.y,h0,l0);
                f32x2_to_bf16x2_hilo(v.z,v.w,h1,l1);
                *reinterpret_cast<uint2*>(&sm.p.x[1][slot][b_x+i*32u][dst_x]) = make_uint2(l0,l1);
            } else {
                h0 = exact_pair({v.x,v.y});
                h1 = exact_pair({v.z,v.w});
            }
            *reinterpret_cast<uint2*>(&sm.p.x[0][slot][b_x+i*32u][dst_x]) = make_uint2(h0,h1);
        }
    };

    const unsigned ar = wm+(lane&15);
    // Address octets select (N8,K8) = (0,0),(0,1),(1,0),(1,1).
    const unsigned br = wn+(lane&7)+((lane&16)>>1);
    const unsigned aw = exact_matrix_offset(ar,lane>>4);
    const unsigned bx = exact_matrix_offset(br,(lane>>3)&1);

    float accum[Precise ? 2 : 1][2][fragments][4]{};
    const unsigned n_steps = cols>>5;
    float4 xv[loads];
    if (n_steps) {
        stage_w(0,0);
        if constexpr (!Packed) load_x(0,xv);
        if (Stages == 3 && n_steps > 1) stage_w(1,32);
        if constexpr (!Packed) store_x(0,xv);
        if (Stages == 3 && n_steps > 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    unsigned cur_w = 0, cur_x = 0;
#pragma unroll 1
    for (unsigned step = 0; step < n_steps; ++step) {
        const unsigned next2_w = cur_w == 0 ? Stages-1 : cur_w-1u;
        if (step+Stages-1 < n_steps) stage_w(next2_w,(step+Stages-1)<<5);
        else if (Stages == 3) asm volatile("cp.async.commit_group;" ::: "memory");
        if (!Packed && step+1 < n_steps) load_x((step+1)<<5,xv);

        #pragma unroll
        for (unsigned s = 0; s < 2; ++s) {
            const unsigned ca = aw^(8*s);
            const unsigned cb = bx^(8*s);
            uint32_t a0[4], a1[4];
            exact_ldmatrix_x4(a0[0],a0[1],a0[2],a0[3],reinterpret_cast<const uint32_t*>(&sm.p.w[cur_w])+ca);
            exact_ldmatrix_x4(a1[0],a1[1],a1[2],a1[3],reinterpret_cast<const uint32_t*>(&sm.p.w[cur_w])+ca+256);
            #pragma unroll
            for (unsigned limb = 0; limb < (Precise ? 2u : 1u); ++limb) {
                auto& d = accum[limb];
                #pragma unroll
                for (unsigned q = 0; q < fragments/2; ++q) {
                    uint32_t b0,b1,b2,b3;
                    exact_ldmatrix_x4(b0,b1,b2,b3,reinterpret_cast<const uint32_t*>(&sm.p.x[limb][Packed ? cur_w : cur_x])+cb+256*q);
                    mma_m16n8k16_f32_bf16(d[0][2*q][0],d[0][2*q][1],d[0][2*q][2],d[0][2*q][3],
                                          a0[0],a0[1],a0[2],a0[3],b0,b1);
                    mma_m16n8k16_f32_bf16(d[0][2*q+1][0],d[0][2*q+1][1],d[0][2*q+1][2],d[0][2*q+1][3],
                                          a0[0],a0[1],a0[2],a0[3],b2,b3);
                    mma_m16n8k16_f32_bf16(d[1][2*q][0],d[1][2*q][1],d[1][2*q][2],d[1][2*q][3],
                                          a1[0],a1[1],a1[2],a1[3],b0,b1);
                    mma_m16n8k16_f32_bf16(d[1][2*q+1][0],d[1][2*q+1][1],d[1][2*q+1][2],d[1][2*q+1][3],
                                          a1[0],a1[1],a1[2],a1[3],b2,b3);
                }
            }
        }
        if (step+1 < n_steps) {
            if constexpr (!Packed) store_x(cur_x^1,xv);
            if constexpr (Stages == 3) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        cur_w = cur_w == Stages-1 ? 0u : cur_w+1u;
        cur_x ^= 1u;
    }
    __syncthreads();
    const bool vec_y = !(uintptr_t(op.y)&15) && !(rows&3);
    const unsigned tok_l = lane>>2, row4 = lane&3;
    #pragma unroll
    for (unsigned mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (unsigned nh = 0; nh < fragments/4; ++nh) {
            #pragma unroll
            for (unsigned p = 0; p < 4; ++p) {
                const unsigned pair = prefill_layout::pair_offset(p*8u+2u*t);
                auto& acc = accum[0][mi][nh*4u+p];
                if constexpr (Precise) {
                    #pragma unroll
                    for (unsigned i = 0; i < 4; ++i) acc[i] += accum[1][mi][nh*4u+p][i];
                }
                sm.y[warp][pair+g] = acc[0];
                sm.y[warp][pair+16u+g] = acc[1];
                sm.y[warp][pair+g+8u] = acc[2];
                sm.y[warp][pair+16u+g+8u] = acc[3];
            }
            __syncwarp();
            #pragma unroll
            for (unsigned tb = 0; tb < 32; tb += 8) {
                const unsigned src = prefill_layout::pair_offset(tb+tok_l)+4u*row4;
                const unsigned tok = n+wn+nh*32u+tb+tok_l;
                const unsigned row = m+wm+mi*16u+4u*row4;
                if (FixedK || tok < count) {
                    if (FixedK || (vec_y && row+3u < rows)) {
                        __stcs(reinterpret_cast<float4*>(op.y+uint64_t(tok)*rows+row),
                               *reinterpret_cast<const float4*>(&sm.y[warp][src]));
                    } else {
                        #pragma unroll
                        for (unsigned c = 0; c < 4; ++c)
                            if (row+c < rows) op.y[uint64_t(tok)*rows+row+c] = sm.y[warp][src+c];
                    }
                }
            }
            __syncwarp();
        }
    }
}

// Fused prefill shared expert: shared_gate + shared_up + SwiGLU + exact FP32
// shared_router (on blockIdx.x == 0) in a single 64xTokensx32 pass, eliminating 2x
// X rereads, intermediate up/gate global roundtrips, and 3 extra launches/layer.
template<unsigned Tokens>
__global__ __launch_bounds__(256,Tokens == 32 ? 4 : 3) void shared_gate_up_swiglu_prefill_kernel(
    const uint8_t* gate,const uint8_t* up,const uint8_t* router,const float* x,
    float* out,float* scale,unsigned rows,unsigned cols,unsigned count) {
    struct alignas(16) Pipe { uint32_t wg[3][64][16], wu[3][64][16], hi[2][Tokens][16]; };
    __shared__ alignas(16) union {
        Pipe p;
        float y[8][Tokens/2][20];
    } sm;
    static_assert(sizeof(sm) <= 48*1024);
    const unsigned tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    const unsigned g = lane>>2, t = lane&3;
    const unsigned m = blockIdx.x*64u, n = blockIdx.y*Tokens;
    const unsigned wm = (warp>>1)*16u, wn = (warp&1)*(Tokens/2);
    const bool route_tile = (blockIdx.x == 0u) && (router != nullptr);

    const unsigned r_w = tid>>2, c_w = tid&3;
    const unsigned swz_w = 4u*exact_chunk_swz(r_w,c_w);
    const unsigned row_w = m+r_w;
    const bool valid_w = row_w < rows;
    const uint64_t w_off = valid_w ? 2*(uint64_t(row_w)*cols+8u*c_w) : 0;
    auto stage_w = [&](unsigned slot,unsigned k) {
        const unsigned bytes = valid_w ? 16u : 0u;
        exact_copy16(&sm.p.wg[slot][r_w][swz_w],valid_w ? gate+w_off+2u*k : gate,bytes);
        exact_copy16(&sm.p.wu[slot][r_w][swz_w],valid_w ? up+w_off+2u*k : up,bytes);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const unsigned b0_x = tid>>3, b1_x = b0_x+32u, j8_x = tid&7;
    const unsigned dst_x0 = 4u*exact_chunk_swz(b0_x,j8_x>>1)+2u*(j8_x&1);
    const unsigned dst_x1 = 4u*exact_chunk_swz(b1_x,j8_x>>1)+2u*(j8_x&1);
    const float* x_ptr0 = n+b0_x < count ? x+uint64_t(n+b0_x)*cols+4u*j8_x : nullptr;
    const float* x_ptr1 = Tokens == 64 && n+b1_x < count ? x+uint64_t(n+b1_x)*cols+4u*j8_x : nullptr;
    float r_sum0 = 0.f, r_sum1 = 0.f;
    auto load_x = [&](unsigned k,float4& x0,float4& x1) {
        x0 = x_ptr0 ? *reinterpret_cast<const float4*>(x_ptr0+k) : make_float4(0.f,0.f,0.f,0.f);
        x1 = x_ptr1 ? *reinterpret_cast<const float4*>(x_ptr1+k) : make_float4(0.f,0.f,0.f,0.f);
    };
    auto store_x = [&](unsigned slot,unsigned k,const float4& x0,const float4& x1) {
        *reinterpret_cast<uint2*>(&sm.p.hi[slot][b0_x][dst_x0]) =
            make_uint2(exact_pair(make_float2(x0.x,x0.y)),exact_pair(make_float2(x0.z,x0.w)));
        if constexpr (Tokens == 64)
            *reinterpret_cast<uint2*>(&sm.p.hi[slot][b1_x][dst_x1]) =
                make_uint2(exact_pair(make_float2(x1.x,x1.y)),exact_pair(make_float2(x1.z,x1.w)));
        if (route_tile) {
            const uint2 ru = *reinterpret_cast<const uint2*>(router+2u*(k+4u*j8_x));
            const float2 rw0 = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(ru.x),uint16_t(ru.x>>16)});
            const float2 rw1 = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(ru.y),uint16_t(ru.y>>16)});
            r_sum0 = __fmaf_rn(rw0.x,x0.x,r_sum0); r_sum0 = __fmaf_rn(rw0.y,x0.y,r_sum0);
            r_sum0 = __fmaf_rn(rw1.x,x0.z,r_sum0); r_sum0 = __fmaf_rn(rw1.y,x0.w,r_sum0);
            r_sum1 = __fmaf_rn(rw0.x,x1.x,r_sum1); r_sum1 = __fmaf_rn(rw0.y,x1.y,r_sum1);
            r_sum1 = __fmaf_rn(rw1.x,x1.z,r_sum1); r_sum1 = __fmaf_rn(rw1.y,x1.w,r_sum1);
        }
    };

    const unsigned aw = exact_matrix_offset(wm+(lane&15),lane>>4);
    const unsigned bx = exact_matrix_offset(wn+(lane&7)+((lane&16)>>1),(lane>>3)&1);

    float dg[4][4]{}, du[4][4]{};
    const unsigned n_steps = cols>>5;
    float4 x0,x1;
    if (n_steps) {
        stage_w(0,0);
        load_x(0,x0,x1);
        if (n_steps > 1) stage_w(1,32);
        store_x(0,0,x0,x1);
        if (n_steps > 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    unsigned cur_w = 0, cur_x = 0;
#pragma unroll 1
    for (unsigned step = 0; step < n_steps; ++step) {
        const unsigned next2_w = cur_w == 0 ? 2u : cur_w-1u;
        if (step+2 < n_steps) stage_w(next2_w,(step+2)<<5);
        else asm volatile("cp.async.commit_group;" ::: "memory");
        if (step+1 < n_steps) load_x((step+1)<<5,x0,x1);

        #pragma unroll
        for (unsigned s = 0; s < 2; ++s) {
            const unsigned ca = aw^(8*s);
            const unsigned cb = bx^(8*s);
            uint32_t ag0,ag1,ag2,ag3,au0,au1,au2,au3,b0,b1,b2,b3,b4,b5,b6,b7;
            exact_ldmatrix_x4(ag0,ag1,ag2,ag3,reinterpret_cast<const uint32_t*>(&sm.p.wg[cur_w])+ca);
            exact_ldmatrix_x4(au0,au1,au2,au3,reinterpret_cast<const uint32_t*>(&sm.p.wu[cur_w])+ca);
            exact_ldmatrix_x4(b0,b1,b2,b3,reinterpret_cast<const uint32_t*>(&sm.p.hi[cur_x])+cb);
            if constexpr (Tokens == 64) {
                exact_ldmatrix_x4(b4,b5,b6,b7,reinterpret_cast<const uint32_t*>(&sm.p.hi[cur_x])+cb+256);
            }
            mma_m16n8k16_f32_bf16(dg[0][0],dg[0][1],dg[0][2],dg[0][3],ag0,ag1,ag2,ag3,b0,b1);
            mma_m16n8k16_f32_bf16(dg[1][0],dg[1][1],dg[1][2],dg[1][3],ag0,ag1,ag2,ag3,b2,b3);
            if constexpr (Tokens == 64) {
                mma_m16n8k16_f32_bf16(dg[2][0],dg[2][1],dg[2][2],dg[2][3],ag0,ag1,ag2,ag3,b4,b5);
                mma_m16n8k16_f32_bf16(dg[3][0],dg[3][1],dg[3][2],dg[3][3],ag0,ag1,ag2,ag3,b6,b7);
            }
            mma_m16n8k16_f32_bf16(du[0][0],du[0][1],du[0][2],du[0][3],au0,au1,au2,au3,b0,b1);
            mma_m16n8k16_f32_bf16(du[1][0],du[1][1],du[1][2],du[1][3],au0,au1,au2,au3,b2,b3);
            if constexpr (Tokens == 64) {
                mma_m16n8k16_f32_bf16(du[2][0],du[2][1],du[2][2],du[2][3],au0,au1,au2,au3,b4,b5);
                mma_m16n8k16_f32_bf16(du[3][0],du[3][1],du[3][2],du[3][3],au0,au1,au2,au3,b6,b7);
            }
        }
        if (step+1 < n_steps) {
            store_x(cur_x^1,(step+1)<<5,x0,x1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
        }
        cur_w = cur_w == 2u ? 0u : cur_w+1u;
        cur_x ^= 1u;
    }
    if (route_tile) {
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            r_sum0 += __shfl_down_sync(0xffffffffu,r_sum0,off,8);
            r_sum1 += __shfl_down_sync(0xffffffffu,r_sum1,off,8);
        }
        if (j8_x == 0u) {
            if (n+b0_x < count) scale[n+b0_x] = r_sum0;
            if (Tokens == 64 && n+b1_x < count) scale[n+b1_x] = r_sum1;
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned p = 0; p < Tokens/16; ++p) {
        const unsigned tok0 = p*8u+2u*t;
        const float v0 = dg[p][0]*sigmoid(dg[p][0])*du[p][0];
        const float v1 = dg[p][1]*sigmoid(dg[p][1])*du[p][1];
        const float v2 = dg[p][2]*sigmoid(dg[p][2])*du[p][2];
        const float v3 = dg[p][3]*sigmoid(dg[p][3])*du[p][3];
        sm.y[warp][tok0][g] = v0;
        sm.y[warp][tok0+1u][g] = v1;
        sm.y[warp][tok0][g+8u] = v2;
        sm.y[warp][tok0+1u][g+8u] = v3;
    }
    __syncwarp();
    const bool vec_y = !(uintptr_t(out)&15) && !(rows&3);
    const unsigned tok_l = lane>>2, row4 = lane&3;
    #pragma unroll
    for (unsigned tb = 0; tb < Tokens/2; tb += 8) {
        const unsigned tok = n+wn+tb+tok_l, row = m+wm+4u*row4;
        if (tok < count) {
            if (vec_y && row+3u < rows) {
                *reinterpret_cast<float4*>(out+uint64_t(tok)*rows+row) =
                    *reinterpret_cast<const float4*>(&sm.y[warp][tb+tok_l][4u*row4]);
            } else {
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c)
                    if (row+c < rows) out[uint64_t(tok)*rows+row+c] = sm.y[warp][tb+tok_l][4u*row4+c];
            }
        }
    }
}

#include "qwen38_exact_gemv.cuh"

bool launch_shared_prefill(cudaStream_t st,Tensor gate,Tensor up,Tensor router,const float* x,
                           float* out,float* scale,unsigned n) {
    const unsigned tiles = ceil_div(gate.rows,64u);
    if (n <= 1024)
        shared_gate_up_swiglu_prefill_kernel<32><<<dim3(tiles,ceil_div(n,32u)),256,0,st>>>(
            gate.raw,up.raw,router.raw,x,out,scale,gate.rows,gate.cols,n);
    else if (gate.rows == 640 && gate.cols == 2560 && !(n&127) &&
             !(uintptr_t(x)&15) && !(uintptr_t(out)&15))
        exact_prefill_full_kernel<64,128><<<dim3(tiles,n/128),256,0,st>>>(
            gate.raw,up.raw,router.raw,x,out,scale);
    else
        shared_gate_up_swiglu_prefill_kernel<64><<<dim3(tiles,ceil_div(n,64u)),256,0,st>>>(
            gate.raw,up.raw,router.raw,x,out,scale,gate.rows,gate.cols,n);
    return cudaGetLastError() == cudaSuccess;
}
#endif

#ifdef __CUDACC__
bool run_bf16_gemv_n12(cudaStream_t st,unsigned count,const Bf16GemvBatch& batch) {
    if (batch.cols <= 640u && batch.total_rows > 640u) {
        const dim3 grid(ceil_div(batch.total_rows,4u),1u);
        if (count == 1u) bf16_gemv::bf16_gemv_halfwarp_kernel<1><<<grid,64,0,st>>>(batch);
        else bf16_gemv::bf16_gemv_halfwarp_kernel<2><<<grid,64,0,st>>>(batch);
    } else if (batch.total_rows >= 768u) {
        const dim3 grid(ceil_div(batch.total_rows,4u),1u);
        if (count == 1u) bf16_gemv::bf16_gemv_warp1_kernel<1><<<grid,128,0,st>>>(batch);
        else bf16_gemv::bf16_gemv_warp1_kernel<2><<<grid,128,0,st>>>(batch);
    } else if (batch.total_rows > 192u) {
        const dim3 grid(ceil_div(batch.total_rows,2u),1u);
        if (count == 1u) bf16_gemv::bf16_gemv_warp2_kernel<1,2><<<grid,128,0,st>>>(batch);
        else bf16_gemv::bf16_gemv_warp2_kernel<2,2><<<grid,128,0,st>>>(batch);
    } else {
        const dim3 grid(batch.total_rows,1u);
        if (count == 1u) bf16_gemv::bf16_gemv_warp2_kernel<1,1><<<grid,64,0,st>>>(batch);
        else bf16_gemv::bf16_gemv_warp2_kernel<2,1><<<grid,64,0,st>>>(batch);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool run_exact_batch(void* stream,unsigned count,const Bf16GemvBatch& batch,
                     Workspace work,ExactSplit split) {
    auto st = static_cast<cudaStream_t>(stream);
    if (count <= 2u) return run_bf16_gemv_n12(st,count,batch);
    if (batch.total_rows > 640u) {
        if (count <= 8u) {
            const dim3 grid(batch.total_rows/8u,1u);
            bf16_gemv::bf16_tc_m8_batch_kernel<8><<<grid,128,0,st>>>(batch,count);
        } else if (count > 16 && count <= 32) {
            bf16_gemv::bf16_tc_m8_batch_kernel<32><<<batch.total_rows/8u,256,0,st>>>(batch,count);
        } else {
            const dim3 grid(batch.total_rows/8u,ceil_div(count,16u));
            bf16_gemv::bf16_tc_m8_batch_kernel<16><<<grid,128,0,st>>>(batch,count);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    const unsigned cap = count <= 4u ? 4u : count <= 8u ? 8u : 16u;
    const unsigned tiles = batch.total_rows/16u, planes = ceil_div(count,cap);
    const uint64_t total = uint64_t(tiles)*planes;
    auto* ws = static_cast<float*>(work.data);
    unsigned S = 1u;
    if (total && total < split.sms && total <= exact_counters && ws &&
        !(uintptr_t(ws)&15) && split.counters && batch.cols >= 128u) {
        const uint64_t per_split = total*16u*cap*sizeof(float);
        const uint64_t target = std::max<uint64_t>(1,split.sms/total);
        const unsigned budget = std::min(512u,exact_counters);
        S = std::max<uint64_t>(1,std::min<uint64_t>({20u,batch.cols/128u,target,
            budget/total,work.bytes/per_split}));
    }
    const dim3 grid(tiles,S,planes);
    if (cap == 4u) bf16_gemv::bf16_tc_split_batch_kernel<4><<<grid,128,0,st>>>(batch,count,ws,split.counters);
    else if (cap == 8u) bf16_gemv::bf16_tc_split_batch_kernel<8><<<grid,128,0,st>>>(batch,count,ws,split.counters);
    else bf16_gemv::bf16_tc_split_batch_kernel<16><<<grid,128,0,st>>>(batch,count,ws,split.counters);
    return cudaGetLastError() == cudaSuccess;
}
#endif

#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
__device__ __forceinline__ char4 hc_quant4(float4 v,float inv) {
    return make_char4(row8::quantize(v.x,inv),row8::quantize(v.y,inv),
                      row8::quantize(v.z,inv),row8::quantize(v.w,inv));
}
#endif
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
#include "qwen38_hc_prefill.cuh"
#if HDLAB_FAST_FMAD
#include "qwen38_hc_mup.cuh"
#endif
#endif
bool run_exact(void* stream,unsigned count,const Exact& op,Workspace work = {},bool fast = false,
               [[maybe_unused]] ExactSplit split = {}) {
#ifdef __CUDACC__
    auto st = static_cast<cudaStream_t>(stream);
#ifdef HDLAB_MODEL_QWEN4_35B
    // HC owns the projection workspace until the next projection on this stream.
    // Quantize each activation row once, keeping scales after the contiguous bytes.
    if (fast && op.w.type == Dtype::I8 && !op.precise && work.data &&
        uint64_t(count)*(op.w.cols+sizeof(float)) <= work.bytes &&
        !((uintptr_t(work.data)|uintptr_t(op.w.raw))&15) && !((op.w.rows|op.w.cols)&31)) {
        auto* x = static_cast<int8_t*>(work.data);
        auto* scales = reinterpret_cast<float*>(x+uint64_t(count)*op.w.cols);
        const auto* w = reinterpret_cast<const int8_t*>(op.w.raw);
        const auto* ws = reinterpret_cast<const float*>(w+uint64_t(op.w.rows)*op.w.cols);
        return plain8_tc::launch_quantize_rows_i8(st,op.x,count,op.w.cols,x,scales) &&
               plain8_tc::launch_gemm_i8(st,{x,scales},{w,ws},count,op.w.rows,op.w.cols,op.y);
    }
#endif
    const bool paired = fast && packed_bf16(op.w) && !(uintptr_t(op.x)&7);
    const bool packed = paired && !(op.w.cols&63);
    if (packed && !op.precise && !(uintptr_t(op.x)&15) && !(uintptr_t(op.w.raw)&15) && count <= 2 &&
        op.w.rows > 640 && op.w.cols <= 640) {
        Bf16GemvBatch batch{op.x,op.w.cols,1u,op.w.rows,{{op.w.raw,op.y,op.w.rows}}};
        return run_bf16_gemv_n12(st,count,batch);
    }
    if (packed && !op.precise && count >= 3 && count <= 32 && op.w.rows > 640 && op.w.cols) {
        if (count <= 8) {
            const dim3 grid(ceil_div(op.w.rows,8),1);
            exact_bf16_tc_m8_kernel<8><<<grid,128,0,st>>>(op,count);
        } else {
            const dim3 grid(ceil_div(op.w.rows,8),ceil_div(count,16));
            exact_bf16_tc_m8_kernel<16><<<grid,128,0,st>>>(op,count);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (packed && !(uintptr_t(op.x)&15) && count <= 2 &&
        op.w.rows >= 16 && op.w.rows <= 640 && op.w.cols >= 1024 && op.w.cols <= 4096) {
        Bf16GemvBatch batch{op.x,op.w.cols,1u,op.w.rows,{{op.w.raw,op.y,op.w.rows}}};
        return run_bf16_gemv_n12(st,count,batch);
    }
    const bool narrow = packed && op.w.rows <= 640 && op.w.cols >= (hidden == 2048 ? 2048u : 2560u);
    // Router retains both limbs. Tiny injection and shared-router GEMVs stay FP32.
    const bool single = paired && !op.precise && op.w.rows > 8;
    const bool aligned16 = !(uintptr_t(op.x)&15);
    const bool w_aligned16 = !(uintptr_t(op.w.raw)&15) && !(op.w.cols&7);
    const uint64_t tc128_tiles = uint64_t(ceil_div(op.w.rows,128))*ceil_div(count,128);
    if (single && aligned16 && w_aligned16 && !(op.w.cols&31) && op.w.rows >= 1024 && count >= 128 &&
        tc128_tiles >= 2ull*split.sms) {
        const dim3 grid(ceil_div(op.w.rows,128),ceil_div(count,128));
        if (op.w.cols == 640 && !((op.w.rows|count)&127) && !(uintptr_t(op.y)&15))
            exact_bf16_tc_128_kernel<128,640><<<grid,256,0,st>>>(op,count);
        else
            exact_bf16_tc_128_kernel<><<<grid,256,0,st>>>(op,count);
        return cudaGetLastError() == cudaSuccess;
    }
#ifdef HDLAB_QWEN38_FIXED_TILES
    if (single && aligned16 && w_aligned16 && !(uintptr_t(op.y)&15) &&
        op.w.rows == hc_rank && op.w.cols == H4 && count >= 64) {
        return run_hc_down<false>(st,count,op,work,split.sms);
    }
#endif
    const uint64_t tc64_tiles = uint64_t(ceil_div(op.w.rows,64))*ceil_div(count,64);
    if (paired && aligned16 && w_aligned16 && op.w.rows >= 64 && count >= 64 &&
        (single || !narrow || tc64_tiles >= split.sms)) {
        // Keep enough independent tiles for the wider router and QSA projections.
        if (op.w.cols == 2560 && !(op.w.rows&127) && !(count&63) && !(uintptr_t(op.y)&15) &&
            tc64_tiles >= 4ull*split.sms) {
            const dim3 wide(op.w.rows/128,count/64);
            if (single) exact_prefill_tile_kernel<2560,false,true><<<dim3(op.w.rows/64,count/64),128,0,st>>>(op,count);
            else exact_bf16_tc_128_kernel<64,2560,true><<<wide,256,0,st>>>(op,count);
            return cudaGetLastError() == cudaSuccess;
        }
        const dim3 grid(ceil_div(op.w.rows,64),ceil_div(count,64));
        if (single) exact_bf16_tc_64x64_kernel<true><<<grid,256,0,st>>>(op,count);
        else exact_bf16_tc_64x64_kernel<false><<<grid,256,0,st>>>(op,count);
        return cudaGetLastError() == cudaSuccess;
    }
    auto* ws = static_cast<float*>(work.data);
    // Preserve both BF16 limbs for the router, including its eight-token tile.
    const unsigned cap = count <= 4 ? 4 : count <= 8 ? 8 : 16;
    const bool small_precise = narrow && op.precise && op.w.rows > 8 && count <= 32;
    if ((single && packed && count < 64) || small_precise) {
        const unsigned tiles = ceil_div(op.w.rows,16), planes = ceil_div(count,cap);
        const uint64_t total = uint64_t(tiles)*planes;
        unsigned S = 1;
        if (total && total < 3ull*split.sms && total <= exact_counters && ws &&
            !(uintptr_t(ws)&15) && split.counters) {
            const uint64_t per_split = total*16*cap*sizeof(float);
            // Stay inside three waves for narrow batches. On 108 SMs,
            // 20/32/40 tiles take 16/10/8 splits (320 CTAs each).
            const bool balance = narrow && count <= 32;
            const uint64_t target = balance ? 3ull*split.sms/total : ceil_div(3ull*split.sms,total);
            const unsigned budget = balance ? std::min(512u,exact_counters) : exact_counters;
            S = std::max<uint64_t>(1,std::min<uint64_t>({32,op.w.cols/64,
                target,budget/total,work.bytes/per_split}));
        }
        const dim3 grid(tiles,S,planes);
        if (small_precise && cap == 4)
            exact_bf16_tc_kernel<4><<<grid,128,0,st>>>(op,count,ws,split.counters);
        else if (small_precise && cap == 8)
            exact_bf16_tc_kernel<8><<<grid,128,0,st>>>(op,count,ws,split.counters);
        else if (small_precise)
            exact_bf16_tc_kernel<16><<<grid,128,0,st>>>(op,count,ws,split.counters);
        else if (cap == 4)
            exact_bf16_tc_kernel<4,true><<<grid,128,0,st>>>(op,count,ws,split.counters);
        else if (cap == 8)
            exact_bf16_tc_kernel<8,true><<<grid,128,0,st>>>(op,count,ws,split.counters);
        else
            exact_bf16_tc_kernel<16,true><<<grid,128,0,st>>>(op,count,ws,split.counters);
        return cudaGetLastError() == cudaSuccess;
    }
    auto splits = [&](uint64_t tiles,unsigned elements,unsigned limit) -> unsigned {
        if (!narrow || !ws || (uintptr_t(ws)&15) || !split.counters ||
            !tiles || tiles >= split.sms || tiles > exact_counters) return 1;
        const unsigned S = std::min<unsigned>(limit,ceil_div(split.sms,tiles));
        return tiles*S <= exact_counters && tiles*S*elements*sizeof(float) <= work.bytes ? S : 1;
    };
    if (narrow && (count == 1 || op.w.rows <= 8)) {
        const unsigned warps = op.w.rows <= 8 ? 1 : 8;
        const unsigned groups = ceil_div(op.w.rows,warps);
        const unsigned S = splits(uint64_t(groups)*count,warps,op.w.cols/256);
        if (S > 1) {
            exact_split_gemv_kernel<<<dim3(groups,S,count),warps*32,0,st>>>(op,ws,split.counters);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    if (fast && count >= 128 && op.w.rows == 4 && op.w.cols == H4 &&
        packed_bf16(op.w) && !(uintptr_t(op.x)&15)) {
        inject4_kernel<<<count,256,0,st>>>(op);
    } else if (packed && op.w.rows > 8 && count >= 2) {
        const unsigned tiles = ceil_div(op.w.rows,16);
        const unsigned wide = ceil_div(count,64);
        // Use the narrower token tile to expose parallelism first, then split
        // only the remaining shortfall. Count all z planes in both leases.
        if (w_aligned16 && count >= 64 && (!narrow || uint64_t(tiles)*wide >= split.sms)) {
            // Cover all GDN a/b rows with one X load per token.
            if (single && op.w.rows == 48 && op.w.cols == 2560 && aligned16 &&
                !(uintptr_t(op.y)&15) && !(count&31) && count/32 >= split.sms)
                exact_prefill_full_kernel<48,32><<<dim3(1,count/32),192,0,st>>>(
                    op.w.raw,nullptr,nullptr,op.x,op.y,nullptr);
            else if (single && op.w.rows == 48 && uint64_t(tiles)*wide < 2ull*split.sms)
                exact_bf16_tc_smem_kernel<16,32,true><<<dim3(tiles,ceil_div(count,32)),128,0,st>>>(op,count);
            else if (single) exact_bf16_tc_smem_kernel<16,64,true><<<dim3(tiles,wide),128,0,st>>>(op,count);
            else exact_bf16_tc_smem_kernel<16,64,false><<<dim3(tiles,wide),128,0,st>>>(op,count);
        } else {
            const unsigned planes = ceil_div(count,cap);
            const unsigned S = splits(uint64_t(tiles)*planes,16*cap,std::min(8u,op.w.cols/64));
            const dim3 grid(tiles,S,planes);
            auto* part = S > 1 ? ws : nullptr;
            auto* cnt = S > 1 ? split.counters : nullptr;
            if (cap == 4)
                exact_bf16_tc_kernel<4><<<grid,128,0,st>>>(op,count,part,cnt);
            else if (cap == 8)
                exact_bf16_tc_kernel<8><<<grid,128,0,st>>>(op,count,part,cnt);
            else
                exact_bf16_tc_kernel<16><<<grid,128,0,st>>>(op,count,part,cnt);
        }
    } else if (op.w.rows <= 8)
        exact_gemv_small_m_kernel<<<dim3(op.w.rows,count),256,0,st>>>(op,count);
    else if (count <= 64) {
        const unsigned groups = std::min(unsigned(ceil_div(op.w.rows,8)),65535u);
        if (count == 1)
            exact_gemv_warp1_kernel<<<dim3(1,groups),256,0,st>>>(op);
        else
            exact_gemv_warp8_kernel<<<dim3(ceil_div(count,8),groups),256,0,st>>>(op,count);
    } else
        exact_gemm_tiled_kernel<<<dim3(ceil_div(op.w.rows,32),ceil_div(count,64)),256,0,st>>>(op,count);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)fast;
    (void)work;
    return run(stream,count,op.w.rows,op);
#endif
}

struct Norm {
    float* x;
    float* y;
    unsigned width, stride;
    Tensor w;
    const float* z{};
    float l2_scale{};
    bool unpack_q{};
#ifndef __CUDACC__
    HDLAB_HD void operator()(unsigned r,unsigned h) const {
        unsigned offset = r*stride+h*width;
        float sum = 0;
        for (unsigned i = 0; i < width; ++i) sum = ::fmaf(x[offset+i],x[offset+i],sum);
        const float inv = inverse(sum);
        for (unsigned i = 0; i < width; ++i) store(offset,h,i,inv);
    }
#endif
    HDLAB_HD float inverse(float sum) const {
        return l2_scale ? l2_scale/::sqrtf(sum+1.e-6f) : 1.f/::sqrtf(sum/width+1.e-6f);
    }
    HDLAB_HD void store(unsigned offset,unsigned h,unsigned i,float inv) const {
        const unsigned wi = w.cols == width ? i : h*width+i;
        // FITQ stores HF deltas. Only linear_attn.norm is a direct gain.
        float a = x[offset+i]*inv;
        y[offset+i] = z ? a*(w.raw ? w.value(wi) : 1.f)*sigmoid(z[offset+i]) : a*w.gain(wi);
    }
};
#ifdef __CUDACC__
// Retain one 128-lane stripe per iteration, preserving the scalar FMA tree.
// For Q, read the even heads of QG directly and leave the gates for Rope.
template<unsigned Stripes>
__device__ __forceinline__ void norm_stripes(const Norm& op,unsigned offset,unsigned h,float (&partial)[4]) {
    const unsigned tid = threadIdx.x;
    const unsigned src = op.unpack_q ? 2*offset : offset;
    float x[Stripes], sum = 0.f;
#pragma unroll
    for (unsigned j = 0; j < Stripes; ++j) {
        x[j] = __ldcs(op.x+src+128*j+tid);
        sum = ::fmaf(x[j],x[j],sum);
    }
    const float inv = op.inverse(block_reduce(sum,partial));
    const unsigned wi = op.w.cols == op.width ? tid : h*op.width+tid;
#pragma unroll
    for (unsigned j = 0; j < Stripes; ++j)
        __stcs(op.y+offset+128*j+tid,(x[j]*inv)*op.w.gain(wi+128*j));
}

__global__ void norm_wide_prefill_kernel(const __grid_constant__ Norm op) {
    __shared__ float partial[4];
    norm_stripes<20>(op,blockIdx.y*op.stride+blockIdx.x*2560,blockIdx.x,partial);
}

__global__ void norm_kernel(unsigned rows,unsigned heads,const __grid_constant__ Norm op) {
    __shared__ float partial[4];
    const unsigned r = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    if (r >= rows || h >= heads) return;
    const unsigned offset = r*op.stride+h*op.width;
    if (rows > 32 && !op.z) {
        if (op.width == 128) return norm_stripes<1>(op,offset,h,partial);
        if (op.width == 256) return norm_stripes<2>(op,offset,h,partial);
    }
    float sum = 0;
    for (unsigned i = tid; i < op.width; i += 128) {
        const float x = op.x[offset+i];
        sum = ::fmaf(x,x,sum);
    }
    const float inv = op.inverse(block_reduce(sum,partial));
    for (unsigned i = tid; i < op.width; i += 128) op.store(offset,h,i,inv);
}
#endif

bool run_norm(void* stream,unsigned rows,unsigned heads,Norm op) {
#ifdef __CUDACC__
    if (rows > 32 && op.width == 2560 && !op.z)
        norm_wide_prefill_kernel<<<dim3(heads,rows),128,0,static_cast<cudaStream_t>(stream)>>>(op);
    else norm_kernel<<<dim3(heads,rows),128,0,static_cast<cudaStream_t>(stream)>>>(rows,heads,op);
    return cudaGetLastError() == cudaSuccess;
#else
    return run(stream,rows,heads,op);
#endif
}

#ifdef __CUDACC__
__device__ __forceinline__ float4 weight4(const Tensor& w,unsigned i) {
    if (w.type == Dtype::F32 && !(uintptr_t(w.raw)&15u))
        return reinterpret_cast<const float4*>(w.raw)[i/4];
    if (w.type == Dtype::Bf16 && !(uintptr_t(w.raw)&7u)) {
        const uint2 v = reinterpret_cast<const uint2*>(w.raw)[i/4];
        return {quant::from_bf16(uint16_t(v.x)),quant::from_bf16(uint16_t(v.x>>16)),
                quant::from_bf16(uint16_t(v.y)),quant::from_bf16(uint16_t(v.y>>16))};
    }
    return {w.value(i),w.value(i+1),w.value(i+2),w.value(i+3)};
}

// Bit-exact 128-lane RMSNorm squared sum in 1 warp (32 lanes x float4).
// Matches norm_kernel<<<..., 128>>> lane-by-lane FMA + XOR reduction order with 0 SMEM.
__device__ __forceinline__ float gdn_norm128_sum_exact(float4 x) {
    float s0 = ::fmaf(x.x,x.x,0.f);
    float s1 = ::fmaf(x.y,x.y,0.f);
    float s2 = ::fmaf(x.z,x.z,0.f);
    float s3 = ::fmaf(x.w,x.w,0.f);
#pragma unroll
    for (unsigned d = 4u; d; d >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu,s0,d);
        s1 += __shfl_xor_sync(0xffffffffu,s1,d);
        s2 += __shfl_xor_sync(0xffffffffu,s2,d);
        s3 += __shfl_xor_sync(0xffffffffu,s3,d);
    }
    float p = (s0+s2)+(s1+s3);
    p += __shfl_xor_sync(0xffffffffu,p,16u);
    p += __shfl_xor_sync(0xffffffffu,p,8u);
    return p;
}

__device__ __forceinline__ float4 gdn_rht_add4(float4 a,float4 b) {
    return {__fadd_rn(a.x,b.x),__fadd_rn(a.y,b.y),__fadd_rn(a.z,b.z),__fadd_rn(a.w,b.w)};
}
__device__ __forceinline__ float4 gdn_rht_sub4(float4 a,float4 b) {
    return {__fsub_rn(a.x,b.x),__fsub_rn(a.y,b.y),__fsub_rn(a.z,b.z),__fsub_rn(a.w,b.w)};
}
__device__ __forceinline__ float gdn_rht_amax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
}
__device__ __forceinline__ float4 gdn_rht_signs4(float4 v,const uint8_t* signs,unsigned q) {
    const uint32_t nib = (signs[q >> 1] >> ((q & 1u) * 4u)) & 0xfu;
    v.x = quant::as_float(quant::bits(v.x) ^ ((nib & 1u) << 31));
    v.y = quant::as_float(quant::bits(v.y) ^ (((nib >> 1) & 1u) << 31));
    v.z = quant::as_float(quant::bits(v.z) ^ (((nib >> 2) & 1u) << 31));
    v.w = quant::as_float(quant::bits(v.w) ^ (((nib >> 3) & 1u) << 31));
    return v;
}
// Reduce the same tree as gdn_norm128_sum_exact, distributing components
// across the lanes that would otherwise hold duplicate partial sums.
// XOR 4 leaves even/odd components in the low/high lanes, then XOR 2
// selects x/y versus z/w. Recombine those bits after the XOR 1 stage.
__device__ __forceinline__ float gdn_norm128_distributed(float4 x) {
    auto split = [](float a,float b,unsigned d) {
        const bool high = (threadIdx.x & d) != 0;
        const float peer = __shfl_xor_sync(0xffffffffu,high ? a : b,d);
        return __fadd_rn(high ? b : a,peer);
    };
    const float xy = split(x.x*x.x,x.y*x.y,4u);
    const float zw = split(x.z*x.z,x.w*x.w,4u);
    float p = split(xy,zw,2u);
    p += __shfl_xor_sync(0xffffffffu,p,1u);
    p += __shfl_xor_sync(0xffffffffu,p,2u);
    p += __shfl_xor_sync(0xffffffffu,p,4u);
    p += __shfl_xor_sync(0xffffffffu,p,16u);
    p += __shfl_xor_sync(0xffffffffu,p,8u);
    return p;
}
template<bool SignedFma>
__device__ __forceinline__ float4 gdn_warp_hadamard_128(float4 v) {
    {
        const float x0 = __fadd_rn(v.x,v.y), x1 = __fsub_rn(v.x,v.y);
        const float x2 = __fadd_rn(v.z,v.w), x3 = __fsub_rn(v.z,v.w);
        v = {x0,x1,x2,x3};
    }
    {
        const float x0 = __fadd_rn(v.x,v.z), x2 = __fsub_rn(v.x,v.z);
        const float x1 = __fadd_rn(v.y,v.w), x3 = __fsub_rn(v.y,v.w);
        v = {x0,x1,x2,x3};
    }
    // Read lane ID per transform so ptxas need not keep five signs live
    // across the other heads' normalization and gain loads.
    unsigned lane = threadIdx.x & 31u;
    if constexpr (SignedFma) asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
#pragma unroll
    for (unsigned d = 1u; d < 32u; d *= 2u) {
        const bool hi = (lane & d) != 0;
        const float bx = __shfl_xor_sync(0xffffffffu,v.x,d);
        const float by = __shfl_xor_sync(0xffffffffu,v.y,d);
        const float bz = __shfl_xor_sync(0xffffffffu,v.z,d);
        const float bw = __shfl_xor_sync(0xffffffffu,v.w,d);
        if constexpr (SignedFma) {
            // Multiplication by +/-1 is exact even for subnormals.
            const float sign = hi ? -1.f : 1.f;
            v.x = __fmaf_rn(sign,v.x,bx);
            v.y = __fmaf_rn(sign,v.y,by);
            v.z = __fmaf_rn(sign,v.z,bz);
            v.w = __fmaf_rn(sign,v.w,bw);
        } else {
            // General per-head gain decoding needs the extra register.
            v.x = hi ? __fsub_rn(bx,v.x) : __fadd_rn(v.x,bx);
            v.y = hi ? __fsub_rn(by,v.y) : __fadd_rn(v.y,by);
            v.z = hi ? __fsub_rn(bz,v.z) : __fadd_rn(v.z,bz);
            v.w = hi ? __fsub_rn(bw,v.w) : __fadd_rn(v.w,bw);
        }
    }
    return v;
}
__device__ __forceinline__ uint32_t gdn_pack_quant4(float4 v,float amax,int& sum) {
    const int q0 = fitq10::sm80::quantize_rne(v.x,amax);
    const int q1 = fitq10::sm80::quantize_rne(v.y,amax);
    const int q2 = fitq10::sm80::quantize_rne(v.z,amax);
    const int q3 = fitq10::sm80::quantize_rne(v.w,amax);
    sum += q0+q1+q2+q3;
    return uint32_t(uint8_t(int8_t(q0))) |
           (uint32_t(uint8_t(int8_t(q1))) << 8) |
           (uint32_t(uint8_t(int8_t(q2))) << 16) |
           (uint32_t(uint8_t(int8_t(q3))) << 24);
}

// Three independent 2048-point transforms share a row scale. Only the
// final max and sum require the whole CTA. Give each eight-warp group a
// separate barrier (1..3, reserving 0 for __syncthreads) and use distinct
// exchange buffers so a fast warp cannot overwrite its partner's input.
template<unsigned D>
__device__ __forceinline__ void gdn_exchange(float4& lo,float4& hi,float4* stage) {
    const unsigned tid = threadIdx.x;
    const bool upper = (tid & (32u*D)) != 0;
    stage[tid] = upper ? lo : hi;
    // Immediate barrier IDs avoid reserving all 16 barriers per CTA.
    if (tid < 256) asm volatile("bar.sync 1, 256;" ::: "memory");
    else if (tid < 512) asm volatile("bar.sync 2, 256;" ::: "memory");
    else asm volatile("bar.sync 3, 256;" ::: "memory");
    const float4 peer = stage[tid ^ (32u*D)];
    const float4 a = upper ? peer : lo, b = upper ? hi : peer;
    lo = gdn_rht_add4(a,b);
    hi = gdn_rht_sub4(a,b);
}

#if HDLAB_FAST_FMAD
static bool gdn_decode_fuse() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_GDN_DECODE_FUSE");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

static bool decode_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_DECODE_FAST");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}
#endif

static bool tiny_decode_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_TINY_DECODE_FAST");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

#ifndef HDLAB_GDN_PREP_FAST
#define HDLAB_GDN_PREP_FAST 1
#endif
// Fused GDN gated RMSNorm (48 heads x 128) + RHT (rot_in=2048, K=6144) + INT8 quantize
// + Split-K counter clear. Eliminates norm_kernel launch and 24 KiB/tok s.recur roundtrip.
// The model shares 128 gains across all heads. Specialize that case
// to keep the general per-head dtype decoder out of the four-head loop.
#if HDLAB_FAST_FMAD
template<bool Decode,bool SharedGain = false,bool Compact = false>
#else
template<bool Decode,bool SharedGain = false>
#endif
__global__ __launch_bounds__(Decode ? 768 : 384,hdlab::sm90_relax_blocks(Decode ? 2 : 4))
void gdn_norm_rht2048_kernel(const float* recur,const float* gate_z,
                             const __grid_constant__ Tensor gdn_norm,
                             const __grid_constant__ fitq10::Sm80Weight w,
                             fitq10::sm80::RhtRows out,uint32_t* counters,uint64_t count) {
#if !HDLAB_FAST_FMAD
    constexpr bool Compact = false;
#endif
    constexpr unsigned heads = Decode ? 2u : 4u;
    __shared__ float maxima[48 / heads];
    __shared__ int sums[48 / heads];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row = blockIdx.x;
    if (!row && count)
        for (uint64_t i = tid; i < count; i += 32u * (48 / heads)) counters[i] = 0;
    const auto* r4 = reinterpret_cast<const float4*>(recur + size_t(row) * 6144u);
    const auto* z4 = reinterpret_cast<const float4*>(gate_z + size_t(row) * 6144u);
    const uint8_t* signs = w.data + w.in_offset();
    const bool shared_gain = SharedGain || gdn_norm.cols == 128u;
    float sg0 = 1.f, sg1 = 1.f, sg2 = 1.f, sg3 = 1.f;
    if (shared_gain && gdn_norm.raw) {
        const float4 g = weight4(gdn_norm,lane << 2);
        sg0 = g.x; sg1 = g.y; sg2 = g.z; sg3 = g.w;
    }
    const unsigned base4 = warp * heads * 32u;
    auto norm_head = [&](unsigned s) -> float4 {
        const unsigned q = base4 + s * 32u + lane;
        float4 x;
        if constexpr (Compact) {
            const uint2 v = __ldcs(reinterpret_cast<const uint2*>(recur)+size_t(row)*1536+q);
            x = {quant::from_bf16(uint16_t(v.x)),quant::from_bf16(uint16_t(v.x>>16)),
                 quant::from_bf16(uint16_t(v.y)),quant::from_bf16(uint16_t(v.y>>16))};
        } else x = Decode || (!SharedGain && gridDim.x <= 32) ? __ldg(r4 + q) : __ldcs(r4 + q);
        const float4 z = Decode || (!SharedGain && gridDim.x <= 32) ? __ldg(z4 + q) : __ldcs(z4 + q);
        const float ss = Decode || SharedGain ? gdn_norm128_distributed(x) : gdn_norm128_sum_exact(x);
        const float inv = 1.f / ::sqrtf(ss / 128.f + 1.e-6f);
        float g0 = sg0, g1 = sg1, g2 = sg2, g3 = sg3;
        if (!shared_gain && gdn_norm.raw) {
            const unsigned wi = ((warp * heads + s) << 7) + (lane << 2);
            if constexpr (Decode) {
                const float4 g = weight4(gdn_norm,wi);
                g0 = g.x; g1 = g.y; g2 = g.z; g3 = g.w;
            } else {
                // Four heads per warp leave less register space for vector loads.
                g0 = gdn_norm.value(wi);
                g1 = gdn_norm.value(wi + 1u);
                g2 = gdn_norm.value(wi + 2u);
                g3 = gdn_norm.value(wi + 3u);
            }
        }
        float4 v{
            (x.x * inv) * g0 * sigmoid(z.x),
            (x.y * inv) * g1 * sigmoid(z.y),
            (x.z * inv) * g2 * sigmoid(z.z),
            (x.w * inv) * g3 * sigmoid(z.w)
        };
        return gdn_warp_hadamard_128<Decode || SharedGain>(gdn_rht_signs4(v,signs,q));
    };
    if constexpr (Decode) {
        // Two heads per warp. Three exchanges complete each 16-head
        // transform, leaving the final high bit in the register index.
        __shared__ float4 exchange[3][768];
        const float4 a = norm_head(0), b = norm_head(1);
        float4 lo = gdn_rht_add4(a,b), hi = gdn_rht_sub4(a,b);
        gdn_exchange<1>(lo,hi,exchange[0]);
        gdn_exchange<2>(lo,hi,exchange[1]);
        gdn_exchange<4>(lo,hi,exchange[2]);
        const float m = fitq10::sm80::rht_decode_max(
            fmaxf(gdn_rht_amax4(lo),gdn_rht_amax4(hi)),maxima,24);
        auto* dst = reinterpret_cast<uint32_t*>(out.xq + size_t(row) * out.stride);
        const unsigned base = (warp >> 3) * 512u + (tid & 255u);
        int sum = 0;
        dst[base] = gdn_pack_quant4(lo,m,sum);
        dst[base + 256] = gdn_pack_quant4(hi,m,sum);
        sum = __reduce_add_sync(0xffffffffu,sum);
        if (!lane) sums[warp] = sum;
        __syncthreads();
        if (!warp) {
            sum = __reduce_add_sync(0xffffffffu,lane < 24u ? sums[lane] : 0);
            if (!lane) {
                out.xsum[row] = sum;
                out.xamax[row] = m;
            }
        }
        return;
    }
    __shared__ float4 tr[3][4][4][32];
    float4 v0 = norm_head(0u), v1 = norm_head(1u), v2 = norm_head(2u), v3 = norm_head(3u);
    {
        const float4 t0 = gdn_rht_add4(v0,v1), t1 = gdn_rht_sub4(v0,v1);
        const float4 t2 = gdn_rht_add4(v2,v3), t3 = gdn_rht_sub4(v2,v3);
        v0 = gdn_rht_add4(t0,t2); v2 = gdn_rht_sub4(t0,t2);
        v1 = gdn_rht_add4(t1,t3); v3 = gdn_rht_sub4(t1,t3);
    }
    const unsigned grp = warp >> 2, sub = warp & 3u;
    tr[grp][sub][0][lane] = v0;
    tr[grp][sub][1][lane] = v1;
    tr[grp][sub][2][lane] = v2;
    tr[grp][sub][3][lane] = v3;
    __syncthreads();
    float4 a0 = tr[grp][0][sub][lane];
    float4 a1 = tr[grp][1][sub][lane];
    float4 a2 = tr[grp][2][sub][lane];
    float4 a3 = tr[grp][3][sub][lane];
    {
        const float4 t0 = gdn_rht_add4(a0,a1), t1 = gdn_rht_sub4(a0,a1);
        const float4 t2 = gdn_rht_add4(a2,a3), t3 = gdn_rht_sub4(a2,a3);
        a0 = gdn_rht_add4(t0,t2); a2 = gdn_rht_sub4(t0,t2);
        a1 = gdn_rht_add4(t1,t3); a3 = gdn_rht_sub4(t1,t3);
    }
    float m = fmaxf(fmaxf(gdn_rht_amax4(a0),gdn_rht_amax4(a1)),
                    fmaxf(gdn_rht_amax4(a2),gdn_rht_amax4(a3)));
    // Absolute maxima are nonnegative. Ignore NaNs just as fmaxf does.
    m = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(m,0.f))));
    if (!lane) maxima[warp] = m;
    __syncthreads();
    m = lane < 12u ? maxima[lane] : 0.f;
    m = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(m)));
    int sum = 0;
    auto* dst4 = reinterpret_cast<uint32_t*>(out.xq + size_t(row) * out.stride);
    const unsigned dst_base = grp * 512u + sub * 32u + lane;
    // Share the exact division/rounding sequence across four output
    // vectors without a dynamically indexed local array.
    #pragma unroll 1
    for (unsigned j = 0; j < 4; ++j) {
#if HDLAB_FAST_FMAD && HDLAB_GDN_PREP_FAST
        if constexpr (SharedGain) {
            // Sum the signed bytes after packing. Keep the same RNE divisions.
            int unused = 0;
            const unsigned word = gdn_pack_quant4(a0,m,unused);
            sum = __dp4a(int(word),0x01010101,sum);
            __stcs(dst4+dst_base+j*128u,word);
        } else
#endif
        __stcs(dst4+dst_base+j*128u,gdn_pack_quant4(a0,m,sum));
        a0 = a1;
        a1 = a2;
        a2 = a3;
    }
    sum = __reduce_add_sync(0xffffffffu,sum);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (tid < 32u) {
        sum = __reduce_add_sync(0xffffffffu,lane < 12u ? sums[lane] : 0);
        if (!tid) {
            out.xsum[row] = sum;
            out.xamax[row] = m;
        }
    }
}

#if HDLAB_FAST_FMAD
__device__ __forceinline__ float4 dense_bf16_load(const float* data,size_t i) {
    const uint2 v = __ldcs(reinterpret_cast<const uint2*>(data)+i);
    return {quant::from_bf16(uint16_t(v.x)),quant::from_bf16(uint16_t(v.x>>16)),
            quant::from_bf16(uint16_t(v.y)),quant::from_bf16(uint16_t(v.y>>16))};
}

static bool gdn_rht_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_GDN_RHT_FAST");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

__device__ __forceinline__ float gdn_sigmoid_fast(float x) {
    float ex, r;
    float t = -x * 1.4426950408889634f;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(t));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + ex));
    return r;
}
__device__ __forceinline__ float gdn_rsqrt_fast(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float gdn_norm128_fast(float4 x) {
    float p = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    p += __shfl_xor_sync(0xffffffffu, p, 1u);
    p += __shfl_xor_sync(0xffffffffu, p, 2u);
    p += __shfl_xor_sync(0xffffffffu, p, 4u);
    p += __shfl_xor_sync(0xffffffffu, p, 8u);
    p += __shfl_xor_sync(0xffffffffu, p, 16u);
    return p;
}
__device__ __forceinline__ uint32_t gdn_pack_quant4_mul(float4 v, float inv_m) {
    auto q = [&](float a) -> uint32_t {
        int iv = __float2int_rn(a * inv_m);
        return uint32_t(int8_t(iv)) & 0xffu;
    };
    return q(v.x) | (q(v.y) << 8) | (q(v.z) << 16) | (q(v.w) << 24);
}

// Each head is one complete rotation. Only the row statistics cross warps.
// Match norm_kernel and FITQ's division-based RNE, including at half steps.
template<bool Decode,bool SharedGain = false,bool Compact = false,bool PackedZ = false,bool WriteRecur = false>
__global__ __launch_bounds__(Decode ? 768 : 384,Decode ? 2 : 3)
void gdn_norm_rht128_fast_kernel(float* recur,const float* gate_z,
                                 const __grid_constant__ Tensor gain,
                                 const __grid_constant__ fitq10::Sm80Weight w,
                                 fitq10::sm80::RhtRows out,uint32_t* counters,uint64_t count) {
    static_assert(!WriteRecur || !Compact);
    constexpr unsigned heads = Decode ? 2u : 4u, warps = 48 / heads;
    __shared__ float maxima[warps];
    __shared__ int sums[warps];
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, row = blockIdx.x;
    if (!row && count)
        for (uint64_t i = tid; i < count; i += warps*32u) counters[i] = 0;
    const auto* signs = w.data + w.in_offset();
    const bool shared = SharedGain || gain.cols == 128u;
    float4 g = {1.f,1.f,1.f,1.f};
    if (shared && gain.raw) g = weight4(gain,lane*4);
    float4 values[heads];
    float peak = 0.f;
#pragma unroll
    for (unsigned j = 0; j < heads; ++j) {
        const unsigned q = tid + j*warps*32u;
        const size_t i = size_t(row)*(G/4) + q;
        auto* r = reinterpret_cast<float4*>(recur) + i;
        const float4 x = Compact ? dense_bf16_load(recur,i) : *r;
        const float4 z = PackedZ ? dense_bf16_load(gate_z,i) : reinterpret_cast<const float4*>(gate_z)[i];
        const float inv = 1.f / ::sqrtf(gdn_norm128_distributed(x) / 128.f + 1.e-6f);
        if (!shared && gain.raw) g = weight4(gain,q*4);
        const float4 v{(x.x*inv)*g.x*sigmoid(z.x),(x.y*inv)*g.y*sigmoid(z.y),
                       (x.z*inv)*g.z*sigmoid(z.z),(x.w*inv)*g.w*sigmoid(z.w)};
        // One owner per FP32 vector. Out LoRA consumes the pre-sign, unrotated gate product.
        if constexpr (WriteRecur) *r = v;
        values[j] = gdn_warp_hadamard_128<false>(gdn_rht_signs4(v,signs,q));
        peak = fmaxf(peak,gdn_rht_amax4(values[j]));
    }
    const float m = fitq10::sm80::rht_decode_max(peak,maxima,warps);
    auto* dst = reinterpret_cast<uint32_t*>(out.xq + size_t(row)*out.stride);
    int sum = 0;
#pragma unroll
    for (unsigned j = 0; j < heads; ++j)
        dst[tid + j*warps*32u] = gdn_pack_quant4(values[j],m,sum);
    sum = __reduce_add_sync(0xffffffffu,sum);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = __reduce_add_sync(0xffffffffu,lane < warps ? sums[lane] : 0);
        if (!lane) {
            out.xsum[row] = sum;
            out.xamax[row] = m;
        }
    }
}

template<bool Decode,bool SharedGain = false,bool Compact = false,bool PackedZ = false>
__global__ __launch_bounds__(Decode ? 768 : 384,Decode ? 2 : 3)
void gdn_norm_rht2048_fast_kernel(const float* recur,const float* gate_z,
                             const __grid_constant__ Tensor gdn_norm,
                             const __grid_constant__ fitq10::Sm80Weight w,
                             fitq10::sm80::RhtRows out,uint32_t* counters,uint64_t count) {
    constexpr unsigned heads = Decode ? 2u : 4u;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row = blockIdx.x;
    if (!row && count)
        for (uint64_t i = tid; i < count; i += 32u * (48 / heads)) counters[i] = 0;
    const auto* r4 = reinterpret_cast<const float4*>(recur + size_t(row) * G);
    const auto* z4 = reinterpret_cast<const float4*>(gate_z + size_t(row) * G);
    const uint8_t* signs = w.data + w.in_offset();
    const bool shared_gain = SharedGain || gdn_norm.cols == 128u;
    float sg0 = 1.f, sg1 = 1.f, sg2 = 1.f, sg3 = 1.f;
    if (shared_gain && gdn_norm.raw) {
        const float4 g = weight4(gdn_norm,lane << 2);
        sg0 = g.x; sg1 = g.y; sg2 = g.z; sg3 = g.w;
    }
    const unsigned base4 = warp * heads * 32u;
    auto norm_head = [&](unsigned s) -> float4 {
        const unsigned q = base4 + s * 32u + lane;
        float4 x;
        if constexpr (Compact) {
            const uint2 v = __ldcs(reinterpret_cast<const uint2*>(recur)+size_t(row)*(G/4)+q);
            x = {quant::from_bf16(uint16_t(v.x)),quant::from_bf16(uint16_t(v.x>>16)),
                 quant::from_bf16(uint16_t(v.y)),quant::from_bf16(uint16_t(v.y>>16))};
        } else x = Decode ? __ldg(r4 + q) : __ldcs(r4 + q);
        const float4 z = PackedZ ? dense_bf16_load(gate_z,size_t(row)*(G/4)+q) :
                         Decode ? __ldg(z4 + q) : __ldcs(z4 + q);
        const float ss = gdn_norm128_fast(x);
        const float inv = gdn_rsqrt_fast(ss * (1.f / 128.f) + 1.e-6f);
        float g0 = sg0, g1 = sg1, g2 = sg2, g3 = sg3;
        if (!shared_gain && gdn_norm.raw) {
            const unsigned wi = ((warp * heads + s) << 7) + (lane << 2);
            if constexpr (Decode) {
                const float4 g = weight4(gdn_norm,wi);
                g0 = g.x; g1 = g.y; g2 = g.z; g3 = g.w;
            } else {
                // Four heads per warp leave less register space for vector loads.
                g0 = gdn_norm.value(wi);
                g1 = gdn_norm.value(wi + 1u);
                g2 = gdn_norm.value(wi + 2u);
                g3 = gdn_norm.value(wi + 3u);
            }
        }
        float4 v{
            (x.x * inv) * g0 * gdn_sigmoid_fast(z.x),
            (x.y * inv) * g1 * gdn_sigmoid_fast(z.y),
            (x.z * inv) * g2 * gdn_sigmoid_fast(z.z),
            (x.w * inv) * g3 * gdn_sigmoid_fast(z.w)
        };
        return gdn_warp_hadamard_128<true>(gdn_rht_signs4(v,signs,q));
    };
    if constexpr (Decode) {
        __shared__ float maxima[24];
        __shared__ int sums[24];
        // Two heads per warp. Three exchanges complete each 16-head
        // transform, leaving the final high bit in the register index.
        __shared__ float4 exchange[3][768];
        const float4 a = norm_head(0), b = norm_head(1);
        float4 lo = gdn_rht_add4(a,b), hi = gdn_rht_sub4(a,b);
        gdn_exchange<1>(lo,hi,exchange[0]);
        gdn_exchange<2>(lo,hi,exchange[1]);
        gdn_exchange<4>(lo,hi,exchange[2]);
        const float m = fitq10::sm80::rht_decode_max(
            fmaxf(gdn_rht_amax4(lo),gdn_rht_amax4(hi)),maxima,24);
        auto* dst = reinterpret_cast<uint32_t*>(out.xq + size_t(row) * out.stride);
        const unsigned base = (warp >> 3) * 512u + (tid & 255u);
        const float inv_m = m > 0.f ? 127.f / m : 0.f;
        const uint32_t low = gdn_pack_quant4_mul(lo,inv_m);
        const uint32_t high = gdn_pack_quant4_mul(hi,inv_m);
        dst[base] = low;
        dst[base + 256] = high;
        int sum = __dp4a(int(low),0x01010101,0);
        sum = __dp4a(int(high),0x01010101,sum);
        sum = __reduce_add_sync(0xffffffffu,sum);
        if (!lane) sums[warp] = sum;
        __syncthreads();
        if (!warp) {
            sum = __reduce_add_sync(0xffffffffu,lane < 24u ? sums[lane] : 0);
            if (!lane) {
                out.xsum[row] = sum;
                out.xamax[row] = m;
            }
        }
        return;
    }
    __shared__ union {
        float4 tr[3][4][4][32];
        struct { float maxima[12]; int sums[12]; } red;
    } sm;
    float4 v0 = norm_head(0u), v1 = norm_head(1u), v2 = norm_head(2u), v3 = norm_head(3u);
    {
        const float4 t0 = gdn_rht_add4(v0,v1), t1 = gdn_rht_sub4(v0,v1);
        const float4 t2 = gdn_rht_add4(v2,v3), t3 = gdn_rht_sub4(v2,v3);
        v0 = gdn_rht_add4(t0,t2); v2 = gdn_rht_sub4(t0,t2);
        v1 = gdn_rht_add4(t1,t3); v3 = gdn_rht_sub4(t1,t3);
    }
    const unsigned grp = warp >> 2, sub = warp & 3u;
    sm.tr[grp][sub][0][lane] = v0;
    sm.tr[grp][sub][1][lane] = v1;
    sm.tr[grp][sub][2][lane] = v2;
    sm.tr[grp][sub][3][lane] = v3;
    __syncthreads();
    float4 a0 = sm.tr[grp][0][sub][lane];
    float4 a1 = sm.tr[grp][1][sub][lane];
    float4 a2 = sm.tr[grp][2][sub][lane];
    float4 a3 = sm.tr[grp][3][sub][lane];
    {
        const float4 t0 = gdn_rht_add4(a0,a1), t1 = gdn_rht_sub4(a0,a1);
        const float4 t2 = gdn_rht_add4(a2,a3), t3 = gdn_rht_sub4(a2,a3);
        a0 = gdn_rht_add4(t0,t2); a2 = gdn_rht_sub4(t0,t2);
        a1 = gdn_rht_add4(t1,t3); a3 = gdn_rht_sub4(t1,t3);
    }
    float m = fmaxf(fmaxf(gdn_rht_amax4(a0),gdn_rht_amax4(a1)),
                    fmaxf(gdn_rht_amax4(a2),gdn_rht_amax4(a3)));
    // Absolute maxima are nonnegative. Ignore NaNs just as fmaxf does.
    m = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fmaxf(m,0.f))));
    // Finish all transpose reads before reusing the storage for reductions.
    __syncthreads();
    if (!lane) sm.red.maxima[warp] = m;
    __syncthreads();
    m = lane < 12u ? sm.red.maxima[lane] : 0.f;
    m = __uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(m)));
    int sum = 0;
    auto* dst4 = reinterpret_cast<uint32_t*>(out.xq + size_t(row) * out.stride);
    const unsigned dst_base = grp * 512u + sub * 32u + lane;
    const float inv_m = m > 0.f ? 127.f / m : 0.f;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const uint32_t word = gdn_pack_quant4_mul(a0,inv_m);
        sum = __dp4a(int(word),0x01010101,sum);
        __stcs(dst4+dst_base+j*128u,word);
        a0 = a1;
        a1 = a2;
        a2 = a3;
    }
    sum = __reduce_add_sync(0xffffffffu,sum);
    if (!lane) sm.red.sums[warp] = sum;
    __syncthreads();
    if (tid < 32u) {
        sum = __reduce_add_sync(0xffffffffu,lane < 12u ? sm.red.sums[lane] : 0);
        if (!tid) {
            out.xsum[row] = sum;
            out.xamax[row] = m;
        }
    }
}
#endif
#endif

struct Activate {
    float* x;
    const float* up;
    unsigned width;
    float scale;
#ifdef __CUDACC__
    HDLAB_HD bool vectorized() const {
        return !(width%4) && !((uintptr_t(x)|uintptr_t(up))&15u);
    }
    __device__ void apply4(unsigned r,unsigned j) const {
        const unsigned i = (r*width+j)/4;
        auto* dst = reinterpret_cast<float4*>(x)+i;
        const float4 v = __ldcs(dst);
        const float4 u = up ? __ldcs(reinterpret_cast<const float4*>(up)+i) : make_float4(1,1,1,1);
        auto act = [&](float a,float b) {
            a *= scale;
            return a*sigmoid(a)*b;
        };
        __stcs(dst,make_float4(act(v.x,u.x),act(v.y,u.y),act(v.z,u.z),act(v.w,u.w)));
    }
#endif
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        j += r*width;
        float a = x[j]*scale;
        x[j] = a*sigmoid(a)*(up ? up[j] : 1.f);
    }
};
struct Mix {
    float *norm,*mix,*x;
    HDLAB_HD float value(unsigned r,unsigned j) const {
        float sum = 0;
        for (unsigned h = 0; h < 4; ++h) {
            unsigned k = r*H4+h*hidden+j;
            sum += norm[k]*sigmoid(mix[k]);
        }
        return .25f*sum;
    }
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        x[r*hidden+j] = value(r,j);
    }
};
struct Inject {
    HcStorage hyper;
    float *inject,*block;
    float *shared{}, *scale{};
    HDLAB_HD float value(unsigned r,unsigned j) const {
        const unsigned k = r*hidden+j%hidden;
        const float y = block[k]+(shared ? sigmoid(scale[r])*shared[k] : 0.f);
        if (!hyper.bf16)
            return hyper.data[r*H4+j] += 2.f*sigmoid(.25f*inject[r*4+j/hidden])*y;
        const float x = hyper.load(r*H4+j)+2.f*sigmoid(.25f*inject[r*4+j/hidden])*y;
        hyper.store(r*H4+j,x);
        return x;
    }
    HDLAB_HD void operator()(unsigned r,unsigned j) const { value(r,j); }
};
#ifdef __CUDACC__
// One CTA per stream, matching the 128-lane reduction in norm_kernel.
// Inject publishes the residual as well. Mix never materializes raw x.
template<class Producer>
__global__ void hc_norm_kernel(const __grid_constant__ Producer op,float* out,
                               const __grid_constant__ Tensor w) {
    __shared__ float values[hidden], partial[4];
    const unsigned h = blockIdx.x, r = blockIdx.y;
    float sum = 0;
    for (unsigned j = threadIdx.x; j < hidden; j += 128) {
        const float x = op.value(r,h*hidden+j);
        values[j] = x;
        sum = ::fmaf(x,x,sum);
    }
    const float inv = 1.f/::sqrtf(block_reduce(sum,partial)/hidden+1.e-6f);
    for (unsigned j = threadIdx.x; j < hidden; j += 128) {
        const unsigned wi = w.cols == hidden ? j : h*hidden+j;
        out[(r*gridDim.x+h)*hidden+j] = values[j]*inv*w.gain(wi);
    }
}

// Give small batches more warps for the producer and gain passes while
// retaining norm_kernel's exact 128-lane FMA and XOR reduction order.
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
__device__ __forceinline__ uint2 hc_pack4(float4 v) {
    uint2 bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits.x) : "f"(v.y),"f"(v.x));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits.y) : "f"(v.w),"f"(v.z));
    return bits;
}
__device__ __forceinline__ void hc_decode_quant(float* out,uint2 bits);
template<class Producer,bool Bf16Out = false,bool Quantize = false>
__global__ __launch_bounds__(Quantize ? 640 : 512)
#else
template<class Producer>
__global__ __launch_bounds__(512)
#endif
void hc_norm_small_kernel(
        const __grid_constant__ Producer op,float* out,const __grid_constant__ Tensor w) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    constexpr unsigned Threads=Quantize ? 640 : 512;
#else
    constexpr unsigned Threads=512;
#endif
    __shared__ float values[hidden], partial[4];
    const unsigned h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    for (unsigned j = tid; j < hidden; j += Threads)
        values[j] = op.value(r,h*hidden+j);
    __syncthreads();
    if (tid < 128) {
        float sum = 0;
        for (unsigned j = tid; j < hidden; j += 128)
            sum = ::fmaf(values[j],values[j],sum);
        sum = warp_reduce(sum);
        if (!(tid%32)) partial[tid/32] = sum;
    }
    __syncthreads();
    const float inv = 1.f/::sqrtf(warp_reduce<false,4>(partial[tid%4])/hidden+1.e-6f);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    if constexpr (Bf16Out) {
        for (unsigned i = tid; i < hidden/4; i += Threads) {
            const unsigned j = i*4, wi = w.cols == hidden ? j : h*hidden+j;
            const uint2 bits = hc_pack4({
                values[j]*inv*w.gain(wi),values[j+1]*inv*w.gain(wi+1),
                values[j+2]*inv*w.gain(wi+2),values[j+3]*inv*w.gain(wi+3)});
            reinterpret_cast<uint2*>(out)[(r*4+h)*(hidden/4)+i] = bits;
            if constexpr (Quantize) hc_decode_quant(out,bits);
        }
    } else
#endif
    for (unsigned j = tid; j < hidden; j += Threads) {
        const unsigned wi = w.cols == hidden ? j : h*hidden+j;
        out[(r*gridDim.x+h)*hidden+j] = values[j]*inv*w.gain(wi);
    }
}

struct HcInput {
    HcStorage x;
    unsigned stride;
    __device__ float value(unsigned r,unsigned j) const { return x.load(r*stride+j); }
};

constexpr unsigned hc_splits = 16, hc_tiles = hc_rank/16;

// Swizzle 16-byte chunks so the eight MMA row groups use distinct banks.
__device__ __forceinline__ unsigned hc_pair(unsigned row,unsigned pair) {
    return pair^((row&7)*4);
}

__device__ __forceinline__ uint64_t hc_l2_evict_first() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

// CUDA 13.1 ptxas can encode an invalid LDGSTS descriptor on sm_120.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
__device__ __forceinline__ uint64_t hc_copy_policy() { return 0; }

__device__ __forceinline__ void hc_copy16_evict(void* dst, const void* src, uint64_t) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}
#else
__device__ __forceinline__ uint64_t hc_copy_policy() { return hc_l2_evict_first(); }

__device__ __forceinline__ void hc_copy16_evict(void* dst, const void* src, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src), "l"(policy) : "memory");
}
#endif

// A split owns ten K64 steps. Keep the four K16 accumulators in the
// same order as exact_bf16_tc_kernel<16,true>. Tile zero also consumes
// its activation fragments for injection, without a second input pass.
template<unsigned N_CAP>
__global__ __launch_bounds__(8*N_CAP,N_CAP == 16 ? 5 : 4) void hc_down_inject_act(
        const uint8_t* down,const uint8_t* inject,const float* x,float* part,unsigned n) {
    constexpr unsigned width = 32*hc_rank, span = width/hc_splits;
    static_assert(span % 128 == 0);
    static_assert(N_CAP == 16 || N_CAP == 32);
    constexpr unsigned Groups = N_CAP/16, Threads = Groups*128;
    __shared__ union {
        __align__(16) uint32_t w[20][span/2];
        float2 red[Groups][4][3][16][4];
    } sm;
    static_assert(sizeof(sm) == sizeof(sm.w));
    const unsigned group = threadIdx.x/128, tid = threadIdx.x%128;
    const unsigned warp = tid/32, g = (tid%32)/4, t = tid%4;
    const unsigned tile = blockIdx.x, split = blockIdx.y;
    const unsigned base = split*span;
    const bool extra = !tile && inject;
    const auto policy = hc_copy_policy();
    // Interleave K64 stripes across groups. Both consume the same staged rows.
    #pragma unroll
    for (unsigned i = 0; i < span/64/Groups; ++i) {
        const unsigned r = tid/8, k = (i*Groups+group)*64+(tid%8)*8;
        hc_copy16_evict(&sm.w[r][hc_pair(r,k/2)],down+2*((tile*16+r)*width+base+k),policy);
    }
    if (extra) {
        for (unsigned j = threadIdx.x; j < 4*span/8; j += Threads) {
            const unsigned r = j/(span/8), k = j%(span/8)*8;
            exact_copy16(&sm.w[16+r][hc_pair(r,k/2)],inject+2*(r*width+base+k));
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const unsigned r0 = group*16+g, r1 = r0+8;
    const auto* a = reinterpret_cast<const float2*>(x+(r0 < n ? r0 : 0)*width+base);
    const auto* b = reinterpret_cast<const float2*>(x+(r1 < n ? r1 : 0)*width+base);
    // Each stripe advances exactly 32 pairs, outside the swizzle bits.
    // Fold the lane offset into each base once. The four address octets
    // feed two adjacent K16 fragments for rows 0..7, then rows 8..15.
    const unsigned j = warp*8+t, row = tid%8+8*((tid/16)%2);
    const auto* weights = &sm.w[row][hc_pair(row,warp*8+4*((tid/8)%2))];
    const auto* inj = sm.w[16+(g&3)];
    const unsigned ij = hc_pair(g&3,j);
    float d[3][4]{};
    auto project = [&](bool single) {
        const auto* lo = a+j;
        const auto* hi = b+j;
        #pragma unroll
        for (unsigned k = 0; k < span/2; k += 32) {
            const unsigned a0 = exact_pair(lo[k]), a2 = exact_pair(lo[k+4]);
            const unsigned a1 = single ? a0 : exact_pair(hi[k]);
            const unsigned a3 = single ? a2 : exact_pair(hi[k+4]);
            if (!k) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
            }
            uint4 w;
            exact_ldmatrix_x4(w.x,w.y,w.z,w.w,weights+k);
            mma_m16n8k16_f32_bf16(d[0][0],d[0][1],d[0][2],d[0][3],a0,a1,a2,a3,w.x,w.y);
            mma_m16n8k16_f32_bf16(d[1][0],d[1][1],d[1][2],d[1][3],a0,a1,a2,a3,w.z,w.w);
            if (extra)
                mma_m16n8k16_f32_bf16(d[2][0],d[2][1],d[2][2],d[2][3],a0,a1,a2,a3,inj[k+ij],inj[k+(ij^4)]);
        }
    };
    // Only row zero is published for a single token.
    if (N_CAP == 16 && n == 1) project(true);
    else project(false);
    __syncthreads();
    auto& red = sm.red[group];
    // Keep each MMA output pair together through the ordered warp sum.
    #pragma unroll
    for (unsigned h = 0; h < 3; ++h) {
        if (h == 2 && (!extra || t >= 2)) continue;
        red[warp][h][g][t] = make_float2(d[h][0],d[h][1]);
        red[warp][h][g+8][t] = make_float2(d[h][2],d[h][3]);
    }
    __syncthreads();
    const unsigned stride = inject ? hc_rank+4 : hc_rank;
    auto* out = part+(split*n+group*16)*stride;
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        if (i && (!extra || tid >= 32)) continue;
        const unsigned r = i ? tid/2 : tid/8, h = i ? 2 : (tid/4)%2;
        const unsigned pair = i ? tid%2 : t;
        const unsigned c = i ? hc_rank+2*pair : tile*16+2*(tid%8);
        if (group*16+r < n) {
            float2 v = red[0][h][r][pair];
            #pragma unroll
            for (unsigned w = 1; w < 4; ++w) {
                const float2 u = red[w][h][r][pair];
                v.x += u.x;
                v.y += u.y;
            }
            out[r*stride+c] = v.x;
            out[r*stride+c+1] = v.y;
        }
    }
}

// Stream ordering publishes the packed partials. Contiguous lanes reduce
// adjacent outputs in split order, including the optional injection tail.
__global__ __launch_bounds__(64,16) void hc_down_finish(
        const float* part,float* low,float* injection,unsigned n,unsigned stride) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n*stride) return;
    float sum = 0.f;
    #pragma unroll
    for (unsigned sp = 0; sp < hc_splits; ++sp)
        sum += part[sp*n*stride+i];
    // The packed row has either zero or four injection columns.
    const unsigned r = stride == hc_rank ? i / hc_rank : (stride == hc_rank + 4 ? i / (hc_rank + 4) : i / stride);
    const unsigned c = i-r*stride;
    if (c >= hc_rank) injection[r*4+c-hc_rank] = sum;
    else {
        const float a = .25f*sum;
        low[r*hc_rank+c] = a*sigmoid(a);
    }
}

// Each group computes 16 tokens. Split the copies of each weight row
// between groups and share the K64 double buffer across both halves.
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
template<unsigned N,bool Pack,bool Bf16Norm = false,bool W8 = false>
#else
template<unsigned N,bool Pack,bool W8 = false>
#endif
__device__ __forceinline__ void hc_up_body(const uint8_t* up,const float* low,
        const float* normalized,float* x,unsigned n,uint16_t* packed,const uint16_t* router) {
    static_assert(N == 16 || N == 32);
    __shared__ __align__(16) uint32_t w[2][32][W8 ? 16 : 32];
    __shared__ alignas(16) union {
        uint32_t a[2][N][32];
        float gates[4][N][8];
    } sm;
    const unsigned group = threadIdx.x/128, tid = threadIdx.x%128;
    const unsigned h = tid/32, lane = tid%32, g = lane/4, t = lane%4;
    const unsigned c0 = blockIdx.x*8, r0 = group*16;
    // The first K-stage barrier also publishes all eight BF16 weights.
    __shared__ uint4 router_tile;
    if constexpr (Pack) {
        if (!threadIdx.x) router_tile = __ldg(reinterpret_cast<const uint4*>(router+c0));
    }
    const auto policy = hc_copy_policy();
    auto stage_w = [&](unsigned stage,unsigned k) {
        const unsigned row = tid/4;
        #pragma unroll
        for (unsigned i = 0; i < 32/N; ++i) {
            const unsigned j = (group+i)*32+t*8;
            if constexpr (W8) {
                if (!(j%16)) hc_copy16_evict(&w[stage][row][4*((j/16)^((row/2)%4))],
                    up+(h*hidden+c0+row%8)*hc_rank+k+j,policy);
            } else hc_copy16_evict(&w[stage][row][hc_pair(row,j/2)],
                            up+2*((h*hidden+c0+row%8)*hc_rank+k+j),policy);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage_w(0,0);
    std::conditional_t<W8,int,float> d[4][4]{};
    #pragma unroll
    for (unsigned k = 0; k < hc_rank; k += 64) {
        const unsigned stage = (k/64)&1;
        if constexpr (W8) {
            if(tid<64) {
                unsigned r=r0+tid/4;
                exact_copy16(&sm.a[stage][r][4*(t^((r/2)%4))],
                             reinterpret_cast<const uint8_t*>(low)+min(r,n-1)*hc_rank+k+16*t);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = r0+h+4*i;
            sm.a[stage][r][hc_pair(r,lane)] = r < n ?
                exact_pair(reinterpret_cast<const float2*>(low+r*hc_rank+k)[lane]) : 0;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // All consumers have retired the previous weight slot at this barrier.
        if (k+64 < hc_rank) stage_w(stage^1,k+64);
        #pragma unroll
        for (unsigned q = 0; q < (W8 ? 2 : 4); ++q) {
            uint32_t a0,a1,a2,a3,b0,b1;
            if constexpr (W8) {
                exact_ldmatrix_x4(a0,a1,a2,a3,&sm.a[stage][r0+lane%16][4*((2*q+lane/16)^((lane/2)%4))]);
                exact_ldmatrix_x2(b0,b1,&w[stage][h*8+lane%8][4*((2*q+(lane/8)%2)^((lane/2)%4))]);
                row8::mma_m16n8k32_s8(d[q],a0,a1,a2,a3,b0,b1);
            } else {
                exact_ldmatrix_x4(a0,a1,a2,a3,&sm.a[stage][r0+lane%16][hc_pair(lane,q*8+4*(lane/16))]);
                exact_ldmatrix_x2(b0,b1,&w[stage][h*8+lane%8][hc_pair(lane,q*8+4*((lane/8)%2))]);
                auto& v = d[q];
                mma_m16n8k16_f32_bf16(v[0],v[1],v[2],v[3],a0,a1,a2,a3,b0,b1);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        {
        float v=d[0][i]+d[1][i]+d[2][i]+d[3][i];
        if constexpr (W8) {
            v*=reinterpret_cast<const float*>(up+H4*hc_rank)[h*hidden+c0+2*t+i%2];
            v*=low[n*(hc_rank/4)+min(r0+g+8*(i/2),n-1)];
        }
        sm.gates[h][r0+g+8*(i/2)][2*t+i%2] = sigmoid(v);
    }
    __syncthreads();
    const unsigned r = r0+tid/8, c = c0+tid%8;
    if (r < n) {
        float sum = 0;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i)
        {
            const unsigned j = r*H4+i*hidden+c;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            if constexpr (Bf16Norm) {
                const uint2 bits = __ldg(reinterpret_cast<const uint2*>(normalized)+j/4);
                const unsigned pair = (c&2) ? bits.y : bits.x;
                const float2 v = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(pair),uint16_t(pair>>16)});
                sum += ((c&1) ? v.y : v.x)*sm.gates[i][r][tid%8];
            } else
#endif
                sum += normalized[j]*sm.gates[i][r][tid%8];
        }
        const float v = .25f*sum;
        x[r*hidden+c] = v;
        if constexpr (Pack) {
            packed[r*hidden+c] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
            // Every complete eight-lane group owns one row fragment.
            const auto* weights = reinterpret_cast<const uint16_t*>(&router_tile);
            float dot = v*quant::from_bf16(weights[tid%8]);
            const unsigned mask = 0xffu << (lane & 24u);
            #pragma unroll
            for (int d = 4; d; d >>= 1) dot += __shfl_down_sync(mask,dot,d,8);
            if (!(tid & 7u))
                reinterpret_cast<float*>(packed+n*hidden)[r*(hidden/8)+blockIdx.x] = dot;
        }
    }
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
template<unsigned N,bool Bf16Norm = false,bool W8 = false>
#else
template<unsigned N>
#endif
__global__ __launch_bounds__(8*N,128/N) void hc_up_mix(
        const uint8_t* up,const float* low,const float* normalized,float* x,unsigned n) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    hc_up_body<N,false,Bf16Norm,W8>(up,low,normalized,x,n,nullptr,nullptr);
#else
    hc_up_body<N,false>(up,low,normalized,x,n,nullptr,nullptr);
#endif
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
template<unsigned N,bool Bf16Norm = false,bool W8 = false>
__global__ __launch_bounds__(8*N,128/N) void hc_up_pack(
        const uint8_t* up,const float* low,const float* normalized,float* x,unsigned n,
        uint16_t* packed,const uint16_t* router) {
    hc_up_body<N,true,Bf16Norm,W8>(up,low,normalized,x,n,packed,router);
}

__global__ __launch_bounds__(128,8) void hc_up_mix_gemv_n1_i8_kernel(const uint8_t*,const float*,const float*,float*,uint16_t*,const uint16_t*);

uint16_t* decode_pack(cudaStream_t st,const Scratch& s,unsigned n,
                      const uint8_t* up,const uint8_t* router,bool bf16_norm = false,bool w8 = false) {
    // The lower half still holds n FP32 H4 rows. Each row of the upper
    // half fits both hidden BF16 values and hidden/8 FP32 partials.
    static_assert(hidden*2 + hidden/8*4 <= H4*2);
    if (!router || 2ull*n > s.capacity) return nullptr;
    auto* dst = reinterpret_cast<uint16_t*>(hc_packed_low(s,s.capacity));
    auto* w = reinterpret_cast<const uint16_t*>(router);
    if (w8 && n==1) hc_up_mix_gemv_n1_i8_kernel<<<hidden/8,128,0,st>>>(up,s.low,s.normalized,s.x,dst,w);
    else if (w8 && n<=16) hc_up_pack<16,true,true><<<hidden/8,128,0,st>>>(up,s.low,s.normalized,s.x,n,dst,w);
    else if (w8) hc_up_pack<32,true,true><<<hidden/8,256,0,st>>>(up,s.low,s.normalized,s.x,n,dst,w);
    else if (n <= 16 && bf16_norm) hc_up_pack<16,true><<<hidden/8,128,0,st>>>(up,s.low,s.normalized,s.x,n,dst,w);
    else if (n <= 16) hc_up_pack<16><<<hidden/8,128,0,st>>>(up,s.low,s.normalized,s.x,n,dst,w);
    else if (bf16_norm) hc_up_pack<32,true><<<hidden/8,256,0,st>>>(up,s.low,s.normalized,s.x,n,dst,w);
    else hc_up_pack<32><<<hidden/8,256,0,st>>>(up,s.low,s.normalized,s.x,n,dst,w);
    return dst;
}
#endif
// Single-token HC up-projection + sigmoid mix GEMV (0 SMEM, 0 barriers, 640 CTAs).
// Restricted to n == 1 so n >= 2 retains BF16 Tensor Core weight reuse.
__global__ __launch_bounds__(128,8) void hc_up_mix_gemv_n1_kernel(
        const uint8_t* up,const float* low,const float* normalized,float* x) {
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const unsigned c = blockIdx.x*4+warp, h = lane/8, kl = lane%8;
    const auto* w = reinterpret_cast<const uint4*>(up)+uint64_t(h*hidden+c)*(hc_rank/8);
    // Start the independent mix load before the five weight stripes.
    float norm;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(norm) : "l"(normalized+h*hidden+c) : "memory");
    float sum = 0.f;
    uint4 next = __ldcs(w+kl);
#pragma unroll
    for (unsigned k = kl; k < hc_rank/8; k += 8) {
        const uint4 bits = next;
        if (k+8 < hc_rank/8) next = __ldcs(w+k+8);
        const float4 a = exact_unpack(bits.x,bits.y), b = exact_unpack(bits.z,bits.w);
        const auto* v = reinterpret_cast<const float4*>(low)+2*k;
        sum = exact_fma4(exact_fma4(sum,a,v[0]),b,v[1]);
    }
    const float dot = warp_reduce<false,8>(sum);
    float total = !kl ? norm*sigmoid(dot) : 0.f;
    total += __shfl_xor_sync(0xffffffffu,total,8);
    total += __shfl_xor_sync(0xffffffffu,total,16);
    if (!lane) x[c] = .25f*total;
}
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
__global__ __launch_bounds__(640,2) void hc_down_gemv_n1_kernel(
        const uint8_t* down,const uint8_t* inject,const float* normalized,float* low,float* injection) {
    constexpr unsigned packets = H4/8, warps = 640/32;
    static_assert(H4%8 == 0);
    __shared__ float partial[warps];
    const unsigned row = blockIdx.x, tid = threadIdx.x, lane = tid%32;
    const auto* weights = row < hc_rank
        ? reinterpret_cast<const uint4*>(down)+uint64_t(row)*packets
        : reinterpret_cast<const uint4*>(inject)+uint64_t(row-hc_rank)*packets;
    const auto policy = hc_l2_evict_first();
    float sum = 0.f;
#pragma unroll
    for (unsigned k = tid; k < packets; k += 640) {
        uint4 w;
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(w.x),"=r"(w.y),"=r"(w.z),"=r"(w.w) : "l"(weights+k),"l"(policy));
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(normalized)+k);
        sum = exact_fma4(sum,exact_unpack(w.x,w.y),exact_unpack(x.x,x.y));
        sum = exact_fma4(sum,exact_unpack(w.z,w.w),exact_unpack(x.z,x.w));
    }
    sum = warp_reduce(sum);
    if (!lane) partial[tid/32] = sum;
    __syncthreads();
    if (tid < 32) {
        const float total = warp_reduce(lane < warps ? partial[lane] : 0.f);
        if (!lane) {
            if (row < hc_rank) {
                const float a = .25f*total;
                low[row] = a*sigmoid(a);
            } else injection[row-hc_rank] = total;
        }
    }
}

__global__ __launch_bounds__(128,8) void hc_up_mix_gemv_n1_bf16_kernel(
        const uint8_t* up,const float* low,const float* normalized,float* x) {
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const unsigned c = blockIdx.x*4+warp, h = lane/8, kl = lane%8;
    const auto* w = reinterpret_cast<const uint4*>(up)+uint64_t(h*hidden+c)*(hc_rank/8);
    // Start the independent mix load before the five weight stripes.
    const float norm = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(normalized)[h*hidden+c]);
    float sum = 0.f;
    uint4 next = __ldcs(w+kl);
#pragma unroll
    for (unsigned k = kl; k < hc_rank/8; k += 8) {
        const uint4 bits = next;
        if (k+8 < hc_rank/8) next = __ldcs(w+k+8);
        const float4 a = exact_unpack(bits.x,bits.y), b = exact_unpack(bits.z,bits.w);
        const auto* v = reinterpret_cast<const float4*>(low)+2*k;
        sum = exact_fma4(exact_fma4(sum,a,v[0]),b,v[1]);
    }
    const float dot = warp_reduce<false,8>(sum);
    float total = !kl ? norm*sigmoid(dot) : 0.f;
    total += __shfl_xor_sync(0xffffffffu,total,8);
    total += __shfl_xor_sync(0xffffffffu,total,16);
    if (!lane) x[c] = .25f*total;
}
#endif
#ifdef HDLAB_QWEN38_FIXED_TILES
#include "qwen38_hc_sm80.cuh"

// Called only by the packed Fast path and its parity harness.
static bool hc_prefill_fast() {
#if HDLAB_FAST_FMAD
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_HC_PREFILL_FAST");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
#else
    return false;
#endif
}

#if HDLAB_FAST_FMAD
#ifdef HDLAB_QWEN38_FIXED_TILES
static bool prefill_shared_late_join() {
    static const bool enabled = fitq10::prefill::enabled_by_default("HDLAB_PREFILL_SHARED_LATE_JOIN");
    return enabled;
}

static bool qsa_skip_dense_score() {
    static const bool enabled = fitq10::prefill::enabled_by_default("HDLAB_QSA_SKIP_DENSE_SCORE");
    return enabled;
}
#endif

static bool moe_combine_fuse() {
    static const char* value = std::getenv("HDLAB_MOE_COMBINE_FUSE");
    return !value || std::strcmp(value,"0") != 0;
}

static bool hyper_bf16_enabled() {
    static const bool enabled = routed::moe_option("HDLAB_HYPER_BF16");
    return enabled;
}

static bool hc_prefill_320_enabled() {
    static const bool enabled = routed::moe_option("HDLAB_HC_PREFILL_320");
    return enabled;
}

static bool hc_prefill_320(const Inject& op,const float* out,const Tensor& w) {
    return hc_prefill_320_enabled() && op.hyper.bf16 && w.raw &&
           (w.type == Dtype::F32 || w.type == Dtype::Bf16) &&
           (w.cols == hidden || w.cols == H4) &&
           !((uintptr_t(op.hyper.data) | uintptr_t(out) | uintptr_t(w.raw)) & 15u);
}

static bool hc_down_n32_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_HC_DOWN_N32");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

static bool hc_packed_n16_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_HC_PACKED_N16");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

static bool hc_down_n1_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_C1_HC_DOWN_GEMV");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

static void inject_combined(cudaStream_t st,unsigned n,MoeInject op,float* normalized,
                            Tensor norm,const uint8_t* weights,float* gates,bool bf16_norm = false) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    if (bf16_norm && hc_warpnorm_batch())
        hc_norm_inject_decode_kernel<true,true,true><<<dim3(4,n),640,0,st>>>(op,normalized,norm);
    else
#endif
    if (bf16_norm)
        hc_norm_inject_decode_kernel<true,true><<<dim3(4,n),640,0,st>>>(op,normalized,norm);
    else if (n <= 32)
        hc_norm_inject_decode_kernel<true><<<dim3(4,n),640,0,st>>>(op,normalized,norm);
    else if (hc_prefill_fast() && hc_prefill_320(op,normalized,norm) && !(uintptr_t(op.dbuf)&15u) &&
             (!op.shared || !(uintptr_t(op.shared)&15u)) && !(uintptr_t(weights)&15u))
        hc_norm_inject_prefill_320_kernel<true,true,true><<<n,320,0,st>>>(
            op,normalized,norm,weights,gates);
    else if (hc_prefill_fast())
        hc_norm_inject_prefill_kernel<true,true,true,true,true,true><<<n,256,0,st>>>(
            op,normalized,norm,weights,gates);
    else
        hc_norm_inject_prefill_kernel<true,true,true,true,false,true><<<n,256,0,st>>>(
            op,normalized,norm,weights,gates);
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
static bool prefill_mup_zero_fuse() {
    static const char* value = std::getenv("HDLAB_PREFILL_MUP_ZERO_FUSE");
    static const bool enabled = !value || std::strcmp(value,"0") != 0;
    return enabled;
}
#endif
static bool hc_mup_fused_h4() {
    static const char* value = std::getenv("HDLAB_MUP_FUSED_H4");
    static const bool enabled = !value || std::strcmp(value,"0") != 0;
    return enabled;
}
static bool hc_mix_fuse() {
    static const char* value = std::getenv("HDLAB_HC_MIX_FUSE");
    static const bool enabled = !value || std::strcmp(value,"0") != 0;
    return enabled;
}
static bool mlp_bf16_x() {
    static const char* value = std::getenv("HDLAB_MLP_BF16_X");
    static const bool enabled = !value || std::strcmp(value,"0") != 0;
    return enabled;
}
static MatrixView packed_mlp_view(void* data,unsigned n) {
    return {data,2ULL*n*hidden,2ULL*hidden,n,hidden,16,Dtype::Bf16};
}
#endif

template<bool Fuse,bool Apply>
void launch_hc_packed(cudaStream_t st,unsigned n,Inject op,float* out,Tensor norm,
                      const uint8_t* weights,float* gates,[[maybe_unused]] bool fast) {
#if HDLAB_FAST_FMAD
    if (fast) {
        // Attention stays on the flat 256-thread kernel.
        if constexpr (!Apply) {
            if (hc_prefill_320(op,out,norm)) {
                hc_norm_inject_prefill_320_kernel<Fuse,false,false><<<n,320,0,st>>>(
                    op,out,norm,weights,gates);
                return;
            }
        }
        hc_norm_inject_prefill_kernel<Fuse,true,true,Apply,true><<<n,256,0,st>>>(
            op,out,norm,weights,gates);
        return;
    }
#endif
    hc_norm_inject_prefill_kernel<Fuse,true,true,Apply><<<n,256,0,st>>>(op,out,norm,weights,gates);
}

static bool attn_pack_fuse() {
#if HDLAB_FAST_FMAD
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_ATTN_PACK_FUSE");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
#else
    return false;
#endif
}

void launch_hc_mix(cudaStream_t st,unsigned n,unsigned width,const uint2* up,
                   const uint2* normalized,float4* x,[[maybe_unused]] bool fast,
                   [[maybe_unused]] uint4* packed = nullptr) {
#if HDLAB_FAST_FMAD
    if (fast && !(width%8) && !((uintptr_t(up)|uintptr_t(normalized)|uintptr_t(x))&15u)) {
        const dim3 grid(ceil_div(width/8,160u),n);
        auto* gates = reinterpret_cast<const uint4*>(up);
        auto* values = reinterpret_cast<const uint4*>(normalized);
        if (packed)
            hc_sigmoid_mix_bf16_vec_kernel<true><<<grid,160,0,st>>>(gates,values,x,width,packed);
        else
            hc_sigmoid_mix_bf16_vec_kernel<false><<<grid,160,0,st>>>(gates,values,x,width,nullptr);
        return;
    }
#endif
    hc_sigmoid_mix_bf16_kernel<<<dim3(ceil_div(width/4,128u),n),128,0,st>>>(up,normalized,x,width,n);
}
#endif
#endif
bool run_inject(void* stream,unsigned n,Inject op,float* normalized,Tensor norm,bool fuse,
                Tensor next_inject = {},float* inject_out = nullptr,bool* inject_ready = nullptr) {
    if (inject_ready) *inject_ready = false;
#ifdef __CUDACC__
    if (fuse) {
        auto st = static_cast<cudaStream_t>(stream);
#ifdef HDLAB_QWEN38_FIXED_TILES
        const bool vec = hidden == 2560u && !(uintptr_t(op.hyper.data)&15u) && !(uintptr_t(op.block)&15u) &&
            (!op.shared || !(uintptr_t(op.shared)&15u)) && !(uintptr_t(normalized)&15u);
        if (n <= 32u && vec) {
            hc_norm_inject_decode_kernel<><<<dim3(4,n),640,0,st>>>(op,normalized,norm);
        } else if (n > 32u && vec) {
            // packed_bf16() guarantees 16B alignment on next_inject.raw; n >= 128 matches inject4_kernel dispatch.
            const bool fuse_inj = n >= 128u && next_inject.raw && inject_out && inject_ready &&
                next_inject.rows == 4u && next_inject.cols == H4 && packed_bf16(next_inject);
            const bool aligned_norm = norm.raw &&
                ((norm.type == Dtype::F32 && !(uintptr_t(norm.raw)&15u)) ||
                 (norm.type == Dtype::Bf16 && !(uintptr_t(norm.raw)&7u)));
            if (fuse_inj) {
                if (aligned_norm)
                    hc_norm_inject_prefill_kernel<true,true><<<n,256,0,st>>>(
                        op,normalized,norm,next_inject.raw,inject_out);
                else
                    hc_norm_inject_prefill_kernel<true><<<n,256,0,st>>>(
                        op,normalized,norm,next_inject.raw,inject_out);
                *inject_ready = true;
            } else if (aligned_norm) {
                hc_norm_inject_prefill_kernel<false,true><<<n,256,0,st>>>(
                    op,normalized,norm,nullptr,nullptr);
            } else {
                hc_norm_inject_prefill_kernel<false><<<n,256,0,st>>>(
                    op,normalized,norm,nullptr,nullptr);
            }
        } else
#else
        (void)next_inject; (void)inject_out;
#endif
        if (n <= 32u && hidden >= 512u) {
            hc_norm_small_kernel<<<dim3(4,n),512,0,st>>>(op,normalized,norm);
        } else {
            hc_norm_kernel<<<dim3(4,n),128,0,st>>>(op,normalized,norm);
        }
        return cudaGetLastError() == cudaSuccess;
    }
#else
    (void)normalized; (void)norm; (void)fuse;
    (void)next_inject; (void)inject_out; (void)inject_ready;
#endif
    return run(stream,n,H4,op);
}
bool run_mix(void* stream,unsigned n,Mix op,Tensor norm,bool fast) {
#ifdef __CUDACC__
    if (fast && n < 64 && hidden >= 512 && norm.raw) {
        hc_norm_small_kernel<<<dim3(1,n),512,0,static_cast<cudaStream_t>(stream)>>>(op,op.x,norm);
        return cudaGetLastError() == cudaSuccess;
    }
    if (fast && n >= 64 && norm.raw) {
        hc_norm_kernel<<<dim3(1,n),128,0,static_cast<cudaStream_t>(stream)>>>(op,op.x,norm);
        return cudaGetLastError() == cudaSuccess;
    }
#else
    (void)fast;
#endif
    return run(stream,n,hidden,op) &&
        (!norm.raw || run_norm(stream,n,1,Norm{op.x,op.x,hidden,hidden,norm}));
}
struct Convolve {
    BatchRow* meta;
    float* qkv;
    Tensor w;
    uint64_t offset;
    Companion* log;
    unsigned g;
    HDLAB_HD float step(unsigned r,unsigned j,float* hist,float x) const {
        const auto& m = meta[r];
        float y = 0;
        for (unsigned i = 0; i < 3; ++i) {
            const unsigned t = m.pos+i-3;
            const float v = m.shadow && m.pos+i >= m.cut+3 ?
                log[m.ancestor(t)].conv[g][j] : hist[(m.pos+i)%3*channels+j];
            y += v*w.value(4*j+i);
        }
        if (m.shadow) log[r].conv[g][j] = x;
        else hist[m.pos%3*channels+j] = x;
        y += x*w.value(4*j+3);
        return y*sigmoid(y);
    }
    HDLAB_HD void operator()(unsigned seq,unsigned j) const {
        const auto first = meta[seq].start;
        if (!meta[first].count || !meta[first].state) return;
        auto* hist = reinterpret_cast<float*>(meta[first].state+offset);
        for (unsigned r = first; r < first+meta[first].count; ++r) {
            auto& x = qkv[r*channels+j];
            x = step(r,j,hist,x);
        }
    }
};
// Keep both the incoming ring and raw QKV immutable until every stencil
// has finished. The next launch publishes just the surviving ring writes.
struct ConvRows {
    Convolve op;
    float* result;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        const auto& m = op.meta[r];
        const auto* hist = reinterpret_cast<const float*>(m.state+op.offset);
        float y = 0;
        for (unsigned i = 0; i < 3; ++i) {
            const float v = r-m.first >= 3-i ? op.qkv[(r+i-3)*channels+j] :
                hist[(m.pos+i)%3*channels+j];
            y += v*op.w.value(4*j+i);
        }
        y += op.qkv[r*channels+j]*op.w.value(4*j+3);
        result[r*channels+j] = y*sigmoid(y);
    }
};
struct ConvPublish {
    const BatchRow* meta;
    float* qkv;
    const float* result;
    uint64_t offset;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        const auto& m = meta[r];
        const unsigned k = r*channels+j;
        if (r+3 >= m.first+meta[m.first].count) {
            auto* hist = reinterpret_cast<float*>(m.state+offset);
            hist[m.pos%3*channels+j] = qkv[k];
        }
        qkv[k] = result[k];
    }
};
struct Decay {
    Gdn inputs;
    Tensor a_log,bias;
    HDLAB_HD void operator()(unsigned r,unsigned h) const {
        const auto j = r*gdn_heads+h;
        const float x = inputs.a[j]+bias.value(h);
        // GGUF ssm_a is already negative. FITQ stores the unconverted HF log.
        const float a = -::expf(a_log.value(h));
        inputs.a[j] = ::expf(a*(::fmaxf(0.f,x)+::log1pf(::expf(-::fabsf(x)))));
        inputs.b[j] = sigmoid(inputs.b[j]);
    }
};
#ifdef __CUDACC__
#if HDLAB_FAST_FMAD
// One live row per sequence. There are no shadow ancestors or later
// readers of this ring slot. Each lane owns all four taps of one channel.
__global__ void conv_decode(const __grid_constant__ Convolve op) {
    const unsigned j = 128*blockIdx.x+threadIdx.x;
    if (j >= channels) return;
    const unsigned r = op.meta[blockIdx.y].start;
    const auto& m = op.meta[r];
    if (!m.count || !m.state) {
        op.qkv[r*channels+j] = 0;
        return;
    }
    auto* ring = reinterpret_cast<float*>(m.state+op.offset)+j;
    const unsigned t = m.pos%3;
    const float4 w = weight4(op.w,4*j);
    const float x = op.qkv[r*channels+j];
    const float a = ring[t*channels], b = ring[((t+1)%3)*channels], c = ring[((t+2)%3)*channels];
    ring[t*channels] = x;
    const float y = ::fmaf(x,w.w,::fmaf(c,w.z,::fmaf(b,w.y,a*w.x)));
    op.qkv[r*channels+j] = y*sigmoid(y);
}

__global__ void conv_prep_decode_kernel(const __grid_constant__ Convolve op,
                                        const __grid_constant__ Decay decay) {
    static_assert(gdn_heads <= 128);
    const unsigned j = 128*blockIdx.x+threadIdx.x;
    const unsigned r = op.meta[blockIdx.y].start;
    if (j >= channels) {
        if (threadIdx.x < gdn_heads) decay(r,threadIdx.x);
        return;
    }
    const auto& m = op.meta[r];
    if (!m.count || !m.state) {
        op.qkv[r*channels+j] = 0;
        return;
    }
    auto* ring = reinterpret_cast<float*>(m.state+op.offset)+j;
    const unsigned t = m.pos%3;
    const float4 w = weight4(op.w,4*j);
    const float x = op.qkv[r*channels+j];
    const float a = ring[t*channels], b = ring[((t+1)%3)*channels], c = ring[((t+2)%3)*channels];
    ring[t*channels] = x;
    const float y = ::fmaf(x,w.w,::fmaf(c,w.z,::fmaf(b,w.y,a*w.x)));
    float v = y*sigmoid(y);
    if (j < 2*D) {
        __shared__ float partial[4];
        const float scale = j < D ? 1.f/::sqrtf(float(state_dim)) : 1.f;
        v *= scale/::sqrtf(block_reduce(v*v,partial)+1.e-6f);
    }
    op.qkv[r*channels+j] = v;
}

bool run_conv_prep_decode(cudaStream_t st,unsigned n,Convolve conv,Decay decay) {
    conv_prep_decode_kernel<<<dim3(channels/128+1,n),128,0,st>>>(conv,decay);
    return cudaGetLastError() == cudaSuccess;
}
#endif

// A single contiguous sequence has only three halo rows per tile. Keep
// consecutive lanes on consecutive channels and slide the stencil in registers.
// Publish the ring in a separate launch after every halo has been read.
constexpr unsigned conv_rows = 16;
constexpr unsigned conv_norm_rows = 32;
// Keep the launch bound valid on targets with 1536 resident threads.
// This is a compiler occupancy hint, not a runtime cap on resident CTAs.
constexpr unsigned conv_min_blocks = 12;
template<bool Normalize>
__global__ __launch_bounds__(128,conv_min_blocks) void conv_prefill_kernel(const __grid_constant__ Convolve op,float* result,unsigned rows) {
    constexpr unsigned tile = Normalize ? conv_norm_rows : conv_rows;
    const unsigned j = blockIdx.x*128+threadIdx.x, first = blockIdx.y*tile;
    if (j >= channels) return;
    const float4 w = weight4(op.w,4*j);
    const float w0 = w.x, w1 = w.y, w2 = w.z, w3 = w.w;
    const auto* hist = reinterpret_cast<const float*>(op.meta[0].state+op.offset);
    auto halo = [&](unsigned i) {
        return first ? op.qkv[(first+i-3)*channels+j] : hist[(op.meta[0].pos+i)%3*channels+j];
    };
    float a = halo(0), b = halo(1), c = halo(2);
    // Four independent rows share a barrier. Each row has its own partials,
    // so the next iteration cannot overwrite another warp's inputs.
    __shared__ float partial[Normalize ? tile : 1][4];
    const bool norm = Normalize && state_dim == 128 && blockIdx.x < 2*key_heads;
    for (unsigned group = 0; group < tile; group += 4) {
        float x[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = first+group+i;
            const float d = r < rows ? (Normalize ? __ldcs(op.qkv+r*channels+j) : op.qkv[r*channels+j]) : 0.f;
            const float y = 0.f+a*w0+b*w1+c*w2+d*w3;
            x[i] = y*sigmoid(y);
            a = b;
            b = c;
            c = d;
            if (norm) {
                const float sum = warp_reduce(x[i]*x[i]);
                if (!(threadIdx.x%32)) partial[group+i][threadIdx.x/32] = sum;
            }
        }
        if (norm) __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = first+group+i;
            if (norm) {
                // Match block_reduce's XOR tree and scale order exactly.
                const float sum = warp_reduce<false,4>(partial[group+i][threadIdx.x%4]);
                const float scale = blockIdx.x < key_heads ? 1.f/::sqrtf(float(state_dim)) : 1.f;
                x[i] *= scale/::sqrtf(sum+1.e-6f);
            }
            if (r < rows) {
                if constexpr (Normalize) __stcs(result+r*channels+j,x[i]);
                else result[r*channels+j] = x[i];
            }
        }
    }
}

// One warp owns all 128 channels of a head. Keep three halo vectors
// live, and use the same 128-lane XOR tree as the scalar Q/K path.
#if HDLAB_FAST_FMAD
template<bool Bf16Out = false,bool PackedIn = false>
#endif
__global__ __launch_bounds__(128,8) void conv_prefill_vec_kernel(
        const __grid_constant__ Convolve op,float* result,unsigned rows) {
    constexpr unsigned stride = channels/4;
    const unsigned q = blockIdx.x*128+threadIdx.x, first = blockIdx.y*conv_norm_rows;
    const unsigned head = q/32;
    const auto* src = reinterpret_cast<const float4*>(op.qkv);
    auto* dst = reinterpret_cast<float4*>(result);
    const float4 wx = weight4(op.w,16*q), wy = weight4(op.w,16*q+4);
    const float4 wz = weight4(op.w,16*q+8), ww = weight4(op.w,16*q+12);
    auto halo = [&](unsigned i) {
#if HDLAB_FAST_FMAD
        if (first) return PackedIn ? dense_bf16_load(op.qkv,(first+i-3)*stride+q) : src[(first+i-3)*stride+q];
#else
        if (first) return src[(first+i-3)*stride+q];
#endif
        const auto& m = op.meta[0];
        const float* h = reinterpret_cast<const float*>(m.state+op.offset) +
                         (m.pos+i)%3*channels+4*q;
        return make_float4(h[0],h[1],h[2],h[3]);
    };
    float4 a = halo(0), b = halo(1), c = halo(2);
    auto convolve = [](float a,float b,float c,float d,float4 w) {
        const float y = 0.f+a*w.x+b*w.y+c*w.z+d*w.w;
        return y*sigmoid(y);
    };
    const unsigned limit = min(rows,first+conv_norm_rows);
    // Issue the next row before the four SiLUs and the Q/K reduction.
    // The grid covers only nonempty tiles, including the partial last tile.
#if HDLAB_FAST_FMAD
    float4 next = PackedIn ? dense_bf16_load(op.qkv,first*stride+q) : __ldcs(src+first*stride+q);
#else
    float4 next = __ldcs(src+first*stride+q);
#endif
#if HDLAB_FAST_FMAD && HDLAB_GDN_PREP_FAST
    // Pipeline adjacent stencils without lengthening the 32-row tile.
#pragma unroll 2
#else
#pragma unroll 1
#endif
    for (unsigned r = first; r < limit; ++r) {
        const float4 d = next;
#if HDLAB_FAST_FMAD
        if (r+1 < limit) next = PackedIn ? dense_bf16_load(op.qkv,(r+1)*stride+q) : __ldcs(src+(r+1)*stride+q);
#else
        if (r+1 < limit) next = __ldcs(src+(r+1)*stride+q);
#endif
        float4 v{convolve(a.x,b.x,c.x,d.x,wx),convolve(a.y,b.y,c.y,d.y,wy),
                 convolve(a.z,b.z,c.z,d.z,wz),convolve(a.w,b.w,c.w,d.w,ww)};
        if (head < 2*key_heads) {
            const float sum = gdn_norm128_distributed(v);
            const float scale = head < key_heads ? 1.f/::sqrtf(float(state_dim)) : 1.f;
            const float inv = scale/::sqrtf(sum+1.e-6f);
            v = {v.x*inv,v.y*inv,v.z*inv,v.w*inv};
        }
#if HDLAB_FAST_FMAD
        if constexpr (Bf16Out) {
            const __nv_bfloat162_raw lo = __floats2bfloat162_rn(v.x,v.y);
            const __nv_bfloat162_raw hi = __floats2bfloat162_rn(v.z,v.w);
            const uint2 packed = make_uint2(lo.x|(unsigned(lo.y)<<16),hi.x|(unsigned(hi.y)<<16));
            __stcs(reinterpret_cast<uint2*>(result)+r*stride+q,packed);
        } else
#endif
        __stcs(dst+r*stride+q,v);
        a = b;
        b = c;
        c = d;
    }
}

#if HDLAB_FAST_FMAD
template<bool PackedIn = false>
__global__ __launch_bounds__(256,4) void conv_prefill_vec256_bf16_kernel(
        const __grid_constant__ Convolve op,float* result,unsigned rows) {
    constexpr unsigned stride = channels/4;
    const unsigned q = blockIdx.x*256u+threadIdx.x, first = blockIdx.y*conv_norm_rows;
    const unsigned head = q/32;
    auto load = [&](size_t idx) -> float4 {
        if constexpr (!PackedIn) return reinterpret_cast<const float4*>(op.qkv)[idx];
        const uint2 v = reinterpret_cast<const uint2*>(op.qkv)[idx];
        return {quant::from_bf16(uint16_t(v.x)),quant::from_bf16(uint16_t(v.x>>16)),
                quant::from_bf16(uint16_t(v.y)),quant::from_bf16(uint16_t(v.y>>16))};
    };
    const float qk_scale = head < key_heads ? 1.f/::sqrtf(float(state_dim)) : 1.f;
    const float4 wx = weight4(op.w,16*q), wy = weight4(op.w,16*q+4);
    const float4 wz = weight4(op.w,16*q+8), ww = weight4(op.w,16*q+12);
    auto halo = [&](unsigned i) {
        if (first) return load((first+i-3)*stride+q);
        const auto& m = op.meta[0];
        const float* h = reinterpret_cast<const float*>(m.state+op.offset) +
                         (m.pos+i)%3*channels+4*q;
        return make_float4(h[0],h[1],h[2],h[3]);
    };
    float4 a = halo(0), b = halo(1), c = halo(2);
    auto convolve = [](float a,float b,float c,float d,float4 w) {
        const float y = 0.f+a*w.x+b*w.y+c*w.z+d*w.w;
        return y*gdn_sigmoid_fast(y);
    };
    const unsigned limit = min(rows,first+conv_norm_rows);
    // Issue the next row before the four SiLUs and the Q/K reduction.
    // The grid covers only nonempty tiles, including the partial last tile.
    float4 next = load(first*stride+q);
#pragma unroll 4
    for (unsigned r = first; r < limit; ++r) {
        const float4 d = next;
        if (r+1 < limit) next = load((r+1)*stride+q);
        float4 v{convolve(a.x,b.x,c.x,d.x,wx),convolve(a.y,b.y,c.y,d.y,wy),
                 convolve(a.z,b.z,c.z,d.z,wz),convolve(a.w,b.w,c.w,d.w,ww)};
        if (head < 2*key_heads) {
            const float sum = gdn_norm128_fast(v);
            const float inv = qk_scale*gdn_rsqrt_fast(sum+1.e-6f);
            v = {v.x*inv,v.y*inv,v.z*inv,v.w*inv};
        }
        const __nv_bfloat162_raw lo = __floats2bfloat162_rn(v.x,v.y);
        const __nv_bfloat162_raw hi = __floats2bfloat162_rn(v.z,v.w);
        const uint2 packed = make_uint2(lo.x|(unsigned(lo.y)<<16),hi.x|(unsigned(hi.y)<<16));
        __stcs(reinterpret_cast<uint2*>(result)+r*stride+q,packed);
        a = b;
        b = c;
        c = d;
    }
}
#endif

// Single sequence only. The next launch may update the ring once every
// convolution CTA has consumed the old halo. Keep raw QKV read-only.
#if HDLAB_FAST_FMAD
template<bool PackedIn = false>
#endif
__global__ void gdn_publish_kernel(const __grid_constant__ Convolve conv,
                                   const __grid_constant__ Decay decay,unsigned rows) {
    const unsigned t = blockIdx.x, j = threadIdx.x;
    if (t < rows) {
        if (j < gdn_heads) decay(t,j);
        return;
    }
    constexpr unsigned blocks = ceil_div(channels,128);
    const unsigned r = rows-3+(t-rows)/blocks;
    const unsigned c = (t-rows)%blocks*128+j;
    const auto& m = conv.meta[r];
    if (!m.state) return;
    auto* hist = reinterpret_cast<float*>(m.state+conv.offset);
#if HDLAB_FAST_FMAD
    if constexpr (PackedIn)
        hist[m.pos%3*channels+c] = quant::from_bf16(reinterpret_cast<const uint16_t*>(conv.qkv)[r*channels+c]);
    else
#endif
    hist[m.pos%3*channels+c] = conv.qkv[r*channels+c];
}

#if HDLAB_FAST_FMAD
bool gdn_bf16_conv_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_GDN_BF16_CONV");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

bool run_conv_norm_bf16(cudaStream_t st,unsigned n,Convolve conv,Decay decay,float* result,bool packed = false) {
    const unsigned tiles = ceil_div(n,conv_norm_rows);
    auto launch = [&]<bool Packed>() {
        if (gdn_rht_fast() && !(channels % 1024))
            conv_prefill_vec256_bf16_kernel<Packed><<<dim3(channels/1024,tiles),256,0,st>>>(conv,result,n);
        else
            conv_prefill_vec_kernel<true,Packed><<<dim3(channels/512,tiles),128,0,st>>>(conv,result,n);
        if (cudaGetLastError() != cudaSuccess) return false;
        gdn_publish_kernel<Packed><<<n+3*ceil_div(channels,128),128,0,st>>>(conv,decay,n);
        return cudaGetLastError() == cudaSuccess;
    };
    return packed ? launch.template operator()<true>() : launch.template operator()<false>();
}
#endif

bool run_conv_norm(cudaStream_t st,unsigned n,Convolve conv,Decay decay,float* result) {
    constexpr unsigned blocks = ceil_div(channels,128);
    const unsigned tiles = ceil_div(n,conv_norm_rows);
    if (state_dim == 128 && !(channels%512) && !((uintptr_t(conv.qkv)|uintptr_t(result))&15))
        conv_prefill_vec_kernel<<<dim3(blocks/4,tiles),128,0,st>>>(conv,result,n);
    else
        conv_prefill_kernel<true><<<dim3(blocks,tiles),128,0,st>>>(conv,result,n);
    if (cudaGetLastError() != cudaSuccess) return false;
    gdn_publish_kernel<<<n+3*blocks,128,0,st>>>(conv,decay,n);
    return cudaGetLastError() == cudaSuccess;
}

bool run_conv_rows(cudaStream_t st,unsigned rows,unsigned seqs,Convolve op,float* result) {
    if (seqs != 1 || rows < 64) return run(st,rows,channels,ConvRows{op,result});
    conv_prefill_kernel<false><<<dim3((channels+127)/128,ceil_div(rows,conv_rows)),128,0,st>>>(op,result,rows);
    return cudaGetLastError() == cudaSuccess;
}

// For short single-sequence runs each channel owns its ring slot across
// tokens. For parallel stencils publish the last three raw inputs here
// and normalize directly from scratch, avoiding a Q/K write and reread.
template<bool Conv,bool PublishRows = false>
__global__ void gdn_prep_kernel(const __grid_constant__ Convolve conv,
                                const __grid_constant__ Decay decay,unsigned rows,const float* result) {
    constexpr unsigned blocks = Conv || PublishRows ? channels/state_dim : 2*key_heads;
    const unsigned h = blockIdx.x, j = threadIdx.x;
    if (h >= blocks) {
        if (j < gdn_heads) decay(Conv ? h-blocks : blockIdx.y,j);
        return;
    }
    __shared__ float partial[4];
    const unsigned c = h*state_dim+j;
    for (unsigned r = blockIdx.y; r < (Conv ? rows : blockIdx.y+1); ++r) {
        float& dst = conv.qkv[r*channels+c];
        float x;
        if constexpr (PublishRows) {
            const auto& m = conv.meta[r];
            if (r+3 >= m.first+conv.meta[m.first].count) {
                if (!m.state) return;
                auto* hist = reinterpret_cast<float*>(m.state+conv.offset);
                hist[m.pos%3*channels+c] = dst;
            }
            x = result[r*channels+c];
        } else x = dst;
        if constexpr (Conv)
            x = conv.step(r,c,reinterpret_cast<float*>(conv.meta[0].state+conv.offset),x);
        if (h < 2*key_heads) {
            const float scale = h < key_heads ? 1.f/::sqrtf(float(state_dim)) : 1.f;
            x *= scale/::sqrtf(block_reduce(x*x,partial)+1.e-6f);
        }
        dst = x;
    }
}
template<bool Conv,bool PublishRows = false>
bool run_prep(cudaStream_t st,unsigned n,Convolve conv,Decay decay,const float* result = nullptr) {
    constexpr unsigned blocks = Conv || PublishRows ? channels/state_dim : 2*key_heads;
    const dim3 grid = Conv ? dim3(blocks+n) : dim3(blocks+1,n);
    gdn_prep_kernel<Conv,PublishRows><<<grid,128,0,st>>>(conv,decay,n,result);
    return cudaGetLastError() == cudaSuccess;
}
#ifdef HDLAB_QWEN38_FIXED_TILES
#include "qwen38_decode_mega.cuh"
#endif
#endif
struct Ple {
    BatchRow* meta;
    float *key,*val;
    HcStorage hyper;
    Tensor nk,nq,nc,conv;
    uint64_t offset;
    Companion* log;
#ifndef __CUDACC__
    HDLAB_HD void operator()(unsigned seq,unsigned h) const {
        const unsigned begin = meta[seq].start;
        auto* history = reinterpret_cast<float*>(meta[begin].state+offset);
        for (unsigned r = begin; r < begin+meta[begin].count; ++r) {
            const unsigned first = h*hidden;
            const float* k = key+r*H4+first;
            float* x = hyper.data+r*H4+first;
            float sk = 0, sq = 0;
            for (unsigned j = 0; j < hidden; ++j) {
                sk = ::fmaf(k[j],k[j],sk);
                sq = ::fmaf(x[j],x[j],sq);
            }
            const float rk = 1/::sqrtf(sk/hidden+1e-6f), rq = 1/::sqrtf(sq/hidden+1e-6f);
            float dot = 0;
            for (unsigned j = 0; j < hidden; ++j)
                dot = ::fmaf(k[j]*rk*nk.gain(first+j),x[j]*rq*nq.gain(first+j),dot);
            const float sig = gate(dot);
            float sv = 0;
            for (unsigned j = 0; j < hidden; ++j) {
                float v = sig*val[r*hidden+j];
                sv = ::fmaf(v,v,sv);
            }
            float rv = 1/::sqrtf(sv/hidden+1e-6f);
            for (unsigned j = 0; j < hidden; ++j) {
                unsigned i = first+j;
                float v = sig*val[r*hidden+j], vn = v*rv*nc.gain(i);
                convolve(history,r,i,v,vn);
            }
        }
    }
#endif
    HDLAB_HD static float gate(float dot) {
        float g = dot/::sqrtf(float(hidden));
        return sigmoid((g > 0 ? 1.f : g < 0 ? -1.f : 0.f)*::sqrtf(::fmaxf(::fabsf(g),1e-6f)));
    }
    HDLAB_HD void convolve(float* history,unsigned r,unsigned i,float v,float vn) const {
        const auto& m = meta[r];
        float acc = vn*conv.value(4*i+3);
        for (unsigned t = 0; t < 3; ++t) {
            if (m.pos+3*t < 9) continue;
            const unsigned p = m.pos+3*t-9;
            const float past = m.shadow && p >= m.cut ?
                log[m.ancestor(p)].ple[i] : history[(p%9)*H4+i];
            acc += past*conv.value(4*i+t);
        }
        hyper.store(r*H4+i,hyper.load(r*H4+i)+(v+acc*sigmoid(acc)));
        if (m.shadow) log[r].ple[i] = vn;
        else history[(m.pos%9)*H4+i] = vn;
    }
};
#ifdef __CUDACC__
__global__ void ple_gate_kernel(const __grid_constant__ Ple op,float* v,float* vn) {
    __shared__ float partial[8];
    const unsigned r = blockIdx.y, first = blockIdx.x*hidden, tid = threadIdx.x;
    const unsigned offset = r*H4+first;
    const float* k = op.key+offset;
    const float* fp = op.hyper.data+offset;
    auto x = [&](unsigned j) { return op.hyper.bf16 ? op.hyper.load(offset+j) : fp[j]; };
    float sk = 0, sq = 0;
    for (unsigned j = tid; j < hidden; j += 256) {
        sk = ::fmaf(k[j],k[j],sk);
        sq = ::fmaf(x(j),x(j),sq);
    }
    const float rk = 1/::sqrtf(block_reduce(sk,partial)/hidden+1e-6f);
    const float rq = 1/::sqrtf(block_reduce(sq,partial)/hidden+1e-6f);
    float dot = 0;
    for (unsigned j = tid; j < hidden; j += 256)
        dot = ::fmaf(k[j]*rk*op.nk.gain(first+j),x(j)*rq*op.nq.gain(first+j),dot);
    const float sig = Ple::gate(block_reduce(dot,partial));
    float sv = 0;
    for (unsigned j = tid; j < hidden; j += 256) {
        const float value = sig*op.val[r*hidden+j];
        v[offset+j] = value;
        sv = ::fmaf(value,value,sv);
    }
    const float rv = 1/::sqrtf(block_reduce(sv,partial)/hidden+1e-6f);
    for (unsigned j = tid; j < hidden; j += 256)
        vn[offset+j] = v[offset+j]*rv*op.nc.gain(first+j);
}

// For a long linear sequence, only the first nine rows read the incoming
// ring. Assign the last nine rows to that same CTA, after those reads, so
// publication needs neither an extra launch nor a cross-block fence.
constexpr unsigned ple_tile_rows = 16;
__global__ void ple_conv_prefill_kernel(const __grid_constant__ Ple op,const float* v,
                                        const float* vn,unsigned rows) {
    const unsigned i = blockIdx.x*128+threadIdx.x;
    if (i >= H4) return;
    auto* history = reinterpret_cast<float*>(op.meta[0].state+op.offset);
    const unsigned pos = op.meta[0].pos;
    float w[4];
    #pragma unroll
    for (unsigned t = 0; t < 4; ++t) w[t] = op.conv.value(4*i+t);
    auto step = [&](unsigned r) {
        const unsigned j = r*H4+i;
        float acc = vn[j]*w[3];
        #pragma unroll
        for (unsigned t = 0; t < 3; ++t) {
            const unsigned lag = 9-3*t;
            if (pos+r >= lag) {
                const float past = r >= lag ? vn[j-lag*H4] : history[(pos+r-lag)%9*H4+i];
                acc += past*w[t];
            }
        }
        op.hyper.store(j,op.hyper.load(j)+(v[j]+acc*sigmoid(acc)));
    };
    const unsigned first = blockIdx.y*ple_tile_rows;
    #pragma unroll 4
    for (unsigned r = first; r < min(first+ple_tile_rows,rows-9); ++r) step(r);
    if (!first) {
        for (unsigned r = rows-9; r < rows; ++r) {
            step(r);
            history[(pos+r)%9*H4+i] = vn[r*H4+i];
        }
    }
}

__global__ void ple_conv_kernel(const __grid_constant__ Ple op,const float* v,const float* vn) {
    const unsigned i = blockIdx.x*128+threadIdx.x;
    if (i >= H4) return;
    const unsigned begin = op.meta[blockIdx.y].start;
    if (!op.meta[begin].count || !op.meta[begin].state) return;
    auto* history = reinterpret_cast<float*>(op.meta[begin].state+op.offset);
    for (unsigned r = begin; r < begin+op.meta[begin].count; ++r)
        op.convolve(history,r,i,v[r*H4+i],vn[r*H4+i]);
}
#endif

bool run_ple(void* stream,[[maybe_unused]] unsigned rows,unsigned seqs,const Ple& op,
             [[maybe_unused]] float* v,[[maybe_unused]] float* vn,
             [[maybe_unused]] bool linear = false) {
#ifdef __CUDACC__
    auto st = static_cast<cudaStream_t>(stream);
    ple_gate_kernel<<<dim3(4,rows),256,0,st>>>(op,v,vn);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (linear && seqs == 1 && rows >= 64) {
        const dim3 grid((H4+127)/128,ceil_div(rows-9,ple_tile_rows));
        ple_conv_prefill_kernel<<<grid,128,0,st>>>(op,v,vn,rows);
    } else ple_conv_kernel<<<dim3((H4+127)/128,seqs),128,0,st>>>(op,v,vn);
    return cudaGetLastError() == cudaSuccess;
#else
    return run(stream,seqs,4,op);
#endif
}

struct Rope {
    static_assert(head_dim % 4 == 0);
    BatchRow* meta;
    float *qg,*q,*gate,*k,*index;
    HDLAB_HD void operator()(unsigned r,unsigned i) const {
        const auto& rotation = meta[r].rotation;
        const unsigned h = i/Mrope::pairs;
        float* x = h < q_heads ? q+r*Q+h*head_dim : h < q_heads+kv_heads ?
            k+r*K+(h-q_heads)*head_dim : index+(r*5+h-q_heads-kv_heads)*index_dim;
        rotation.rotate(x,i%Mrope::pairs);
        if (h < q_heads) {
#ifdef __CUDA_ARCH__
            if (!((uintptr_t(gate)|uintptr_t(qg))&15u)) {
                const auto* src = reinterpret_cast<const float4*>(qg+2*r*Q+(2*h+1)*head_dim);
                auto* dst = reinterpret_cast<float4*>(gate+r*Q+h*head_dim);
#pragma unroll
                for (unsigned j = i%Mrope::pairs; j < head_dim/4; j += Mrope::pairs)
                    if (gridDim.y > 32) __stcs(dst+j,__ldcs(src+j));
                    else dst[j] = src[j];
                return;
            }
#endif
            for (unsigned j = i%Mrope::pairs; j < head_dim; j += Mrope::pairs)
                gate[r*Q+h*head_dim+j] = qg[2*r*Q+(2*h+1)*head_dim+j];
        }
    }
};
#if defined(__CUDACC__) && HDLAB_FAST_FMAD
// Each warp owns two contiguous 32-float stripes. Warp zero owns all
// rotary pairs. Pairing changes the RMS reduction order in Fast mode.
__global__ __launch_bounds__(128) void qsa_norm_rope_fused_kernel(
    const __grid_constant__ Rope op,const __grid_constant__ Tensor qn,
    const __grid_constant__ Tensor kn,const __grid_constant__ Tensor inorm) {
    static_assert(Mrope::pairs == 32 && head_dim == 256 && index_dim == 128);
    __shared__ float partial[4];
    const unsigned h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    const unsigned warp = t/32, lane = t%32, i = warp*64+lane;
    const bool query = h < q_heads, index = h >= q_heads+kv_heads;
    const unsigned local = query ? h : index ? h-q_heads-kv_heads : h-q_heads;
    const unsigned width = index ? index_dim : head_dim;
    const unsigned offset = r*(query ? Q : index ? 5*index_dim : K)+local*width;
    float* dst = (query ? op.q : index ? op.index : op.k)+offset;
    const float* src = query ? op.qg+2*offset : dst;
    float a = 0.f, b = 0.f;
    if (i < width) {
        a = __ldcs(src+i);
        b = __ldcs(src+i+32);
    }
    if (query) {
        __stcs(op.gate+offset+i,__ldcs(src+head_dim+i));
        __stcs(op.gate+offset+i+32,__ldcs(src+head_dim+i+32));
    }
    const float sum = warp_reduce(::fmaf(b,b,a*a));
    if (!lane) partial[warp] = sum;
    __syncthreads(); // Single-use partials, including two zero warps for index.
    if (i >= width) return;
    const float total = warp_reduce<false,4>(partial[lane%4]);
    const float inv = 1.f/::sqrtf(total/width+1.e-6f);
    const Tensor& gain = query ? qn : index ? inorm : kn;
    const unsigned wi = gain.cols == width ? i : local*width+i;
    a = (a*inv)*gain.gain(wi);
    b = (b*inv)*gain.gain(wi+32);
    if (!warp) {
        const auto phase = op.meta[r].rotation.phase[lane];
        const float x = a;
        a = x*phase.c-b*phase.s;
        b = x*phase.s+b*phase.c;
    }
    __stcs(dst+i,a);
    __stcs(dst+i+32,b);
}

static bool qsa_nr_warp_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_NR_WARP");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
template<bool PackedQ,bool SharedKey = false>
__device__ __forceinline__ void qsa_norm_rope_head(
    const Rope& op,const Tensor& qn,const Tensor& kn,const Tensor& inorm,
    unsigned h,float* key = nullptr) {
    const unsigned r = blockIdx.y, lane = threadIdx.x%32;
#else
template<bool PackedQ = false>
__global__ __launch_bounds__(256, 4) void qsa_norm_rope_warp_kernel(
    const __grid_constant__ Rope op,const __grid_constant__ Tensor qn,
    const __grid_constant__ Tensor kn,const __grid_constant__ Tensor inorm) {
    const unsigned h = blockIdx.x*8+threadIdx.x/32, r = blockIdx.y, lane = threadIdx.x%32;
#endif
    if (h >= q_heads+kv_heads+4) return;
    const bool query = h < q_heads, index = h >= q_heads+kv_heads;
    const unsigned local = query ? h : index ? h-q_heads-kv_heads : h-q_heads;
    const unsigned width = index ? index_dim : head_dim;
    const unsigned offset = r*(query ? Q : index ? 5*index_dim : K)+local*width;
    float* dst = (query ? op.q : index ? op.index : op.k)+offset;
    const float* src = query ? op.qg+2*offset : dst;
    const float* packed = op.qg+offset;
    if (query) {
        const auto* g = reinterpret_cast<const float4*>(src+head_dim)+lane;
        auto* out = reinterpret_cast<float4*>(op.gate+offset)+lane;
        __stcs(out,PackedQ ? dense_bf16_load(packed,head_dim/4+lane) : __ldcs(g));
        __stcs(out+32,PackedQ ? dense_bf16_load(packed,head_dim/4+32+lane) : __ldcs(g+32));
    }

    auto load = [&](unsigned i) {
        return PackedQ && query ? quant::from_bf16(reinterpret_cast<const uint16_t*>(packed)[i]) : __ldcs(src+i);
    };
    const float a = load(lane), b = load(32+lane);
    float sum = ::fmaf(b,b,a*a);
    float4 lo{}, hi{};
    float2 pair{};
    if (index) {
        pair = __ldcs(reinterpret_cast<const float2*>(src+64)+lane);
        sum = ::fmaf(pair.y,pair.y,::fmaf(pair.x,pair.x,sum));
    } else {
        const auto* tail = reinterpret_cast<const float4*>(src+64)+lane;
        lo = PackedQ && query ? dense_bf16_load(packed,16+lane) : __ldcs(tail);
        sum = exact_fma4(sum,lo,lo);
        if (lane < 16) {
            hi = PackedQ && query ? dense_bf16_load(packed,48+lane) : __ldcs(tail+32);
            sum = exact_fma4(sum,hi,hi);
        }
    }
    const float rms2 = warp_reduce(sum)*(index ? 1.f/128 : 1.f/256)+1.e-6f;
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(rms2));

    const Tensor& gain = query ? qn : index ? inorm : kn;
    const unsigned base = gain.cols == width ? 0 : local*width;
    const bool fp32 = gain.type == Dtype::F32;
    const auto* f = reinterpret_cast<const float*>(gain.raw)+base;
    const auto* bf = reinterpret_cast<const uint16_t*>(gain.raw)+base;
    auto norm = [&](float x,unsigned i) {
        return x*inv*(1.f+(fp32 ? f[i] : quant::from_bf16(bf[i])));
    };
    const float x = norm(a,lane), y = norm(b,32+lane);
    const auto phase = op.meta[r].rotation.phase[lane];
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    auto write = [&](auto* out,auto value) {
        if constexpr (SharedKey) *out = value;
        else __stcs(out,value);
    };
    if constexpr (SharedKey) dst = key;
    write(dst+lane,x*phase.c-y*phase.s);
    write(dst+32+lane,x*phase.s+y*phase.c);
#else
    __stcs(dst+lane,x*phase.c-y*phase.s);
    __stcs(dst+32+lane,x*phase.s+y*phase.c);
#endif
    if (index) {
        const unsigned i = 64+2*lane;
        __stcs(reinterpret_cast<float2*>(dst+i),make_float2(norm(pair.x,i),norm(pair.y,i+1)));
    } else {
        auto store = [&](unsigned i,float4 v) {
            float4 g;
            if (fp32) g = __ldg(reinterpret_cast<const float4*>(f+i));
            else {
                const uint2 bits = __ldg(reinterpret_cast<const uint2*>(bf+i));
                g = exact_unpack(bits.x,bits.y);
            }
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            write(reinterpret_cast<float4*>(dst+i),make_float4(
#else
            __stcs(reinterpret_cast<float4*>(dst+i),make_float4(
#endif
                v.x*inv*(1.f+g.x),v.y*inv*(1.f+g.y),v.z*inv*(1.f+g.z),v.w*inv*(1.f+g.w)));
        };
        store(64+4*lane,lo);
        if (lane < 16) store(192+4*lane,hi);
    }
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
template<bool PackedQ = false>
__global__ __launch_bounds__(256, 4) void qsa_norm_rope_warp_kernel(
    const __grid_constant__ Rope op,const __grid_constant__ Tensor qn,
    const __grid_constant__ Tensor kn,const __grid_constant__ Tensor inorm) {
    const unsigned h = blockIdx.x*8+threadIdx.x/32;
    qsa_norm_rope_head<PackedQ>(op,qn,kn,inorm,h);
}
#endif

bool can_use_qsa_warp(Rope op,Tensor qn,Tensor kn,Tensor inorm) {
    auto aligned = [](const Tensor& g) {
        return g.raw && ((g.type == Dtype::F32 && !(uintptr_t(g.raw)&15u)) ||
                         (g.type == Dtype::Bf16 && !(uintptr_t(g.raw)&7u)));
    };
    return qsa_nr_warp_fast() && aligned(qn) && aligned(kn) && aligned(inorm) &&
        !((uintptr_t(op.qg)|uintptr_t(op.q)|uintptr_t(op.gate)|uintptr_t(op.k))&15u) &&
        !(uintptr_t(op.index)&7u);
}

bool launch_qsa_norm_rope(void* stream,unsigned n,Rope op,Tensor qn,Tensor kn,Tensor inorm) {
    if (can_use_qsa_warp(op,qn,kn,inorm)) {
        const dim3 grid(ceil_div(q_heads+kv_heads+4u,8u),n);
        qsa_norm_rope_warp_kernel<<<grid,256,0,static_cast<cudaStream_t>(stream)>>>(op,qn,kn,inorm);
        return cudaGetLastError() == cudaSuccess;
    }
    qsa_norm_rope_fused_kernel<<<dim3(q_heads+kv_heads+4,n),128,0,static_cast<cudaStream_t>(stream)>>>(
        op,qn,kn,inorm);
    return cudaGetLastError() == cudaSuccess;
}
#endif
struct Unpack {
    float *qg,*q;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        q[r*Q+j] = qg[2*r*Q+j+j/head_dim*head_dim];
    }
};
struct Pool {
    BatchRow* meta;
    float *index,*pooled;
    Companion* log;
    unsigned layer;
    uint64_t offset;
    HDLAB_HD void operator()(unsigned seq,unsigned j) const {
        const auto first = meta[seq].start;
        if (!meta[first].count || !meta[first].state) {
            pooled[first*index_dim+j] = 0;
            return;
        }
        auto* hist = reinterpret_cast<RawKeys*>(meta[first].state+offset);
        for (unsigned r = first; r < first+meta[first].count; ++r) {
            const auto& m = meta[r];
            const auto key = index[(5*r+4)*index_dim+j];
            if (m.shadow) log[r].index[layer][j] = key;
            else hist->key[m.pos%pool_ratio][j] = key;
            float total = 0;
            if (m.pos%pool_ratio == pool_ratio-1) {
                for (unsigned t = 0; t < pool_ratio; ++t) {
                    const unsigned p = m.pos+1-pool_ratio+t;
                    total += m.shadow && p >= m.cut ? log[m.ancestor(p)].index[layer][j] :
                             hist->key[t][j];
                }
            }
            pooled[r*index_dim+j] = total/pool_ratio;
        }
    }
};
// Parallel prefill pooling for non-shadow contiguous sequences. Reads incoming
// RawKeys ring read-only across all n rows; PoolPublish commits the final <=4
// raw keys per sequence in a tiny follow-up launch.
struct PoolRows {
    const BatchRow* meta;
    const float* index;
    float* pooled;
    uint64_t offset;
    HDLAB_HD float average(unsigned r,unsigned j) const {
        const auto& m = meta[r];
        float total = 0;
        if (m.pos%pool_ratio == pool_ratio-1) {
            const auto* hist = reinterpret_cast<const RawKeys*>(m.state+offset);
            for (unsigned t = 0; t < pool_ratio; ++t) {
                const unsigned dist = pool_ratio-1-t;
                total += r-m.first >= dist ? index[(5*(r-dist)+4)*index_dim+j] : hist->key[t][j];
            }
        }
        return total/pool_ratio;
    }
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        pooled[r*index_dim+j] = average(r,j);
    }
};
struct PoolPublish {
    const BatchRow* meta;
    const float* index;
    uint64_t offset;
    HDLAB_HD void operator()(unsigned seq,unsigned j) const {
        const auto first = meta[seq].start;
        const auto cnt = meta[first].count;
        if (!cnt || !meta[first].state) return;
        auto* hist = reinterpret_cast<RawKeys*>(meta[first].state+offset);
        const unsigned begin = cnt > pool_ratio ? first+cnt-pool_ratio : first;
        for (unsigned r = begin; r < first+cnt; ++r)
            hist->key[meta[r].pos%pool_ratio][j] = index[(5*r+4)*index_dim+j];
    }
};
template<class P> struct PoolRope {
    BatchRow* meta;
    float* pooled;
    unsigned layer;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        const auto& m = meta[r];
        if (!m.pages || m.pos%pool_ratio != pool_ratio-1) return;
        unsigned off;
        auto* dst = m.page<P>(layer,m.pos,off);
        auto* x = pooled+r*index_dim;
        m.pool.rotate(x,j);
        for (unsigned i = j; i < index_dim; i += Mrope::pairs)
            dst->pooled[off/pool_ratio][i] = x[i];
    }
};
// Publish only accepted private tree vectors. The committed prefix and
// partial pages never contain a sibling's speculative K, V or pooled key.
template<class P> struct Publish {
    BatchRow* meta;
    Accepted path;
    unsigned sources;
    HDLAB_HD void operator()(unsigned i,unsigned j) const {
        const auto& m = meta[path.row(i)];
        const unsigned layer = j/(kv_heads*head_dim);
        if (layer >= sources) return;
        unsigned from;
        const auto* src = m.page<P>(layer,m.pos,from);
        auto* dst = reinterpret_cast<P*>(m.pages[m.pos/page_tokens])+layer;
        const auto to = m.pos%page_tokens;
        j %= kv_heads*head_dim;
        const unsigned h = j/head_dim, col = j%head_dim;
        dst->k[h].data[to][col] = src->k[h].data[from][col];
        dst->v[h].data[to][col] = src->v[h].data[from][col];
        if constexpr (std::is_same_v<P,QsaPage>) {
            if (!col) {
                dst->k[h].scale[to] = src->k[h].scale[from];
                dst->v[h].scale[to] = src->v[h].scale[from];
            }
        }
        if (j < index_dim && to%pool_ratio == pool_ratio-1)
            dst->pooled[to/pool_ratio][j] = src->pooled[from/pool_ratio][j];
    }
};
struct Restore {
    BatchRow* meta;
    Companion* log;
    MtpHidden* saved;
    Accepted path;
    uint64_t ple_offset,mtp_offset,hidden_offset;
    bool bf16_state;
    HDLAB_HD void operator()(unsigned section,unsigned j) const {
        const auto& m = meta[path.first];
        const bool conv = section < gdn_layers, ple = section == gdn_layers;
        const auto source = section-gdn_layers-1;
        const auto width = conv ? channels : ple ? H4 : index_dim;
        if (j >= width) return;
        const auto depth = conv ? 3u : ple ? 9u : pool_ratio;
        const auto offset = conv ? rec_offset(section,bf16_state)+stored_recurrent_bytes(bf16_state) : ple ? ple_offset :
            source == qsa_layers ? mtp_offset : raw_offset(source,bf16_state);
        auto* dst = reinterpret_cast<float*>(m.shadow+offset);
        const auto* src = reinterpret_cast<float*>(m.state+offset);
        for (unsigned t = 0; t < depth; ++t) dst[t*width+j] = src[t*width+j];
        for (unsigned t = 0; t < path.count; ++t) {
            const auto& v = log[path.row(t)];
            dst[(m.pos+t)%depth*width+j] = conv ? v.conv[section][j] :
                ple ? v.ple[j] : v.index[source][j];
        }
        if (ple && hidden_offset && j < hidden) {
            auto* h = reinterpret_cast<MtpHidden*>(m.shadow+hidden_offset);
            const auto& last = saved[path.row(path.count-1)];
            h->values[j] = last.values[j];
            if (!j) { h->cut = last.cut; h->valid = 1; }
        }
    }
};
#ifdef __CUDACC__
struct RestoreDevice {
    Restore restore;
    const ds::DeviceAcceptOut* result;
    HDLAB_HD void operator()(unsigned section,unsigned j) const {
        if (!result->valid || !result->writes) return;
        auto op = restore;
        op.path = {result->first,result->writes,result->path_bits};
        op(section,j);
    }
};

#if HDLAB_ENABLE_DRAFTER || defined(HDLAB_QWEN38_FIXED_TILES)
static __global__ void commit_verify(const ds::DeviceAcceptOut* out,const dspark::VerifyStage* stage,
        drafter::DraftLayout layout,int8_t* codes,float* scales,uint64_t base,ProposeParams* params) {
    const unsigned writes = out->valid ? out->writes : 0;
    const auto cut = base+writes;
    if (!threadIdx.x)
        *params = {codes,scales,cut,out->bonus_root,
                   !writes || out->finish_reason || cut >= context || out->bonus_root >= dspark::V};
    // Eight lanes copy one 128-byte plane. Preserve sink positions across wrap.
    constexpr unsigned lanes = dspark::D/sizeof(uint4);
    for (unsigned i = threadIdx.x; i < writes*layout.planes*lanes; i += blockDim.x) {
        const unsigned plane = i/lanes%layout.planes, row = i/(lanes*layout.planes), lane = i%lanes;
        const unsigned src = plane*stage->rows+row;
        const unsigned dst = plane*layout.physical()+layout.slot(base+row);
        reinterpret_cast<uint4*>(codes)[dst*lanes+lane] =
            reinterpret_cast<const uint4*>(stage->codes)[src*lanes+lane];
        if (!lane) scales[dst] = stage->scales[src];
    }
}
#endif

// Two warps per 256-vector. K and V run concurrently, sharing only the
// final validity check. Preserve the codec's butterfly order and overflow shift.
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
__device__ __forceinline__ void store_kv_head(BatchRow* meta,unsigned layer,unsigned h,
                                               const float* k,const float* v,bool rot) {
#else
__global__ __launch_bounds__(128) void store_kv_tiny(BatchRow* meta,unsigned layer,
                                                     const float* k,const float* v,bool rot) {
#endif
    namespace codec = quant::rht_kv::detail;
    static_assert(head_dim == 256);
    constexpr unsigned dim = head_dim;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
#else
    const unsigned h = blockIdx.x, tid = threadIdx.x, warp = tid/32, lane = tid%32;
#endif
    const unsigned side = tid/64, base = 4*(tid%64);
    unsigned row;
    if (!meta->pages) return;
    auto* page = meta->page<QsaPage>(layer,meta->pos,row);
    auto& plane = side ? page->v[h] : page->k[h];
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    const float* src = (side ? v : k)+base;
#else
    const float* src = (side ? v : k)+h*dim+base;
#endif
    float x[4];
    bool large = false;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        x[i] = src[i];
        large |= codec::needs_shift(x[i]);
    }
    __shared__ unsigned shifts[4], peaks[4];
    __shared__ float4 exchange[128];
    const unsigned shift_mask = __ballot_sync(0xffffffffu,large);
    if (!lane) shifts[warp] = shift_mask;
    __syncthreads();
    if (!side || rot) {
        const bool shift = shift_mask || shifts[warp^1];
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        // Force constant evaluation even when inlining into the larger prologue.
        auto apply_sign = [&]<unsigned I>() {
            constexpr unsigned a = codec::sign_word(I), b = codec::sign_word(I+4);
            constexpr unsigned c = codec::sign_word(I+8), d = codec::sign_word(I+12);
            const unsigned word = base&8 ? (base&4 ? d : c) : (base&4 ? b : a);
            x[I] = quant::as_float(quant::bits(x[I]) ^ ((word >> (base/16)) << 31));
            if (shift) x[I] = quant::mul(x[I],0x1p-9f);
        };
        apply_sign.template operator()<0>();
        apply_sign.template operator()<1>();
        apply_sign.template operator()<2>();
        apply_sign.template operator()<3>();
#else
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            // Select a constant sign word without indexing a local array.
            unsigned word = codec::sign_word(i);
#pragma unroll
            for (unsigned j = 4; j < 16; j += 4)
                if (base%16 == j) word = codec::sign_word(i+j);
            x[i] = quant::as_float(quant::bits(x[i]) ^ ((word >> (base/16)) << 31));
            if (shift) x[i] = quant::mul(x[i],0x1p-9f);
        }
#endif
#pragma unroll
        for (unsigned step = 1; step < 4; step *= 2)
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                if (i & step) continue;
                const float a = x[i], b = x[i+step];
                x[i] = quant::add(a,b);
                x[i+step] = quant::add(a,-b);
            }
#pragma unroll
        for (unsigned step = 1; step < 32; step *= 2)
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const float peer = __shfl_xor_sync(0xffffffffu,x[i],step);
                x[i] = lane & step ? quant::add(peer,-x[i]) : quant::add(x[i],peer);
            }
    }
    exchange[tid] = make_float4(x[0],x[1],x[2],x[3]);
    __syncthreads();
    if (!side || rot) {
        const float4 p = exchange[tid^32];
        const float peer[] = {p.x,p.y,p.z,p.w};
        const bool shift = shift_mask || shifts[warp^1];
        const float norm = codec::normalization<dim>()*(shift ? 512.f : 1.f);
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            x[i] = quant::mul(warp & 1 ? quant::add(peer[i],-x[i]) : quant::add(x[i],peer[i]),norm);
    }
    unsigned peak = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) peak = max(peak,quant::bits(x[i])&0x7fffffffu);
    peak = __reduce_max_sync(0xffffffffu,peak);
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    const float amax = quant::as_float(max(peak,peaks[warp^1]));
    const float scale = codec::vector_scale(amax);
    if (__syncthreads_or(!quant::finite(amax) || scale == 0.f || !plane.row(row))) {
        if (!tid) page->k[h].scale[row] = 0;
        return;
    }
    unsigned packed = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        packed |= unsigned(uint8_t(codec::quantize_one(x[i],scale))) << (8*i);
    *reinterpret_cast<unsigned*>(plane.row(row)+base) = packed;
    if (!base) plane.scale[row] = scale;
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
__global__ __launch_bounds__(128) void store_kv_tiny(BatchRow* meta,unsigned layer,
                                                     const float* k,const float* v,bool rot) {
    const unsigned h = blockIdx.x;
    store_kv_head(meta,layer,h,k+h*head_dim,v+h*head_dim,rot);
}

static bool gdn_ab_decode_overlap() {
    static const bool enabled = fitq10::prefill::enabled_by_default("HDLAB_GDN_AB_DECODE_OVERLAP");
    return enabled;
}

static bool qsa_kvi_bf16tc_overlap() {
    static const bool enabled = fitq10::prefill::enabled_by_default("HDLAB_QSA_KVI_BF16TC_OVERLAP");
    return enabled;
}

static bool rht_bf16_overlap_n32() {
    static const bool enabled = fitq10::prefill::enabled_by_default("HDLAB_RHT_BF16_OVERLAP_N32");
    return enabled;
}

static bool rht_bf16_overlap() {
    static const bool enabled = fitq10::prefill::enabled_by_default("HDLAB_RHT_BF16_OVERLAP");
    return enabled;
}

static bool qsa_combine_epi_v1() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_COMBINE_EPI_V1");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

static bool qsa_prologue_v1() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_PROLOGUE_V1");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

static bool qsa_score_dyn_stride() {
    static const bool enabled = fitq10::prefill::enabled_by_default("HDLAB_QSA_SCORE_DYN_STRIDE");
    return enabled;
}

static bool qsa_prefill_prelude_opt() {
    static const bool enabled = fitq10::prefill::enabled_by_default("HDLAB_QSA_PREFILL_PRELUDE_OPT");
    return enabled;
}

// Four query heads per CTA, then four index queries, one CTA per KV
// head and one ring owner per sequence. Selection remains a later consumer.
constexpr unsigned qsa_query_blocks = q_heads/4;
constexpr unsigned qsa_pool_block = qsa_query_blocks+1+kv_heads;
template<bool PackedQ,bool Parallel = false>
__global__ __launch_bounds__(128) void qsa_prep_kv_prologue_kernel(
    const __grid_constant__ Rope op,const __grid_constant__ Tensor qn,
    const __grid_constant__ Tensor kn,const __grid_constant__ Tensor iq,
    const __grid_constant__ Norm norm,const __grid_constant__ Pool pool,
    const float* v,unsigned seqs,bool rot) {
    static_assert(q_heads%4 == 0 && index_dim == 128 && Mrope::pairs == 32);
    const unsigned block = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    // Decode has one sequence per row. Multi-token prefill stores count
    // only on the first row of each sequence.
    if constexpr (!Parallel)
        if (seqs == gridDim.y && !op.meta[r].count) return;
    if (block <= qsa_query_blocks) {
        const unsigned first = block == qsa_query_blocks ? q_heads+kv_heads : block*4;
        qsa_norm_rope_head<PackedQ>(op,qn,kn,iq,first+tid/32);
    } else if (block < qsa_pool_block) {
        const unsigned h = block-qsa_query_blocks-1;
        __shared__ float4 key[head_dim/4];
        auto* k = reinterpret_cast<float*>(key);
        if (tid < 32) qsa_norm_rope_head<false,true>(op,qn,kn,iq,q_heads+h,k);
        __syncthreads();
        store_kv_head(op.meta+r,pool.layer,h,k,v+r*K+h*head_dim,rot);
    } else if constexpr (Parallel) {
        const auto& m = op.meta[r];
        if (m.pos%pool_ratio != pool_ratio-1) return;
        // Match norm_stripes<1>. Ring updates wait until all CTAs have read history.
        __shared__ float partial[4], pooled[index_dim];
        const float x = PoolRows{op.meta,pool.index,nullptr,pool.offset}.average(r,tid);
        const float inv = norm.inverse(block_reduce(::fmaf(x,x,0.f),partial));
        pooled[tid] = (x*inv)*norm.w.gain(tid);
        __syncthreads();
        if (tid < Mrope::pairs) {
            unsigned off;
            auto* page = m.page<QsaPage>(pool.layer,m.pos,off);
            m.pool.rotate(pooled,tid);
            for (unsigned j = tid; j < index_dim; j += Mrope::pairs)
                page->pooled[off/pool_ratio][j] = pooled[j];
        }
    } else if (r < seqs) {
        // Pool reads only the fifth (raw) index vector. Preserve ring order
        // across multi-token sequences and publish only complete groups.
        pool(r,tid);
        const unsigned first = op.meta[r].start;
        __shared__ float partial[4];
        for (unsigned row = first; row < first+op.meta[first].count; ++row) {
            if (op.meta[row].pos%pool_ratio != pool_ratio-1) continue;
            const unsigned offset = row*index_dim;
            const float x = pool.pooled[offset+tid];
            const float inv = norm.inverse(block_reduce(::fmaf(x,x,0.f),partial));
            norm.store(offset,0,tid,inv);
            __syncthreads();
            if (tid < Mrope::pairs) PoolRope<QsaPage>{op.meta,pool.pooled,pool.layer}(row,tid);
            __syncthreads();
        }
    }
}
#endif

template<class P>
__global__ void store_kv(BatchRow* meta,unsigned layer,const float* k,const float* v,bool rot) {
    const auto r = blockIdx.y, h = blockIdx.x;
    unsigned row;
    if (!meta[r].pages) return;
    auto* p = meta[r].page<P>(layer,meta[r].pos,row);
    k += r*K;
    v += r*K;
    if constexpr (std::is_same_v<P,QsaPage>) {
        quant::rht_kv::Warp<head_dim> key, val;
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            unsigned j = h*head_dim+16*threadIdx.x+i;
            key.values[i] = k[j];
            val.values[i] = v[j];
        }
        key.rotate();
        if (rot) val.rotate();
        if (!key.store_rotated(p->k[h],row) || !val.store_rotated(p->v[h],row)) {
            if (!threadIdx.x) p->k[h].scale[row] = 0;
        }
    } else {
        for (unsigned j = threadIdx.x; j < head_dim; j += blockDim.x) {
            p->k[h].data[row][j] = quant::to_bf16(k[h*head_dim+j]);
            p->v[h].data[row][j] = quant::to_bf16(v[h*head_dim+j]);
        }
    }
}
__device__ __forceinline__ void score_group(unsigned r,unsigned group,const float* index,
                                            const float* key,float* scores,unsigned stride = blocks) {
    float score = 0;
    const unsigned lane = threadIdx.x%32;
    for (unsigned h = 0; h < 4; ++h) {
        float dot = 0;
#pragma unroll
        for (unsigned j = lane; j < index_dim; j += 32) dot += index[(r*5+h)*index_dim+j]*key[j];
#pragma unroll
        for (unsigned step = 16; step; step /= 2) dot += __shfl_xor_sync(0xffffffff,dot,step);
        score += fmaxf(dot,0.f);
    }
    if (!lane) scores[r*stride+group] = score/sqrtf(float(index_dim));
}
template<class P>
__global__ void score_groups(const BatchRow* rows,unsigned layer,const float* index,float* scores,unsigned stride = blocks) {
    const unsigned r = blockIdx.y, group = blockIdx.x*4+threadIdx.x/32;
    const auto& m = rows[r];
    if ((m.pos+1)/4 <= index_top_k || group >= (m.pos+1)/4) return;
    unsigned off;
    const auto* page = m.page<P>(layer,4*group+3,off);
    score_group(r,group,index,page->pooled[off/4],scores,stride);
}
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
inline bool indexer_decode_fast() {
    static const bool enabled = fitq10::prefill::enabled_by_default("HDLAB_INDEXER_DECODE_FAST");
    return enabled;
}

template<class P>
__global__ __launch_bounds__(256,4)
void score_groups_decode_fast(const BatchRow* rows,unsigned layer,const float* index,float* scores,unsigned stride = blocks) {
    constexpr unsigned score_keys = page_tokens/pool_ratio;
    static_assert(index_dim == 128 && pool_ratio == 4 && page_tokens == 64 && score_keys == 16 &&
                  alignof(P) >= alignof(float4) && offsetof(P,pooled)%alignof(float4) == 0);
    // Match score_group: four query heads start at r*5, followed by the key.
    const unsigned r = blockIdx.y, lane = threadIdx.x%32, warp = threadIdx.x/32;
    const auto& m = rows[r];
    const unsigned n_groups = (m.pos+1)/pool_ratio;
    if (n_groups <= index_top_k) return;
    const unsigned num_pages = (n_groups+15)/16;
    if (blockIdx.x >= num_pages) return;

    float q[4][4];
#pragma unroll
    for (unsigned h = 0; h < 4; ++h)
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            q[h][j] = index[(r*5+h)*index_dim+lane+32*j];

    for (unsigned p = blockIdx.x; p < num_pages; p += gridDim.x) {
        const bool flat = !m.branches || (p+1)*page_tokens <= m.cut;
        const P* page = flat ? reinterpret_cast<const P*>(m.pages[p])+layer : nullptr;
#pragma unroll
        for (unsigned k = 0; k < 2; ++k) {
            const unsigned group = p*16+warp+8*k;
            if (group >= n_groups || group >= stride) continue;
            unsigned off = (group&15u)*pool_ratio;
            // A page crossing the cut can contain both committed and branch keys.
            const P* src = flat ? page : m.page<P>(layer,4*group+3,off);
            const float* key = src->pooled[off/pool_ratio];
            float score = 0;
#pragma unroll
            for (unsigned h = 0; h < 4; ++h) {
                float dot = 0;
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) dot += q[h][j]*key[lane+32*j];
#pragma unroll
                for (unsigned step = 16; step; step /= 2) dot += __shfl_xor_sync(0xffffffff,dot,step);
                score += fmaxf(dot,0.f);
            }
            if (!lane) scores[r*stride+group] = score/sqrtf(float(index_dim));
        }
    }
}
#endif
constexpr unsigned score_keys = page_tokens/pool_ratio, score_warps = 8;
template<unsigned PageLog2 = 0>
inline dim3 score_grid(unsigned groups,unsigned n) {
    constexpr unsigned keys = score_keys << PageLog2;
    return dim3((groups+keys-1)/keys,(n+score_rows-1)/score_rows);
}
// One warp scores two queries. Stage 16-byte chunks in MMA bank order.
// Each ldmatrix returns exactly the original lane's two K8 halves.
template<unsigned Pages,class P>
__device__ __forceinline__ void score_page_tc(const P* page,unsigned layer,const BatchRow* rows,
        const float* index,float* scores,unsigned n,unsigned end_max,unsigned limit,unsigned stride = blocks) {
    static_assert(score_rows == 2*score_warps && score_keys == 16);
    __shared__ __align__(16) uint32_t q[score_rows*4][64], k[Pages*score_keys][64];
    const unsigned warp = threadIdx.x/32, lane = threadIdx.x%32;
    const unsigned r0 = blockIdx.y*score_rows, base = blockIdx.x*score_keys*Pages;
    static_assert(sizeof(q)+sizeof(k) <= 32*1024);
    auto stage = [&](uint32_t* dst,unsigned row,float4 v) {
        *reinterpret_cast<uint2*>(dst+hc_pair(row,2*lane)) =
            make_uint2(exact_pair({v.x,v.y}),exact_pair({v.z,v.w}));
    };
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned h = warp*8+i, r = r0+h/4;
        float4 v{};
        if (r < n) v = reinterpret_cast<const float4*>(index+(r*5+h%4)*index_dim)[lane];
        stage(q[h],h,v);
    }
    // Long prefill reuses the query conversion and each B fragment
    // across adjacent pages. The final page pointer may be absent.
    #pragma unroll
    for (unsigned t = 0; t < Pages; ++t) {
        const P* src = page;
        if (t && base+t*score_keys < end_max)
            src = reinterpret_cast<const P*>(rows[r0].pages[blockIdx.x*Pages+t])+layer;
        #pragma unroll
        for (unsigned g = warp; g < score_keys; g += score_warps) {
            float4 v{};
            if (base+t*score_keys+g < end_max) v = reinterpret_cast<const float4*>(src->pooled[g])[lane];
            stage(k[t*score_keys+g],g,v);
        }
    }
    __syncthreads();
    float d[Pages][4]{};
    #pragma unroll
    for (unsigned j = 0; j < 64; j += 8) {
        uint32_t a0,a1,a2,a3,b0,b1;
        exact_ldmatrix_x4(a0,a1,a2,a3,&k[lane%16][hc_pair(lane,j+4*(lane/16))]);
        const auto* ptr = &q[warp*8+lane%8][hc_pair(lane,j+4*((lane/8)%2))];
        exact_ldmatrix_x2(b0,b1,ptr);
        mma_m16n8k16_f32_bf16(d[0][0],d[0][1],d[0][2],d[0][3],a0,a1,a2,a3,b0,b1);
        #pragma unroll
        for (unsigned t = 1; t < Pages; ++t) {
            exact_ldmatrix_x4(a0,a1,a2,a3,&k[t*score_keys+lane%16][hc_pair(lane,j+4*(lane/16))]);
            mma_m16n8k16_f32_bf16(d[t][0],d[t][1],d[t][2],d[t][3],a0,a1,a2,a3,b0,b1);
        }
    }
    // Each warp already loaded the row limits in lanes 0..15.
    const unsigned row = warp*2+(lane%4)/2;
    const unsigned row_limit = Pages > 1 ? __shfl_sync(0xffffffffu,limit,row) : 0;
    const unsigned r = r0+row;
    const unsigned first = base+lane/4+8*(lane%2);
    float result[Pages];
    #pragma unroll
    for (unsigned t = 0; t < Pages; ++t) {
        const float lo = fmaxf(d[t][0],0.f)+fmaxf(d[t][1],0.f);
        const float hi = fmaxf(d[t][2],0.f)+fmaxf(d[t][3],0.f);
        // Send the other lane's half and keep our own. Both destinations
        // get the same ordered sum as two separate XOR reductions.
        const float peer = __shfl_xor_sync(0xffffffffu,lane%2 ? lo : hi,1);
        result[t] = ((lane%2 ? hi : lo)+peer)*(1.f/sqrtf(float(index_dim)));
    }
    if (r >= n) return;
    const unsigned end = Pages > 1 ? row_limit : (rows[r].pos+1)/pool_ratio;
    if (end <= index_top_k) return;
    #pragma unroll
    for (unsigned t = 0; t < Pages; ++t)
        if (first+t*score_keys < end)
            scores[r*stride+first+t*score_keys] = result[t];
}
template<class P,bool TC = false,unsigned PageLog2 = 0>
__global__ __launch_bounds__(score_warps*32,PageLog2 == 2 ? 4 : TC ? 6 : 4)
void score_groups_tiled(const BatchRow* rows,unsigned layer,const float* index,
                        float* scores,unsigned n,unsigned stride = blocks) {
    constexpr unsigned Pages = 1u << PageLog2;
    static_assert(Pages == 1 || (TC && Pages == 4));
    constexpr unsigned mask = 0xffffffffu;
    static_assert(index_dim == 128 && pool_ratio == 4 && score_keys == 16 && score_rows <= 32);
    static_assert(alignof(P) >= alignof(float4) && offsetof(P,pooled)%alignof(float4) == 0);
    const unsigned warp = threadIdx.x/32, lane = threadIdx.x%32;
    const unsigned base = blockIdx.x*score_keys*Pages, r0 = blockIdx.y*score_rows;
    const bool valid = lane < score_rows && r0+lane < n;
    const auto& m = rows[valid ? r0+lane : r0];
    const unsigned limit = valid ? (m.pos+1)/pool_ratio : 0;
    const unsigned end_max = __reduce_max_sync(mask,limit);
    // Every warp examines the same rows, so empty tiles exit block-wide.
    if (end_max <= index_top_k || base >= end_max) return;
    if (!__all_sync(mask,!m.branches && m.pages == rows[r0].pages)) {
        for (unsigned g = warp; g < score_keys*Pages; g += score_warps) {
            const unsigned group = base+g;
            unsigned active = __ballot_sync(mask,limit > index_top_k && group < limit);
            for (; active; active &= active-1) {
                const unsigned r = r0+__ffs(active)-1;
                unsigned off;
                const auto* page = rows[r].page<P>(layer,4*group+3,off);
                score_group(r,group,index,page->pooled[off/4],scores,stride);
            }
        }
        return;
    }
    // Every active row shares this page table.
    const auto* page = reinterpret_cast<const P*>(rows[r0].pages[blockIdx.x*Pages])+layer;
    if constexpr (TC) {
        score_page_tc<Pages>(page,layer,rows,index,scores,n,end_max,limit,stride);
    } else {
        __shared__ float4 keys[score_keys][index_dim/4];
        static_assert(sizeof(keys) <= 48*1024);
        #pragma unroll
        for (unsigned g = warp; g < score_keys; g += score_warps) {
            float4 v{};
            if (base+g < end_max) v = reinterpret_cast<const float4*>(page->pooled[g])[lane];
            keys[g][lane] = v;
        }
        __syncthreads();
        #pragma unroll 1
        for (unsigned r = r0+warp; r < min(r0+score_rows,n); r += score_warps) {
            const unsigned end = (rows[r].pos+1)/pool_ratio;
            if (end <= index_top_k || base >= end) continue;
            // Cache all four heads in 16 lane-local floats across the page.
            float q[4][4];
            #pragma unroll
            for (unsigned h = 0; h < 4; ++h) {
                #pragma unroll
                for (unsigned i = 0; i < 4; ++i)
                    q[h][i] = index[(r*5+h)*index_dim+lane+32*i];
            }
            #pragma unroll 1
            for (unsigned g = 0; g < score_keys && base+g < end; g += 4) {
                // Share each key load across heads. Keep score_group's lane,
                // FMA, XOR reduction and head accumulation order for each key.
                float dot[4][4]{};
                #pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (unsigned k = 0; k < 4; ++k) {
                        const float key = reinterpret_cast<const float*>(keys[g+k])[lane+32*i];
                        #pragma unroll
                        for (unsigned h = 0; h < 4; ++h) dot[h][k] += q[h][i]*key;
                    }
                }
                #pragma unroll
                for (unsigned k = 0; k < 4; ++k) {
                    float score = 0;
                    #pragma unroll
                    for (unsigned h = 0; h < 4; ++h)
                        score += fmaxf(warp_reduce(dot[h][k]),0.f);
                    if (lane == k && base+g+k < end)
                        scores[r*stride+base+g+k] = score/sqrtf(float(index_dim));
                }
            }
        }
    }
}
__device__ __forceinline__ unsigned groups_above_bin(unsigned count,unsigned* totals,
                                                     unsigned lane,unsigned warp) {
    // Inclusive suffix within each warp, plus all higher-numbered warps.
    unsigned suffix = count;
    #pragma unroll
    for (unsigned step = 1; step < 32; step *= 2) {
        const unsigned next = __shfl_down_sync(0xffffffffu,suffix,step);
        if (lane+step < 32) suffix += next;
    }
    if (!lane) totals[warp] = suffix;
    __syncthreads();
    const unsigned upper = lane < 8 && lane > warp ? totals[lane] : 0;
    return suffix-count+__reduce_add_sync(0xffffffffu,upper);
}
// Find the kth largest nonnegative float by a four-pass radix selection.
// Stable parallel compaction breaks threshold ties by the lowest block ID
// and emits chronological keys, as in ref_model.cpp.
__global__ void select_groups_kernel(const BatchRow* rows,const float* all,Selection* out,unsigned limit,unsigned stride = blocks) {
    const unsigned r = blockIdx.x, n = (rows[r].pos+1)/4, tid = threadIdx.x;
    if (n <= limit) return;
    const float* x = all+r*stride;
    const unsigned lane = tid%32, warp = tid/32;
    __shared__ unsigned hist[256], totals[8], prefix, remaining;
    if (!tid) { prefix = 0; remaining = limit; }
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        // Each bin has a single reader/clearer. This fence also publishes
        // the winning prefix and remaining rank from the previous pass.
        hist[tid] = 0;
        __syncthreads();
        const auto key = prefix;
        for (unsigned i = tid; i < n; i += 256) {
            auto b = __float_as_uint(x[i]);
            if ((b&mask) == key) {
                const unsigned bin = (b>>shift)&255;
                const unsigned peers = __match_any_sync(__activemask(),bin);
                if (lane == unsigned(__ffs(peers)-1)) atomicAdd(&hist[bin],unsigned(__popc(peers)));
            }
        }
        __syncthreads();
        const unsigned count = hist[tid];
        const unsigned above = groups_above_bin(count,totals,lane,warp);
        const auto target = remaining;
        __syncthreads();
        if (above < target && target <= above+count) {
            prefix = key|(tid<<shift);
            remaining = target-above;
        }
        mask |= 255u<<shift;
    }
    __syncthreads();
    const float threshold = __uint_as_float(prefix);
    const unsigned quota = remaining;
    unsigned ties = 0, greater = 0;
    for (unsigned base = 0; base < n; base += 256) {
        const unsigned i = base+tid;
        const float v = i < n ? x[i] : -1.f;
        // Pack only tile-local counts (<=256), never a whole context.
        // Chronological offset = earlier greater + min(earlier equal,quota).
        const unsigned eq = __ballot_sync(0xffffffffu,v == threshold);
        const unsigned gt = __ballot_sync(0xffffffffu,v > threshold);
        if (!lane) totals[warp] = __popc(eq) | (__popc(gt)<<16);
        __syncthreads();
        const unsigned pair = lane < 8 ? totals[lane] : 0;
        const unsigned before = __reduce_add_sync(0xffffffffu,lane < warp ? pair : 0u);
        const unsigned tile = __reduce_add_sync(0xffffffffu,pair);
        const unsigned lower = (1u<<lane)-1;
        const unsigned rank = ties+(before&65535)+__popc(eq&lower);
        const unsigned offset = greater+(before>>16)+__popc(gt&lower)+min(rank,quota);
        if (v > threshold || (v == threshold && rank < quota)) out[r*limit+offset] = {v,i};
        ties += tile&65535;
        greater += tile>>16;
        __syncthreads();
        if (greater+min(ties,quota) == limit) break;
    }
}
// One warp owns a contiguous run of groups. Cache up to 32 stripes
// per warp in registers, then stream longer contexts (Stripes == 0).
template<unsigned Stripes>
__global__ __launch_bounds__(256,4)
void select_groups_prefill(const BatchRow* rows,const float* all,Selection* out,unsigned limit,unsigned stride = blocks) {
    const unsigned r = blockIdx.x, n = (rows[r].pos+1)/pool_ratio, tid = threadIdx.x;
    if (!limit || n <= limit) return;
    constexpr unsigned full = 0xffffffffu;
    const unsigned lane = tid%32, warp = tid/32;
    __shared__ unsigned hist[256], totals[8], prefix, remaining;
    const unsigned span = Stripes ? Stripes : (n+255)/256;
    const unsigned first = warp*span*32+lane;
    float cached[Stripes ? Stripes : 1];
    auto read = [&](unsigned j) {
        const unsigned i = first+32*j;
        // Keep valid scores in the nonnegative radix domain, including
        // signed zero and NaNs. Only padding may have its sign bit set.
        return i < n ? fmaxf(0.f,all[r*stride+i]) : -1.f;
    };
#pragma unroll
    for (unsigned j = 0; j != Stripes; ++j) cached[j] = read(j);
    auto score = [&](unsigned j) {
        if constexpr (Stripes) return cached[j];
        else return read(j);
    };
    // Only the exponent byte is heavily contended. Combine its votes
    // within each warp, then use single shared adds for matching mantissas.
    hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < span; ++j) {
        const unsigned bin = __float_as_uint(score(j))>>24;
        const unsigned peers = __match_any_sync(full,bin);
        if (bin < 128 && lane == unsigned(__ffs(peers)-1))
            atomicAdd(&hist[bin],unsigned(__popc(peers)));
    }
    unsigned key = 0, target = limit;
#pragma unroll 1
    for (int shift = 24; ; shift -= 8) {
        __syncthreads();
        const unsigned count = hist[tid];
        hist[tid] = 0;
        const unsigned above = groups_above_bin(count,totals,lane,warp);
        if (above < target && target <= above+count) {
            prefix = key|(tid<<shift);
            // If the entire boundary bin fits, its lower bound is already
            // an exact cutoff. Only a partially selected bin needs refinement.
            remaining = target == above+count ? 0 : target-above;
        }
        __syncthreads();
        key = prefix;
        target = remaining;
        if (!shift || !target) break;
        const unsigned mask = full<<shift;
#pragma unroll
        for (unsigned j = 0; j < span; ++j) {
            const unsigned bits = __float_as_uint(score(j));
            if ((bits&mask) == key) atomicAdd(&hist[(bits>>(shift-8))&255],1u);
        }
    }
    const float threshold = __uint_as_float(key);
    const unsigned quota = target ? target : limit;
    // Each warp covers at most 8192 scores. Only the exclusive prefix
    // is packed, so even 65536 equal scores cannot overflow either field.
    static_assert(blocks <= 65536 && Stripes <= 32);
    unsigned local = 0;
#pragma unroll
    for (unsigned j = 0; j < span; ++j) {
        const float v = score(j);
        local += unsigned(v == threshold)+(unsigned(v > threshold)<<16);
    }
    const unsigned total = __reduce_add_sync(full,local);
    if (!lane) totals[warp] = total;
    __syncthreads();
    const unsigned before = __reduce_add_sync(full,lane < warp ? totals[lane] : 0u);
    unsigned ties = before&65535, greater = before>>16;
    const unsigned lower = (1u<<lane)-1;
#pragma unroll
    for (unsigned j = 0; j < span; ++j) {
        const float v = score(j);
        const unsigned eq = __ballot_sync(full,v == threshold);
        const unsigned gt = __ballot_sync(full,v > threshold);
        const unsigned rank = ties+__popc(eq&lower);
        const unsigned offset = greater+__popc(gt&lower)+min(rank,quota);
        if (v > threshold || (v == threshold && rank < quota))
            out[r*limit+offset] = {v,first+32*j};
        ties += __popc(eq);
        greater += __popc(gt);
    }
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
static bool score_r32_p32_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_SCORE_R32_P32");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

template<class P,unsigned OuterK>
__global__ __launch_bounds__(256,3)
void score_groups_r32_p32_kernel(const BatchRow* rows,unsigned layer,const float* index,
                                 float* scores,unsigned n,unsigned stride = blocks) {
    constexpr unsigned mask = 0xffffffffu;
    static_assert(index_dim == 128 && pool_ratio == 4 && score_keys == 16 && blocks%4 == 0);
    const unsigned warp = threadIdx.x/32, lane = threadIdx.x%32;
    constexpr unsigned PoolsPerCta = 64u*OuterK, PagesPerCta = 4u*OuterK;
    const unsigned base = blockIdx.x*PoolsPerCta, r0 = blockIdx.y*32u;
    const bool valid = r0+lane < n;
    const auto& m = rows[valid ? r0+lane : r0];
    const unsigned limit = valid ? (m.pos+1)/pool_ratio : 0;
    const unsigned end_max = __reduce_max_sync(mask,limit);
    // Every warp examines the same rows, so empty tiles exit block-wide.
    if (end_max <= index_top_k || base >= end_max) return;
    if (!__all_sync(mask,!m.branches && m.pages == rows[r0].pages)) {
        for (unsigned g = warp; g < PoolsPerCta; g += score_warps) {
            const unsigned group = base+g;
            unsigned active = __ballot_sync(mask,limit > index_top_k && group < limit);
            for (; active; active &= active-1) {
                const unsigned r = r0+__ffs(active)-1;
                unsigned off;
                const auto* page = rows[r].page<P>(layer,4*group+3,off);
                score_group(r,group,index,page->pooled[off/4],scores,stride);
            }
        }
        return;
    }

    __shared__ __align__(16) uint32_t q[128][64], k[64][64];
    static_assert(sizeof(q)+sizeof(k) == 49152);
    auto stage = [&](uint32_t* dst,unsigned row,float4 v) {
        *reinterpret_cast<uint2*>(dst+hc_pair(row,2*lane)) =
            make_uint2(exact_pair({v.x,v.y}),exact_pair({v.z,v.w}));
    };
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned h = warp*16+i, r = r0+h/4;
        float4 v{};
        if (r < n) v = reinterpret_cast<const float4*>(index+(r*5+h%4)*index_dim)[lane];
        stage(q[h],h,v);
    }

    // Reuse four rows per warp across OuterK batches of four pages.
    #pragma unroll 1
    for (unsigned ok = 0; ok < OuterK; ++ok) {
        const unsigned kbase = base+ok*64;
        if (kbase >= end_max) break;
        if (ok) __syncthreads(); // Finish reading the previous score overlay.
        #pragma unroll
        for (unsigned t = 0; t < 4; ++t) {
            #pragma unroll
            for (unsigned g = warp; g < 16; g += 8) {
                float4 v{};
                if (kbase+t*16+g < end_max) {
                    const auto* page = reinterpret_cast<const P*>(rows[r0].pages[blockIdx.x*PagesPerCta+ok*4+t])+layer;
                    v = reinterpret_cast<const float4*>(page->pooled[g])[lane];
                }
                stage(k[t*16+g],g,v);
            }
        }
        __syncthreads();
        float d[2][4][4]{};
        #pragma unroll
        for (unsigned j = 0; j < 64; j += 8) {
            uint32_t b[2][2];
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i)
                exact_ldmatrix_x2(b[i][0],b[i][1],&q[warp*16+i*8+lane%8][hc_pair(lane,j+4*((lane/8)%2))]);
            #pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                uint32_t a0,a1,a2,a3;
                exact_ldmatrix_x4(a0,a1,a2,a3,&k[t*16+lane%16][hc_pair(lane,j+4*(lane/16))]);
                #pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    auto& v = d[i][t];
                    mma_m16n8k16_f32_bf16(v[0],v[1],v[2],v[3],a0,a1,a2,a3,b[i][0],b[i][1]);
                }
            }
        }
        // Transpose the MMA results in the now unused key tile.
        __syncthreads();
        float* tile = reinterpret_cast<float*>(k);
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned row = warp*4+i*2+(lane%4)/2;
            #pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                const auto& v = d[i][t];
                const float lo = fmaxf(v[0],0.f)+fmaxf(v[1],0.f);
                const float hi = fmaxf(v[2],0.f)+fmaxf(v[3],0.f);
                const float peer = __shfl_xor_sync(mask,lane%2 ? lo : hi,1);
                tile[row*64+t*16+lane/4+8*(lane%2)] = ((lane%2 ? hi : lo)+peer)*(1.f/sqrtf(float(index_dim)));
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned row = half*16+threadIdx.x/16, col = lane%16*4;
            const unsigned end = __shfl_sync(mask,limit,row);
            if (end <= index_top_k || kbase+col >= end) continue;
            float* dst = scores+(r0+row)*stride+kbase+col;
            const float* src = tile+row*64+col;
            if (kbase+col+4 <= end)
                __stcs(reinterpret_cast<float4*>(dst),*reinterpret_cast<const float4*>(src));
            else
                for (unsigned c = 0; kbase+col+c < end; ++c) dst[c] = src[c];
        }
    }
}

template<class P>
void launch_score_r32(const BatchRow* meta,unsigned layer,const float* index,float* scores,
                      unsigned count,unsigned groups,cudaStream_t stream,unsigned stride = blocks) {
    auto launch = [&]<unsigned OuterK>() {
        const dim3 grid(ceil_div(groups,64u*OuterK),ceil_div(count,32));
        score_groups_r32_p32_kernel<P,OuterK><<<grid,256,0,stream>>>(meta,layer,index,scores,count,stride);
    };
    // Use smaller tiles on short prefixes to expose more independent CTAs.
    if (groups < 2048) launch.template operator()<2>();
    else if (groups < 4096) launch.template operator()<4>();
    else launch.template operator()<8>();
}

static bool select_64k_512t_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_SELECT_64K_512T");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

template<unsigned Warps>
__device__ __forceinline__ unsigned groups_above_bin_warps(unsigned count,unsigned* totals,
                                                     unsigned lane,unsigned warp) {
    // Inclusive suffix within each warp, plus all higher-numbered warps.
    unsigned suffix = count;
    #pragma unroll
    for (unsigned step = 1; step < 32; step *= 2) {
        const unsigned next = __shfl_down_sync(0xffffffffu,suffix,step);
        if (lane+step < 32) suffix += next;
    }
    if (!lane) totals[warp] = suffix;
    __syncthreads();
    const unsigned upper = lane < Warps && lane > warp ? totals[lane] : 0;
    return suffix-count+__reduce_add_sync(0xffffffffu,upper);
}

// Each warp owns consecutive stripes of 128 groups. Stripes4 == 0
// streams the same layout on each pass for rows too large to cache.
template<unsigned Warps,unsigned Stripes4>
__device__ __forceinline__ void select_vector_groups(unsigned n,const float* src,Selection* out,unsigned limit) {
    static_assert(Warps == 16 || Warps == 32);
    constexpr unsigned full = 0xffffffffu;
    const unsigned tid = threadIdx.x, lane = tid%32, warp = tid/32;
    __shared__ unsigned hist[256], totals[Warps], prefix, remaining;
    const unsigned stripes = Stripes4 ? Stripes4 : (n+Warps*128-1)/(Warps*128);
    const unsigned first = (warp*stripes*32+lane)*4;
    auto load = [&](unsigned j) {
        const unsigned base = first+128*j;
        float4 v{};
        if (blocks%4 == 0 && !(uintptr_t(src)&15u) && base+4 <= n)
            v = __ldcs(reinterpret_cast<const float4*>(src+base));
        else {
            if (base < n) v.x = src[base];
            if (base+1 < n) v.y = src[base+1];
            if (base+2 < n) v.z = src[base+2];
            if (base+3 < n) v.w = src[base+3];
        }
        return make_float4(base < n ? fmaxf(0.f,v.x) + 0.f : -1.f,
                                base+1 < n ? fmaxf(0.f,v.y) + 0.f : -1.f,
                                base+2 < n ? fmaxf(0.f,v.z) + 0.f : -1.f,
                                base+3 < n ? fmaxf(0.f,v.w) + 0.f : -1.f);
    };
    float4 cached[Stripes4 ? Stripes4 : 1];
    if constexpr (Stripes4) {
#pragma unroll
        for (unsigned j = 0; j < Stripes4; ++j) cached[j] = load(j);
    }
    auto stripe = [&](unsigned j) {
        if constexpr (Stripes4) return cached[j];
        else return load(j);
    };
    auto score = [](float4 v,unsigned c) {
        return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w;
    };
    // Only the exponent byte is heavily contended. Combine its votes
    // within each warp, then use single shared adds for matching mantissas.
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < stripes; ++j) {
        const float4 values = stripe(j);
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const unsigned bin = __float_as_uint(score(values,c))>>24;
            const unsigned peers = __match_any_sync(full,bin);
            if (bin < 128 && lane == unsigned(__ffs(peers)-1))
                atomicAdd(&hist[bin],unsigned(__popc(peers)));
        }
    }
    unsigned key = 0, target = limit;
#pragma unroll 1
    for (int shift = 24; ; shift -= 8) {
        __syncthreads();
        const unsigned count = tid < 256 ? hist[tid] : 0;
        if (tid < 256) hist[tid] = 0;
        const unsigned above = groups_above_bin_warps<Warps>(count,totals,lane,warp);
        if (above < target && target <= above+count) {
            prefix = key|(tid<<shift);
            // If the entire boundary bin fits, its lower bound is already
            // an exact cutoff. Only a partially selected bin needs refinement.
            remaining = target == above+count ? 0 : target-above;
        }
        __syncthreads();
        key = prefix;
        target = remaining;
        if (!shift || !target) break;
        const unsigned mask = full<<shift;
#pragma unroll
        for (unsigned j = 0; j < stripes; ++j) {
            const float4 values = stripe(j);
#pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                const unsigned bits = __float_as_uint(score(values,c));
                if ((bits&mask) == key) atomicAdd(&hist[(bits>>(shift-8))&255],1u);
            }
        }
    }
    const float threshold = __uint_as_float(key);
    const unsigned quota = target ? target : limit;
    static_assert(blocks <= 65536);
    unsigned local = 0;
#pragma unroll
    for (unsigned j = 0; j < stripes; ++j) {
        const float4 values = stripe(j);
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const float v = score(values,c);
            local += unsigned(v == threshold)+(unsigned(v > threshold)<<16);
        }
    }
    const unsigned total = __reduce_add_sync(full,local);
    if (!lane) totals[warp] = total;
    __syncthreads();
    const unsigned before = __reduce_add_sync(full,lane < warp ? totals[lane] : 0u);
    // Scan contiguous float4s in lane order, then visit components in order.
    // Only exclusive counts are unpacked, so even 65536 ties fit before the last float4.
    unsigned prior = before;
#pragma unroll
    for (unsigned j = 0; j < stripes; ++j) {
        const float4 values = stripe(j);
        unsigned own = 0;
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const float v = score(values,c);
            own += unsigned(v == threshold)+(unsigned(v > threshold)<<16);
        }
        unsigned prefix4 = own;
#pragma unroll
        for (unsigned step = 1; step < 32; step *= 2) {
            const unsigned left = __shfl_up_sync(full,prefix4,step);
            if (lane >= step) prefix4 += left;
        }
        const unsigned offset = prior+prefix4-own;
        prior += __shfl_sync(full,prefix4,31);
        unsigned rank = offset&65535, above = offset>>16;
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            const float v = score(values,c);
            if (v > threshold || (v == threshold && rank < quota))
                out[above+min(rank,quota)] = {v,first+128*j+c};
            rank += v == threshold;
            above += v > threshold;
        }
    }
}

template<unsigned Stripes4>
__global__ __launch_bounds__(512,Stripes4 == 16 ? 1 : 2)
void select_groups_prefill_512t(const BatchRow* rows,const float* all,Selection* out,unsigned limit,unsigned stride = blocks) {
    const unsigned r = blockIdx.x, n = (rows[r].pos+1)/pool_ratio;
    if (!limit || n <= limit) return;
    select_vector_groups<16,Stripes4>(n,all+r*stride,out+r*limit,limit);
}

template<unsigned Stripes4>
__device__ __forceinline__ void select_1024t_cached(unsigned n,const float* src,Selection* out,unsigned limit) {
    select_vector_groups<32,Stripes4>(n,src,out,limit);
}

__global__ __launch_bounds__(1024,1)
void select_groups_decode_1024t(const BatchRow* rows,const float* all,Selection* out,unsigned limit,unsigned stride = blocks) {
    const unsigned r = blockIdx.x, n = (rows[r].pos+1)/pool_ratio;
    if (!limit || n <= limit) return;
    const float* src = all+r*stride;
    out += r*limit;
    if (n <= 4096) select_1024t_cached<1>(n,src,out,limit);
    else if (n <= 8192) select_1024t_cached<2>(n,src,out,limit);
    else if (n <= 16384) select_1024t_cached<4>(n,src,out,limit);
    else select_vector_groups<32,0>(n,src,out,limit);
}
#endif

void launch_select_prefill(cudaStream_t st,unsigned count,unsigned groups,const BatchRow* meta,
                           const float* scores,Selection* selected,unsigned limit,unsigned stride = blocks) {
    if (groups <= 1024)
        select_groups_prefill<4><<<count,256,0,st>>>(meta,scores,selected,limit,stride);
    else if (groups <= 2048)
        select_groups_prefill<8><<<count,256,0,st>>>(meta,scores,selected,limit,stride);
    else if (groups <= 4096)
        select_groups_prefill<16><<<count,256,0,st>>>(meta,scores,selected,limit,stride);
    else if (groups <= 8192)
        select_groups_prefill<32><<<count,256,0,st>>>(meta,scores,selected,limit,stride);
    else
        select_groups_prefill<0><<<count,256,0,st>>>(meta,scores,selected,limit,stride);
}
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
static bool configure_mup() {
    (void)mup::mup_n128_fast();
    using mup::hc_mup_mix_h4_kernel;
    const void* kernels[] = {
        reinterpret_cast<const void*>(hc_mup_mix_h4_kernel<true,false,false>),
        reinterpret_cast<const void*>(hc_mup_mix_h4_kernel<true,true,false>),
        reinterpret_cast<const void*>(hc_mup_mix_h4_kernel<false,true,true>),
        reinterpret_cast<const void*>(hc_mup_mix_h4_kernel<true,true,true>),
        reinterpret_cast<const void*>(hc_mup_mix_h4_kernel<false,true,false>)};
    for (auto fn : kernels) {
        if (cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,mup::smem) != cudaSuccess ||
            cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) != cudaSuccess) return false;
    }
    using mup::hc_mup_mix_h4_n128_kernel;
    const void* kernels_n128[] = {
        reinterpret_cast<const void*>(hc_mup_mix_h4_n128_kernel<true,false,false>),
        reinterpret_cast<const void*>(hc_mup_mix_h4_n128_kernel<true,true,false>),
        reinterpret_cast<const void*>(hc_mup_mix_h4_n128_kernel<false,true,true>),
        reinterpret_cast<const void*>(hc_mup_mix_h4_n128_kernel<true,true,true>),
        reinterpret_cast<const void*>(hc_mup_mix_h4_n128_kernel<false,true,false>)};
    for (auto fn : kernels_n128) {
        if (cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,mup::smem_n128) != cudaSuccess ||
            cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) != cudaSuccess) return false;
    }
    return true;
}
#endif
template<class... Ops> bool configure_forward() {
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    (void)qsa_prologue_v1();
    (void)qsa_prefill_prelude_opt();
    (void)qsa_score_dyn_stride();
    (void)qsa_combine_epi_v1();
    (void)gdn_ab_decode_overlap();
    (void)qsa_kvi_bf16tc_overlap();
    (void)rht_bf16_overlap();
    (void)rht_bf16_overlap_n32();
    configure_qsa_splits();
    (void)routed::small_moe_v3();
    (void)prefill_shared_late_join();
    (void)qsa_skip_dense_score();
    (void)indexer_decode_fast();
    (void)routed::rs_wave_split();
    (void)fitq10::prefill::moe_sched_v2();
    (void)fitq10::prefill::gate128_t4_interleave();
    (void)fitq10::prefill::gate128_fast();
    (void)fitq10::prefill::moe_multi_stream_mode();
    (void)fitq10::prefill::plain8_atomic_evict();
    (void)fitq10::prefill::prefill_high_only();
#endif
#if HDLAB_FAST_FMAD
    (void)fitq10::qsa_norm_rope_fuse();
    (void)gdn_decode_fuse();
    (void)decode_fast();
    (void)tiny_decode_fast();
    (void)routed::decode_options();
    (void)routed::rs_fast();
    (void)gdn_rht_fast();
    (void)fast_swiglu();
    (void)qsa_nr_warp_fast();
    (void)fitq10::sm80::dense_out_bf16_fast();
    (void)gdn_bf16_conv_fast();
    (void)routed::prefill_moe_tail_fast();
    (void)routed::rs_down_direct();
    (void)routed::prefill_tail_down_direct();
#endif
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    (void)packed_decode_flags();
    for (unsigned n : {16u,32u})
        if (configure_sm80_kernel_attrs(reinterpret_cast<const void*>(bf16_gemv::split_k_kernel(n)),0)
            != cudaSuccess) return false;
    for (unsigned m : {8u,16u,32u}) {
        for (unsigned n : {16u,32u}) {
            auto single = bf16_gemv::packed_kernel<false,float>(m,n);
            auto fused = bf16_gemv::packed_kernel<true,__nv_bfloat16>(m,n);
            if (configure_sm80_kernel_attrs(reinterpret_cast<const void*>(single),0) != cudaSuccess ||
                configure_sm80_kernel_attrs(reinterpret_cast<const void*>(fused),0) != cudaSuccess)
                return false;
        }
    }
    (void)routed::prefill_tail_opt();
    (void)prefill_mup_zero_fuse();
    (void)decode_bf16_fuse();
    (void)moe_combine_fuse();
    (void)hc_prefill_320_enabled();
    (void)hyper_bf16_enabled();
    (void)route_small_input_fuse();
    (void)router_redux_fast();
    (void)routed::moe_mid_bf16_fast();
    (void)routed::rht_1warp_fast();
    (void)hc_i8tc();
    (void)hc_mup_fused_h4();
    (void)hc_mix_fuse();
    (void)attn_pack_fuse();
    (void)mlp_bf16_x();
    (void)hc_prefill_fast();
    if (!configure_mup()) return false;
    (void)hc_down_n1_fast();
    if (cudaFuncSetAttribute(hc_up_mix_gemv_n1_bf16_kernel,cudaFuncAttributePreferredSharedMemoryCarveout,25)
        != cudaSuccess) return false;
    (void)hc_plugin_v1();
    (void)hc_warpnorm_batch();
    (void)hc_packed_n16_fast();
    (void)hc_down_n32_fast(); // Cache the environment before seal and graph capture.
    (void)score_r32_p32_fast();
    (void)select_64k_512t_fast();
#endif
    if (cudaFuncSetAttribute(hc_up_mix_gemv_n1_kernel,cudaFuncAttributePreferredSharedMemoryCarveout,25)
        != cudaSuccess) return false;
    const void* kernels[] = {reinterpret_cast<const void*>(apply<Ops>)...,
        reinterpret_cast<const void*>(router_topk_kernel<experts,top_k,true>),
        reinterpret_cast<const void*>(router_topk_decode_kernel<experts,top_k,false,BatchRow>),
        reinterpret_cast<const void*>(router_topk_decode_kernel<experts,top_k,true,BatchRow>),
#ifndef HDLAB_MODEL_QWEN4_35B
        reinterpret_cast<const void*>(router_topk_prefill_kernel),
#endif
        reinterpret_cast<const void*>(exact_bf16_tc_m8_kernel<8>),
        reinterpret_cast<const void*>(exact_bf16_tc_m8_kernel<16>),
        reinterpret_cast<const void*>(shared_gate_up_swiglu_tc_kernel<8>),
        reinterpret_cast<const void*>(shared_gate_up_swiglu_tc_kernel<16>),
        reinterpret_cast<const void*>(shared_gate_up_swiglu_tc_kernel<32>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_gemv_halfwarp_kernel<1>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_gemv_halfwarp_kernel<2>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_gemv_warp1_kernel<1>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_gemv_warp1_kernel<2>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_gemv_warp2_kernel<1,1>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_gemv_warp2_kernel<2,1>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_gemv_warp2_kernel<1,2>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_gemv_warp2_kernel<2,2>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_tc_m8_batch_kernel<8>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_tc_m8_batch_kernel<16>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_tc_m8_batch_kernel<32>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_tc_split_batch_kernel<4>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_tc_split_batch_kernel<8>),
        reinterpret_cast<const void*>(bf16_gemv::bf16_tc_split_batch_kernel<16>),
        reinterpret_cast<const void*>(exact_gemv_small_m_kernel),
        reinterpret_cast<const void*>(inject4_kernel),
        reinterpret_cast<const void*>(exact_gemv_warp1_kernel),
        reinterpret_cast<const void*>(exact_gemv_warp8_kernel),
        reinterpret_cast<const void*>(exact_gemm_tiled_kernel),
        reinterpret_cast<const void*>(exact_split_gemv_kernel),
        reinterpret_cast<const void*>(exact_bf16_tc_kernel<4>),
        reinterpret_cast<const void*>(exact_bf16_tc_kernel<8>),
        reinterpret_cast<const void*>(exact_bf16_tc_kernel<16>),
        reinterpret_cast<const void*>(exact_bf16_tc_smem_kernel<16,64,false>),
        reinterpret_cast<const void*>(exact_bf16_tc_smem_kernel<16,32,true>),
        reinterpret_cast<const void*>(exact_bf16_tc_smem_kernel<16,64,true>),
        reinterpret_cast<const void*>(exact_bf16_tc_kernel<4,true>),
        reinterpret_cast<const void*>(exact_bf16_tc_kernel<8,true>),
        reinterpret_cast<const void*>(exact_bf16_tc_kernel<16,true>),
        reinterpret_cast<const void*>(exact_bf16_tc_64x64_kernel<true>),
        reinterpret_cast<const void*>(exact_bf16_tc_64x64_kernel<false>),
#if HDLAB_FAST_FMAD
        reinterpret_cast<const void*>(conv_prefill_vec_kernel<true,true>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<true,true>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<true>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<false,true>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<false>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<false,true,true>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<false,true,true,true>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<false,true,false,true>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<false,false,false,true>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<true,false,false,false,true>),
        reinterpret_cast<const void*>(gdn_norm_rht128_fast_kernel<false,false,false,false,true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_fast_kernel<false,true,true,true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_fast_kernel<false,true,false,true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_fast_kernel<false,false,false,true>),
        reinterpret_cast<const void*>(conv_decode),
        reinterpret_cast<const void*>(conv_prep_decode_kernel),
        reinterpret_cast<const void*>(gdn_norm_rht2048_fast_kernel<false,true,true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_fast_kernel<true,true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_fast_kernel<true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_fast_kernel<false,true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_fast_kernel<false>),
        reinterpret_cast<const void*>(conv_prefill_vec256_bf16_kernel<false>),
        reinterpret_cast<const void*>(conv_prefill_vec256_bf16_kernel<true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_kernel<false,true,true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_kernel<true,true>),
#ifdef HDLAB_QWEN38_FIXED_TILES
        reinterpret_cast<const void*>(decode_gate_router<1>),
        reinterpret_cast<const void*>(decode_gate_router<4>),
        reinterpret_cast<const void*>(decode_shared_down<1>),
        reinterpret_cast<const void*>(decode_shared_down<4>),
        reinterpret_cast<const void*>(hc_norm_small_kernel<HcInput,true,true>),
        reinterpret_cast<const void*>(hc_norm_small_kernel<Inject,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_decode_kernel<false,true,false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_decode_kernel<true,true,false,true>),
        reinterpret_cast<const void*>(hc_norm_small_kernel<HcInput,true>),
        reinterpret_cast<const void*>(hc_norm_small_kernel<Inject,true>),
        reinterpret_cast<const void*>(hc_norm_inject_decode_kernel<false,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_decode_kernel<true,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_decode_kernel<false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_decode_kernel<true,true>),
        reinterpret_cast<const void*>(hc_up_mix<16,true>),
        reinterpret_cast<const void*>(hc_up_mix<32,true>),
        reinterpret_cast<const void*>(hc_up_pack<16,true>),
        reinterpret_cast<const void*>(hc_down_gemv_n1_kernel),
        reinterpret_cast<const void*>(hc_down_gemv_n1_i8_kernel),
        reinterpret_cast<const void*>(hc_up_mix_gemv_n1_i8_kernel),
        reinterpret_cast<const void*>(hc_down_i8_tc_kernel<64>),
        reinterpret_cast<const void*>(hc_down_i8_tc_kernel<128>),
        reinterpret_cast<const void*>(hc_down_64x32_bf16_kernel<16,4,true>),
        reinterpret_cast<const void*>(hc_down_64x32_bf16_kernel<20,4,true>),
        reinterpret_cast<const void*>(hc_down_finish_vec_i8_kernel<20>),
        reinterpret_cast<const void*>(hc_down_finish_vec_i8_kernel<16>),
        reinterpret_cast<const void*>(hc_up_mix<16,true,true>),
        reinterpret_cast<const void*>(hc_up_mix<32,true,true>),
        reinterpret_cast<const void*>(hc_up_pack<16,true,true>),
        reinterpret_cast<const void*>(hc_up_pack<32,true,true>),
        reinterpret_cast<const void*>(hc_prefill_tiles_i8<false,true,true>),
        reinterpret_cast<const void*>(hc_prefill_tiles_i8<false,false,true>),
        reinterpret_cast<const void*>(hc_prefill_tiles_i8<false,false,false>),
        reinterpret_cast<const void*>(hc_activate_fast_i8_kernel),
        reinterpret_cast<const void*>(mup::hc_mup_mix_h4_n128_i8_kernel<true,false,false>),
        reinterpret_cast<const void*>(mup::hc_mup_mix_h4_n128_i8_kernel<true,true,false>),
        reinterpret_cast<const void*>(mup::hc_mup_mix_h4_n128_i8_kernel<true,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_320_kernel<true,true,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_320_kernel<true,false,false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_320_kernel<false,false,false,true>),
        reinterpret_cast<const void*>(hc_prefill_tiles_i8<true,false,true>),
        reinterpret_cast<const void*>(hc_prefill_tiles_i8<true,false,false>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,true,true,false,false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,false,true,false,false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<false,true,true,false,true,false,false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,true,true,false,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,true,true,true,false,true>),
        reinterpret_cast<const void*>(hc_up_pack<32,true>),
        reinterpret_cast<const void*>(hc_down_64x32_bf16_kernel<16>),
        reinterpret_cast<const void*>(hc_down_64x32_bf16_kernel<20>),
        reinterpret_cast<const void*>(hc_down_finish_vec_kernel<16>),
        reinterpret_cast<const void*>(hc_down_finish_vec_kernel<20>),
        reinterpret_cast<const void*>(hc_norm_inject_decode_kernel<true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_320_kernel<true,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_320_kernel<true,false,false>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_320_kernel<false,false,false>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,true,true,false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,true,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,true,false,true>),
        reinterpret_cast<const void*>(hc_up_pack<16>),
        reinterpret_cast<const void*>(hc_up_pack<32>),
        reinterpret_cast<const void*>(routed::finish_router_decode<routed::Shape>),
        reinterpret_cast<const void*>(routed::rht_gate_decode<routed::Shape>),
#endif
#endif
        reinterpret_cast<const void*>(exact_pack_mlp_kernel),
        reinterpret_cast<const void*>(exact_bf16_tc_128_kernel<64,2560,true,true>),
        reinterpret_cast<const void*>(exact_prefill_tile_kernel<2560>),
        reinterpret_cast<const void*>(exact_prefill_tile_kernel<640>),
        reinterpret_cast<const void*>(exact_bf16_tc_128_kernel<>),
        reinterpret_cast<const void*>(exact_bf16_tc_128_kernel<128,640>),
        reinterpret_cast<const void*>(exact_prefill_tile_kernel<2560,false,true>),
        reinterpret_cast<const void*>(exact_bf16_tc_128_kernel<64,2560,true>),
        reinterpret_cast<const void*>(shared_gate_up_swiglu_prefill_kernel<32>),
        reinterpret_cast<const void*>(shared_gate_up_swiglu_prefill_kernel<64>),
        reinterpret_cast<const void*>(exact_prefill_full_kernel<64,128>),
        reinterpret_cast<const void*>(exact_prefill_full_kernel<48,32>),
        reinterpret_cast<const void*>(exact_prefill_full_kernel<48,32,true>),
        reinterpret_cast<const void*>(hc_down_inject_act<16>),
        reinterpret_cast<const void*>(hc_down_inject_act<32>),
        reinterpret_cast<const void*>(hc_down_finish),
        reinterpret_cast<const void*>(hc_up_mix<16>),
        reinterpret_cast<const void*>(hc_up_mix<32>),
#ifdef HDLAB_QWEN38_FIXED_TILES
        reinterpret_cast<const void*>(hc_down_inject_act_sm80<true>),
        reinterpret_cast<const void*>(hc_down_inject_act_sm80<false>),
        reinterpret_cast<const void*>(hc_up_mix_sm80<true>),
        reinterpret_cast<const void*>(hc_up_mix_sm80<false>),
        reinterpret_cast<const void*>(hc_down_prefill_kernel<false,64u>),
        reinterpret_cast<const void*>(hc_down_prefill_kernel<false,72u>),
        reinterpret_cast<const void*>(hc_down_prefill_kernel<false,48u>),
        reinterpret_cast<const void*>(hc_down_prefill_kernel<true,64u>),
        reinterpret_cast<const void*>(hc_down_prefill_kernel<true,72u>),
        reinterpret_cast<const void*>(hc_down_prefill_kernel<true,48u>),
        reinterpret_cast<const void*>(hc_down_reduce_kernel<false>),
        reinterpret_cast<const void*>(hc_down_reduce_kernel<true>),
        reinterpret_cast<const void*>(hc_up_mix_prefill_kernel<false>),
        reinterpret_cast<const void*>(hc_up_mix_prefill_kernel<true>),
        reinterpret_cast<const void*>(hc_activate_fast_kernel<false>),
        reinterpret_cast<const void*>(hc_activate_fast_kernel<true>),
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        reinterpret_cast<const void*>(hc_activate_fast_kernel<true,true>),
#endif
#if HDLAB_FAST_FMAD
        reinterpret_cast<const void*>(hc_sigmoid_mix_bf16_vec_kernel<false>),
        reinterpret_cast<const void*>(hc_sigmoid_mix_bf16_vec_kernel<true>),
        reinterpret_cast<const void*>(hc_sigmoid_mix_pack_mlp_kernel<true>),
        reinterpret_cast<const void*>(hc_sigmoid_mix_pack_mlp_kernel<false>),
        reinterpret_cast<const void*>(routed::rht_hq<routed::Shape,false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<false,true,true,false,true>),
#endif
        reinterpret_cast<const void*>(hc_sigmoid_mix_bf16_kernel),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true,true,false>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<false,true,true,false>),
        reinterpret_cast<const void*>(hc_norm_inject_decode_kernel<>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<false,true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<false>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true>),
        reinterpret_cast<const void*>(hc_norm_inject_prefill_kernel<true,true>),
#endif
        reinterpret_cast<const void*>(hc_norm_small_kernel<HcInput>),
        reinterpret_cast<const void*>(hc_norm_small_kernel<Mix>),
        reinterpret_cast<const void*>(hc_norm_small_kernel<Inject>),
        reinterpret_cast<const void*>(hc_norm_kernel<Mix>),
        reinterpret_cast<const void*>(hc_norm_kernel<Inject>),
        reinterpret_cast<const void*>(gdn_prep_kernel<true>),
        reinterpret_cast<const void*>(gdn_prep_kernel<false>),
        reinterpret_cast<const void*>(gdn_prep_kernel<false,true>),
#if HDLAB_FAST_FMAD
        reinterpret_cast<const void*>(qsa_norm_rope_fused_kernel),
        reinterpret_cast<const void*>(qsa_norm_rope_warp_kernel<false>),
        reinterpret_cast<const void*>(qsa_norm_rope_warp_kernel<true>),
#endif
        reinterpret_cast<const void*>(norm_wide_prefill_kernel),
        reinterpret_cast<const void*>(norm_kernel),reinterpret_cast<const void*>(gdn_norm_rht2048_kernel<false>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_kernel<false,true>),
        reinterpret_cast<const void*>(gdn_norm_rht2048_kernel<true>),
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        qsa_epilogue_kernel_ptr(),
        reinterpret_cast<const void*>(qsa_prep_kv_prologue_kernel<false>),
        reinterpret_cast<const void*>(qsa_prep_kv_prologue_kernel<true>),
        reinterpret_cast<const void*>(qsa_prep_kv_prologue_kernel<true,true>),
#endif
        reinterpret_cast<const void*>(store_kv_tiny),
        reinterpret_cast<const void*>(ple_gate_kernel),
        reinterpret_cast<const void*>(conv_prefill_kernel<false>),
        reinterpret_cast<const void*>(conv_prefill_kernel<true>),
#if HDLAB_FAST_FMAD
        reinterpret_cast<const void*>(conv_prefill_vec_kernel<false>),
        reinterpret_cast<const void*>(conv_prefill_vec_kernel<true>),
#else
        reinterpret_cast<const void*>(conv_prefill_vec_kernel),
#endif
#if HDLAB_FAST_FMAD
        reinterpret_cast<const void*>(gdn_publish_kernel<false>),
        reinterpret_cast<const void*>(gdn_publish_kernel<true>),
#else
        reinterpret_cast<const void*>(gdn_publish_kernel),
#endif
        reinterpret_cast<const void*>(ple_conv_prefill_kernel),
        reinterpret_cast<const void*>(ple_conv_kernel),
        reinterpret_cast<const void*>(store_kv<QsaPage>),reinterpret_cast<const void*>(store_kv<Bf16Page>),
        reinterpret_cast<const void*>(score_groups<QsaPage>),reinterpret_cast<const void*>(score_groups<Bf16Page>),
        reinterpret_cast<const void*>(score_groups_tiled<QsaPage,true,2>),
        reinterpret_cast<const void*>(score_groups_tiled<Bf16Page,true,2>),
        reinterpret_cast<const void*>(score_groups_tiled<QsaPage,true>),
        reinterpret_cast<const void*>(score_groups_tiled<Bf16Page,true>),
        reinterpret_cast<const void*>(score_groups_tiled<QsaPage>),
        reinterpret_cast<const void*>(score_groups_tiled<Bf16Page>),
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        reinterpret_cast<const void*>(score_groups_decode_fast<QsaPage>),
        reinterpret_cast<const void*>(score_groups_decode_fast<Bf16Page>),
        reinterpret_cast<const void*>(select_groups_decode_1024t),
        reinterpret_cast<const void*>(score_groups_r32_p32_kernel<QsaPage,2>),
        reinterpret_cast<const void*>(score_groups_r32_p32_kernel<QsaPage,4>),
        reinterpret_cast<const void*>(score_groups_r32_p32_kernel<QsaPage,8>),
        reinterpret_cast<const void*>(score_groups_r32_p32_kernel<Bf16Page,2>),
        reinterpret_cast<const void*>(score_groups_r32_p32_kernel<Bf16Page,4>),
        reinterpret_cast<const void*>(score_groups_r32_p32_kernel<Bf16Page,8>),
        reinterpret_cast<const void*>(select_groups_prefill_512t<8>),
        reinterpret_cast<const void*>(select_groups_prefill_512t<16>),
#endif
        reinterpret_cast<const void*>(select_groups_kernel),
        reinterpret_cast<const void*>(select_groups_prefill<4>),
        reinterpret_cast<const void*>(select_groups_prefill<8>),
        reinterpret_cast<const void*>(select_groups_prefill<16>),
        reinterpret_cast<const void*>(select_groups_prefill<32>),
        reinterpret_cast<const void*>(select_groups_prefill<0>),
#ifdef HDLAB_QWEN38_FIXED_TILES
        reinterpret_cast<const void*>(commit_verify),
        reinterpret_cast<const void*>(routed::group_routes<experts,top_k,4>),
#if HDLAB_FAST_FMAD
        reinterpret_cast<const void*>(routed::gu_swiglu_p5<true>),
        reinterpret_cast<const void*>(routed::gu_swiglu_p5<false>),
        reinterpret_cast<const void*>(routed::exp_down_fused),
#endif
        reinterpret_cast<const void*>(routed::small_input),
        reinterpret_cast<const void*>(routed::small_gu_finish<1>),
        reinterpret_cast<const void*>(routed::small_gu_finish<2>),
        reinterpret_cast<const void*>(routed::gu_swiglu<1,5>),
        reinterpret_cast<const void*>(routed::gu_swiglu<1,8>),
        reinterpret_cast<const void*>(routed::gu_swiglu<4,4>),
        reinterpret_cast<const void*>(routed::gu_swiglu<4,2>),
        reinterpret_cast<const void*>(routed::exp_down<1,1>),
        reinterpret_cast<const void*>(routed::exp_down<4,1>),
#endif
        reinterpret_cast<const void*>(routed::group_decode_routes<experts,top_k,8,routed::Shape::gu_chunks>),
        reinterpret_cast<const void*>(routed::group_decode_routes<experts,top_k,16,routed::Shape::gu_chunks>),
        reinterpret_cast<const void*>(routed::group_routes<experts,top_k,8>),
        reinterpret_cast<const void*>(routed::group_routes<experts,top_k,16>),
        reinterpret_cast<const void*>(routed::group_routes<experts,top_k,32>),
        reinterpret_cast<const void*>(routed::group_routes<experts,top_k,16,true>),
        reinterpret_cast<const void*>(routed::group_routes<experts,top_k,32,true>),
        reinterpret_cast<const void*>(routed::route_counts<experts,top_k>),
        reinterpret_cast<const void*>(routed::route_scatter<experts,top_k>),
        reinterpret_cast<const void*>(routed::rht_reference<routed::Shape>),
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        reinterpret_cast<const void*>(fitq10::sm80::rht_down_1warp_kernel<expert_width,false,hidden,true>),
        reinterpret_cast<const void*>(fitq10::sm80::rht_down_1warp_kernel<expert_width,true,hidden,true>),
        reinterpret_cast<const void*>(routed::rht_hq<routed::Shape,true,true>),
        reinterpret_cast<const void*>(router_topk_prefill_redux_kernel),
        reinterpret_cast<const void*>(routed::route_shared_small_n1_kernel),
#endif
        reinterpret_cast<const void*>(routed::rht_hq<routed::Shape,true>),
        reinterpret_cast<const void*>(routed::rht_hq<routed::Shape,false>),
        reinterpret_cast<const void*>(routed::moe_combine<routed::Shape,false>),
        reinterpret_cast<const void*>(routed::moe_combine<routed::Shape,true>)};
    for (auto fn : kernels)
        if (configure_sm80_kernel_attrs(fn,0) != cudaSuccess) return false;
#ifdef HDLAB_QWEN38_FIXED_TILES
    if (!routed::configure_small_decode()) return false;
#endif
    auto configure_routed = []<unsigned T>(std::integral_constant<unsigned,T>) {
        using fitq10::Code;
        auto configure = []<unsigned Tile = T>(auto fn) {
            constexpr auto bytes = sizeof(fitq10::sm80::Stage<Tile>);
            return configure_sm80_kernel_attrs(reinterpret_cast<const void*>(fn),bytes) == cudaSuccess;
        };
        if constexpr (T >= 8) {
            if (!configure(routed::routed_kernel<routed::Shape,T,Code::invalid>) ||
                !configure(routed::routed_kernel<routed::Shape,T,Code::t4>)) return false;
        }
        if constexpr (T == 8) {
            if (!configure(routed::routed_kernel<routed::Shape,T,Code::t4,false,true>) ||
                !configure(routed::routed_kernel<routed::Shape,T,Code::invalid,false,true>)) return false;
        }
        constexpr bool aligned = expert_width%fitq10::sm80::M_CTA == 0 &&
                                 hidden%fitq10::sm80::M_CTA == 0;
        if constexpr (aligned) {
            auto cfg_stream = [](auto fn, int carveout) {
                return cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                                            cudaFuncAttributePreferredSharedMemoryCarveout,
                                            carveout) == cudaSuccess;
            };
            // Four CTAs including the per-block reservation need <54 KiB
            // for gate/up and <22 KiB for down. Ampere rounds up to a
            // supported partition (at least 64 and 32 KiB respectively).
            auto streams = [&]<fitq10::Code C>() {
#if HDLAB_FAST_FMAD
                if constexpr (T == 32) {
                    if (!cfg_stream(routed::routed_kernel<routed::Shape,16,C,true,true,true>,40) ||
                        !cfg_stream(routed::routed_kernel<routed::Shape,16,C,true,true,true,true>,40) ||
                        !cfg_stream(routed::routed_kernel<routed::Shape,16,C,true,false,true>,40)) return false;
                } else if constexpr (T == 16) {
                    if (!cfg_stream(routed::routed_stream_kernel<routed::Shape,16,C,true,false,true>,40) ||
                        !cfg_stream(routed::routed_stream_kernel<routed::Shape,16,C,true,false,true,true>,40) ||
                        !cfg_stream(routed::routed_stream_kernel<routed::Shape,16,C,false,false,true>,25) ||
                        !cfg_stream(routed::routed_stream_kernel<routed::Shape,16,C,true,true,true>,40) ||
                        !cfg_stream(routed::routed_stream_kernel<routed::Shape,16,C,true,true,true,true>,40) ||
                        !cfg_stream(routed::routed_stream_kernel<routed::Shape,16,C,false,true,true>,25)) return false;
                }
#endif
                if constexpr (T == 32) {
                    return cfg_stream(routed::routed_kernel<routed::Shape,16,C,true,true>,40) &&
                           cfg_stream(routed::routed_kernel<routed::Shape,16,C,true,false>,25);
                } else {
                    return cfg_stream(routed::routed_stream_kernel<routed::Shape,T,C,true,false>,T == 16 ? 40 : 25) &&
                           cfg_stream(routed::routed_stream_kernel<routed::Shape,T,C,false,false>,25);
                }
            };
            return streams.template operator()<Code::t4>() && streams.template operator()<Code::invalid>();
        }
        return true;
    };
    return configure_routed(std::integral_constant<unsigned,8>{}) &&
           configure_routed(std::integral_constant<unsigned,16>{}) &&
           configure_routed(std::integral_constant<unsigned,32>{});
}
#else
bool scan_host(Scratch& s,Gdn v,unsigned g,unsigned seq,bool bf16,Accepted replay = {}) {
    const auto first = replay.count ? replay.first : s.meta[seq].start;
    const auto& m = s.meta[first];
    const auto start = rec_offset(g,bf16);
    const auto* state = m.state+start;
    const auto steps = replay.count ? replay.count : m.count;
    const bool tree = m.branches && !replay.count;
    for (unsigned h = 0; h < gdn_heads; ++h) for (unsigned j = 0; j < state_dim; ++j) {
        const unsigned column = h*state_dim+j, offset = column*state_dim;
        float x[state_dim];
        if (bf16) {
            const auto* src = reinterpret_cast<const uint16_t*>(state)+offset;
            for (unsigned i = 0; i < state_dim; ++i) x[i] = quant::from_bf16(src[i]);
        } else std::copy_n(reinterpret_cast<const float*>(state)+offset,state_dim,x);
        for (unsigned step = 0; step < steps; ++step) {
            const auto r = replay.count ? replay.row(step) : first+step;
            if (tree && step) {
                const unsigned parent = s.meta[r].ancestor(s.meta[r].pos-1)-first;
                std::copy_n(s.tree+parent*recurrent_bytes/4+offset,state_dim,x);
            }
            const auto key = v.qkv+r*channels+(h/(gdn_heads/key_heads))*state_dim;
            const float y = update_column(x,state_dim,key,key+D,v.qkv[r*channels+2*D+column],
                                          v.a[r*gdn_heads+h],v.b[r*gdn_heads+h]);
            if (!replay.count) s.recur[r*G+column] = y;
            if (tree) std::copy_n(x,state_dim,s.tree+step*recurrent_bytes/4+offset);
        }
        if (!tree) {
            auto* dst = (m.shadow ? m.shadow : m.state)+start;
            if (bf16) {
                auto* out = reinterpret_cast<uint16_t*>(dst)+offset;
                for (unsigned i = 0; i < state_dim; ++i) out[i] = quant::to_bf16(x[i]);
            } else std::copy_n(x,state_dim,reinterpret_cast<float*>(dst)+offset);
        }
    }
    return true;
}
#endif
template<class P>
bool prepare_attention(Scratch& s,unsigned n,unsigned seqs,unsigned layer,uint64_t offset,Tensor norm,
                       RhtKvPolicy policy,[[maybe_unused]] unsigned longest,void* stream,[[maybe_unused]] bool fast,
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                       bool parallel_pool,[[maybe_unused]] const BatchRow* host_rows,
                       [[maybe_unused]] bool prepared) {
#else
                       bool parallel_pool = false) {
#endif
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
#ifdef __CUDACC__
    auto st = static_cast<cudaStream_t>(stream);
#endif
    if (!prepared) {
#endif
    const bool pooled_ok = parallel_pool
        ? (run(stream,n,index_dim,PoolRows{s.meta,s.index,s.pooled,offset}) &&
           run(stream,seqs,index_dim,PoolPublish{s.meta,s.index,offset}))
        : run(stream,seqs,index_dim,Pool{s.meta,s.index,s.pooled,s.companion,layer,offset});
    if (!pooled_ok ||
        !run_norm(stream,n,1,Norm{s.pooled,s.pooled,index_dim,index_dim,norm}) ||
        !run(stream,n,Mrope::pairs,PoolRope<P>{s.meta,s.pooled,layer})) return false;
#ifdef __CUDACC__
#if !HDLAB_FAST_FMAD || !defined(HDLAB_QWEN38_FIXED_TILES)
    auto st = static_cast<cudaStream_t>(stream);
#endif
    if (fast && n == 1 && tiny_decode_fast()) {
        if constexpr (std::is_same_v<P,QsaPage>)
            store_kv_tiny<<<kv_heads,128,0,st>>>(s.meta,layer,s.k,s.v,rotate_v(policy));
        else
            store_kv<P><<<kv_heads,head_dim,0,st>>>(s.meta,layer,s.k,s.v,rotate_v(policy));
    } else {
        store_kv<P><<<dim3(kv_heads,n),16,0,st>>>(s.meta,layer,s.k,s.v,rotate_v(policy));
    }
#endif
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    }
#endif
#ifdef __CUDACC__
    if (longest/pool_ratio > s.group_limit) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        unsigned dense_prefix = 0;
        if (fast && host_rows && s.group_limit == index_top_k && qsa_skip_dense_score()) {
            while (dense_prefix < n) {
                const auto& r = host_rows[dense_prefix];
                if (r.branches || r.shadow || r.pos >= index_top_k*pool_ratio ||
                    r.pages != host_rows[0].pages || r.pos != host_rows[0].pos+dense_prefix) break;
                ++dense_prefix;
            }
        }
#else
        constexpr unsigned dense_prefix = 0;
#endif
        const unsigned groups = longest/pool_ratio;
        unsigned stride = blocks, slice_cap = s.score_capacity;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (fast && n >= 128 && dense_prefix < n && qsa_score_dyn_stride()) {
            stride = std::min<unsigned>(blocks,ceil_div(groups,16u)*16u);
            if (!stride) stride = blocks;
            if (groups > stride) return false;
            const uint64_t score_floats = uint64_t(s.score_capacity)*blocks;
            // Mixed page tables can switch a tile from MMA to scalar scoring.
            // Keep their original tile boundaries and dispatch thresholds.
            if (seqs == 1 && parallel_pool && s.score_capacity) {
                const unsigned rows = n-dense_prefix;
                const unsigned cap = std::min<uint64_t>(rows,score_floats/stride);
                // A sub-tile tail uses FP32 scalar dots instead of BF16 MMA.
                // Do not create, absorb or move one when merging slices.
                auto scalar_tail = [rows](unsigned size) {
                    const unsigned tail = rows%size;
                    return tail < score_rows ? tail : 0u;
                };
                if (cap && scalar_tail(cap) == scalar_tail(s.score_capacity)) slice_cap = cap;
            }
        }
#endif
        if (!slice_cap) return false;
        for (unsigned first = dense_prefix; first < n; first += slice_cap) {
            const unsigned count = std::min(n-first,slice_cap);
            const auto* meta = s.meta+first;
            const float* index = s.index+first*5*index_dim;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            if (fast && count >= 256 && groups >= 512 && score_r32_p32_fast())
                launch_score_r32<P>(meta,layer,index,s.index_scores,count,groups,st,stride);
            else
#endif
            if (fast && count >= 128)
                score_groups_tiled<P,true,2><<<score_grid<2>(groups,count),score_warps*32,0,st>>>(
                    meta,layer,index,s.index_scores,count,stride);
            else if (fast && count >= score_rows)
                score_groups_tiled<P,true><<<score_grid(groups,count),score_warps*32,0,st>>>(
                    meta,layer,index,s.index_scores,count,stride);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            else if (fast && indexer_decode_fast()) {
                const dim3 grid(std::min<unsigned>(ceil_div(groups,16u),256u),count);
                score_groups_decode_fast<P><<<grid,256,0,st>>>(meta,layer,index,s.index_scores,stride);
            }
#endif
            else if (n >= score_rows)
                score_groups_tiled<P><<<score_grid(groups,count),score_warps*32,0,st>>>(
                    meta,layer,index,s.index_scores,count,stride);
            else
                score_groups<P><<<dim3((longest/4+3)/4,count),128,0,st>>>(meta,layer,index,s.index_scores,stride);
            auto* selected = s.groups+first*s.group_limit;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            if (fast && count < 128 && indexer_decode_fast())
                select_groups_decode_1024t<<<count,1024,0,st>>>(meta,s.index_scores,selected,s.group_limit,stride);
            else
#endif
            if (count < 128)
                select_groups_kernel<<<count,256,0,st>>>(meta,s.index_scores,selected,s.group_limit,stride);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            else if (longest > 16384u*pool_ratio && longest <= 32768u*pool_ratio && select_64k_512t_fast())
                select_groups_prefill_512t<16><<<count,512,0,st>>>(meta,s.index_scores,selected,s.group_limit,stride);
            else if (longest > 8192u*pool_ratio && longest <= 16384u*pool_ratio && select_64k_512t_fast())
                select_groups_prefill_512t<8><<<count,512,0,st>>>(meta,s.index_scores,selected,s.group_limit,stride);
#endif
            else
                launch_select_prefill(st,count,groups,meta,s.index_scores,selected,s.group_limit,stride);
        }
    }
    return cudaGetLastError() == cudaSuccess;
#else
    const P* pages[max_pages];
    for (unsigned r = 0; r < n; ++r) {
        const auto& m = s.meta[r];
        unsigned off;
        auto* p = m.page<P>(layer,m.pos,off);
        // Pooling uses the raw-key ring above, independent of the KV codec.
        for (unsigned h = 0; h < kv_heads; ++h) {
            const auto* k = s.k+r*K+h*head_dim;
            const auto* v = s.v+r*K+h*head_dim;
            if constexpr (std::is_same_v<P,QsaPage>) {
                auto& val = p->v[h];
                if (!p->k[h].store(off,k) || !(rotate_v(policy) ? val.store(off,v) :
                    quant::rht_kv::quantize<head_dim>(v,val.data[off],val.scale[off]))) return false;
            } else for (unsigned j = 0; j < head_dim; ++j) {
                p->k[h].data[off][j] = quant::to_bf16(k[j]);
                p->v[h].data[off][j] = quant::to_bf16(v[j]);
            }
        }
        if (m.branches) {
            Accepted ancestors{m.first,m.pos-m.cut+1,m.parents};
            for (unsigned i = 0; i < ancestors.count; ++i)
                for (unsigned j = 0; j < K; ++j)
                    Publish<P>{s.meta,ancestors,layer+1}(i,layer*K+j);
        }
        const unsigned count = m.pos/page_tokens+1;
        for (unsigned j = 0; j < count; ++j) pages[j] = reinterpret_cast<P*>(m.pages[j])+layer;
        std::span<const P* const> view{pages,count};
        auto* groups = s.groups+r*s.group_limit;
        unsigned chosen = 0;
        if (!select_groups(view,m.pos+1,{s.index+5*r*index_dim,4*index_dim},
                           {groups,s.group_limit},chosen)) return false;
        std::sort(groups,groups+chosen,[](auto a,auto b){return a.group < b.group;});
        const std::span<const float> q{s.q+r*Q,Q}, gate{s.gate+r*Q,Q};
        std::span<float> out{s.attn+r*Q,Q};
        if constexpr (std::is_same_v<P,QsaPage>) {
            if (!qsa_decode(view,m.pos+1,{groups,chosen},q,out,nullptr,policy,gate)) return false;
        } else if (!qsa_decode(view,m.pos+1,{groups,chosen},q,out,nullptr,gate)) return false;
    }
    return true;
#endif
}
} // namespace
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_PROD_PARITY)
bool test_count_experts(const Route* routes,unsigned n,unsigned* total,float* scores) {
    return launch_expert_count(routes,n,total,scores,nullptr);
}
cudaError_t test_forward_route(const float* scores,Route* routes) {
    return forward_route(scores,routes,1,nullptr);
}
bool test_select(const BatchRow* rows,const float* scores,Selection* out,unsigned limit) {
    // The parity fixture uses one managed row. Force the large-batch path.
    launch_select_prefill(nullptr,1,(rows[0].pos+1)/pool_ratio,rows,scores,out,limit);
    return cudaGetLastError() == cudaSuccess;
}
#if HDLAB_FAST_FMAD
#ifdef HDLAB_QWEN38_FIXED_TILES
bool test_hc_down_n1(const uint16_t* weights,const uint16_t* up,const float* norm,
                     const uint16_t* packed,float* part,float* ref,float* got,bool inject) {
    const auto* down = reinterpret_cast<const uint8_t*>(weights);
    const auto* extra = inject ? down+2*hc_rank*H4 : nullptr;
    const auto* w = reinterpret_cast<const uint8_t*>(up);
    const unsigned stride = hc_rank+(inject ? 4 : 0);
    hc_down_inject_act<16><<<dim3(hc_tiles,hc_splits),128>>>(down,extra,norm,part,1);
    hc_down_finish<<<ceil_div(stride,64),64>>>(part,ref,ref+hc_rank,1,stride);
    hc_up_mix_gemv_n1_kernel<<<hidden/4,128>>>(w,ref,norm,ref+stride);
    const auto* bf16 = reinterpret_cast<const float*>(packed);
    hc_down_gemv_n1_kernel<<<stride,640>>>(down,extra,bf16,got,got+hc_rank);
    hc_up_mix_gemv_n1_bf16_kernel<<<hidden/4,128>>>(w,got,bf16,got+stride);
    return cudaGetLastError() == cudaSuccess;
}

bool test_hc_down_n32(cudaStream_t st,unsigned n,float* hyper,float* gates,float* block,
                      const uint16_t* moe,const Route* routes,Tensor gain,float* norm,
                      const uint16_t* weights,const uint16_t* up,const uint16_t* router,
                      float* part,float* low,float* inject,float* x,uint16_t* packed,unsigned splits) {
    Inject op{HcStorage{hyper},gates,block};
    if (moe)
        hc_norm_inject_decode_kernel<true,true><<<dim3(4,n),640,0,st>>>(
            MoeInject{op,reinterpret_cast<const uint2*>(moe),routes},norm,gain);
    else if (block)
        hc_norm_inject_decode_kernel<false,true><<<dim3(4,n),640,0,st>>>(op,norm,gain);
    else
        hc_norm_small_kernel<HcInput,true><<<dim3(4,n),512,0,st>>>(HcInput{op.hyper,H4},norm,gain);
    if (cudaGetLastError() != cudaSuccess) return false;
    const auto launch = splits == 20 ? launch_hc_down_n32<20> : launch_hc_down_n32<16>;
    auto* down = reinterpret_cast<const uint8_t*>(weights);
    if (!launch(st,n,down,inject ? down+2*hc_rank*H4 : nullptr,norm,part,low,inject)) return false;
    auto* w = reinterpret_cast<const uint8_t*>(up);
    if (packed)
        hc_up_pack<32,true><<<hidden/8,256,0,st>>>(w,low,norm,x,n,packed,router);
    else
        hc_up_mix<32,true><<<hidden/8,256,0,st>>>(w,low,norm,x,n);
    return cudaGetLastError() == cudaSuccess;
}

bool test_hc_prefill_320(unsigned n,uint16_t* hyper,float* gates,float* shared,float* scale,
                         const uint16_t* down,const Route* routes,Tensor norm,const uint16_t* weights,
                         uint16_t* out,bool fuse,bool moe,bool candidate) {
    Inject op{HcStorage{reinterpret_cast<float*>(hyper),true},gates,nullptr,shared,scale};
    auto launch = [&]<bool Fuse,bool Moe>() {
        const MoeInject input{op,reinterpret_cast<const uint2*>(down),routes};
        auto* dst = reinterpret_cast<float*>(out);
        const auto* wt = reinterpret_cast<const uint8_t*>(weights);
        if (candidate)
            hc_norm_inject_prefill_320_kernel<Fuse,Moe,Moe><<<n,320>>>(input,dst,norm,wt,gates);
        else
            hc_norm_inject_prefill_kernel<Fuse,true,true,Moe,true,Moe><<<n,256>>>(input,dst,norm,wt,gates);
    };
    if (moe) launch.template operator()<true,true>();
    else if (fuse) launch.template operator()<true,false>();
    else launch.template operator()<false,false>();
    return cudaGetLastError() == cudaSuccess;
}
#endif
bool test_hyper_io(unsigned n,BatchRow* meta,const uint8_t* bytes,const uint16_t* images,
                   float* hyper,float* gates,float* block,Tensor gain,float* norm,uint16_t* mean,bool packed) {
    HcStorage storage{hyper,packed};
    if (!run(nullptr,n,H4,Embed{meta,bytes,images,storage}) ||
        !run(nullptr,n,H4,Inject{storage,gates,block})) return false;
    hc_norm_small_kernel<<<dim3(4,n),512>>>(HcInput{storage,H4},norm,gain);
    return cudaGetLastError() == cudaSuccess &&
           run(nullptr,n,hidden,TapHc4Mean{hyper,mean,packed});
}
bool test_decode_bf16(cudaStream_t st,const Layer& l,unsigned n,const float* x,
                      float* gate,float* scores,float* scale,float* down) {
    return tiny_gate_router(st,n,l,x,gate,scores,scale) &&
           tiny_shared_down(st,n,l.shared_down,gate,down);
}
bool test_combine_inject(unsigned n,const uint16_t* down,const Route* routes,float* hyper,
                         float* gates,float* block,float* shared,float* scale,Tensor norm,
                         const uint8_t* weights,float* normalized,bool fused,bool packed,cudaStream_t st) {
    Inject op{HcStorage{hyper,packed},gates,block,shared,scale};
    if (fused) {
        inject_combined(st,n,{op,reinterpret_cast<const uint2*>(down),routes},
                        normalized,norm,weights,gates);
    } else {
        routed::moe_combine<routed::Shape,true><<<dim3(hidden/512,n),128,0,st>>>(
            reinterpret_cast<const float*>(down),routes,block);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (n <= 32)
            hc_norm_inject_decode_kernel<><<<dim3(4,n),640,0,st>>>(op,normalized,norm);
        else
            launch_hc_packed<true,true>(st,n,op,normalized,norm,weights,gates,hc_prefill_fast());
    }
    return cudaGetLastError() == cudaSuccess;
}

bool test_decode_fast(const DecodeFixture& f,cudaStream_t st,bool candidate,bool serial) {
    const unsigned n = f.rows;
    ArenaConfigC config{};
    config.chunk_tokens = 2*n;
    config.logits_rows = 1;
    Descriptor desc;
    desc.exec_mode = ExecMode::Fast;
    Scratch s(nullptr,config,desc,nullptr);
    s.normalized = f.norm;
    s.x = f.x;
    s.low = f.low;
    const Convolve conv{f.meta,f.qkv,f.conv,0,nullptr,0};
    const Decay decay{{f.qkv,f.a,f.b},f.decay,f.bias};
    const auto* up = reinterpret_cast<const uint8_t*>(f.up);
    if (candidate) {
        // Force the epilogue even below the live projection threshold. A tight
        // arena must decline before launching or touching the input.
        const auto* router = reinterpret_cast<const uint8_t*>(f.router);
        s.capacity = 2*n-1;
        if (decode_pack(st,s,n,up,router)) return false;
        s.capacity = 2*n;
        auto* packed = decode_pack(st,s,n,up,router);
        if (packed != f.packed) return false;
        const auto* partial = reinterpret_cast<const float*>(packed+n*hidden);
        if (serial) routed::finish_router_decode<routed::Shape><<<ceil_div(n,4u),128,0,st>>>(partial,f.scale,n);
        routed::rht_gate_decode<routed::Shape><<<n+(serial ? 0 : ceil_div(n,10u)),320,0,st>>>(
            f.x,f.table,f.routed,serial ? nullptr : partial,f.scale);
        if (!run_conv_prep_decode(st,n,conv,decay)) return false;
        gdn_norm_rht2048_kernel<true,true><<<n,768,0,st>>>(
            f.recur,f.z,f.gdn_gain,f.weight,f.gdn,nullptr,0);
    } else {
        if (n <= 16) hc_up_mix<16><<<hidden/8,128,0,st>>>(up,f.low,f.norm,f.x,n);
        else hc_up_mix<32><<<hidden/8,256,0,st>>>(up,f.low,f.norm,f.x,n);
        exact_pack_mlp_kernel<<<ceil_div(n,4u),128,0,st>>>(reinterpret_cast<float4*>(f.x),
            reinterpret_cast<const uint2*>(f.router),reinterpret_cast<uint2*>(f.packed),f.scale,n,hidden/4);
        conv_decode<<<dim3(ceil_div(channels,128u),n),128,0,st>>>(conv);
        if (cudaGetLastError() != cudaSuccess || !run_prep<false>(st,n,conv,decay)) return false;
        routed::rht_hq<routed::Shape,false><<<n,160,0,st>>>(matrix(f.x,n,hidden),f.table,nullptr,f.routed);
        gdn_norm_rht2048_kernel<true><<<n,768,0,st>>>(
            f.recur,f.z,f.gdn_gain,f.weight,f.gdn,nullptr,0);
    }
    return cudaGetLastError() == cudaSuccess;
}
#endif
bool test_up_decode(unsigned n,Tensor up,const float* low,const float* norm,float* x,bool reference) {
    if (reference)
        hc_up_mix_sm80<false><<<dim3(hidden/8,ceil_div(n,16)),128>>>(up.raw,low,norm,x,n);
    else if (n <= 16)
        hc_up_mix<16><<<hidden/8,128>>>(up.raw,low,norm,x,n);
    else
        hc_up_mix<32><<<hidden/8,256>>>(up.raw,low,norm,x,n);
    return cudaGetLastError() == cudaSuccess;
}
bool test_split_batch(unsigned n,Tensor w,const float* x,float* y) {
    const Bf16GemvBatch batch{x,w.cols,2u,96u,
        {{w.raw,y,48u},{w.raw+2u*48u*w.cols,y+48u*n,48u}}};
    return run_exact_batch(nullptr,n,batch,{},{});
}
bool test_up_prefill(unsigned n,Tensor up,float* low,float* norm,float* mix,float* x,bool fused) {
    if (fused) {
        hc_up_mix_prefill_kernel<false><<<dim3(hidden/64u,ceil_div(n,64u)),512>>>(up.raw,low,norm,x,n);
        return cudaGetLastError() == cudaSuccess;
    }
    exact_bf16_tc_64x64_kernel<true><<<dim3(H4/64,ceil_div(n,64u)),256>>>(Exact{up,low,mix},n);
    return cudaGetLastError() == cudaSuccess && run(nullptr,n,hidden,Mix{norm,mix,x});
}
bool test_ple_prefill(unsigned n,BatchRow* meta,float* hyper,Tensor conv,float* v,float* vn,bool tiled,bool packed) {
    const Ple op{meta,nullptr,nullptr,HcStorage{hyper,packed},{},{},{},conv,0,nullptr};
    if (tiled)
        ple_conv_prefill_kernel<<<dim3(H4/128,ceil_div(n-9,ple_tile_rows)),128>>>(op,v,vn,n);
    else ple_conv_kernel<<<H4/128,128>>>(op,v,vn);
    return cudaGetLastError() == cudaSuccess;
}
bool test_hc_fusion(unsigned n,float* hyper,float* normalized,float* inject,float* block,
                    float* shared,float* scale,float* mix,float* x,Tensor hc,Tensor post,bool fast) {
    return run_inject(nullptr,n,{hyper,inject,block,shared,scale},normalized,hc,fast) &&
        (fast || run_norm(nullptr,n,4,{hyper,normalized,hidden,H4,hc})) &&
        run_mix(nullptr,n,{normalized,mix,x},post,fast);
}
#if HDLAB_FAST_FMAD
#ifdef HDLAB_QWEN38_FIXED_TILES
bool test_c1_parts(float* x,float* out,const fitq10::ExpertDesc* table,const Route* routes,
                   Workspace work,bool parts5,bool fused) {
    const auto stream = static_cast<cudaStream_t>(work.stream);
    // Exercise the requested partition even on devices where it takes multiple waves.
    return routed::small_moe(1,x,out,table,routes,{},work,nullptr,stream,stream,[]{ return true; },nullptr,parts5,fused,true);
}

bool test_packed_block(unsigned n,uint16_t* hyper,float* gates,float* block,Tensor norm,
                       const uint16_t* weights,uint16_t* out,bool packed) {
    Inject op{HcStorage{reinterpret_cast<float*>(hyper),true},gates,block};
    auto launch = [&]<bool Packed>() {
        hc_norm_inject_prefill_kernel<true,true,true,true,true,false,Packed><<<n,256>>>(
            op,reinterpret_cast<float*>(out),norm,reinterpret_cast<const uint8_t*>(weights),gates);
    };
    if (packed) launch.template operator()<true>();
    else launch.template operator()<false>();
    return cudaGetLastError() == cudaSuccess;
}
#endif

bool test_packed_qsa(unsigned n,BatchRow* rows,float* qg,float* q,float* gate,float* k,
                     float* index,Tensor qn,Tensor kn,Tensor inorm) {
    qsa_norm_rope_warp_kernel<true><<<dim3(ceil_div(q_heads+kv_heads+4u,8u),n),256>>>(
        {rows,qg,q,gate,k,index},qn,kn,inorm);
    return cudaGetLastError() == cudaSuccess;
}

bool test_packed_gdn(unsigned n,const float* recur,const float* gate,Tensor norm,
                     fitq10::Sm80Weight w,fitq10::sm80::RhtRows out) {
    gdn_norm_rht2048_fast_kernel<false,true,true,true><<<n,384>>>(recur,gate,norm,w,out,nullptr,0);
    return cudaGetLastError() == cudaSuccess;
}

bool test_packed_conv(unsigned n,BatchRow* rows,float* qkv,Tensor w,float* out) {
    conv_prefill_vec256_bf16_kernel<true><<<dim3(channels/1024,ceil_div(n,conv_norm_rows)),256>>>(
        {rows,qkv,w,0,nullptr,0},out,n);
    return cudaGetLastError() == cudaSuccess;
}

bool test_gdn_rht128(unsigned n,float* ref,float* recur,const float* gate,Tensor gain,
                     fitq10::Sm80Weight w,fitq10::sm80::RhtRows out,bool compact) {
    if (!run_norm(nullptr,n,48,{ref,ref,128,G,gain,gate})) return false;
    if (compact)
        gdn_norm_rht128_fast_kernel<false,true,true><<<n,384>>>(recur,gate,gain,w,out,nullptr,0);
    else if (n == 1)
        gdn_norm_rht128_fast_kernel<true,false,false,false,true><<<n,768>>>(recur,gate,gain,w,out,nullptr,0);
    else
        gdn_norm_rht128_fast_kernel<false,false,false,false,true><<<n,384>>>(recur,gate,gain,w,out,nullptr,0);
    return cudaGetLastError() == cudaSuccess;
}

bool test_gdn_rht_pair(unsigned n,const float* recur,const float* gate,Tensor gain,
                       fitq10::Sm80Weight w,fitq10::sm80::RhtRows ref,fitq10::sm80::RhtRows fast,
                       bool decode) {
    if (decode) {
        gdn_norm_rht2048_kernel<true,true><<<n,768>>>(recur,gate,gain,w,ref,nullptr,0);
        gdn_norm_rht2048_fast_kernel<true,true><<<n,768>>>(recur,gate,gain,w,fast,nullptr,0);
    } else {
        gdn_norm_rht2048_kernel<false,true,true><<<n,384>>>(recur,gate,gain,w,ref,nullptr,0);
        gdn_norm_rht2048_fast_kernel<false,true,true><<<n,384>>>(recur,gate,gain,w,fast,nullptr,0);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool test_conv_bf16_pair(unsigned n,BatchRow* meta,float* qkv,Tensor w,float* ref,float* fast) {
    const Convolve conv{meta,qkv,w,0,nullptr,0};
    const unsigned tiles = ceil_div(n,conv_norm_rows);
    conv_prefill_vec_kernel<true><<<dim3(channels/512,tiles),128>>>(conv,ref,n);
    conv_prefill_vec256_bf16_kernel<false><<<dim3(channels/1024,tiles),256>>>(conv,fast,n);
    return cudaGetLastError() == cudaSuccess;
}

bool test_gdn_compact_rht(unsigned n,const float* recur,const float* gate,Tensor gain,
                          fitq10::Sm80Weight w,fitq10::sm80::RhtRows out) {
    gdn_norm_rht2048_kernel<false,true,true><<<n,384>>>(recur,gate,gain,w,out,nullptr,0);
    return cudaGetLastError() == cudaSuccess;
}
#endif
#if HDLAB_FAST_FMAD
bool test_conv_norm_bf16(unsigned n,BatchRow* meta,float* qkv,float* a,float* b,
                         Tensor w,Tensor decay,Tensor bias,float* result) {
    return run_conv_norm_bf16(nullptr,n,{meta,qkv,w,0,nullptr,0},{{qkv,a,b},decay,bias},result);
}
#endif
bool test_conv_norm(unsigned n,BatchRow* meta,float* qkv,float* a,float* b,
                    Tensor w,Tensor decay,Tensor bias,float* result) {
    return run_conv_norm(nullptr,n,{meta,qkv,w,0,nullptr,0},{{qkv,a,b},decay,bias},result);
}
bool test_gdn_prep(unsigned n,BatchRow* meta,float* qkv,float* a,float* b,
                   Tensor w,Tensor decay,Tensor bias,bool fast,float* result) {
    const Convolve conv{meta,qkv,w,0,nullptr,0};
    const Decay op{{qkv,a,b},decay,bias};
    if (fast && meta && result)
        return run_conv_rows(nullptr,n,1,conv,result) &&
            run_prep<false,true>(nullptr,n,conv,op,result);
    if (fast && meta) return run_prep<true>(nullptr,n,conv,op);
    if (fast) return run_prep<false>(nullptr,n,conv,op);
    return (!meta || run(nullptr,1,channels,conv)) &&
        run_norm(nullptr,n,key_heads,{qkv,qkv,state_dim,channels,{},nullptr,1/std::sqrt(float(state_dim))}) &&
        run_norm(nullptr,n,key_heads,{qkv+D,qkv+D,state_dim,channels,{},nullptr,1.f}) &&
        run(nullptr,n,gdn_heads,op);
}
#if HDLAB_FAST_FMAD
#ifdef HDLAB_QWEN38_FIXED_TILES
bool test_router_redux(const float* input,Route* ref,Route* out,unsigned n) {
    router_topk_prefill_kernel<<<n,128>>>(input,ref);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (n >= 256) router_topk_prefill_redux_kernel<<<ceil_div(n,8u),256>>>(input,out,n);
    else router_topk_prefill_redux_kernel<<<n,32>>>(input,out,n);
    return cudaGetLastError() == cudaSuccess;
}

bool test_mid_projection(unsigned n,float* x,float* y,const fitq10::ExpertDesc* table,const Route* routes,
                         Workspace queues,Workspace work,bool compact) {
    if (compact && !routed::moe_mid_bf16_fast()) return false;
    auto run = [&]<unsigned T>() {
        return routed::launch_tile<T>(n,x,y,table,routes,queues,work,false,fitq10::Mode::Fast,
                                      nullptr,true,nullptr,compact);
    };
    return n == 32 ? run.template operator()<16>() : run.template operator()<32>();
}

bool test_rht_1warp(MatrixView x,const fitq10::ExpertDesc* table,const Route* routes,
                    fitq10::sm80::RhtRows ref,fitq10::sm80::RhtRows out) {
    if (x.dtype == Dtype::Bf16) {
        routed::rht_hq<routed::Shape,true,true><<<ref.rows,routed::rht_hq_threads<routed::Shape,true>()>>>(x,table,routes,ref);
        if (cudaGetLastError() != cudaSuccess) return false;
        fitq10::sm80::rht_down_1warp_kernel<expert_width,true,hidden><<<ceil_div(out.rows,8u),256>>>(x,table,routes,out);
        return cudaGetLastError() == cudaSuccess;
    }
    routed::rht_hq<routed::Shape,true><<<ref.rows,routed::rht_hq_threads<routed::Shape,true>()>>>(x,table,routes,ref);
    if (cudaGetLastError() != cudaSuccess) return false;
    fitq10::sm80::rht_down_1warp_kernel<expert_width,false,hidden><<<ceil_div(out.rows,8u),256>>>(x,table,routes,out);
    return cudaGetLastError() == cudaSuccess;
}
#endif
// A null up plane runs just the FP32 transform on a widened packed reference.
bool test_hc_mix_pack(unsigned n,const uint16_t* up,const uint16_t* norm,const uint16_t* router,
                      float* x,uint16_t* packed,float* scale,const fitq10::ExpertDesc* table,
                      fitq10::sm80::RhtRows rows,bool fuse) {
    auto* gates = reinterpret_cast<const uint4*>(up);
    auto* src = reinterpret_cast<const uint4*>(norm);
    auto* rw = reinterpret_cast<const uint4*>(router);
    auto* dst = reinterpret_cast<uint4*>(packed);
    auto* fp = reinterpret_cast<float4*>(x);
    if (fuse) {
        if (x) hc_sigmoid_mix_pack_mlp_kernel<true><<<n,hidden/8>>>(gates,src,rw,dst,fp,scale);
        else hc_sigmoid_mix_pack_mlp_kernel<false><<<n,hidden/8>>>(gates,src,rw,dst,nullptr,scale);
    } else if (up) {
        launch_hc_mix(nullptr,n,hidden,reinterpret_cast<const uint2*>(up),
                      reinterpret_cast<const uint2*>(norm),fp,true);
        exact_pack_mlp_kernel<<<ceil_div(n,4u),128>>>(fp,reinterpret_cast<const uint2*>(router),
            reinterpret_cast<uint2*>(packed),scale,n,hidden/4);
    }
    constexpr auto threads = routed::rht_hq_threads<routed::Shape,false>();
    if (x) routed::rht_hq<routed::Shape,false,false><<<n,threads>>>(matrix(x,n,hidden),table,nullptr,rows);
    else routed::rht_hq<routed::Shape,false,true><<<n,threads>>>(packed_mlp_view(packed,n),table,nullptr,rows);
    return cudaGetLastError() == cudaSuccess;
}
#endif
bool test_hc_packed(unsigned n,float* hyper,float* block,float* shared,float* scale,
                    float* gates,Tensor norm,const uint8_t* weights,float* normalized,
                    const uint16_t* up,float* x,bool candidate) {
    const bool fast = candidate && hc_prefill_fast();
    const Inject op{hyper,gates,block,shared,scale};
    if (block)
        launch_hc_packed<true,true>(nullptr,n,op,normalized,norm,weights,gates,fast);
    else if (weights)
        launch_hc_packed<true,false>(nullptr,n,op,normalized,norm,weights,gates,fast);
    else
        launch_hc_packed<false,false>(nullptr,n,op,normalized,norm,nullptr,nullptr,fast);
    if (cudaGetLastError() != cudaSuccess) return false;
    launch_hc_mix(nullptr,n,hidden,reinterpret_cast<const uint2*>(up),
                  reinterpret_cast<const uint2*>(normalized),reinterpret_cast<float4*>(x),fast);
    return cudaGetLastError() == cudaSuccess;
}
bool test_bf16_scratch(const ArenaConfigC& c,const Descriptor& d) {
    const Scratch s(nullptr,c,d,nullptr);
    return s.capacity == std::max(c.bucket_rows,c.chunk_tokens) &&
           s.bytes >= s.work.bytes && s.router_work.bytes <= s.work.bytes;
}

bool test_hc_down_i8(unsigned n,const int8_t* w,const int8_t* x,int* out) {
    return launch_hc_down_i8(nullptr,n,w,x,out);
}

bool test_attn_mix(unsigned n,const uint16_t* up,const uint16_t* normalized,float* ref,float* x,
                   uint16_t* packed) {
    auto mix = [&](float* dst,uint16_t* bf) {
        launch_hc_mix(nullptr,n,hidden,reinterpret_cast<const uint2*>(up),
                      reinterpret_cast<const uint2*>(normalized),reinterpret_cast<float4*>(dst),
                      true,reinterpret_cast<uint4*>(bf));
    };
    mix(ref,nullptr);
    mix(x,packed);
    return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess;
}

bool test_attn_bf16(unsigned n,Tensor a,Tensor b,const Tensor* qsa,const float* x,const uint16_t* packed,
                    float* ref,float* got,float* ref_a,float* ref_b,
                    float* ya,float* yb,float* joined,Workspace work) {
    if (2ull*n*hidden > work.bytes) return false;
    auto* standalone = work.data;
    bf16_pack(nullptr,x,standalone,n*hidden);
    for (unsigned i=0; i<3; ++i) {
        const auto& w = qsa[i];
        if (cudaGetLastError() != cudaSuccess ||
            !run_bf16(nullptr,80,n,w,standalone,ref) ||
            !run_bf16(nullptr,80,n,w,packed,got)) return false;
        ref += n*w.rows;
        got += n*w.rows;
    }
    // Only the reference requires padded rows.
    exact_prefill_full_kernel<48,32,true><<<dim3(1,ceil_div(n,32u)),192>>>(
        a.raw,b.raw,nullptr,x,ref_a,ref_b);
    Tensor both = a;
    both.rows += b.rows;
    return cudaGetLastError() == cudaSuccess &&
        run_bf16_ab(nullptr,80,n,a,b,x,ya,yb,work.data,work.bytes,packed) &&
        run_bf16(nullptr,80,n,both,standalone,joined) &&
        cudaStreamSynchronize(nullptr) == cudaSuccess;
}

#if HDLAB_FAST_FMAD
bool test_mup_reference(unsigned n,Tensor up,const uint16_t* low,float* normalized,float* mix,
                        float* ref) {
    if (!configure_mup()) return false;
    auto* packed = reinterpret_cast<uint2*>(normalized)+uint64_t(n)*(H4/4);
    auto* gates = reinterpret_cast<uint2*>(mix);
    if (cudaMemcpyAsync(packed,low,2ull*n*hc_rank,cudaMemcpyDefault) != cudaSuccess ||
        !run_bf16(nullptr,80,n,up,packed,reinterpret_cast<__nv_bfloat16*>(gates))) return false;
    launch_hc_mix(nullptr,n,hidden,gates,reinterpret_cast<const uint2*>(normalized),
                  reinterpret_cast<float4*>(ref),true);
    return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess;
}

bool test_mup(unsigned n,Tensor up,float* normalized,float* x,uint16_t* pack,
              const uint16_t* router,float* scale,bool use_n128) {
    auto* low = reinterpret_cast<uint2*>(normalized)+uint64_t(n)*(H4/4);
    auto* dst = router ? mup::mlp_dst(low,n) : reinterpret_cast<uint4*>(pack);
    bool ok;
    if (router) {
        ok = x ? mup::launch<true,true,true>(nullptr,n,up,low,normalized,x,dst,router,scale,use_n128)
               : mup::launch<false,true,true>(nullptr,n,up,low,normalized,x,dst,router,scale,use_n128);
        if (ok) ok = cudaMemcpyAsync(pack,dst,2ull*n*hidden,cudaMemcpyDefault) == cudaSuccess;
    } else if (pack) {
        ok = x ? mup::launch<true,true,false>(nullptr,n,up,low,normalized,x,dst,nullptr,nullptr,use_n128)
               : mup::launch<false,true,false>(nullptr,n,up,low,normalized,x,dst,nullptr,nullptr,use_n128);
    } else {
        ok = mup::launch<true,false,false>(nullptr,n,up,low,normalized,x,nullptr,nullptr,nullptr,use_n128);
    }
    return ok && cudaStreamSynchronize(nullptr) == cudaSuccess;
}
#endif
bool test_hc_bf16(unsigned n,Tensor down,Tensor up,const float* norm,float* low,float* x,
                float* normalized,float* mix) {
    auto* input = reinterpret_cast<uint2*>(normalized);
    auto* packed = reinterpret_cast<uint2*>(normalized)+uint64_t(n)*(H4/4);
    auto* gates = reinterpret_cast<uint2*>(mix);
    bf16_pack(nullptr,norm,input,n*H4);
    if (cudaGetLastError() != cudaSuccess || !run_bf16(nullptr,80,n,down,input,low)) return false;
    const unsigned count = n*(down.rows/4);
    hc_activate_fast_kernel<true><<<ceil_div(count,256u),256>>>(reinterpret_cast<float4*>(low),packed,count);
    if (cudaGetLastError() != cudaSuccess ||
        !run_bf16(nullptr,80,n,up,packed,reinterpret_cast<__nv_bfloat16*>(gates))) return false;
    launch_hc_mix(nullptr,n,hidden,gates,input,reinterpret_cast<float4*>(x),hc_prefill_fast());
    return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess;
}
bool test_hc_down(Tensor w,const float* x,float* ref,float* got,unsigned n,Workspace work) {
    ExactSplit split{};
    split.sms = 80;
    return run_exact(nullptr,n,{w,x,ref},work,true,split) &&
           run(nullptr,n,w.rows,Activate{ref,nullptr,w.rows,.25f}) &&
           run_hc_down<true>(nullptr,n,{w,x,got},work,split.sms);
}
bool test_projection(Tensor w,const float* x,float* y,unsigned n,Workspace work,bool fast,bool precise) {
    // Standalone parity calls have no Live scratch or bind-time initialization.
    ExactSplit split{};
    constexpr size_t bytes = exact_counters*sizeof(unsigned);
    if (fast && work.data && work.bytes >= bytes && !(uintptr_t(work.data)&15)) {
        split.counters = static_cast<unsigned*>(work.data);
        if (!split.initialize(static_cast<cudaStream_t>(work.stream))) return false;
        work.data = static_cast<uint8_t*>(work.data)+bytes;
        work.bytes -= bytes;
    }
    return run_exact(work.stream,n,{w,x,y,precise},work,fast,split);
}
bool test_projection(Tensor w,const float* x,float* y,unsigned n,Workspace work,bool fast) {
    return test_projection(w,x,y,n,work,fast,false);
}
bool test_shared_gate_up_swiglu(Tensor gate,Tensor up,Tensor router,const float* x,float* out,
                                float* scale,unsigned n,Workspace work) {
    ExactSplit split{};
    constexpr size_t bytes = exact_counters*sizeof(unsigned);
    if (work.data && work.bytes >= bytes && !(uintptr_t(work.data)&15)) {
        split.counters = static_cast<unsigned*>(work.data);
        if (!split.initialize(static_cast<cudaStream_t>(work.stream))) return false;
        work.data = static_cast<uint8_t*>(work.data)+bytes;
        work.bytes -= bytes;
    }
    if (n >= 64)
        return launch_shared_prefill(static_cast<cudaStream_t>(work.stream),gate,up,router,x,out,scale,n);
    return run_shared_gate_up_swiglu(work.stream,n,gate,up,router,x,out,scale,work,split);
}
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
bool test_score_r32(const BatchRow* meta,const float* index,float* ref,float* got,unsigned groups,unsigned n,bool bf16) {
    auto launch = [&]<class P>() {
        score_groups_tiled<P,true,2><<<score_grid<2>(groups,n),256>>>(meta,0,index,ref,n);
        launch_score_r32<P>(meta,0,index,got,n,groups,nullptr);
    };
    if (bf16) launch.operator()<Bf16Page>();
    else launch.operator()<QsaPage>();
    return cudaGetLastError() == cudaSuccess;
}
bool test_select_512(const BatchRow* meta,const float* scores,Selection* ref,Selection* got,unsigned n,unsigned limit,unsigned groups) {
    select_groups_prefill<0><<<n,256>>>(meta,scores,ref,limit);
    if (groups > 16384) select_groups_prefill_512t<16><<<n,512>>>(meta,scores,got,limit);
    else select_groups_prefill_512t<8><<<n,512>>>(meta,scores,got,limit);
    return cudaGetLastError() == cudaSuccess;
}
#endif
bool test_scores(const BatchRow* meta,const float* index,float* scores,unsigned groups,unsigned n,
                 bool tiled,bool single_page) {
    if (tiled && n >= 128 && !single_page)
        score_groups_tiled<QsaPage,true,2><<<score_grid<2>(groups,n),score_warps*32>>>(meta,0,index,scores,n);
    else if (tiled)
        score_groups_tiled<QsaPage,true><<<score_grid(groups,n),score_warps*32>>>(meta,0,index,scores,n);
    else
        score_groups<QsaPage><<<dim3((groups+3)/4,n),128>>>(meta,0,index,scores);
    return cudaGetLastError() == cudaSuccess;
}
bool test_post_moe(unsigned n,const float* down,const Route* routes,float* hyper,float* inject,
                   float* block,float* shared,float* scale,float* normalized,Tensor gain,bool fused,
                   bool packed) {
    Inject op{HcStorage{hyper,packed},inject,block,shared,scale};
    if (fused) {
        decode::post_moe<<<n,512>>>(down,routes,op,gain,normalized);
        return cudaGetLastError() == cudaSuccess;
    }
    routed::moe_combine<routed::Shape><<<dim3((hidden/4+127)/128,n),128>>>(down,routes,block);
    return run_inject(nullptr,n,op,normalized,gain,normalized != nullptr);
}
#if HDLAB_FAST_FMAD
bool test_qsa_norm_rope(unsigned n,BatchRow* meta,float* qg,float* q,float* gate,float* k,float* index,
                        Tensor qn,Tensor kn,Tensor inorm,bool candidate,bool direct) {
    Rope op{meta,qg,q,gate,k,index};
    if (direct) {
        if (candidate)
            qsa_norm_rope_warp_kernel<<<dim3(ceil_div(q_heads+kv_heads+4u,8u),n),256>>>(op,qn,kn,inorm);
        else
            qsa_norm_rope_fused_kernel<<<dim3(q_heads+kv_heads+4,n),128>>>(op,qn,kn,inorm);
        return cudaGetLastError() == cudaSuccess;
    }
    if (candidate) return launch_qsa_norm_rope(nullptr,n,op,qn,kn,inorm);
    const bool unpack = n > 32;
    return (unpack || run(nullptr,n,Q,Unpack{qg,q})) &&
        run_norm(nullptr,n,q_heads,{unpack ? qg : q,q,head_dim,Q,qn,nullptr,0.f,unpack}) &&
        run_norm(nullptr,n,kv_heads,{k,k,head_dim,K,kn}) &&
        run_norm(nullptr,n,4,{index,index,index_dim,5*index_dim,inorm}) &&
        run(nullptr,n,(q_heads+kv_heads+4)*Mrope::pairs,op);
}
#endif
bool test_gdn_rht(unsigned n,const float* recur,const float* gate,Tensor gain,fitq10::Sm80Weight w,
                  fitq10::sm80::RhtRows out,bool decode) {
    if (decode) gdn_norm_rht2048_kernel<true><<<n,768>>>(recur,gate,gain,w,out,nullptr,0);
    else if (gain.cols == 128) gdn_norm_rht2048_kernel<false,true><<<n,384>>>(recur,gate,gain,w,out,nullptr,0);
    else gdn_norm_rht2048_kernel<false><<<n,384>>>(recur,gate,gain,w,out,nullptr,0);
    return cudaGetLastError() == cudaSuccess;
}
bool test_gdn_resources(bool (*check)(const char*,const void*,unsigned,int));
// Launch the production shapes on independent buffers for bitwise comparison.
bool test_store_kv_tiny(BatchRow* meta,const float* k,const float* v,bool rot) {
    store_kv<QsaPage><<<kv_heads,16>>>(meta,0,k,v,rot);
    if (cudaGetLastError() != cudaSuccess) return false;
    store_kv_tiny<<<kv_heads,128>>>(meta+1,0,k,v,rot);
    return cudaGetLastError() == cudaSuccess;
}
bool test_hc_down_finish16(const float* part,float* low,float* inject,unsigned n,unsigned stride) {
    hc_down_finish<<<ceil_div(n*stride,64),64>>>(part,low,inject,n,stride);
    if (cudaGetLastError() != cudaSuccess) return false;
    hc_down_finish<<<ceil_div(n*stride,16),16>>>(part,low+n*hc_rank,inject+n*4,n,stride);
    return cudaGetLastError() == cudaSuccess;
}
bool test_decode_resources() {
    using fitq10::Code;
    static constexpr auto check = [](const char* name,unsigned tile,auto kernel,unsigned threads,size_t dynamic = 0,int minimum = 1) {
        cudaFuncAttributes attr{};
        int resident{};
        if (cudaFuncGetAttributes(&attr,kernel) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,kernel,threads,dynamic) != cudaSuccess)
            return false;
        std::printf("%s[%u] regs=%d local=%zu shared=%zu CTAs/SM=%d\n",
                    name,tile,attr.numRegs,attr.localSizeBytes,attr.sharedSizeBytes+dynamic,resident);
        return resident >= minimum && !attr.localSizeBytes;
    };
    auto streams = [&]<Code C>(const char* decode,const char* tail) {
        constexpr auto gu = sizeof(routed::RoutedStreamSmem<16,true>);
        constexpr auto down = sizeof(routed::RoutedStreamSmem<16,false>);
#if HDLAB_FAST_FMAD
        constexpr auto compact = sizeof(routed::RoutedStreamSmem<16,true,true>);
        if (!check(decode,16,routed::routed_stream_kernel<routed::Shape,16,C,true,true,true>,256,compact,4) ||
            !check(decode,16,routed::routed_stream_kernel<routed::Shape,16,C,false,true,true>,256,down,4) ||
            !check(tail,16,routed::routed_kernel<routed::Shape,16,C,true,true,true>,256,compact,4) ||
            !check(tail,16,routed::routed_kernel<routed::Shape,16,C,true,false,true>,256,down,4)) return false;
#endif
        // Decode keeps the default partition. Two gate/up CTAs fit in 32 KiB.
        return check(decode,16,routed::routed_stream_kernel<routed::Shape,16,C,true,true>,256,gu,2) &&
               check(decode,16,routed::routed_stream_kernel<routed::Shape,16,C,false,true>,256,down,4) &&
               check(tail,16,routed::routed_kernel<routed::Shape,16,C,true,true>,256,gu,4) &&
               check(tail,16,routed::routed_kernel<routed::Shape,16,C,true,false>,256,down,4);
    };
    auto cfg_she = [] {
        return configure_sm80_kernel_attrs(reinterpret_cast<const void*>(exact_bf16_tc_m8_kernel<8>),0) == cudaSuccess &&
               configure_sm80_kernel_attrs(reinterpret_cast<const void*>(exact_bf16_tc_m8_kernel<16>),0) == cudaSuccess &&
               configure_sm80_kernel_attrs(reinterpret_cast<const void*>(bf16_gemv::bf16_tc_m8_batch_kernel<8>),0) == cudaSuccess &&
               configure_sm80_kernel_attrs(reinterpret_cast<const void*>(bf16_gemv::bf16_tc_m8_batch_kernel<16>),0) == cudaSuccess &&
               configure_sm80_kernel_attrs(reinterpret_cast<const void*>(bf16_gemv::bf16_tc_m8_batch_kernel<32>),0) == cudaSuccess &&
               configure_sm80_kernel_attrs(reinterpret_cast<const void*>(shared_gate_up_swiglu_tc_kernel<8>),0) == cudaSuccess &&
               configure_sm80_kernel_attrs(reinterpret_cast<const void*>(shared_gate_up_swiglu_tc_kernel<16>),0) == cudaSuccess &&
               configure_sm80_kernel_attrs(reinterpret_cast<const void*>(shared_gate_up_swiglu_tc_kernel<32>),0) == cudaSuccess;
    };
    return check("selection",0,select_groups_kernel,256) &&
           check("selection 1024",0,select_groups_prefill<4>,256) &&
           check("selection 2048",0,select_groups_prefill<8>,256) &&
           check("selection 4096",0,select_groups_prefill<16>,256) &&
           check("selection 8192",0,select_groups_prefill<32>,256) &&
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
           check("selection 16384",0,select_groups_prefill_512t<8>,512) &&
           check("selection 32768",0,select_groups_prefill_512t<16>,512) &&
           check("index R32 QSA",2,score_groups_r32_p32_kernel<QsaPage,2>,256) &&
           check("index R32 QSA",4,score_groups_r32_p32_kernel<QsaPage,4>,256) &&
           check("index R32 QSA",8,score_groups_r32_p32_kernel<QsaPage,8>,256) &&
           check("index R32 BF16",2,score_groups_r32_p32_kernel<Bf16Page,2>,256) &&
           check("index R32 BF16",4,score_groups_r32_p32_kernel<Bf16Page,4>,256) &&
           check("index R32 BF16",8,score_groups_r32_p32_kernel<Bf16Page,8>,256) &&
#endif
           check("selection stream",0,select_groups_prefill<0>,256) &&
           test_gdn_resources([](const char* name,const void* kernel,unsigned threads,int minimum) {
               return check(name,0,kernel,threads,0,minimum);
           }) &&
           check("index TC2",0,score_groups_tiled<QsaPage,true,2>,256) &&
           check("index TC",0,score_groups_tiled<QsaPage,true>,256) &&
           check("MLP pack",0,exact_pack_mlp_kernel,128) &&
           check("MLP router",0,exact_bf16_tc_128_kernel<64,2560,true,true>,256) &&
           check("MLP gate/up",0,exact_prefill_tile_kernel<2560>,128) &&
           check("MLP down",0,exact_prefill_tile_kernel<640>,128) &&
           check("BF16 projection",0,exact_prefill_tile_kernel<2560,false,true>,128) &&
           check("GDN pair",0,exact_prefill_full_kernel<48,32,true>,192) &&
           check("HC down",72,hc_down_prefill_kernel<true,72u>,320,0,2) &&
           check("HC down",64,hc_down_prefill_kernel<true,64u>,320) &&
           check("HC down",48,hc_down_prefill_kernel<true,48u>,320) &&
           check("HC reduce",0,hc_down_reduce_kernel<true>,hc_rank/4) &&
           check("GDN shared gain",0,gdn_norm_rht2048_kernel<false,true>,384) &&
           check("GDN RHT",0,gdn_norm_rht2048_kernel<false>,384) &&
           check("GDN decode",0,gdn_norm_rht2048_kernel<true>,768) &&
           check("HC inject decode",0,hc_norm_inject_decode_kernel<>,640) &&
           check("KV tiny",0,store_kv_tiny,128) &&
           check("HC finish",16,hc_down_finish,16) &&
#if HDLAB_FAST_FMAD
           check("GDN fast compact",0,gdn_norm_rht2048_fast_kernel<false,true,true>,384) &&
           check("GDN fast shared decode",0,gdn_norm_rht2048_fast_kernel<true,true>,768) &&
           check("GDN fast decode",0,gdn_norm_rht2048_fast_kernel<true>,768) &&
           check("GDN fast shared",0,gdn_norm_rht2048_fast_kernel<false,true>,384) &&
           check("GDN fast",0,gdn_norm_rht2048_fast_kernel<false>,384) &&
           check("conv BF16 fast",0,conv_prefill_vec256_bf16_kernel<false>,256) &&
           check("conv vector",0,conv_prefill_vec_kernel<false>,128) &&
           check("conv vector BF16",0,conv_prefill_vec_kernel<true>,128) &&
#else
           check("conv vector",0,conv_prefill_vec_kernel,128) &&
#endif
           check("conv norm",0,conv_prefill_kernel<true>,128) &&
           check("HC aligned",0,hc_norm_inject_prefill_kernel<true,true>,256) &&
           check("HC inject",0,hc_norm_inject_prefill_kernel<true>,256) &&
           check("HC mix",16,hc_up_mix<16>,128,0,8) &&
           check("HC mix",32,hc_up_mix<32>,256,0,4) &&
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
           check("HC down GEMV",1,hc_down_gemv_n1_kernel,640,0,2) &&
           check("HC mix GEMV",1,hc_up_mix_gemv_n1_bf16_kernel,128) &&
#endif
           check("HC down",16,hc_down_inject_act<16>,128,0,5) &&
           check("HC down",32,hc_down_inject_act<32>,256,0,4) &&
           check("HC finish",0,hc_down_finish,64) &&
           check("router",16,exact_bf16_tc_kernel<16>,128) &&
           routed::configure_small_decode() && cfg_she() && check("post MoE",0,decode::post_moe,512) &&
           check("exact_bf16_tc_m8",8,exact_bf16_tc_m8_kernel<8>,128,0,8) &&
           check("exact_bf16_tc_m8",16,exact_bf16_tc_m8_kernel<16>,128,0,8) &&
           check("bf16_tc_m8_batch",8,bf16_gemv::bf16_tc_m8_batch_kernel<8>,128,0,8) &&
           check("bf16_tc_m8_batch",16,bf16_gemv::bf16_tc_m8_batch_kernel<16>,128,0,8) &&
           check("bf16_tc_m8_batch",32,bf16_gemv::bf16_tc_m8_batch_kernel<32>,256,0,4) &&
           check("shared_gate_up_tc",8,shared_gate_up_swiglu_tc_kernel<8>,128,0,8) &&
           check("shared_gate_up_tc",16,shared_gate_up_swiglu_tc_kernel<16>,128,0,8) &&
           check("shared_gate_up_tc",32,shared_gate_up_swiglu_tc_kernel<32>,256,0,4) &&
#if HDLAB_FAST_FMAD
           check("gu_swiglu_p5<true>",1,routed::gu_swiglu_p5<true>,256,0,4) &&
           check("gu_swiglu_p5<false>",1,routed::gu_swiglu_p5<false>,256,0,4) &&
           check("exp_down_fused",1,routed::exp_down_fused,512,0,2) &&
           check("route_shared_small_n1",1,routed::route_shared_small_n1_kernel,routed::decode_threads,0,2) &&
#endif
           check("small_input",1,routed::small_input,640,0,2) &&
           check("gu_swiglu",5,routed::gu_swiglu<1,5>,512,0,2) &&
           check("gu_swiglu",8,routed::gu_swiglu<1,8>,512,0,2) &&
           check("gu_swiglu",4,routed::gu_swiglu<4,4>,256,0,4) &&
           check("gu_swiglu",2,routed::gu_swiglu<4,2>,256,0,4) &&
           check("exp_down",1,routed::exp_down<1,1>,512,0,2) &&
           check("exp_down",4,routed::exp_down<4,1>,256,0,4) &&
           streams.template operator()<Code::t4>("decode t4","tail t4") &&
           streams.template operator()<Code::invalid>("decode mixed","tail mixed");
}
bool test_group_routes(const Route* routes,unsigned slots,void* storage,const fitq10::ExpertDesc* table,
                       bool narrow,unsigned* active,cudaStream_t st) {
    using namespace routed;
    auto* queue = static_cast<Queue*>(storage);
    if (active) build_queue<16>(routes,slots,queue,table,st,active);
    else if (narrow) {
        route_counts<experts,top_k><<<route_chunks<top_k>(slots),experts>>>(routes,slots,queue);
        group_routes<experts,top_k,32,true,64><<<1,experts>>>(routes,slots,queue,table);
        route_scatter<experts,top_k><<<(slots+127)/128,128>>>(routes,slots,queue);
    } else build_queue<32>(routes,slots,queue,table,nullptr);
    return cudaGetLastError() == cudaSuccess;
}

bool test_rs_projection(const Route* routes,unsigned slots,void* storage,const fitq10::ExpertDesc* table,
                        fitq10::sm80::RhtRows rows,float* dst,bool decode,bool gu,bool compact,bool all_t4) {
    using namespace routed;
    auto* queue = static_cast<Queue*>(storage);
    auto run = [&]<unsigned T>() {
        build_queue<T>(routes,slots,queue,table,nullptr);
        auto output = matrix(dst,slots,gu ? expert_width : hidden);
        if (gu) launch_projection<T,true>(table,routes,queue,slots,rows,output,all_t4,true,nullptr,compact);
        else launch_projection<T,false>(table,routes,queue,slots,rows,output,all_t4,true,nullptr,compact);
    };
    if (decode) run.template operator()<16>();
    else run.template operator()<32>();
    return cudaGetLastError() == cudaSuccess;
}

// Exercise T=16 separately from the T=32 FP32 oracle in test_routed.
bool test_routed_decode32(float* x,float* y,const fitq10::ExpertDesc* table,const Route* routes,
                          Workspace queues,Workspace work,bool all_t4) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    return routed::launch_tile<16>(32,x,y,table,routes,queues,work,all_t4,fitq10::Mode::Fast,nullptr,false,nullptr,false);
#else
    return routed::launch_tile<16>(32,x,y,table,routes,queues,work,all_t4,fitq10::Mode::Fast,nullptr,false);
#endif
}
bool test_routed(unsigned n,float* x,float* y,const fitq10::ExpertDesc* table,const Route* routes,
                 Workspace queues,Workspace work,bool all_t4,fitq10::Mode mode) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    // This fixture inspects per-expert down storage. The fused path has
    // no such storage and is exercised separately in c1_graph_parity.
    if (mode == fitq10::Mode::Fast && n == 1)
        return test_c1_parts(x,y,table,routes,work,routed::c1_gu_parts5_fast(),false);
#endif
    // Keep the DP4A bitwise oracle on the FP32 cache. Test BF16 before
    // intermediate requantization in test_rs_projection.
    if (mode == fitq10::Mode::Fast && n > 8) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (n >= 32) return routed::launch_tile<32>(n,x,y,table,routes,queues,work,all_t4,mode,nullptr,false,nullptr,false);
        return routed::launch_tile<8>(n,x,y,table,routes,queues,work,all_t4,mode,nullptr,false,nullptr,false);
#else
        if (n >= 32) return routed::launch_tile<32>(n,x,y,table,routes,queues,work,all_t4,mode,nullptr,false);
        return routed::launch_tile<8>(n,x,y,table,routes,queues,work,all_t4,mode,nullptr,false);
#endif
    }
    return routed::launch(n,x,y,table,routes,queues,work,all_t4,mode);
}
#endif
#ifdef HDLAB_QWEN38_SCALED_TEST
bool test_exact(Tensor w,const float* x,float* y,unsigned count) {
    return run_exact(nullptr,count,{w,x,y});
}
bool test_norm(float* x,const float* z,Tensor w,unsigned rows,unsigned heads,unsigned width,float scale) {
    return run_norm(nullptr,rows,heads,{x,x,width,width*heads,w,z,scale});
}
bool test_ple(BatchRow* meta,unsigned rows,unsigned seqs,float* key,float* val,float* hyper,
              Tensor gain,Tensor conv,float* v,float* vn) {
    return run_ple(nullptr,rows,seqs,{meta,key,val,hyper,gain,gain,gain,conv,0,nullptr},v,vn);
}
#endif
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_SCALED_TEST)
// Exercise the long-context kernels without running 8K prompt rows through
// all 48 layers of the numerical fixture. All inputs are device addresses.
bool test_indexer(const BatchRow* meta,const float* queries,float* scores,Selection* chosen,
                  unsigned groups) {
    score_groups<QsaPage><<<dim3((groups+3)/4,2),128>>>(meta,0,queries,scores);
    select_groups_kernel<<<2,256>>>(meta,scores,chosen,index_top_k);
    return cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}
#endif
struct LiveBatch {
    uint16_t* lora_slots{};
    float* lora_scales{};
    bool active_lora{};
    struct Sequence {
        uint8_t *state{}, *shadow{}, *branches{};
        unsigned cut{}, first{}, count{}, page_start{}, pages{};
    };
    Scratch s;
#ifdef __CUDACC__
    bool hc_up_tc = true;
    // Live owns this batch through graph teardown, including partial bind failures.
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    fitq10::prefill::BucketSync moe_bkt_{};
    bool initialize_buckets(cudaStream_t main) {
        auto& sync = moe_bkt_;
        if (cudaEventCreateWithFlags(&sync.fork,cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(sync.fork,main) != cudaSuccess) return false;
        for (unsigned k = 0; k < 3; ++k) {
            if (cudaStreamCreateWithFlags(&sync.aux[k],cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&sync.join[k],cudaEventDisableTiming) != cudaSuccess ||
                cudaStreamWaitEvent(sync.aux[k],sync.fork,0) != cudaSuccess ||
                cudaEventRecord(sync.join[k],sync.aux[k]) != cudaSuccess ||
                cudaStreamWaitEvent(main,sync.join[k],0) != cudaSuccess) return false;
        }
        return true;
    }
#endif
    cudaStream_t aux_stream_{}, prefill_stream_{}, input_stream_{}, dspark_stream_{};
    cudaEvent_t ev_moe_fork_{}, ev_moe_join_{}, ev_input_join_{};
    cudaEvent_t ev_dspark_fork_{}, ev_dspark_join_{};
    bool stage_verify(cudaStream_t main,unsigned count) {
        auto& d = s.draft;
        auto* stage = reinterpret_cast<dspark::VerifyStage*>(d.taps);
        auto ws = d.mma;
        // The default MMA lease fits seven FC rows. Borrow unused draft
        // logits above the projection matrices for the eight-row case.
        constexpr unsigned used = dspark::VerifyStage::rows*2*dspark::packed;
        static_assert(used+256*1024 < dspark::logits_count);
        if (count > dspark::B) ws = {d.base_logits+used,1u<<20,dspark_stream_};
        ws.stream = dspark_stream_;
        if (cudaEventRecord(ev_dspark_fork_,main) != cudaSuccess ||
            cudaStreamWaitEvent(dspark_stream_,ev_dspark_fork_,0) != cudaSuccess) return false;
        const bool ok = cudaMemsetAsync(&stage->bad,0,sizeof(stage->bad),dspark_stream_) == cudaSuccess &&
            dspark::ingest_context_device(draft,ws,d,s.capture,count,0,stage->codes,stage->scales,
                {},0,count,&stage->bad,fitq10::Mode::Fast,s.meta);
        return cudaEventRecord(ev_dspark_join_,dspark_stream_) == cudaSuccess && ok;
    }
    cudaStream_t moe_aux() const { return n > 32 ? prefill_stream_ : aux_stream_; }
    bool fork_moe(cudaStream_t main,bool parallel_input) {
        return cudaEventRecord(ev_moe_fork_,main) == cudaSuccess &&
               cudaStreamWaitEvent(moe_aux(),ev_moe_fork_,0) == cudaSuccess &&
               (!parallel_input || cudaStreamWaitEvent(input_stream_,ev_moe_fork_,0) == cudaSuccess);
    }
    bool join_aux(cudaStream_t main) {
        return cudaEventRecord(ev_moe_join_,moe_aux()) == cudaSuccess &&
               cudaStreamWaitEvent(main,ev_moe_join_,0) == cudaSuccess;
    }
    bool join_moe(cudaStream_t main,bool parallel_input,bool wait_aux = true) {
        const bool aux = !wait_aux || join_aux(main);
        const bool input = !parallel_input ||
            (cudaEventRecord(ev_input_join_,input_stream_) == cudaSuccess &&
             cudaStreamWaitEvent(main,ev_input_join_,0) == cudaSuccess);
        return aux && input;
    }
    ~LiveBatch() {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        for (auto stream : moe_bkt_.aux) if (stream) cudaStreamSynchronize(stream);
        for (auto event : moe_bkt_.join) if (event) cudaEventDestroy(event);
        if (moe_bkt_.fork) cudaEventDestroy(moe_bkt_.fork);
        for (auto stream : moe_bkt_.aux) if (stream) cudaStreamDestroy(stream);
#endif
        if (dspark_stream_) cudaStreamSynchronize(dspark_stream_);
        if (input_stream_) cudaStreamSynchronize(input_stream_);
        if (ev_input_join_) cudaEventDestroy(ev_input_join_);
        if (input_stream_) cudaStreamDestroy(input_stream_);
        if (prefill_stream_) cudaStreamSynchronize(prefill_stream_);
        if (aux_stream_) cudaStreamSynchronize(aux_stream_);
        if (ev_dspark_join_) cudaEventDestroy(ev_dspark_join_);
        if (ev_dspark_fork_) cudaEventDestroy(ev_dspark_fork_);
        if (ev_moe_join_) cudaEventDestroy(ev_moe_join_);
        if (ev_moe_fork_) cudaEventDestroy(ev_moe_fork_);
        if (dspark_stream_) cudaStreamDestroy(dspark_stream_);
        if (prefill_stream_) cudaStreamDestroy(prefill_stream_);
        if (aux_stream_) cudaStreamDestroy(aux_stream_);
    }
#endif
    dspark::Weights draft{};
    std::vector<Sequence> seq;
    std::vector<BatchRow> rows;
    // Build with the original host libm path before seal. No recurrence or
    // phase rounding changes. One entry per reachable text coordinate.
    std::vector<Mrope> rotations;
    Mrope rotation(int32_t text,const int32_t* axes) const {
        if (axes && (axes[0] != axes[1] || axes[0] != axes[2])) return Mrope(text,axes);
        const auto pos = axes ? axes[0] : text;
        if (unsigned(pos) < rotations.size()) return rotations[pos];
        return Mrope(pos);
    }
    std::vector<uint8_t*> maps;
    std::vector<unsigned> row_index;
    std::vector<fitq10::ExpertDesc> expert;
    std::vector<fitq10::Selection> selections;
    TokenInput tap{};
    unsigned n{}, seqs{}, page_count{}, sampled{}, longest{};
    // Captured tap planes use the executable's stride. Ingest still visits only live rows.
    unsigned tap_stride_rows{};
    bool compact{};
    LiveBatch(uint8_t* base,const ArenaConfigC& c,const Descriptor& d,void* stream)
        : s(base,c,d,stream),seq(c.n_active+c.n_pm),rows(s.capacity),
          maps(seq.size()*max_pages),row_index(s.capacity),expert((layers+d.loader.mtp)*experts),
          selections(s.capacity*top_k) {
        const auto count = std::min<uint64_t>(c.pages,max_pages)*page_tokens;
        rotations.reserve(count);
        for (unsigned i = 0; i < count; ++i) rotations.emplace_back(int32_t(i));
    }
};
#ifdef __CUDACC__
// Fast counterpart of routed::launch_tile. Queue construction and the input
// transform are independent. Keep all expert weight reads after the join.
template<unsigned T>
static bool overlap_routed(LiveBatch& b,MatrixView input,const fitq10::ExpertDesc* table,bool all_t4,
                           cudaStream_t st,cudaStream_t route,cudaStream_t prep,float** down,
                          [[maybe_unused]] const float* partial,unsigned* active) {
    using namespace routed;
    auto& s = b.s;
    const unsigned n = b.n, slots = n*top_k;
    constexpr bool aligned = expert_width%M_CTA == 0 && hidden%M_CTA == 0;
    constexpr bool bucketed = T == 32 && aligned;
    auto* queue = n > 1 ? static_cast<Queue*>(s.queues.data) : nullptr;
    const bool lpt_table = bucketed || (aligned && (T == 8 || T == 16));
    if (queue) build_queue<T>(s.routes,slots,queue,lpt_table ? table : nullptr,route,active);
    constexpr unsigned dx = (hidden+63)/64*64, dh = (expert_width+63)/64*64;
    auto* xq = static_cast<int8_t*>(s.work.data);
    auto* hq = xq+n*dx;
    auto* dbuf = reinterpret_cast<float*>(hq+slots*dh);
    auto* tmp = dbuf+slots*hidden;
    auto* stats = tmp+slots*expert_width;
    RhtRows x{xq,stats,reinterpret_cast<int*>(stats+n),dx,n};
    stats += 2*n;
    RhtRows h{hq,stats,reinterpret_cast<int*>(stats+slots),dh,slots};
    // Gate input reads table[0] only, independent of routes and queue construction.
    if constexpr (aligned) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (input.dtype == Dtype::Bf16)
            rht_hq<routed::Shape,false,true><<<n,rht_hq_threads<routed::Shape,false>(),0,prep>>>(input,table,nullptr,x);
        else if (n <= 32 && decode_fast() && !(uintptr_t(s.x)&15u))
            rht_gate_decode<routed::Shape><<<n+(partial ? ceil_div(n,10u) : 0),320,0,prep>>>(
                s.x,table,x,partial,s.shared_scale);
        else
#endif
            rht_hq<routed::Shape,false><<<n,rht_hq_threads<routed::Shape,false>(),0,prep>>>(input,table,nullptr,x);
    } else rht_reference<routed::Shape><<<n,128,0,prep>>>(input,table,nullptr,x,false);
    if (!b.join_moe(st,prep != st,route != st) || cudaGetLastError() != cudaSuccess) return false;
    auto project = [&]<bool Gu>(RhtRows rows,MatrixView dst) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if constexpr (T == 32)
            return launch_projection<T,Gu>(table,s.routes,queue,slots,rows,dst,all_t4,true,st,
                                           rs_fast(),&b.moe_bkt_);
        else {
            launch_projection<T,Gu>(table,s.routes,queue,slots,rows,dst,all_t4,true,st);
            return true;
        }
#else
        launch_projection<T,Gu>(table,s.routes,queue,slots,rows,dst,all_t4,true,st);
#endif
    };
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    auto mid = mid_view(tmp,slots,aligned && (T != 32 || queue));
#else
    auto mid = matrix(tmp,slots,expert_width);
#endif
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    if (!project.template operator()<true>(x,mid)) return false;
#else
    project.template operator()<true>(x,mid);
#endif
    if constexpr (aligned) launch_rht_down(mid,table,s.routes,h,st);
    else rht_reference<routed::Shape><<<slots,128,0,st>>>(mid,table,s.routes,h,true);
    const auto dst = down_view(dbuf,slots,aligned && (T != 32 || queue),down != nullptr);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    if (!project.template operator()<false>(h,dst)) return false;
#else
    project.template operator()<false>(h,dst);
#endif
    if (!retain_down(down,dst)) combine_down(dst,s.routes,s.block,st);
    return cudaGetLastError() == cudaSuccess;
}
static bool overlap_moe(LiveBatch& b,MatrixView input,const fitq10::ExpertDesc* table,bool all_t4,
                        cudaStream_t st,cudaStream_t route,cudaStream_t prep,float** down,
                          [[maybe_unused]] const float* partial,unsigned* active) {
#ifdef HDLAB_QWEN38_FIXED_TILES
    if (b.n <= 8) {
        auto& s = b.s;
        return routed::small_moe(b.n,s.x,s.block,table,s.routes,s.queues,s.work,down,
                                 route,prep,[&] { return b.join_moe(st,prep != st,route != st); }
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                                 ,active
#endif
                                 );
    }
#endif
    if (b.n >= 128) return overlap_routed<32>(b,input,table,all_t4,st,route,prep,down,partial,active);
    if (b.n >= 32 || routed::count_in_queue(b.n)) return overlap_routed<16>(b,input,table,all_t4,st,route,prep,down,partial,active);
    return overlap_routed<8>(b,input,table,all_t4,st,route,prep,down,partial,active);
}
template<class Submit>
static bool capture_graph(cudaStream_t st,void*& target,Submit submit) {
    if (cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    const bool ok = submit();
    cudaGraph_t graph{};
    const auto end = cudaStreamEndCapture(st,&graph);
    cudaGraphExec_t exec{};
    const bool instantiated = ok && end == cudaSuccess && graph &&
        cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0) == cudaSuccess;
    if (graph) cudaGraphDestroy(graph);
    if (!instantiated) return false;
    target = exec;
    return cudaGraphUpload(exec,st) == cudaSuccess;
}
#endif
Live::Live(bool skip_multi_ingest) : dspark_skip_multi_ingest_(skip_multi_ingest) {}
void Live::reset_graphs() {
    auto reset = [](DecodeGraph& g) {
#ifdef __CUDACC__
        if (g.exec) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g.exec));
#endif
        g = {};
    };
    reset(prefill_graph_);
    for (auto& g : graphs_) reset(g);
    for (auto& g : verify_graphs_) reset(g);
#ifdef __CUDACC__
    if (propose_graph_) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(propose_graph_));
#endif
    propose_graph_ = nullptr;
    capture_propose_ = false;
    graph_exec_bytes_ = 0;
#ifdef HDLAB_QWEN38_SCALED_TEST
    graph_replays = 0;
#endif
    verify_graph_replays = verify_graph_misses = 0;
    propose_graph_launches = propose_graph_misses = 0;
}
void Live::reset_profiler() {
#ifdef __CUDACC__
    if (prof_a_) cudaEventDestroy(static_cast<cudaEvent_t>(prof_a_));
    if (prof_b_) cudaEventDestroy(static_cast<cudaEvent_t>(prof_b_));
#endif
    prof_a_ = prof_b_ = nullptr;
    prof_ = prof_has_prev_ = false;
}
Live::~Live() {
    reset_profiler();
    reset_graphs();
#ifdef __CUDACC__
    if (io_stream_) cudaStreamDestroy(io_stream_);
#endif
}
bool Live::copy(void* dst,const void* src,size_t bytes,[[maybe_unused]] Copy direction,
                [[maybe_unused]] bool io) {
#ifdef __CUDACC__
    if (direction == Copy::Local)
        return cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,static_cast<cudaStream_t>(stream_)) == cudaSuccess;
    auto& stage = io ? pinned_io_ : pinned_main_;
    auto stream = io ? io_stream_ : static_cast<cudaStream_t>(stream_);
    const auto kind = direction == Copy::Upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    return stage.transfer(dst,src,bytes,kind,stream) == cudaSuccess;
#else
    std::memcpy(dst,src,bytes);
    return true;
#endif
}
DeviceBuffer::~DeviceBuffer() {
#ifdef __CUDACC__
    if (data) cudaFree(data);
#else
    delete[] data;
#endif
}
void DeviceBuffer::allocate(uint64_t bytes) {
    size = bytes;
#ifdef __CUDACC__
    if (cudaMalloc(&data,bytes) != cudaSuccess) throw std::runtime_error("CUDA arena allocation failed");
#else
    data = new uint8_t[bytes];
#endif
}
void Live::bind(Descriptor& d,const ArenaConfigC& c,void* stream) {
    reset_profiler();
    reset_graphs();
    desc_ = &d;
    stream_ = stream;
#ifdef __CUDACC__
    const char* env = std::getenv("HDLAB_PROF_STAGES");
    if (env && env[0] == '1' && !env[1]) {
        cudaEvent_t a{}, b{};
        if (cudaEventCreate(&a) != cudaSuccess || cudaEventCreate(&b) != cudaSuccess) {
            if (a) cudaEventDestroy(a);
            throw std::runtime_error("CUDA profiling event setup failed");
        }
        prof_a_ = a;
        prof_b_ = b;
        prof_ = true;
    }
    bool defer_ingest = d.dspark && options_.mode == fitq10::Mode::Fast && !prof_;
#ifdef HDLAB_QWEN38_SCALED_TEST
#ifdef PROD_PARITY_GRAPH_TEST
    defer_ingest &= test_async_ingest;
#else
    defer_ingest = false;
#endif
#endif
    const bool count_experts = enable_expert_counts();
    const size_t status_bytes = defer_ingest ? sizeof(uint32_t) : 0;
    const size_t adapter_host_bytes = d.adapters.slots ?
        size_t(std::max(c.bucket_rows,c.chunk_tokens))*(sizeof(float)+sizeof(uint16_t)) : 0;
    if (pinned_main_.allocate(status_bytes+adapter_host_bytes) != cudaSuccess ||
        pinned_io_.allocate(count_experts ? layers*sizeof(unsigned) : 0) != cudaSuccess ||
        cudaStreamCreateWithFlags(&io_stream_,cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("CUDA host staging setup failed");
    if (count_experts) {
        // UVA cudaHostAlloc memory has identical host and device addresses.
        // The IO transfer/warmup range ends strictly before these 48 words.
        void* mapped{};
        cudaFuncAttributes attr{};
        if (cudaHostGetDevicePointer(&mapped,pinned_io_.data,0) != cudaSuccess || mapped != pinned_io_.data ||
            cudaFuncGetAttributes(&attr,count_active_experts) != cudaSuccess ||
            cudaFuncGetAttributes(&attr,merge_expert_masks) != cudaSuccess)
            throw std::runtime_error("expert telemetry mapping failed");
    }
    if (defer_ingest) {
        // Only append_plane's error branch writes this mapped word. Keep it
        // outside all transfer ranges and read it only after a stream fence.
        void* mapped{};
        if (cudaHostGetDevicePointer(&mapped,pinned_main_.data,0) != cudaSuccess)
            throw std::runtime_error("DSpark ingest status mapping failed");
        ingest_status_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(pinned_main_.data)+PinnedStage::capacity);
        device_ingest_status_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(mapped)+PinnedStage::capacity);
        *ingest_status_ = 0;
    }
    if (fitq10::init_sm80() != DispatchStatus::Ok ||
        !configure_forward<Embed,Gather,Capture,TapHc4Mean,SaveHidden,MergeInput,Activate,Mix,Inject,
            Convolve,ConvRows,ConvPublish,Decay,Unpack,Rope,Pool,PoolRows,PoolPublish,PoolRope<QsaPage>,PoolRope<Bf16Page>,
            Restore,RestoreDevice,Publish<QsaPage>,Publish<Bf16Page>>())
        throw std::runtime_error("FITQ SM80 setup failed");
#endif
    weights_.allocate(d.plan.W.bytes);
    struct FileNameKey {
        const fitq10::Container* file{};
        std::string_view name;
        bool operator==(const FileNameKey&) const = default;
    };
    struct FileNameHash {
        size_t operator()(const FileNameKey& k) const noexcept {
            return std::hash<const void*>{}(k.file) ^
                   (std::hash<std::string_view>{}(k.name) * 0x9e3779b97f4a7c15ULL);
        }
    };
    std::vector<RamShard*> ram_shards;
    std::vector<const HostShard*> ram_meta;
    std::unordered_set<FileNameKey, FileNameHash> ram_ple_keys;
    ram_shards_.clear();
    {
        uint64_t first = 0;
        for (const auto& shard : shards_) {
            auto t = d.table;
            t.first_row = first;
            t.row_count = shard.rows;
            t.shard = shard.id;
            t.cache_bytes /= shards_.size();
            TablePart parts[] = {d.parts[0],d.parts[1]};
            parts[0].offset = shard.data;
            parts[1].offset = shard.scales;
            for (auto& p : parts) {
                p.length = p.row_stride*t.row_count;
                if (t.mode == TableMode::Hybrid) p.backing = PinKind::EvictableCache;
            }
            t.parts = parts;
            const auto fd = shard.file->fd;
            t.fd_lease = fd;
            const unsigned max_rows = std::min(16*std::max(c.chunk_tokens,c.bucket_rows),shard.rows);
            if (t.mode == TableMode::Ram) {
                auto ptr = std::make_unique<RamShard>(t,fd,/*defer_populate=*/true);
                ram_shards.push_back(ptr.get());
                ram_shards_.push_back(ptr.get());
                ram_meta.push_back(&shard);
                if (!shard.tensor_name.empty()) ram_ple_keys.insert({shard.container, shard.tensor_name});
                tables_.push_back(std::move(ptr));
            } else {
                ram_shards_.push_back(nullptr);
                tables_.push_back(std::make_unique<TieredTableStore>(t,TableStoreOptions{fd,max_rows}));
            }
            first += shard.rows;
        }
    }

    bool ple_warm = false;
    if (!ram_shards.empty()) {
        uint64_t ple_lo = UINT64_MAX, ple_hi = 0;
        const fitq10::Container* ple_c = ram_meta[0]->container;
        for (size_t i = 0; i < ram_shards.size(); ++i) {
            for (unsigned pi = 0; pi < 2; ++pi) {
                ple_lo = std::min(ple_lo, ram_shards[i]->parts[pi].offset);
                ple_hi = std::max(ple_hi, ram_shards[i]->parts[pi].offset + ram_shards[i]->parts[pi].length);
            }
        }
        ple_warm = !ple_c || !ple_c->is_streamed() || (ple_hi > ple_lo && ple_c->region_warm(ple_lo, ple_hi - ple_lo));
    }

    AbortSignal abort_sig;
    std::exception_ptr ple_error;
    auto run_ple_populate = [&] {
        timetable::Span populate("cb_ple_mlock");
        if (ram_shards.empty()) return;
        const size_t nw = std::min<size_t>(12, ram_shards.size());
        std::atomic<size_t> next_sh{0};
        std::mutex err_mu;
        auto worker = [&] {
            try {
                for (;;) {
                    if (abort_sig.load()) return;
                    const size_t i = next_sh.fetch_add(1, std::memory_order_relaxed);
                    if (i >= ram_shards.size()) return;
                    auto* ram = ram_shards[i];
                    const auto& sh = *ram_meta[i];
                    bool already_faulted = false;
                    if (sh.container && sh.container->is_streamed()) {
                        const std::pair<std::string_view, fitq10::Bytes> mp[2] = {
                            {"scale", {ram->map[1].data, ram->parts[1].length}},
                            {"u8",    {ram->map[0].data, ram->parts[0].length}},
                        };
                        sh.container->verify_streamed_tensor(sh.tensor_name, mp);
                        already_faulted = true;
                    }
                    ram->finish_populate(already_faulted);
                }
            } catch (...) {
                {
                    std::lock_guard lock(err_mu);
                    if (!ple_error) ple_error = std::current_exception();
                }
                abort_sig.trigger();
            }
        };
        if (nw <= 1) {
            worker();
        } else {
            std::vector<std::jthread> pool;
            pool.reserve(nw - 1);
            for (size_t t = 1; t < nw; ++t) pool.emplace_back(worker);
            worker();
        }
    };

    bool dspark_uploaded_in_pool = false;
    {
        auto stage_immediate = [&](const std::string& name,const Record& r,auto& strip,auto write) {
            if (!r.target) return;
            const bool mtp = r.destination == Destination::ExternalMtp;
            if (mtp && !d.loader.mtp) return;
            uint64_t offset;
            if (!checked_add(r.offset,mtp ? mtp_offset_ : 0,offset) ||
                !fits(offset,r.bytes,d.plan.W.bytes)) throw std::runtime_error("FITQ W extent");
            auto dst = weights_.data+offset;
            auto& t = *r.target;
            auto format = r.tensor->format;
            if (r.row8) {
                t.raw = dst;
                uint64_t off=0, written=0;
                for (const auto& [key,p] : r.tensor->parts) {
                    written+=fitq10::stage_rows8(*r.tensor,off,p.bytes,
                        [&](uint64_t pos,fitq10::Bytes b){ write(dst+pos,b); });
                    off+=p.bytes.size();
                }
                if (written!=r.bytes) throw std::runtime_error("HC byte coverage");
            } else if (format == QuantFormatId::Plain8 || format == QuantFormatId::FitqPacked) {
#ifdef __CUDACC__
                if (uintptr_t(dst)%16) throw std::runtime_error("invalid SM80 weight alignment");
                uint64_t written = 0;
                t.matrix = r.file->repack_sm80(name,strip,[&](uint64_t pos,fitq10::Bytes bytes) {
                    if (!fits(pos,bytes.size(),r.bytes)) return false;
                    write(dst+pos,bytes);
                    written += bytes.size();
                    return true;
                },options_);
                t.matrix.data = dst;
                if (written != r.bytes) throw std::runtime_error("FITQ repack byte coverage mismatch");
#else
                t.matrix = r.file->stage_sm80(name,strip,{dst,r.bytes,stream},options_);
#endif
                if (t.matrix.bytes() != r.bytes) throw std::runtime_error("FITQ repack size changed");
            } else {
                t.raw = dst;
                uint64_t used = 0;
                auto upload_part = [&](const char* key) {
                    auto bytes = r.tensor->parts.at(key).bytes;
                    if (!fits(used,bytes.size(),r.bytes)) throw std::runtime_error("FITQ raw extent");
                    write(dst+used,bytes);
                    used += bytes.size();
                };
                if (format == QuantFormatId::Int8Row) {
                    upload_part("scale");
                    upload_part("u8");
                } else upload_part("data");
                if (used != r.bytes) throw std::runtime_error("FITQ raw size changed");
            }
        };

        std::unordered_set<const void*> targets;
        targets.reserve(index_.size());
        struct TargetBind {
            const Record* r{};
            uint8_t* dst{};
            uint64_t bytes{};
            bool is_matrix{};
            bool is_exact{};
            bool written{};
        };
        std::unordered_map<FileNameKey, TargetBind, FileNameHash> active_targets;
        active_targets.reserve(index_.size());
        std::vector<const decltype(index_)::value_type*> imm_jobs;
        for (const auto& entry : index_) {
            const auto& [name,r] = entry;
            if (!r.target) continue;
            const bool mtp = r.destination == Destination::ExternalMtp;
            if (mtp && !d.loader.mtp) continue;
            if (!targets.insert(r.target).second)
                throw std::runtime_error("duplicate FITQ weight target: "+name);
            uint64_t offset;
            if (!checked_add(r.offset,mtp ? mtp_offset_ : 0,offset) ||
                !fits(offset,r.bytes,d.plan.W.bytes)) throw std::runtime_error("FITQ W extent");
            auto* dst = weights_.data+offset;
            const auto fmt = r.tensor->format;
            const bool is_mat = !r.row8 && (fmt == QuantFormatId::Plain8 || fmt == QuantFormatId::FitqPacked);
            if (is_mat && uintptr_t(dst)%16) throw std::runtime_error("invalid SM80 weight alignment");
            if (r.file && r.file->is_streamed()) {
                active_targets.emplace(FileNameKey{r.file, std::string_view(name)},
                                       TargetBind{&r, dst, r.bytes, is_mat, fmt == QuantFormatId::Exact, false});
            } else {
                imm_jobs.push_back(&entry);
            }
        }

        // Optional DSpark sidecar target map (uploaded in the same GPU/WeightUpload pipeline on CUDA!).
#ifdef __CUDACC__
        struct DSparkBind {
            uint64_t offset{};
            uint64_t bytes{};
            QuantFormatId format{};
            bool written{};
        };
        bool stage_dspark_here = false;
        uint8_t* dspark_base = nullptr;
        std::unordered_map<std::string_view, DSparkBind> dspark_targets;
#ifdef PROD_PARITY_GRAPH_TEST
        const bool use_test_draft = (test_draft != nullptr);
#else
        const bool use_test_draft = false;
#endif
        if (d.dspark && !use_test_draft) {
            timetable::Span sidecar("cb_dspark_load","kind=plan");
            const auto& dw = dspark_plan_;
            if (!sidecar_ || dw.bytes > d.request.W)
                throw std::runtime_error("missing DSpark weights or shared target tensors");
            dspark_base = weights_.data + (d.request.W - d.adapters.bytes - dw.bytes);
            if (sidecar_->is_streamed()) {
                stage_dspark_here = true;
                for (const auto& rec : sidecar_->records()) {
                    const auto& t = sidecar_->container().tensors.at(rec.name);
                    const uint64_t bytes = (t.format != QuantFormatId::Exact)
                        ? sidecar_->container().sm80_plan(rec.name, sidecar_->options()).bytes()
                        : t.parts.at("data").byte_size();
                    if (!fits(rec.offset, bytes, dw.bytes))
                        throw std::runtime_error("DSpark weight extent overflow");
                    dspark_targets.emplace(rec.name, DSparkBind{rec.offset, bytes, t.format, false});
                }
            }
        }
#endif

        std::jthread ple_thread;
        struct PleAbortGuard {
            AbortSignal& sig;
            bool armed{true};
            ~PleAbortGuard() { if (armed) sig.trigger(); }
        } ple_abort_guard{abort_sig};
        bool ple_started = false;
        auto start_ple_if_warm = [&] {
            if (!ple_started && !ram_shards.empty() && ple_warm) {
                ple_started = true;
                ple_thread = std::jthread(run_ple_populate);
            }
        };

#ifdef __CUDACC__
        // 1. Direct-to-GPU 1-pass streaming (O_DIRECT -> Pinned -> H2D in parallel with CPU SHA-256
        //    -> GPU SM80 Repack & weight_row_sums -> final W VRAM). Default to the
        //    same 24 MiB payload as HDLAB_GPU_LOAD_MAX_MB=24.
        uint64_t gpu_max_bytes = GpuDirectUpload::kMaxSubReadBytes;
        if (const char* env = std::getenv("HDLAB_GPU_LOAD_MAX_MB"); env && *env) {
            uint64_t mb = 0;
            const auto end = env + std::strlen(env);
            const auto res = std::from_chars(env, end, mb);
            if (res.ec == std::errc{} && res.ptr == end && mb <= 64)
                gpu_max_bytes = std::min<uint64_t>(mb << 20, GpuDirectUpload::kMaxSubReadBytes);
        }
        size_t free_vram = 0, total_vram = 0;
        const bool have_mem_info = (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess);
        size_t gpu_slot_bytes = 0;
        if (have_mem_info && gpu_max_bytes > 0 && free_vram >= (256ULL << 20)) {
            const size_t quarter = (free_vram / 4u) & ~((32ULL << 20) - 1ULL);
            gpu_slot_bytes = std::clamp<size_t>(quarter, 64ULL << 20, 512ULL << 20);
        }

        if (gpu_slot_bytes > 0) {
            using namespace fitq10::gpu_loader;
            std::vector<uint8_t> h_all_signs;
            std::unordered_map<const void*, uint64_t> signs_off_map;
            auto intern_signs = [&](const StorageView& sv) -> uint64_t {
                if (!sv.data || !sv.bytes) return 0;
                auto [it, inserted] = signs_off_map.emplace(sv.data, h_all_signs.size());
                if (inserted) {
                    const size_t pad = (16 - (h_all_signs.size() % 16)) % 16;
                    h_all_signs.resize(h_all_signs.size() + pad);
                    it->second = h_all_signs.size();
                    const auto* sp = static_cast<const uint8_t*>(sv.data);
                    h_all_signs.insert(h_all_signs.end(), sp, sp + sv.bytes);
                }
                return it->second;
            };

            struct GpuCandidate {
                const fitq10::Container* file{};
                fitq10::Container::RawTensorMeta meta{};
                GpuTensorDesc desc{};
                TargetBind* target_bind{};
                DSparkBind* dspark_bind{};
            };
            std::vector<GpuCandidate> cands;
            auto collect_gpu_candidates = [&](const fitq10::Container& cf, bool is_dspark_file) {
                if (!cf.is_streamed()) return;
                auto metas = cf.unverified_raw_entries();
                for (const auto& m : metas) {
                    if (!m.gpu_eligible) continue;
                    const uint64_t span = m.end_off - m.first_off;
                    if (span == 0 || span > gpu_max_bytes) continue;
                    if (!is_dspark_file && ram_ple_keys.contains({&cf, m.name})) continue;

                    GpuTensorDesc desc{};
                    desc.num_parts = m.num_parts;
                    desc.num_gaps = m.num_gaps;
                    desc.data_part_idx = m.data_part_idx;
                    desc.scale_part_idx = m.scale_part_idx;
                    desc.out_sign_part_idx = m.out_sign_part_idx;
                    desc.expected_hex_valid = m.expected_hex_valid ? 1u : 0u;
                    for (unsigned w = 0; w < 8; ++w) {
                        desc.expected[w] =
                            (uint32_t(m.expected_digest[4 * w + 0]) << 24) |
                            (uint32_t(m.expected_digest[4 * w + 1]) << 16) |
                            (uint32_t(m.expected_digest[4 * w + 2]) << 8)  |
                             uint32_t(m.expected_digest[4 * w + 3]);
                    }

                    TargetBind* tb_ptr = nullptr;
                    DSparkBind* db_ptr = nullptr;
                    if (!is_dspark_file) {
                        auto it = active_targets.find({&cf, m.name});
                        if (it != active_targets.end() && it->second.r->row8) continue;
                        if (it == active_targets.end()) {
                            desc.action = GPU_ACTION_VERIFY_ONLY;
                            if (m.tensor && m.tensor->weight) {
                                desc.rows = m.tensor->weight->rows;
                                desc.cols = m.tensor->weight->columns;
                                if (m.tensor->output_rotation <= 1) desc.out_sign_part_idx = 0xFF;
                            } else {
                                desc.scale_part_idx = 0xFF;
                                desc.out_sign_part_idx = 0xFF;
                            }
                        } else {
                            auto& tb = it->second;
                            tb_ptr = &tb;
                            const auto& t = *m.tensor;
                            desc.dst_ptr = tb.dst;
                            desc.format = static_cast<uint8_t>(t.format);
                            if (tb.is_matrix) {
                                auto plan = cf.sm80_plan(m.name, options_);
                                if (plan.bytes() != tb.bytes)
                                    throw std::runtime_error("FITQ repack size changed");
                                tb.r->target->matrix = plan;
                                tb.r->target->matrix.data = tb.dst;
                                desc.action = GPU_ACTION_REPACK_SM80;
                                desc.rows = t.weight->rows;
                                desc.cols = t.weight->columns;
                                desc.stride_bytes = static_cast<uint32_t>(t.weight->data.stride_bytes);
                                desc.code = static_cast<uint8_t>(t.format == QuantFormatId::Plain8 ? fitq10::Code::plain8 : t.code);
                                desc.has_row_sum = plan.has_row_sum ? 1u : 0u;
                                desc.input_signs_bytes = static_cast<uint32_t>(t.weight->input_signs.bytes);
                                desc.input_signs_off = intern_signs(t.weight->input_signs);
                                desc.output_signs_bytes = static_cast<uint32_t>(t.weight->output_signs.bytes);
                                if (t.output_rotation <= 1) desc.out_sign_part_idx = 0xFF;
                            } else {
                                tb.r->target->raw = tb.dst;
                                desc.action = GPU_ACTION_COPY_RAW;
                                desc.check_exact_finite = tb.is_exact ? 1u : 0u;
                                desc.exact_dtype = static_cast<uint8_t>(tb.r->target->type);
                                desc.rows = t.weight ? t.weight->rows : 0u;
                                if (tb.is_exact) desc.scale_part_idx = 0xFF;
                                desc.out_sign_part_idx = 0xFF;
                            }
                        }
                    } else {
                        auto it = dspark_targets.find(m.name);
                        if (it == dspark_targets.end()) {
                            desc.action = GPU_ACTION_VERIFY_ONLY;
                            desc.scale_part_idx = (m.tensor && m.tensor->weight) ? m.scale_part_idx : 0xFF;
                            desc.out_sign_part_idx = (m.tensor && m.tensor->weight && m.tensor->output_rotation > 1)
                                ? m.out_sign_part_idx : 0xFF;
                            if (m.tensor && m.tensor->weight) desc.rows = m.tensor->weight->rows;
                        } else {
                            auto& db = it->second;
                            db_ptr = &db;
                            const auto& t = *m.tensor;
                            desc.dst_ptr = dspark_base + db.offset;
                            desc.format = static_cast<uint8_t>(t.format);
                            if (t.format != QuantFormatId::Exact) {
                                auto plan = cf.sm80_plan(m.name, sidecar_->options());
                                if (plan.bytes() != db.bytes || !fits(db.offset, plan.bytes(), dspark_plan_.bytes))
                                    throw std::runtime_error("DSpark repack size changed");
                                desc.action = GPU_ACTION_REPACK_SM80;
                                desc.rows = t.weight->rows;
                                desc.cols = t.weight->columns;
                                desc.stride_bytes = static_cast<uint32_t>(t.weight->data.stride_bytes);
                                desc.code = static_cast<uint8_t>(plan.layout.code);
                                desc.has_row_sum = plan.has_row_sum ? 1u : 0u;
                                desc.input_signs_bytes = static_cast<uint32_t>(t.weight->input_signs.bytes);
                                desc.input_signs_off = intern_signs(t.weight->input_signs);
                                desc.output_signs_bytes = static_cast<uint32_t>(t.weight->output_signs.bytes);
                                if (t.output_rotation <= 1) desc.out_sign_part_idx = 0xFF;
                            } else {
                                if (t.parts.at("data").byte_size() != db.bytes ||
                                    !fits(db.offset, db.bytes, dspark_plan_.bytes))
                                    throw std::runtime_error("DSpark raw size changed");
                                desc.action = GPU_ACTION_COPY_RAW;
                                desc.check_exact_finite = (t.format == QuantFormatId::Exact) ? 1u : 0u;
                                desc.exact_dtype = static_cast<uint8_t>(Dtype::Bf16);
                                desc.scale_part_idx = 0xFF;
                                desc.out_sign_part_idx = 0xFF;
                            }
                        }
                    }
                    cands.push_back({&cf, m, desc, tb_ptr, db_ptr});
                }
            };

            for (const auto& f : files_) collect_gpu_candidates(f, false);
            if (stage_dspark_here) collect_gpu_candidates(sidecar_->container(), true);

            if (!cands.empty()) {
                constexpr uint64_t kMaxHole = 256u << 10;
                std::vector<GpuMacroBatch> macro_batches;
                GpuMacroBatch cur_macro;
                uint64_t cur_slot_used = 0;

                size_t ci = 0;
                while (ci < cands.size()) {
                    const auto* cf = cands[ci].file;
                    const uint64_t fsize = cf->streamed_file_size();
                    const uint64_t sub_lo = cands[ci].meta.first_off;
                    uint64_t sub_hi = cands[ci].meta.end_off;
                    const uint64_t copy_lo = sub_lo & ~63ULL;
                    size_t cj = ci + 1;
                    while (cj < cands.size() && cands[cj].file == cf) {
                        const auto& nm = cands[cj].meta;
                        const uint64_t hole = nm.first_off >= sub_hi ? (nm.first_off - sub_hi) : 0;
                        const uint64_t nh = std::max(sub_hi, nm.end_off);
                        const uint64_t next_copy_hi = std::min<uint64_t>(fsize, (nh + 63ULL) & ~63ULL);
                        if (hole > kMaxHole || (next_copy_hi - copy_lo) > GpuDirectUpload::kMaxSubReadBytes ||
                            (cj - ci) >= 256) break;
                        sub_hi = nh;
                        ++cj;
                    }
                    const uint64_t copy_hi = std::min<uint64_t>(fsize, (sub_hi + 63ULL) & ~63ULL);
                    const uint64_t copy_bytes = copy_hi - copy_lo;
                    const uint64_t aligned_adv = (copy_bytes + 63ULL) & ~63ULL;

                    if (!cur_macro.subreads.empty() &&
                        (cur_slot_used + aligned_adv > gpu_slot_bytes ||
                         cur_macro.descs.size() + (cj - ci) > GpuDirectUpload::kMaxDescsPerBatch)) {
                        macro_batches.push_back(std::move(cur_macro));
                        cur_macro = {};
                        cur_slot_used = 0;
                    }
                    const uint64_t slot_off = cur_slot_used;
                    const bool warm = cf->region_warm(copy_lo, copy_bytes);
                    cur_macro.subreads.push_back({cf, copy_lo, copy_bytes, slot_off, warm,
                                                  cur_macro.descs.size(), cj - ci});
                    for (size_t k = ci; k < cj; ++k) {
                        auto desc = cands[k].desc;
                        const auto& m = cands[k].meta;
                        for (uint8_t pi = 0; pi < m.num_parts; ++pi) {
                            desc.part_off[pi] = slot_off + (m.part_file_off[pi] - copy_lo);
                            desc.part_len[pi] = m.part_size[pi];
                        }
                        for (uint8_t gi = 0; gi < m.num_gaps; ++gi) {
                            desc.gap_off[gi] = slot_off + (m.gap_file_off[gi] - copy_lo);
                            desc.gap_len[gi] = m.gap_size[gi];
                        }
                        cur_macro.descs.push_back(desc);
                        cur_macro.entries.emplace_back(cf, m.entry_idx);
                    }
                    cur_slot_used += aligned_adv;
                    ci = cj;
                }
                if (!cur_macro.subreads.empty()) macro_batches.push_back(std::move(cur_macro));

                size_t max_descs = 0;
                for (const auto& mb : macro_batches) max_descs = std::max(max_descs, mb.descs.size());
                GpuDirectUpload gpu_upload;
                gpu_upload.run(gpu_slot_bytes, max_descs, h_all_signs, macro_batches,
                               abort_sig, start_ple_if_warm);
                if (!abort_sig.load()) {
                    for (const auto& c : cands) {
                        if (c.target_bind) {
                            if (c.target_bind->written) throw std::runtime_error("duplicate GPU weight target write");
                            c.target_bind->written = true;
                        }
                        if (c.dspark_bind) {
                            if (c.dspark_bind->written) throw std::runtime_error("duplicate GPU DSpark target write");
                            c.dspark_bind->written = true;
                        }
                    }
                }
            }
        }

        // 2. Remaining streamed tensors + any Immediate-mode files via WeightUpload
        //    (O_DIRECT + CPU SHA-NI 1.8 GB/s/thread + AVX2 repack + async pinned-slab H2D).
        struct CpuStreamTarget {
            uint8_t* dst{};
            uint64_t bytes{};
            const Record* rec{};
            TargetBind* tb{};
            DSparkBind* db{};
            uint64_t bytes_written{};
        };
        std::deque<CpuStreamTarget> cpu_targets;
        struct ActiveSession {
            const fitq10::Container* file{};
            std::shared_ptr<fitq10::Container::StreamSession> session;
        };
        std::vector<ActiveSession> sessions;
        for (const auto& f : files_) {
            if (!f.is_streamed()) continue;
            auto sess = f.prepare_stream([&](std::string_view name, const fitq10::Tensor&) {
                fitq10::Container::StreamPlan sp{};
                if (ram_ple_keys.contains({&f, name})) {
                    sp.action = fitq10::Container::StreamAction::VerifyExternal;
                    return sp;
                }
                auto it = active_targets.find({&f, name});
                if (it == active_targets.end()) {
                    sp.action = fitq10::Container::StreamAction::VerifyOnly;
                    return sp;
                }
                auto& tb = it->second;
                cpu_targets.push_back({tb.dst, tb.bytes, tb.r, &tb, nullptr, 0});
                sp.user = &cpu_targets.back();
                if (tb.is_matrix) {
                    sp.action = fitq10::Container::StreamAction::RepackSm80;
                    sp.repack_options = options_;
                } else {
                    tb.r->target->raw = tb.dst;
                    sp.action = fitq10::Container::StreamAction::StreamRaw;
                    sp.check_exact_finite = tb.is_exact;
                }
                return sp;
            });
            sessions.push_back({&f, std::move(sess)});
        }
        if (stage_dspark_here) {
            auto sess = sidecar_->container().prepare_stream([&](std::string_view name, const fitq10::Tensor& t) {
                fitq10::Container::StreamPlan sp{};
                auto it = dspark_targets.find(name);
                if (it == dspark_targets.end()) {
                    sp.action = fitq10::Container::StreamAction::VerifyOnly;
                    return sp;
                }
                auto& db = it->second;
                const uint64_t bytes = (t.format != QuantFormatId::Exact)
                    ? sidecar_->container().sm80_plan(name, sidecar_->options()).bytes()
                    : t.parts.at("data").byte_size();
                if (bytes != db.bytes || !fits(db.offset, bytes, dspark_plan_.bytes))
                    throw std::runtime_error("DSpark streamed size mismatch");
                cpu_targets.push_back({dspark_base + db.offset, db.bytes, nullptr, nullptr, &db, 0});
                sp.user = &cpu_targets.back();
                if (t.format != QuantFormatId::Exact) {
                    sp.action = fitq10::Container::StreamAction::RepackSm80;
                    sp.repack_options = sidecar_->options();
                } else {
                    sp.action = fitq10::Container::StreamAction::StreamRaw;
                    sp.check_exact_finite = (t.format == QuantFormatId::Exact);
                }
                return sp;
            });
            sessions.push_back({&sidecar_->container(), std::move(sess)});
            dspark_uploaded_in_pool = true;
        }

        const bool have_cpu_work = !imm_jobs.empty() || !sessions.empty() ||
                                   (dspark_uploaded_in_pool && !sidecar_->vocab_ids().empty());
        if (have_cpu_work && !abort_sig.load()) {
            std::atomic<size_t> next_imm{0};
            std::atomic<bool> ids_claimed{false};
            constexpr size_t batch = 4;
            WeightUpload upload;
            upload.run(static_cast<cudaStream_t>(stream),[&](auto& strip,auto write) {
                fitq10::Container::StreamScratch scratch;
                scratch.strip.swap(strip);
                for (const auto& as : sessions) {
                    if (abort_sig.load()) break;
                    as.file->run_stream_worker(*as.session, scratch,
                        [&](void* user, uint64_t rel, fitq10::Bytes bytes) -> bool {
                            auto* ct = static_cast<CpuStreamTarget*>(user);
                            if (ct->rec && ct->rec->row8) {
                                ct->bytes_written+=fitq10::stage_rows8(*ct->rec->tensor,rel,bytes,
                                    [&](uint64_t pos,fitq10::Bytes b){ write(ct->dst+pos,b); });
                                return true;
                            }
                            if (!fits(rel, bytes.size(), ct->bytes)) return false;
                            write(ct->dst + rel, bytes);
                            ct->bytes_written += bytes.size();
                            return true;
                        },
                        [&](void* user, const fitq10::Sm80Weight& plan) {
                            auto* ct = static_cast<CpuStreamTarget*>(user);
                            if (ct->db) {
                                if (plan.bytes() != ct->bytes)
                                    throw std::runtime_error("DSpark repack size changed");
                                return;
                            }
                            if (plan.bytes() != ct->bytes)
                                throw std::runtime_error("FITQ repack size changed");
                            ct->rec->target->matrix = plan;
                            ct->rec->target->matrix.data = ct->dst;
                        }, &abort_sig.flag);
                }
                scratch.strip.swap(strip);
                if (dspark_uploaded_in_pool && !sidecar_->vocab_ids().empty() &&
                    !ids_claimed.exchange(true, std::memory_order_relaxed)) {
                    const auto& ids = sidecar_->vocab_ids();
                    write(dspark_base + dspark_plan_.fc.ids_offset,
                          {reinterpret_cast<const uint8_t*>(ids.data()), ids.size() * sizeof(uint32_t)});
                }
                for (;;) {
                    if (abort_sig.load()) return;
                    const size_t begin = next_imm.fetch_add(batch,std::memory_order_relaxed);
                    if (begin >= imm_jobs.size()) return;
                    const size_t stop = std::min(begin+batch,imm_jobs.size());
                    for (size_t i = begin; i < stop; ++i) {
                        const auto& [name,r] = *imm_jobs[i];
                        stage_immediate(name,r,strip,write);
                    }
                }
            }, start_ple_if_warm);
            if (!abort_sig.load()) {
                for (const auto& ct : cpu_targets) {
                    if (ct.bytes_written != ct.bytes)
                        throw std::runtime_error("FITQ streamed byte coverage mismatch");
                    if (ct.tb) {
                        if (ct.tb->written) throw std::runtime_error("duplicate CPU weight target write");
                        ct.tb->written = true;
                    }
                    if (ct.db) {
                        if (ct.db->written) throw std::runtime_error("duplicate CPU DSpark target write");
                        ct.db->written = true;
                    }
                }
            }
        }
        start_ple_if_warm();
#else
        start_ple_if_warm();
        std::vector<uint8_t> strip(fitq10::min_strip_bytes);
        fitq10::Container::StreamScratch scratch;
        scratch.strip.resize(fitq10::min_strip_bytes);
        for (const auto& f : files_) {
            if (!f.is_streamed()) continue;
            struct HostTarget {
                uint8_t* dst{};
                uint64_t bytes{};
                const Record* rec{};
                TargetBind* tb{};
                uint64_t bytes_written{};
            };
            std::deque<HostTarget> htargets;
            auto sess = f.prepare_stream([&](std::string_view name, const fitq10::Tensor&) {
                fitq10::Container::StreamPlan sp{};
                if (ram_ple_keys.contains({&f, name})) {
                    sp.action = fitq10::Container::StreamAction::VerifyExternal;
                    return sp;
                }
                auto it = active_targets.find({&f, name});
                if (it == active_targets.end()) {
                    sp.action = fitq10::Container::StreamAction::VerifyOnly;
                    return sp;
                }
                auto& tb = it->second;
                htargets.push_back({tb.dst, tb.bytes, tb.r, &tb, 0});
                sp.user = &htargets.back();
                if (tb.is_matrix) {
                    sp.action = fitq10::Container::StreamAction::RepackSm80;
                    sp.repack_options = options_;
                } else {
                    tb.r->target->raw = tb.dst;
                    sp.action = fitq10::Container::StreamAction::StreamRaw;
                    sp.check_exact_finite = tb.is_exact;
                }
                return sp;
            }, 4);
            f.run_stream_worker(*sess, scratch,
                [&](void* user, uint64_t rel, fitq10::Bytes bytes) -> bool {
                    auto* ht = static_cast<HostTarget*>(user);
                    if (ht->rec->row8) {
                        ht->bytes_written+=fitq10::stage_rows8(*ht->rec->tensor,rel,bytes,
                            [&](uint64_t pos,fitq10::Bytes b){ std::memcpy(ht->dst+pos,b.data(),b.size()); });
                        return true;
                    }
                    if (!fits(rel, bytes.size(), ht->bytes) ||
                        !copy(ht->dst + rel, bytes.data(), bytes.size(), Copy::Upload))
                        return false;
                    ht->bytes_written += bytes.size();
                    return true;
                },
                [&](void* user, const fitq10::Sm80Weight& plan) {
                    auto* ht = static_cast<HostTarget*>(user);
                    if (plan.bytes() != ht->bytes)
                        throw std::runtime_error("FITQ repack size changed");
                    ht->rec->target->matrix = plan;
                    ht->rec->target->matrix.data = ht->dst;
                }, &abort_sig.flag);
            if (!abort_sig.load()) {
                for (const auto& ht : htargets) {
                    if (ht.bytes_written != ht.bytes)
                        throw std::runtime_error("FITQ host streamed byte coverage mismatch");
                    if (ht.tb->written) throw std::runtime_error("duplicate host weight target write");
                    ht.tb->written = true;
                }
            }
        }
        for (const auto* entry : imm_jobs) {
            const auto& [name,r] = *entry;
            stage_immediate(name,r,strip,[&](uint8_t* dst,fitq10::Bytes bytes) {
                if (!copy(dst,bytes.data(),bytes.size(),Copy::Upload))
                    throw std::runtime_error("FITQ W upload");
            });
        }
#endif

        ple_abort_guard.armed = false;
        if (ple_thread.joinable()) ple_thread.join();
        if (!ple_started && !ram_shards.empty()) run_ple_populate();
        if (ple_error) std::rethrow_exception(ple_error);

        // Assert every active streamed W target (and DSpark target) was actually staged (P1-B).
        for (const auto& [key, tb] : active_targets) {
            if (!tb.written)
                throw std::runtime_error("FITQ active weight target was not staged: " + std::string(key.name));
        }
#ifdef __CUDACC__
        if (stage_dspark_here) {
            for (const auto& [name, db] : dspark_targets) {
                if (!db.written)
                    throw std::runtime_error("DSpark weight target was not staged: " + std::string(name));
            }
        }
#endif

        // Finalize all table descriptors after RamShard verification + mlock completes.
        for (const auto& store : tables_) {
            table_descriptors_.push_back(store->descriptor());
            if (d.table.mode == TableMode::Ram) {
                for (const auto& p : table_descriptors_.back().parts) {
                    if (p.backing != PinKind::EvictableCache) continue;
                    d.ple_prefetch.mlock_resident = false;
                    d.pinned_tables -= p.length;
                    d.cache_tables += p.length;
                }
            }
        }
        if (!tables_.empty()) d.model.tables = table_descriptors_;

        // Assert 100.000% of every tensor & gap in every streamed Container passed FIPS 180-4 SHA-256!
        for (auto& f : files_)
            if (f.is_streamed()) f.finalize_stream();
        if (dspark_uploaded_in_pool && sidecar_->is_streamed())
            sidecar_->container().finalize_stream();
    }
    dspark::Weights bound{};
#ifdef PROD_PARITY_GRAPH_TEST
    // The scaled checkpoint has no production-width sidecar or shared head.
    if (test_draft) {
        bound = *test_draft;
        tap_mode_ = TapMode::Mean;
    } else
#endif
    if (d.dspark) {
        const auto& w = dspark_plan_;
        timetable::Span sidecar("cb_dspark_load","kind=bind");
        if (!sidecar_ || !embed_.raw || !head_.matrix.data || w.bytes > d.request.W)
            throw std::runtime_error("missing DSpark weights or shared target tensors");
        auto* base = weights_.data+(d.request.W-d.adapters.bytes-w.bytes);
        if (!dspark_uploaded_in_pool) {
            std::vector<uint8_t> strip(fitq10::min_strip_bytes);
            sidecar_->stage(strip,[&](uint64_t pos,fitq10::Bytes bytes) {
                return fits(pos,bytes.size(),w.bytes) && copy(base+pos,bytes.data(),bytes.size(),Copy::Upload);
            });
        }
        sidecar_.reset();
        auto scalar = [base](DSparkBf16 t) { return dspark::Scalars{base+t.offset}; };
        bound.embedding = embed_.raw;
        bound.lm_head = head_.matrix;
        bound.fc = w.fc.bind(base);
        bound.hidden_norm = scalar(w.hidden_norm);
        bound.norm = scalar(w.norm);
        bound.markov_w1 = scalar(w.markov_w1);
        bound.markov_w2 = scalar(w.markov_w2);
        bound.confidence_weight = scalar(w.confidence_weight);
        bound.confidence_bias = scalar(w.confidence_bias);
        for (unsigned i = 0; i < dspark::L; ++i) {
            const auto& l = w.layers[i];
            bound.layer[i] = {l.q.bind(base),l.k.bind(base),l.v.bind(base),l.out.bind(base),
                l.gate.bind(base),l.up.bind(base),l.down.bind(base),scalar(l.input_norm),
                scalar(l.q_norm),scalar(l.k_norm),scalar(l.post_norm)};
        }
    }
    for (auto& sh : shards_) sh.container = nullptr;
    index_.clear();
    files_.clear();
    states_.allocate(d.plan.S.bytes);
    pages_.allocate(d.rank.page_count*d.plan.page_bytes);
    scratch_.allocate(scratch_bytes(c,d));
    batch_ = std::make_unique<LiveBatch>(scratch_.data,c,d,stream);
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
    if (d.adapters.slots) {
        batch_->s.adapters.table = lora::load(d.adapters,weights_.data+d.request.W-d.adapters.bytes);
        auto* tail = static_cast<uint8_t*>(pinned_main_.data)+PinnedStage::capacity+status_bytes;
        batch_->lora_scales = reinterpret_cast<float*>(tail);
        batch_->lora_slots = reinterpret_cast<uint16_t*>(batch_->lora_scales+batch_->s.capacity);
    }
#endif
    auto& b = *batch_;
    b.draft = bound;
    if (d.dspark) {
        // Validate every actual projection against the stream's fixed MMA
        // lease, including the borrowed target head, before sealing.
        auto check = [&](const dspark::Weight& w,unsigned n) {
            if (w.is_exact()) return;
            const auto width = w.layout.rows;
            MatrixView out{b.s.draft.base_logits,4ULL*n*width,4ULL*width,n,width,4,Dtype::F32};
            fitq10::SegTab table{};
            if (table.append(w.group(uintptr_t(b.s.draft.head_hidden),0,0),{w,out}) != DispatchStatus::Ok ||
                fitq10::workspace_bytes(table) > b.s.draft.mma.bytes)
                throw std::runtime_error("invalid DSpark projection or workspace");
        };
        check(bound.fc,dspark::B);
        check(bound.lm_head,dspark::B-1);
        for (const auto& l : bound.layer)
            for (auto* w : {&l.q,&l.k,&l.v,&l.o,&l.gate,&l.up,&l.down}) check(*w,dspark_query_rows_);
    }
    for (unsigned l = 0; l < layers+d.loader.mtp; ++l) {
        const auto& layer = layers_[l];
#ifdef HDLAB_MODEL_QWEN4_35B
        if (layer.stacked_gu.raw) continue;
#endif
        auto* table = b.expert.data()+l*experts;
        all_t4_[l] = true;
        for (unsigned e = 0; e < experts; ++e) {
            const auto& w = layer.expert[e];
            table[e] = {w.gate_up.matrix,w.down.matrix};
            all_t4_[l] &= table[e].gate_up.layout.code == fitq10::Code::t4 &&
                          table[e].down.layout.code == fitq10::Code::t4;
            if (table[e].gate_up.group(0,0,0) != table[0].gate_up.group(0,0,0) ||
                expert_width%table[e].gate_up.rot_out)
                throw std::runtime_error("incompatible expert FITQ rotation group");
        }
    }
    if (!copy(b.s.experts_device,b.expert.data(),b.expert.size()*sizeof(fitq10::ExpertDesc),Copy::Upload))
        throw std::runtime_error("expert metadata upload");
#ifdef __CUDACC__
    if (!b.s.work.data || b.s.work.bytes < 256)
        throw std::runtime_error("insufficient warmup scratch");
    const auto prefix = fitq10::routed_bytes(b.s.capacity,top_k,hidden,expert_width).l2_prefix;
    size_t window_mb = 8;
    if (const char* value = std::getenv("HDLAB_L2_WINDOW_MB")) {
        size_t parsed{};
        const auto end = value+std::strlen(value);
        const auto result = std::from_chars(value,end,parsed);
        if (result.ec == std::errc{} && result.ptr == end && parsed <= SIZE_MAX/mib)
            window_mb = parsed;
    }
    if (window_mb)
        (void)fitq10::bind_l2_window({b.s.work.data,std::min<size_t>(prefix,window_mb*mib),stream});
    const auto st = static_cast<cudaStream_t>(stream_);
    const char* up_env = std::getenv("HDLAB_HC_UP_LT");
    b.hc_up_tc = !up_env || std::strcmp(up_env,"0") != 0;
    bool overlap = options_.mode == fitq10::Mode::Fast && !prof_;
#ifdef PROD_PARITY_GRAPH_TEST
    // Keep the eager reference serial to detect overlap-induced differences.
    overlap &= c.graph_count != 0;
#endif
    int greatest_priority = 0;
    if (overlap &&
        (cudaDeviceGetStreamPriorityRange(nullptr,&greatest_priority) != cudaSuccess ||
         cudaStreamCreateWithFlags(&b.aux_stream_,cudaStreamNonBlocking) != cudaSuccess ||
         cudaStreamCreateWithPriority(&b.prefill_stream_,cudaStreamNonBlocking,greatest_priority) != cudaSuccess ||
         cudaStreamCreateWithFlags(&b.input_stream_,cudaStreamNonBlocking) != cudaSuccess ||
         cudaEventCreateWithFlags(&b.ev_input_join_,cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&b.ev_moe_fork_,cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&b.ev_moe_join_,cudaEventDisableTiming) != cudaSuccess ||
         (d.dspark && (cudaStreamCreateWithFlags(&b.dspark_stream_,cudaStreamNonBlocking) != cudaSuccess ||
                       cudaEventCreateWithFlags(&b.ev_dspark_fork_,cudaEventDisableTiming) != cudaSuccess ||
                       cudaEventCreateWithFlags(&b.ev_dspark_join_,cudaEventDisableTiming) != cudaSuccess)) ||
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
         !b.initialize_buckets(st) ||
#endif
         !b.s.router_split.initialize(st) || !b.fork_moe(st,true) || !b.join_moe(st,true)))
        throw std::runtime_error("CUDA MoE stream setup failed");
    const size_t n = std::min<size_t>(b.s.work.bytes / 2,PinnedStage::capacity);
    auto* src = static_cast<uint8_t*>(b.s.work.data);
    if (pinned_main_.warmup(src,b.s.work.bytes,st) != cudaSuccess || !warmup_io() ||
        !copy(src+n,src,n,Copy::Local) || !clear(src,n,stream_) ||
        !b.s.split.initialize(st) ||
        cudaMemsetAsync(src,0,n,st) != cudaSuccess || !finish())
        throw std::runtime_error("CUDA model stream warmup failed");
#endif
    if (d.loader.mtp) {
        draft_pages_.allocate(2*d.plan.page_bytes);

        draft_logits_.resize(vocab);
    }
    for (unsigned i = 0; i < d.plan.leases; ++i)
        current_.push_back(states_.data+i*d.plan.S_slot);
    for (unsigned i = 0; i < d.plan.shadows; ++i)
        next_.push_back(states_.data+(d.plan.leases+i)*d.plan.S_slot);
    for (const auto& part : d.model.state) {
        if (part.kind == StateKind::History) ple_offset_ = part.offset;
        else if (part.kind == StateKind::Convolution) conv_offset_[part.layer] = part.offset;
        else if (part.kind == StateKind::MtpHidden) hidden_offset_ = part.offset;
        else if (part.layer <= layers) state_offset_[part.layer] = part.offset;
    }
#ifdef __CUDACC__
    b.s.draft.sms = b.s.split.sms;
    timetable::Span capture_time("cb_graph_capture","kind=decode_verify");
    if (d.exec_mode != ExecMode::Fast || !c.graph_count || d.loader.mtp) return;
    (void)decode_graph_pad(); // Cache the runtime switch before seal.
    const bool expand = !d.dspark && c.graph_count == 2 && c.graph_rows[0] == 1 && c.graph_rows[1] >= 32 &&
        !c.draft_mask;
    const bool expand_dspark = d.dspark && c.graph_count == 2 && c.graph_rows[0] == 1 && c.graph_rows[1] >= 32 &&
        !d.loader.mtp && c.draft_mask == uint32_t(DraftStrategy::BlockTapDrafter);
    const bool expanded = expand || expand_dspark;
    constexpr unsigned short_count = std::size(decode_buckets);
    const unsigned captures = expanded ? short_count+(long_ctx_multi_graph() ? short_count : 1)
                                       : std::min<unsigned>(c.graph_count,2);
    // ABI graph_count counts pools. Executables share the prebound buffers.
    const unsigned graph_count = captures+verify_graphs_.size()+1;
    if (captures > graphs_.size()) throw std::runtime_error("decode graph executable budget exceeded");
    graph_exec_bytes_ = c.graph_count*graph_pool_bytes;
    auto capture = [&](DecodeGraph& g,unsigned rows,bool long_context) {
        g = {rows,nullptr,long_context,!b.tap.tap_layers.empty()};
        return capture_graph(st,g.exec,[&] {
            return forward_body(b.s.ple,nullptr,nullptr,true,Untimed{});
        }) && finish();
    };
    unsigned slot = 0;
    for (unsigned gi = 0; gi < captures; ++gi) {
        const unsigned B = expanded ? decode_buckets[gi%short_count] : c.graph_rows[gi];
        const bool long_context = expanded && gi >= short_count;
        if (!B || B > b.s.capacity || B > b.seq.size() || B > b.s.logits_cap) continue;
        reset_batch();
        b.n = b.seqs = b.sampled = B;
        // The long graph covers the maximum score grid. score_groups
        // checks the live row position before any page lookup, and selection
        // reads only that row's populated prefix.
        b.longest = long_context ? context : 1;
        // Capture records device pointers only. Replay replaces every row and page map.
        for (unsigned r = 0; r < B; ++r) {
            auto& m = b.rows[r];
            m = {};
            m.start = m.first = m.input = m.logit = r;
            m.count = m.sample = 1;
            m.state = current_[0];
            m.pages = b.s.pages;
        }
        b.maps[0] = pages_.data;
        b.page_count = 1;
        if (!copy(b.s.meta,b.rows.data(),B*sizeof(BatchRow),Copy::Upload) ||
            !copy(b.s.pages,b.maps.data(),sizeof(uint8_t*),Copy::Upload) || !finish())
            throw std::runtime_error("decode graph metadata upload failed");
        if (d.dspark && (!dspark_skip_multi_ingest_ || B == 1))
            b.tap.tap_layers = DSparkWeights::target_layer_ids;
        if (!capture(graphs_[slot],B,long_context))
            throw std::runtime_error("decode graph setup failed");
        ++slot;
    }
    capture_propose_ = d.dspark && c.graph_count == 2;
    const unsigned max_rows = std::min({c.max_k+1,b.s.capacity,b.s.verifying,b.s.logits_cap,verify_rows});
    unsigned captured = 0;
    // Short chains skip scoring entirely. Keep a maximum-grid full chain
    // for long contexts when it fits. Other long chains take the eager path.
    for (unsigned i = 2; capture_propose_ && i <= max_rows+1 && max_rows >= 2; ++i) {
        const bool long_context = i > max_rows;
        if (slot+captured+1 >= graph_count) break;
        const unsigned rows = std::min(i,max_rows);
        reset_batch();
        const PageRef page{0,1};
        if (!begin(0,0,0,VerifyKind::Chain,{&page,1},{},{}))
            throw std::runtime_error("verify graph sequence setup failed");
        TokenInput input{};
        input.tap_layers = DSparkWeights::target_layer_ids;
        for (unsigned r = 0; r < rows; ++r)
            if (!add(0,r,0,r,r ? r-1 : HDLAB_NONE,true,input))
                throw std::runtime_error("verify graph row setup failed");
        if (long_context) b.longest = context;
        if (!finish() || !capture(verify_graphs_[captured],rows,long_context))
            throw std::runtime_error("verify graph setup failed");
        ++captured;
    }
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    // Prefill graphs share the existing pool. Require full score tiles
    // and a single slice even at the largest captured stride. OuterK changes
    // only the number of independent 64-group iterations per CTA. Selection
    // preserves group order, including ties, across stripe counts.
    const char* prefill = std::getenv("HDLAB_PREFILL_GRAPH");
    const unsigned chunk = c.chunk_tokens;
    if ((!prefill || std::strcmp(prefill,"0") != 0) && chunk == prefill_graph_groups &&
        chunk <= b.s.capacity && chunk <= b.rows.size() && b.s.group_limit == index_top_k &&
        uint64_t(b.s.score_capacity)*blocks >= uint64_t(chunk)*prefill_graph_groups &&
        b.s.score_capacity && (chunk%b.s.score_capacity == 0 || chunk%b.s.score_capacity >= score_rows) &&
        qsa_score_dyn_stride() && score_r32_p32_fast() && (!d.dspark || b.s.capture)) {
        reset_batch();
        b.n = chunk;
        b.seqs = 1;
        b.longest = prefill_graph_groups*pool_ratio;
        std::fill_n(b.rows.begin(),chunk,BatchRow{});
        b.rows[0].count = chunk;
        if (d.dspark) b.tap.tap_layers = DSparkWeights::target_layer_ids;
        if (!finish() || !capture(prefill_graph_,chunk,false))
            throw std::runtime_error("prefill graph setup failed");
    }
#endif
    reset_batch();
#endif
}

#if HDLAB_ENABLE_DRAFTER
#ifdef __CUDACC__
// The download already waits for the stop event on the same stream.
template<class Submit,class Download>
static bool profile_dspark(const char* op,void* a,void* b,void* stream,Submit submit,Download download) {
    const auto start = static_cast<cudaEvent_t>(a), stop = static_cast<cudaEvent_t>(b);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto entry = prof_now_ns();
    float ms{};
    if (cudaEventRecord(start,st) != cudaSuccess || !submit() ||
        cudaEventRecord(stop,st) != cudaSuccess || !download() ||
        cudaEventElapsedTime(&ms,start,stop) != cudaSuccess) return false;
    std::fprintf(stderr,"[PROF_DSPARK] %s gpu_ms=%.3f wall_ms=%.3f\n",
                 op,ms,(prof_now_ns()-entry)*1e-6);
    return true;
}
#endif

bool Live::warmup_dspark(drafter::DraftRing& ring) {
    timetable::Span capture_time("cb_graph_capture","kind=dspark");
#ifdef __CUDACC__
    auto& b = *batch_;
    auto& s = b.s.draft;
    auto st = static_cast<cudaStream_t>(stream_);
    auto flag = reinterpret_cast<uint32_t*>(ring.device_scratch());
    const auto ws = b.s.work.data && b.s.work.bytes >= s.mma.bytes ?
        Workspace{b.s.work.data,b.s.work.bytes,stream_} : s.mma;
    const auto mode = options_.mode;
    const unsigned multi = dspark::context_tile(b.draft.fc,ws,s.base_logits,
        s.base_logits+32*dspark::packed,std::min(32u,b.s.capacity));
    const unsigned cap_pre = uint64_t(b.s.capacity)*H4/dspark::packed;
    const unsigned pre = dspark::context_tile(b.draft.fc,ws,b.s.hyper,b.s.normalized,cap_pre);
    const unsigned warm_n = std::max(pre,multi);
    if (!multi || !flag || cudaMemsetAsync(b.s.capture,0,uint64_t(dspark::packed)*warm_n*sizeof(uint16_t),st) != cudaSuccess ||
        cudaMemsetAsync(flag,0,sizeof(*flag),st) != cudaSuccess ||
        !dspark::ingest_context_device(b.draft,ws,s,b.s.capture,warm_n,0,ring.mutable_codes(),
            ring.mutable_scales(),ring.layout(),0,1,flag,mode)) return false;
    if (pre > 32) {
        auto hid = b.s.normalized;
        if (!dspark::ingest_context_device_buf(b.draft,ws,mode,b.s.capture,warm_n,0,b.s.hyper,hid,
                hid+pre*dspark::H,hid+pre*(dspark::H+dspark::L*dspark::K),ring.mutable_codes(),
                ring.mutable_scales(),ring.layout(),0,pre,flag,s.sms)) return false;
    }
    dspark::MultiSlotArgs targets{};
    for (unsigned r = 0; r < multi; ++r)
        targets.items[r] = {ring.mutable_codes(),ring.mutable_scales(),r};
    uint32_t invalid{};
    if (!dspark::ingest_context_multi_device(b.draft,ws,s,b.s.capture,warm_n,0,ring.layout(),targets,multi,flag,mode) ||
        !copy(&invalid,flag,sizeof(invalid),Copy::Download) || invalid) return false;
    ring.reset();
    std::array<int32_t,dspark::B-1> ids{};
    std::array<float,dspark::B-1> scores{};
    if (capture_propose_ && mode != fitq10::Mode::Strict && !propose_graph_) {
        const auto& p = desc_->policy;
        if (!capture_graph(st,propose_graph_,[&] {
                return dspark::propose_block(b.draft,s,ring,{p.draft_window_cap,p.draft_sink_tokens},
                    0,dspark_query_rows_,dspark_sample_off_,dspark::ProjectFused{s.sms,&s.params->skip},ws,mode,s.params);
            }) || !finish()) return false;
        propose_config_ = {mode,dspark_query_rows_,dspark_sample_off_,ws.data,ws.bytes};
    }
    if (!propose_dspark(ring,0,ids,scores)) return false;
#endif
    ring.reset();
    return true;
}

DSparkScratch& Live::dspark_scratch() { return batch_->s.draft; }

bool Live::ingest_dspark(drafter::DraftRing& ring,uint64_t pos,unsigned tx,unsigned count) {
    const DSparkIngestSlot slot{&ring,pos,tx,count};
    return ingest_dspark_slots({&slot,1});
}

bool Live::ingest_dspark_slots(std::span<const DSparkIngestSlot> slots) {
    auto& b = *batch_;
    auto& s = b.s.draft;
    const auto& p = desc_->policy;
    if (slots.empty() || !s.taps || !b.s.capture) return false;
    // Validated positions double as the saved cursors for the entire batch.
    for (const auto& slot : slots) {
        auto* ring = slot.ring;
        if (!ring || !ring->mutable_codes() || slot.tx >= b.seq.size() ||
            slot.count > b.seq[slot.tx].count || slot.pos > UINT64_MAX-slot.count ||
            ring->committed() != slot.pos || ring->end() != slot.pos ||
            ring->layout().window != p.draft_window_cap || ring->layout().sink != p.draft_sink_tokens)
            return false;
    }
#ifdef __CUDACC__
    const auto layout = slots.front().ring->layout();
    const auto ws = b.s.work.data && b.s.work.bytes >= s.mma.bytes ?
        Workspace{b.s.work.data,b.s.work.bytes,stream_} : s.mma;
    const auto mode = options_.mode;
    const unsigned tile_max = dspark::context_tile(b.draft.fc,ws,s.base_logits,
                                                  s.base_logits+32*dspark::packed,32);
    const unsigned cap_pre = uint64_t(b.s.capacity)*H4/dspark::packed;
    // Cursor validation cannot rule out nonfinite K/V or scale underflow.
    // Fast mode latches these errors until teardown without a per-step DMA.
    auto flag = device_ingest_status_ ? device_ingest_status_ :
        reinterpret_cast<uint32_t*>(slots.front().ring->device_scratch());
    if (!tile_max || !flag) return false;
    auto submit = [&] {
        if (!device_ingest_status_ && cudaMemsetAsync(flag,0,sizeof(*flag),static_cast<cudaStream_t>(stream_)) != cudaSuccess)
            return false;
        for (size_t i = 0; i < slots.size();) {
            const auto& slot = slots[i];
            const unsigned first = b.seq[slot.tx].first;
            unsigned rows = 1;
            if (slot.count == 1) {
                while (rows < tile_max && i+rows < slots.size() && slots[i+rows].count == 1 &&
                       b.seq[slots[i+rows].tx].first == first+rows) ++rows;
            }
            if (rows > 1) {
                dspark::MultiSlotArgs targets{};
                for (unsigned r = 0; r < rows; ++r) {
                    const auto& dst = slots[i+r];
                    targets.items[r] = {dst.ring->mutable_codes(),dst.ring->mutable_scales(),dst.pos};
                }
                if (!dspark::ingest_context_multi_device(b.draft,ws,s,b.s.capture,b.tap_stride_rows,first,
                                                        layout,targets,rows,flag,mode)) return false;
                for (unsigned r = 0; r < rows; ++r)
                    if (!slots[i+r].ring->advance_committed(1)) return false;
            } else {
                // Forward has finished with both HC4 buffers on this stream.
                auto hid = b.s.normalized;
                const unsigned pre = slot.count > 32 ?
                    dspark::context_tile(b.draft.fc,ws,b.s.hyper,hid,cap_pre) : 0;
                auto codes = slot.ring->mutable_codes();
                auto scales = slot.ring->mutable_scales();
                for (unsigned start = 0; start < slot.count;) {
                    const unsigned n = std::min(pre > 32 ? pre : tile_max,slot.count-start);
                    const bool appended = pre > 32 ?
                        dspark::ingest_context_device_buf(b.draft,ws,mode,b.s.capture,b.tap_stride_rows,first+start,
                            b.s.hyper,hid,hid+n*dspark::H,hid+n*(dspark::H+dspark::L*dspark::K),
                            codes,scales,layout,slot.pos+start,n,flag,s.sms) :
                        dspark::ingest_context_device(b.draft,ws,s,b.s.capture,b.tap_stride_rows,first+start,
                            codes,scales,layout,slot.pos+start,n,flag,mode);
                    if (!appended || !slot.ring->advance_committed(n)) return false;
                    start += n;
                }
            }
            i += rows;
        }
        return true;
    };
    auto download = [&] {
        uint32_t invalid{};
        return copy(&invalid,flag,sizeof(invalid),Copy::Download) && !invalid;
    };
    bool ok;
    if (__builtin_expect(prof_, 0))
        ok = profile_dspark("ingest",prof_a_,prof_b_,stream_,submit,download);
    else
        ok = submit() && (device_ingest_status_ || download());
#else
    auto submit = [&] {
        for (const auto& slot : slots) {
            for (unsigned start = 0; start < slot.count; start += dspark::B) {
                const unsigned n = std::min(dspark::B,slot.count-start);
                for (unsigned j = 0; j < dspark::L; ++j) {
                    const auto row = uint64_t(j)*b.n+b.seq[slot.tx].first+start;
                    std::copy_n(b.s.capture+row*hidden,n*hidden,s.taps+j*n*hidden);
                }
                if (!ingest_context_tile(b.draft,s,*slot.ring,slot.pos+start,n)) return false;
            }
        }
        return true;
    };
    const bool ok = submit();
#endif
    if (!ok) for (const auto& slot : slots) slot.ring->restore_committed(slot.pos);
    return ok;
}

static_assert(Live::proposal_capacity == dspark::B-1);

bool Live::eligible_dspark(const drafter::DraftRing& ring,drafter::DraftLayout layout,unsigned root) {
    return root < dspark::V && dspark::valid_proposal_ring(ring,layout);
}

bool Live::submit_dspark(const drafter::DraftRing& ring,unsigned root,const DraftSampleParams& draft) {
    timetable::Span propose_time("drv_sample_submit","kind=dspark");
    auto& s = dspark_scratch();
    const auto& p = desc_->policy;
    if (!eligible_dspark(ring,{p.draft_window_cap,p.draft_sink_tokens},root)) return false;
    constexpr unsigned count = dspark::B-1;
    if (!s.candidates ||
        reinterpret_cast<const uint8_t*>(s.confidence) !=
        reinterpret_cast<const uint8_t*>(s.candidates)+count*sizeof(int32_t)) return false;
    const auto& work = batch_->s.work;
    const Workspace mma_ws = work.data && work.bytes >= s.mma.bytes ?
        Workspace{work.data,work.bytes,stream_} : s.mma;
    if (draft.stop_count > 16 || !std::isfinite(draft.temp) || draft.temp < 0) return false;
    const auto& layout = ring.layout();
#ifdef __CUDACC__
    const ProposeConfig config{options_.mode,dspark_query_rows_,dspark_sample_off_,mma_ws.data,mma_ws.bytes};
    const bool graph = propose_graph_ && !prof_ && config == propose_config_;
    if (graph || draft.temp > 0) {
        const auto codes = ring.codes(0,0);
        const auto scales = reinterpret_cast<const float*>(codes+layout.planes*layout.physical()*dspark::D);
        ProposeParams params{codes,scales,ring.committed(),root,0};
        params.draft_temp = draft.temp;
        params.draft_seed = draft.seed;
        params.draft_rng_offset = draft.rng_offset;
        params.stop_count = draft.stop_count;
        std::copy_n(draft.stops,draft.stop_count,params.stops);
        // The result DMA reuses this slot on the same stream, then fences it.
        auto st = static_cast<cudaStream_t>(stream_);
        std::memcpy(pinned_main_.data,&params,sizeof(params));
        if (cudaMemcpyAsync(s.params,pinned_main_.data,sizeof(params),cudaMemcpyHostToDevice,st) != cudaSuccess)
            return false;
        if (graph) {
            if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(propose_graph_),st) != cudaSuccess) return false;
            ++propose_graph_launches;
            return true;
        }
    }
    ++propose_graph_misses;
#else
    *s.params = {nullptr,nullptr,ring.committed(),root,0,draft.temp,draft.stop_count,draft.seed,draft.rng_offset};
    std::copy_n(draft.stops,draft.stop_count,s.params->stops);
#endif
    if (draft.temp > 0)
        return dspark::propose_block(batch_->draft,s,ring,layout,root,dspark_query_rows_,dspark_sample_off_,
                                     dspark::ProjectFused{s.sms},mma_ws,options_.mode,s.params);
    return dspark::propose_block_fast(batch_->draft,mma_ws,options_.mode,s,ring,
        {p.draft_window_cap,p.draft_sink_tokens},root,dspark_query_rows_,dspark_sample_off_);
}

#ifdef __CUDACC__
const uint32_t* Live::verify_stage_status(const drafter::DraftRing& ring,uint64_t base) const {
    const auto& b = *batch_;
    const auto& p = desc_->policy;
    if (!can_queue_dspark() || !propose_graph_ || !b.dspark_stream_ || b.seqs != 1 || b.compact ||
        !b.rows[0].shadow || b.rows[0].branches || b.rows[0].pos != base || b.n > dspark::VerifyStage::rows ||
        tap_mode_ != TapMode::Mean || b.tap.tap_layers.size() != dspark::L || b.tap.tap_layers.back() != DSparkWeights::target_layer_ids.back() ||
        ring.committed() != base || !eligible_dspark(ring,{p.draft_window_cap,p.draft_sink_tokens},0)) return nullptr;
    const auto& d = b.s.draft;
    const auto& ws = b.s.work.data && b.s.work.bytes >= d.mma.bytes ? b.s.work : d.mma;
    if (!(propose_config_ == ProposeConfig{options_.mode,dspark_query_rows_,dspark_sample_off_,ws.data,ws.bytes}))
        return nullptr;
    return &reinterpret_cast<const dspark::VerifyStage*>(d.taps)->bad;
}

bool Live::accept_and_propose_device(unsigned tx,drafter::DraftRing& ring,uint64_t base,
                                     const ds::DeviceAcceptOut* out) {
    timetable::Span propose_time("drv_sample_submit","kind=accept_propose");
    auto& b = *batch_;
    auto& s = b.s;
    auto& d = s.draft;
    auto st = static_cast<cudaStream_t>(stream_);
    const auto& seq = b.seq[tx];
    const auto v = s.journal;
    DeviceGdn scan{nullptr,nullptr,nullptr,v.qkv+D,v.qkv+2*D,v.a,v.b,seq.count};
    scan.batch = s.meta;
    scan.bf16_state = desc_->bf16_state;
    scan.fast = true;
    scan.replay = {seq.first,seq.count,0};
    scan.device_replay = out;
    scan.journal_rows = s.verifying;
    scan.verify_kind = VerifyKind::Chain;
    static_assert(dspark::result_bytes <= PinnedStage::capacity);
    const Restore restore{s.meta,s.companion,s.saved,{},ple_offset_,state_offset_[layers],hidden_offset_,desc_->bf16_state};
    if (b.dspark_stream_) {
        // Fork state replay and restore onto dspark_stream_ while commit_verify,
        // propose_graph_ and the compact result D2H execute concurrently on stream_.
        // Disjoint device state: replay reads s.meta/journal/companion/saved/out
        // and writes shadow state; propose reads out/VerifyStage/ring and writes
        // ring/d.params/s.work/d.candidates/pinned_main_. Rejoin on stream_ after
        // D2H so finish() and collect_dspark() fence both streams.
        if (cudaEventRecord(b.ev_dspark_fork_,st) != cudaSuccess) return false;
        commit_verify<<<1,256,0,st>>>(out,reinterpret_cast<const dspark::VerifyStage*>(d.taps),
            ring.layout(),ring.mutable_codes(),ring.mutable_scales(),base,d.params);
        if (cudaGetLastError() != cudaSuccess ||
            cudaGraphLaunch(static_cast<cudaGraphExec_t>(propose_graph_),st) != cudaSuccess ||
            cudaMemcpyAsync(pinned_main_.data,d.candidates,dspark::result_bytes,cudaMemcpyDeviceToHost,st) != cudaSuccess)
            return false;
        ++propose_graph_launches;
        if (cudaStreamWaitEvent(b.dspark_stream_,b.ev_dspark_fork_,0) != cudaSuccess)
            return false;
        const bool replay_ok = launch_gdn(scan,b.dspark_stream_) == cudaSuccess &&
            run(b.dspark_stream_,gdn_layers+1+qsa_layers+desc_->loader.mtp,std::max(channels,H4),
                RestoreDevice{restore,out});
        const bool join_ok = cudaEventRecord(b.ev_dspark_join_,b.dspark_stream_) == cudaSuccess &&
            cudaStreamWaitEvent(st,b.ev_dspark_join_,0) == cudaSuccess;
        return replay_ok && join_ok;
    }
    if (launch_gdn(scan,st) != cudaSuccess ||
        !run(stream_,gdn_layers+1+qsa_layers+desc_->loader.mtp,std::max(channels,H4),RestoreDevice{restore,out}))
        return false;
    commit_verify<<<1,256,0,st>>>(out,reinterpret_cast<const dspark::VerifyStage*>(d.taps),
        ring.layout(),ring.mutable_codes(),ring.mutable_scales(),base,d.params);
    if (cudaGetLastError() != cudaSuccess ||
        cudaGraphLaunch(static_cast<cudaGraphExec_t>(propose_graph_),st) != cudaSuccess) return false;
    ++propose_graph_launches;
    return cudaMemcpyAsync(pinned_main_.data,d.candidates,dspark::result_bytes,cudaMemcpyDeviceToHost,st) == cudaSuccess;
}
#endif

// Reserve the main pinned slot through collect or discard. The graph parameter
// upload, proposal and compact result DMA follow accept/ingest on one stream.
bool Live::queue_dspark(const drafter::DraftRing& ring,unsigned root) {
#ifdef __CUDACC__
    constexpr size_t bytes = (dspark::B-1)*(sizeof(int32_t)+sizeof(float));
    static_assert(bytes <= PinnedStage::capacity);
    return can_queue_dspark() && submit_dspark(ring,root) &&
        cudaMemcpyAsync(pinned_main_.data,dspark_scratch().candidates,bytes,
                        cudaMemcpyDeviceToHost,static_cast<cudaStream_t>(stream_)) == cudaSuccess;
#else
    (void)ring;
    (void)root;
    return false;
#endif
}

bool Live::collect_dspark(std::span<int32_t> ids,std::span<float> scores) {
#ifdef __CUDACC__
    constexpr unsigned count = dspark::B-1;
    if (!finish() || ids.size() > count || ids.size() != scores.size()) return false;
    if (!ids.empty()) {
        std::memcpy(ids.data(),pinned_main_.data,ids.size_bytes());
        std::memcpy(scores.data(),static_cast<uint8_t*>(pinned_main_.data)+count*sizeof(int32_t),
                    scores.size_bytes());
    }
    return true;
#else
    (void)ids;
    (void)scores;
    return false;
#endif
}

bool Live::propose_dspark(const drafter::DraftRing& ring,unsigned root,
                          std::span<int32_t> ids,std::span<float> scores,
                          const DraftSampleParams& draft,DraftProposal* dst_proposals) {
    auto& s = dspark_scratch();
    constexpr unsigned count = dspark::B-1;
    if (ids.size() > count || ids.size() != scores.size()) return false;
    if (draft.temp > 0 && !dst_proposals) return false;
    auto submit = [&] {
        return submit_dspark(ring,root,draft) && (!draft.temp ||
            copy(dst_proposals,s.proposals,ids.size()*sizeof(DraftProposal),Copy::Local));
    };
    auto download = [&] {
        std::array<uint32_t,2*count> result;
        if (!copy(result.data(),s.candidates,sizeof(result),Copy::Download) || !ingest_ok()) return false;
        if (!ids.empty()) {
            std::memcpy(ids.data(),result.data(),ids.size_bytes());
            std::memcpy(scores.data(),result.data()+count,scores.size_bytes());
        }
        return true;
    };
#ifdef __CUDACC__
    if (__builtin_expect(prof_, 0))
        return profile_dspark("propose",prof_a_,prof_b_,stream_,submit,download);
#endif
    return submit() && download();
}

#endif

uint64_t Live::scratch_bytes(const ArenaConfigC& c,const Descriptor& d) {
    return Scratch(nullptr,c,d,nullptr).bytes;
}
uint64_t Live::allocated_bytes() const {
    return weights_.size+pages_.size+states_.size+scratch_.size+draft_pages_.size+graph_exec_bytes_;
}
#if HDLAB_ENABLE_VISION && defined(HDLAB_QWEN38_FIXED_TILES) && defined(__CUDACC__)
bool Live::encode_image(const VisionSpanC& v) {
    auto& s=batch_->s;
    const auto st=static_cast<cudaStream_t>(stream_);
    if (!vision_ || !s.vision_work || uint64_t(v.grid_h)*v.grid_w>4ull*s.vision_tokens ||
        !fits(v.first_row,v.token_count,s.capacity)) return false;
    // A prefill or prefix checkpoint can cut through an image. Keep the
    // last complete projection in scratch, independent of slot ownership.
    Sha256 hash;
    hash.update(&v.grid_h,sizeof(v.grid_h));
    hash.update(&v.grid_w,sizeof(v.grid_w));
    hash.update(v.data.ptr,v.data.bytes);
    const auto key=hash.finish();
    auto result=reinterpret_cast<vit::B*>(s.vision_result);
    if (!image_valid_ || cached_image_!=key) {
        image_valid_=false;
        if (!vit::encode(st,s.split.sms,options_.mode,*vision_,{v.grid_h,v.grid_w},v.data.ptr,
                         reinterpret_cast<vit::B*>(s.vision_work),result)) return false;
        cached_image_=key;
        image_valid_=true;
    }
    return cudaMemcpyAsync(s.images+v.first_row*hidden,result+v.data.lease*hidden,
                           2ull*v.token_count*hidden,cudaMemcpyDeviceToDevice,st)==cudaSuccess;
}
#endif
void Live::reset_batch() {
    auto& b = *batch_;
    b.n = b.seqs = b.page_count = b.sampled = b.longest = 0;
    b.compact = false;
    b.active_lora = false;
    b.tap = {};
}
bool Live::begin(unsigned slot,unsigned tx,uint64_t cut,VerifyKind kind,std::span<const PageRef> resident,
                 std::span<const PageRef> additions,std::span<const PageCopy> copies) {
    auto& b = *batch_;
    const bool verify = kind != VerifyKind::None;
    if (tx >= b.seq.size() || (verify && tx >= next_.size()) || resident.size() > max_pages)
        return false;
    auto& seq = b.seq[tx];
    seq = {};
    seq.cut = cut;
    seq.first = b.n;
    seq.state = current_[slot];
    if (verify) seq.shadow = next_[tx];
    const auto bytes = desc_->plan.page_bytes;
    if (kind == VerifyKind::Tree) seq.branches = b.s.branches+tx*bytes;
    if (!cut && !clear(seq.state,desc_->plan.S_slot,stream_)) return false;
    seq.page_start = b.page_count;
    auto** map = b.maps.data()+seq.page_start;
    for (auto ref : resident) map[seq.pages++] = pages_.data+ref.id*bytes;
    for (auto ref : additions) {
        if (seq.pages >= max_pages) break;
        map[seq.pages++] = pages_.data+ref.id*bytes;
    }
    for (auto c : copies) {
        auto* dst = pages_.data+c.dst.id*bytes;
        if (!copy(dst,map[c.page_index],bytes,Copy::Local)) return false;
        map[c.page_index] = dst;
    }
    b.page_count += seq.pages;
    return true;
}
bool Live::add(unsigned tx,unsigned row,unsigned token,unsigned pos,unsigned parent,bool sample,TokenInput input) {
    auto& b = *batch_;
    auto& seq = b.seq[tx];
    const int64_t coordinate = int64_t(pos)+input.delta;
    if (b.n >= b.rows.size() || row >= b.row_index.size() || pos/page_tokens >= seq.pages ||
        coordinate < 0 || coordinate > INT32_MAX || (sample && b.sampled >= b.s.logits_cap) ||
        (seq.shadow && b.n >= b.s.verifying)) return false;
    if (!seq.count) b.rows[b.seqs++].start = b.n;
    auto& m = b.rows[b.n];
    const auto start = m.start;
    m = {};
    m.start = start;
    m.first = seq.first;
    m.state = seq.state;
    m.shadow = seq.shadow;
    m.branches = seq.branches;
    m.cut = seq.cut;
    m.pages = b.s.pages+seq.page_start;
    m.pos = pos;
    m.token = token;
    m.input = row;
    m.image = input.device_image || input.image != nullptr;
    if (input.image && !copy(b.s.images+row*hidden,input.image,2*hidden,Copy::Upload)) return false;
    m.rotation = b.rotation(int32_t(coordinate),input.axes);
    if (pos%pool_ratio == pool_ratio-1)
        m.pool = b.rotation(int32_t(coordinate)-int(pool_ratio-1),input.pool_axes);
    if (seq.shadow && seq.count) {
        if (parent >= row || pos-seq.cut >= verify_rows) return false;
        m.parents = b.rows[b.row_index[parent]].parents | (seq.count<<(4*(pos-seq.cut)));
    }
    m.sample = sample;
    if (sample) m.logit = b.sampled++;
    if (row != b.n) b.compact = true;
    if (!input.tap_layers.empty() && !b.n) b.tap = input;
    b.longest = std::max(b.longest,pos+1);
    if (b.lora_slots) {
        const uint16_t slot = input.lora_pack & 0xffffu;
        const unsigned milli = input.lora_pack >> 16;
        b.lora_slots[b.n] = milli ? slot : 0;
        b.lora_scales[b.n] = milli/1000.f;
        b.active_lora |= slot && milli;
    }
    b.row_index[row] = b.n++;
    b.rows[seq.first].count = ++seq.count;
    return true;
}
const float* Live::scores(unsigned row) const {
    const auto& b = *batch_;
    const auto& m = b.rows[b.row_index[row]];
    return b.s.logits+uint64_t(m.logit)*vocab;
}
#ifdef PROD_PARITY_GRAPH_TEST
bool Live::read_verify(std::span<float> journal,std::span<uint16_t> taps) {
    auto& b = *batch_;
    if (journal.size() != b.n*gdn_layers*(channels+2*gdn_heads) ||
        taps.size() != b.n*dspark::L*hidden) return false;
    for (unsigned g = 0; g < gdn_layers; ++g) {
        auto v = b.s.journal.layer(g,b.s.verifying);
        for (auto ptr : {v.qkv,v.a,v.b}) {
            const unsigned count = b.n*(ptr == v.qkv ? channels : gdn_heads);
            if (!copy(journal.data(),ptr,count*sizeof(float),Copy::Download)) return false;
            journal = journal.subspan(count);
        }
    }
    return copy(taps.data(),b.s.capture,taps.size_bytes(),Copy::Download);
}
#endif
float* Live::dense_ple() const { return batch_->s.ple; }

bool Live::finish() {
#ifdef __CUDACC__
    return timetable::sync(static_cast<cudaStream_t>(stream_)) == cudaSuccess && ingest_ok();
#else
    return true;
#endif
}
void Live::commit(unsigned slot,unsigned tx) {
    if (batch_->seq[tx].shadow) std::swap(current_[slot],next_[tx]);
}

bool Live::warmup_io() {
#ifdef __CUDACC__
    return pages_.data && pinned_io_.warmup(pages_.data,pages_.size,io_stream_) == cudaSuccess;
#else
    return true;
#endif
}

bool Live::vram_copy(void* dst,const void* src,size_t bytes,Copy kind) {
#ifdef __CUDACC__
    auto dir = kind == Copy::Local ? cudaMemcpyDeviceToDevice :
               kind == Copy::Upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    return cudaMemcpyAsync(dst,src,bytes,dir,io_stream_) == cudaSuccess;
#else
    (void)kind;
    std::memcpy(dst,src,bytes);
    return true;
#endif
}

bool Live::finish_vram(bool ok) {
#ifdef __CUDACC__
    return cudaStreamSynchronize(io_stream_) == cudaSuccess && ok;
#else
    return ok;
#endif
}

bool Live::write_vram_header(uint64_t page,const void* hdr,size_t bytes) {
    return finish_vram(vram_copy(pages_.data+page*desc_->plan.page_bytes,hdr,bytes,Copy::Upload));
}

bool Live::read_vram_header(uint64_t page,void* hdr,size_t bytes) {
    return finish_vram(vram_copy(hdr,pages_.data+page*desc_->plan.page_bytes,bytes,Copy::Download));
}

bool Live::exchange_vram(const PageRefC* refs,uint32_t count,uint64_t offset,
                         void* data,uint64_t bytes,bool load,bool host) {
    const auto stride = desc_->plan.page_bytes;
    auto* ptr = static_cast<uint8_t*>(data);
    while (bytes) {
        if (offset/stride >= count) return finish_vram(false);
        auto* page = pages_.data+refs[offset/stride].id*stride+offset%stride;
        const auto n = std::min<uint64_t>(bytes,stride-offset%stride);
        if (!vram_copy(load ? ptr : page,load ? page : ptr,n,
                       !host ? Copy::Local : load ? Copy::Download : Copy::Upload))
            return finish_vram(false);
        ptr += n;
        offset += n;
        bytes -= n;
    }
    return finish_vram(true);
}

bool Live::copy_state_to_pages(unsigned slot,const PageRefC* refs,uint32_t count,
                               uint64_t offset,uint64_t bytes) {
    return exchange_vram(refs,count,offset,current_[slot],bytes,false,false);
}

bool Live::copy_state_from_pages(unsigned slot,const PageRefC* refs,uint32_t count,
                                 uint64_t offset,uint64_t bytes) {
    return exchange_vram(refs,count,offset,current_[slot],bytes,true,false);
}

bool Live::copy_page_d2d(uint64_t dst,uint64_t src,unsigned valid) {
    const auto bytes = desc_->plan.page_bytes;
    auto* data = pages_.data+dst*bytes;
    bool ok = vram_copy(data,pages_.data+src*bytes,bytes,Copy::Local);
    auto zero = [&](void* start,size_t n) {
#ifdef __CUDACC__
        if (ok) ok = cudaMemsetAsync(start,0,n,io_stream_) == cudaSuccess;
#else
        std::memset(start,0,n);
#endif
    };
    auto trim = [&](auto* p) {
        for (unsigned l = 0; l < qsa_layers+desc_->loader.mtp; ++l) {
            for (unsigned h = 0; h < kv_heads; ++h)
                for (auto plane : {&p[l].k[h],&p[l].v[h]}) {
                    zero(&plane->data[valid],(page_tokens-valid)*sizeof(plane->data[0]));
                    if constexpr (requires { plane->scale[valid]; })
                        zero(&plane->scale[valid],(page_tokens-valid)*sizeof(plane->scale[0]));
                }
            zero(&p[l].pooled[valid/pool_ratio],
                 (page_tokens/pool_ratio-valid/pool_ratio)*sizeof(p[l].pooled[0]));
        }
    };
    if (valid < page_tokens) {
        if (desc_->policy.kv_format == KvFormat::Bf16) trim(reinterpret_cast<Bf16Page*>(data));
        else trim(reinterpret_cast<QsaPage*>(data));
    }
    return finish_vram(ok);
}

bool Live::exchange_state(unsigned slot,const StateSection& section,std::byte* data,bool load) {
    auto start = current_[slot]+section.offset;
    return load ? copy(start,data,section.bytes,Copy::Upload,true) :
                  copy(data,start,section.bytes,Copy::Download,true);
}

bool Live::exchange_page(uint64_t page,unsigned valid,std::byte* data,bool load) {
    auto bytes = desc_->plan.page_bytes;
    auto start = pages_.data+page*bytes;
    if (load) return copy(start,data,bytes,Copy::Upload,true);
    if (!copy(data,start,bytes,Copy::Download,true)) return false;
    // Never export uncommitted bytes from failed steps or recycled pages.
    auto trim = [&](auto* p) {
        for (unsigned l = 0; l < qsa_layers+desc_->loader.mtp; ++l) {
            for (unsigned h = 0; h < kv_heads; ++h)
                for (auto plane : {&p[l].k[h],&p[l].v[h]}) {
                    for (unsigned j = valid; j < page_tokens; ++j) {
                        std::memset(plane->data[j],0,sizeof(plane->data[j]));
                        if constexpr (requires { plane->scale[j]; }) plane->scale[j] = 0;
                    }
                }
            for (unsigned j = valid/pool_ratio; j < page_tokens/pool_ratio; ++j)
                std::memset(p[l].pooled[j],0,sizeof(p[l].pooled[j]));
        }
    };
    if (desc_->policy.kv_format == KvFormat::Bf16) trim(reinterpret_cast<Bf16Page*>(data));
    else trim(reinterpret_cast<QsaPage*>(data));
    return true;
}


bool Live::forward(float* ple,bool (*wait)(void*),void* owner) {
    auto& b = *batch_;
    auto& s = b.s;
    const unsigned n = b.n;
    b.tap_stride_rows = n;
    if (!n) return true;
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
    auto upload_adapters = [&](unsigned count) {
        // Shared graphs read every captured row, even on a base-only replay.
        const unsigned live = b.active_lora ? n : 0;
        std::fill(b.lora_slots+live,b.lora_slots+count,0);
        std::fill(b.lora_scales+live,b.lora_scales+count,0.f);
        auto st = static_cast<cudaStream_t>(stream_);
        return cudaMemcpyAsync(s.adapters.slots,b.lora_slots,count*sizeof(uint16_t),cudaMemcpyHostToDevice,st) == cudaSuccess &&
               cudaMemcpyAsync(s.adapters.scales,b.lora_scales,count*sizeof(float),cudaMemcpyHostToDevice,st) == cudaSuccess;
    };
#endif
    auto upload = [&] {
        timetable::Span transfer("drv_h2d_upload","kind=copy");
        return copy(s.meta,b.rows.data(),n*sizeof(BatchRow),Copy::Upload) &&
               copy(s.pages,b.maps.data(),b.page_count*sizeof(uint8_t*),Copy::Upload);
    };
#ifdef __CUDACC__
    if (__builtin_expect(prof_, 0)) {
        if (b.rows[0].shadow && !b.rows[0].branches) ++verify_graph_misses;
        const auto entry = prof_now_ns();
        const double gap = prof_has_prev_ ? (entry-prof_last_return_ns_)*1e-6 : 0.;
#ifdef HDLAB_QWEN38_FIXED_TILES
        if (b.active_lora && !upload_adapters(n)) return false;
#endif
        if (!upload()) return false;
        const double up = (prof_now_ns()-entry)*1e-6;
        ProfAccum p{};
        const auto start = static_cast<cudaEvent_t>(prof_a_);
        const auto stop = static_cast<cudaEvent_t>(prof_b_);
        const auto st = static_cast<cudaStream_t>(stream_);
        auto tick = [&](double ProfAccum::*dst,auto op) {
            // ple_w includes the host wait and compact gather. Only the nested
            // gather contributes CUDA event time to the GPU total.
            if (dst == &ProfAccum::ple_w) {
                const auto begin = prof_now_ns();
                if (!op()) return false;
                p.ple_w += (prof_now_ns()-begin)*1e-6;
                return true;
            }
            float ms{};
            if (cudaEventRecord(start,st) != cudaSuccess || !op() ||
                cudaEventRecord(stop,st) != cudaSuccess) return false;
            timetable::Span sync_wait("drv_sync_wait","kind=prof_event");
            if (cudaEventSynchronize(stop) != cudaSuccess) return false;
            sync_wait.end();
            if (cudaEventElapsedTime(&ms,start,stop) != cudaSuccess) return false;
            p.*dst += ms;
            p.gpu += ms;
            return true;
        };
        if (!forward_body(ple,wait,owner,false,tick) || !finish()) return false;
        const double wall = (prof_now_ns()-entry)*1e-6;
        std::fprintf(stderr,
            "[PROF_FWD] n=%u seqs=%u longest=%u sampled=%u fast=%u total_wall=%.2fms total_gpu=%.2fms host_gap=%.2fms"
            " | up=%.2f emb=%.2f ple_w=%.2f ple_p=%.2f ple_g=%.2f | hc_n=%.2f hc_e=%.2f hc_m=%.2f"
            " | gdn_f=%.2f gdn_e=%.2f gdn_c=%.2f gdn_s=%.2f gdn_no=%.2f"
            " | qsa_f=%.2f qsa_e=%.2f qsa_r=%.2f qsa_a=%.2f qsa_o=%.2f"
            " | rte=%.2f rtk=%.2f moe=%.2f sh_e=%.2f sh_a=%.2f head=%.2f\n",
            n,b.seqs,b.longest,b.sampled,unsigned(options_.mode == fitq10::Mode::Fast),wall,p.gpu,gap,
            up,p.emb,p.ple_w,p.ple_p,p.ple_g,p.hc_n,p.hc_e,p.hc_m,
            p.gdn_f,p.gdn_e,p.gdn_c,p.gdn_s,p.gdn_no,p.qsa_f,p.qsa_e,p.qsa_r,p.qsa_a,p.qsa_o,
            p.rte,p.rtk,p.moe,p.sh_e,p.sh_a,p.head);
        std::fflush(stderr);
        prof_has_prev_ = true;
        prof_last_return_ns_ = prof_now_ns();
        return true;
    }
    const bool verify = b.rows[0].shadow != nullptr, proposing = !ple;
    const DecodeGraph* hit = nullptr;
    const auto taps = b.tap.tap_layers;
    const auto& ids = DSparkWeights::target_layer_ids;
    const bool graph_taps = taps.empty() || (desc_->dspark && taps.size() == ids.size() &&
                                            std::equal(taps.begin(),taps.end(),ids.begin()));
    if (desc_->exec_mode == ExecMode::Fast && !verify && !proposing && !b.compact && graph_taps &&
        !desc_->loader.mtp && b.seqs == n && b.sampled == n
#ifdef HDLAB_QWEN38_SCALED_TEST
        && trace.empty()
#endif
    ) {
        const bool long_context = b.longest/pool_ratio > index_top_k;
        hit = decode_graph(graphs_,n,long_context,s.capacity,s.logits_cap,b.rows.size(),
                           b.page_count,PinnedStage::capacity,!taps.empty());
    }
    if (prefill_graph_.exec && n == prefill_graph_.rows && b.seqs == 1 &&
        !verify && !proposing && !b.compact && graph_taps && !prof_ &&
        (desc_->dspark ? !taps.empty() : taps.empty()) &&
        sparse_prefill_rows(b.rows.data(),n,b.longest))
        hit = &prefill_graph_;
    // begin/add put current_[slot], next_[tx] and the page map in s.meta.
    // The captured scan sequence_base is a batch ordinal, independent of tx.
    if (verify && !b.rows[0].branches && b.seqs == 1 &&
        b.sampled == n && !b.compact && !prof_ && !proposing && graph_taps
#ifdef HDLAB_QWEN38_SCALED_TEST
        && trace.empty()
#endif
    ) {
        const bool long_context = b.longest/pool_ratio > index_top_k;
        for (const auto& g : verify_graphs_)
            if (g.exec && g.rows == n && g.long_context == long_context) hit = &g;
    }
#ifdef HDLAB_QWEN38_FIXED_TILES
    if (s.adapters.table && (hit || b.active_lora) && !upload_adapters(hit ? hit->rows : n)) return false;
#endif
    // Audited invariant: forward_body() writes/reads Live::pinned_main_ ONLY for
    // scaled-test trace downloads (!trace.empty()) or non-DSpark host tap downloads
    // (!desc_->dspark && !taps.empty()). Driver::Impl::sample_batch() uses its own
    // separate PinnedStage instance, so Fast eager steps with no_host_taps never
    // alias Live::pinned_main_ before the step fence.
    const bool no_host_taps = taps.empty() || desc_->dspark;
    const bool async_eager = desc_->exec_mode == ExecMode::Fast && !prof_ && !proposing && !b.compact && no_host_taps
#ifdef HDLAB_QWEN38_SCALED_TEST
        && trace.empty()
#endif
        ;
    // Batch both uploads into one staging slot. Graph replay and Fast eager
    // steps without host tap/trace downloads retain that slot until the step fence.
    if (hit || async_eager || (verify && !proposing && b.seqs == 1 && !b.compact && can_queue_dspark())) {
        // The sampler (or finish) fences the main staging slot before reuse.
        // Tree storage and the journal are device scratch written by forward.
        const unsigned uploaded = hit ? hit->rows : n;
        const size_t meta = uploaded*sizeof(BatchRow), pages = b.page_count*sizeof(uint8_t*);
        auto* stage = static_cast<uint8_t*>(pinned_main_.data);
        auto st = static_cast<cudaStream_t>(stream_);
        if (meta+pages <= PinnedStage::capacity) {
            timetable::Span transfer("drv_h2d_upload","kind=pinned");
            stage_decode_rows(stage,b.rows.data(),n,uploaded);
            std::memcpy(stage+meta,b.maps.data(),pages);
            if (cudaMemcpyAsync(s.meta,stage,meta,cudaMemcpyHostToDevice,st) != cudaSuccess ||
                cudaMemcpyAsync(s.pages,stage+meta,pages,cudaMemcpyHostToDevice,st) != cudaSuccess) return false;
            // Eager execution may use main staging for trace or tap downloads.
            if (!hit && !async_eager && !finish()) return false;
        } else if (!upload()) return false;
        if (!hit) {
            if (verify && !b.rows[0].branches) ++verify_graph_misses;
            return forward_body(ple,wait,owner,false,Untimed{});
        }
        if (!wait(owner)) return false;
        // wait_ple queues its event on this nonblocking stream. Keep the copy after it.
        if (ple != s.ple && cudaMemcpyAsync(s.ple,ple,uint64_t(n)*hidden*sizeof(float),
                                            cudaMemcpyDeviceToDevice,st) != cudaSuccess) return false;
        // PLE projection consumes the entire captured matrix after the producer event.
        if (uploaded > n && cudaMemsetAsync(s.ple+uint64_t(n)*hidden,0,
                uint64_t(uploaded-n)*hidden*sizeof(float),st) != cudaSuccess) return false;
        b.tap_stride_rows = uploaded;
        timetable::Span submit("drv_gpu_submit",verify ? "mode=graph,verify=1" : "mode=graph,verify=0");
        begin_forward(st,pinned_io_);
        if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(hit->exec),st) != cudaSuccess) return false;
        // Sampling is a per-submission decision. The graph ends with the
        // last layer's hyper state, so reuse the eager head on this stream.
        if (hit == &prefill_graph_ && b.sampled)
            return forward_body(ple,wait,owner,false,Untimed{},true);
        if (verify) ++verify_graph_replays;
#ifdef HDLAB_QWEN38_SCALED_TEST
        else ++graph_replays;
#endif
        return true;
    }
    if (verify && !b.rows[0].branches) ++verify_graph_misses;
#endif
    return upload() && forward_body(ple,wait,owner,false,Untimed{});
}

template<class Tick>
bool Live::forward_body(float* ple,bool (*wait)(void*),void* owner,bool in_graph,Tick tick,bool head_only) {
#ifdef __CUDACC__
    // Specialize once per submission/capture. No per-layer test in the
    // ordinary body and no telemetry nodes in ordinary graphs.
    if constexpr (std::is_same_v<Tick,Untimed>) {
        if (timetable::sink == expert_sink)
            return forward_body(ple,wait,owner,in_graph,Counted{},head_only);
    }
#endif
    timetable::Span submit("drv_gpu_submit","mode=eager");
    auto& b = *batch_;
    auto& s = b.s;
    const unsigned n = b.n;
    const bool verify = b.rows[0].shadow != nullptr, proposing = !ple;
#ifdef __CUDACC__
    // Reuse dense KV across rows. Keep the four-row kernel for small
    // single-sequence batches, but avoid sparse unions on long prefills.
    const bool allow_q16 = (n > b.seqs && b.longest/pool_ratio <= index_top_k) ||
                           (b.seqs == 1 && n < 64 && b.longest <= 24576);
    auto st = static_cast<cudaStream_t>(stream_);
#endif
    const bool fast = options_.mode == fitq10::Mode::Fast;
#ifdef __CUDACC__
    // Preserve all split choices when lending the unused routed tail to
    // shared BF16 projections. Fused gate/up needs up to 16 splits, each
    // with two partials per output and one router partial per padded row.
    constexpr uint64_t gate_bytes = 16ull*32*(2*shared_width+1)*sizeof(float);
    constexpr auto shared_bytes = std::max<uint64_t>(gate_bytes,exact_counters*256*sizeof(float));
    const auto used = b.input_stream_ && n <= 32 ?
        fitq10::routed_bytes(n,top_k,hidden,expert_width).scratch : 0;
    const auto shared_offset = (used+255u)&~uint64_t(255);
    const bool spare_work = used && shared_offset+shared_bytes <= s.work.bytes;
    const bool dspark_overlap_ingest = fast && !prof_ && desc_->dspark && verify && !proposing &&
        b.seqs == 1 && !b.rows[0].branches && n <= dspark::VerifyStage::rows && b.dspark_stream_ &&
        tap_mode_ == TapMode::Mean && b.tap.tap_layers.size() == dspark::L && b.tap.tap_layers.back() == DSparkWeights::target_layer_ids.back();
#endif
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
    const auto* adapter_mask = s.adapters.table && (in_graph || b.active_lora) ?
        desc_->adapters.mask.data() : nullptr;
#endif
    struct Projection { const Tensor& w; float* y; bool precise = false; };
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    const bool dense_bf16 = fast && n >= 128 && !verify && !proposing &&
                            fitq10::sm80::dense_out_bf16_fast();
    // Only commit to packed storage if the complete group can use IMMA128.
    auto packed_group = [&](fitq10::SegTab& table,float* src,std::initializer_list<Projection> list) {
        for (const auto& item : list) {
            const auto& w = item.w;
            if (w.raw) return false;
            MatrixView dst{item.y,2ull*n*w.rows,2ull*w.rows,n,w.rows,8,Dtype::Bf16};
            if (table.append(w.matrix.group(uintptr_t(src),0,0),fitq10::Segment{w.matrix,dst}) != DispatchStatus::Ok)
                return false;
        }
        return fitq10::sm80::dense_bf16_fits(table,s.work);
    };
    static const bool async_unpack = [] {
        const char* value = std::getenv("HDLAB_ASYNC_UNPACK");
        return !value || std::strcmp(value,"0") != 0;
    }();
    const bool overlap_unpack = async_unpack && fast && n >= 128 && !verify && !proposing && b.aux_stream_;
    void* pending_weights = nullptr;
    uint64_t unpack_offset = 0;
    const uint8_t* sources[2]{};
    unsigned source_count = 0;
    auto start_unpack = [&](float* src,std::initializer_list<Projection> list,uint64_t live) {
        fitq10::SegTab table;
        if (list.size() > 2) return true;
        for (const auto& item : list) {
            const auto& w = item.w;
            if (w.raw || table.append(w.matrix.group(uintptr_t(src),0,0),
                fitq10::Segment{w.matrix,matrix(item.y,n,w.rows)}) != DispatchStatus::Ok) return true;
        }
        const auto bytes = fitq10::sm80::dense_unpack_bytes(table);
        if (!bytes || bytes > s.work.bytes) return true;
        const auto base = uintptr_t(s.work.data);
        const auto tail = (base+s.work.bytes-bytes)&~uintptr_t(127);
        // Leave the full serial dense lease below the packets, including
        // surplus borrowed by RHT. The next main-stream MMA sees only this prefix.
        const auto rows = fitq10::workspace_bytes(table,{options_.mode,1});
        if (tail < base || tail-base < live || tail-base < rows+127+bytes) return true;
        unpack_offset = tail-base;
        pending_weights = reinterpret_cast<void*>(tail);
        source_count = table.count;
        for (unsigned j = 0; j < table.count; ++j) sources[j] = table.segments[j].weight.data;
        // MoE is joined before HC and starts again only after o_proj.
        return cudaEventRecord(b.ev_moe_fork_,st) == cudaSuccess &&
            cudaStreamWaitEvent(b.aux_stream_,b.ev_moe_fork_,0) == cudaSuccess &&
            fitq10::sm80::unpack_dense_async(table,pending_weights,bytes,b.aux_stream_) == DispatchStatus::Ok &&
            cudaEventRecord(b.ev_moe_join_,b.aux_stream_) == cudaSuccess;
    };
    unsigned attention_layer = 0;
    auto unpack_input = [&](uint64_t live) {
        const auto& l = layers_[attention_layer];
        if (attention_layer < layers && attention_layer%4 != 3)
            return start_unpack(s.x,{{l.qkv,s.ordinary.qkv},{l.z,s.z}},live);
        return start_unpack(s.x,{{l.q,s.qg}},live);
    };
    auto dense_mma = [&](MatrixView input,const fitq10::SegTab& table,Workspace work,fitq10::LaunchOptions opt) {
        if (pending_weights) {
            if (cudaStreamWaitEvent(st,b.ev_moe_join_,0) != cudaSuccess) return DispatchStatus::Invalid;
            bool match = table.count == source_count && work.data == s.work.data && work.stream == stream_;
            for (unsigned j = 0; match && j < table.count; ++j)
                match = sources[j] == table.segments[j].weight.data;
            if (match) {
                work.bytes = unpack_offset;
                opt.preunpacked_weights = pending_weights;
            }
            pending_weights = nullptr;
        }
        return fitq10::integer_mma(input,table,work,opt);
    };
    auto project_packed = [&](float* src,const fitq10::SegTab& table) {
        return dense_mma(matrix(src,n,table.group.K),table,s.work,{options_.mode,1}) == DispatchStatus::Ok;
    };
#endif
    auto project = [&](float* x,std::initializer_list<Projection> list,unsigned count = 0,
                       Workspace lease = {},[[maybe_unused]] const void* packed_x = nullptr) {
        auto work = lease.data ? lease : s.work;
        if (!count) count = n;
        fitq10::SegTab table;
        auto flush = [&] {
            if (!table.count) return true;
            auto input = matrix(x,count,table.group.K);
            fitq10::LaunchOptions opt{options_.mode,1};
#ifdef __CUDACC__
            const auto kt = ceil_div(table.group.K,64);
            // A narrow HC down projection has only eight 64-token tiles
            // at n=512. FITQ combines integer partials before dequantizing
            // and clears its counters in integer_mma on this stream.
            if (fast && count >= 128 && x == s.normalized && table.count == 1 &&
                table.group.K == H4 && kt >= 8) {
                const unsigned chunks = ceil_div(table.segments[0].output.columns,fitq10::sm80::M_CTA);
                const unsigned tiles = chunks*ceil_div(count,fitq10::sm80::dense_tile(count,chunks));
                if (tiles && tiles < s.split.sms) {
                    const unsigned splits = std::min({16u,unsigned(kt/4),unsigned(ceil_div(s.split.sms,tiles))});
                    const fitq10::LaunchOptions candidate{options_.mode,splits};
                    const auto need = fitq10::workspace_bytes(table,candidate);
                    if (need && need <= work.bytes) opt = candidate;
                }
            }
            if (fast && count <= 16 && kt >= 8) {
                opt.splits = fitq10::sm80::decode_splits(table,s.split.sms,work.bytes);
            } else if (count <= 4 && kt >= 8) {
                uint64_t chunks = 0, total_out_rows = 0, counters = 0;
                for (unsigned i = 0; i < table.count; ++i) {
                    const auto& seg = table.segments[i];
                    chunks += ceil_div(seg.output.columns,64);
                    total_out_rows += seg.weight.layout.rows;
                    // Physical counters follow the FITQ plan, independent of the heuristic.
                    counters += ceil_div(seg.output.columns,fitq10::sm80::M_CTA);
                }
                counters *= ceil_div(count,fitq10::sm80::token_tile(count));
                if (chunks*ceil_div(count,8) < 128 && total_out_rows <= 16384) {
                    const fitq10::LaunchOptions opt4{options_.mode,4};
                    const uint64_t need = fitq10::workspace_bytes(table,opt4);
                    const uint64_t rht_bytes = uint64_t(count)*(kt*64+8);
                    const uint64_t partial_bytes = total_out_rows*count*opt4.splits*sizeof(int32_t);
                    const uint64_t cnt_bytes = counters*sizeof(uint32_t);
                    if (need <= work.bytes && need == rht_bytes+partial_bytes+cnt_bytes) {
                        // Routed MoE reuses this lease, so counters must start fresh on every flush.
                        auto* cnt = static_cast<uint8_t*>(work.data)+rht_bytes+partial_bytes;
                        if (cudaMemsetAsync(cnt,0,cnt_bytes,static_cast<cudaStream_t>(work.stream)) != cudaSuccess) return false;
                        opt = opt4;
                    }
                }
            }
#endif
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            auto result = dense_mma(input,table,work,opt);
#else
            auto result = fitq10::integer_mma(input,table,work,opt);
#endif
            table.count = 0;
            return result == DispatchStatus::Ok;
        };
#ifdef __CUDACC__
        Bf16GemvBatch exact_batch{};
        const Projection* first_exact = nullptr;
        auto flush_exact = [&] {
            if (!exact_batch.count) return true;
            const bool ok = exact_batch.count == 1u
                ? run_exact(work.stream,count,Exact{first_exact->w,x,first_exact->y,first_exact->precise},work,fast,s.split)
                : run_exact_batch(work.stream,count,exact_batch,work,s.split);
            exact_batch = {};
            first_exact = nullptr;
            return ok;
        };
        bool kvi_tc = false;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        // Keep K/V/index together through table construction. Prefer a single
        // workspace-free TC batch when possible.
        bool defer_bf16 = false;
        if (fast && count == n && n >= 8 && n <= 32 && n <= s.capacity &&
            x == s.x && !lease.data && b.aux_stream_ && !pending_weights &&
            list.size() == 4 && rht_bf16_overlap_n32()) {
            const auto* items = list.begin();
            auto eligible = [&](unsigned i,float* dst,unsigned rows) {
                const auto& w = items[i].w;
                return items[i].y == dst && w.raw && w.cols == hidden && w.rows == rows &&
                    rows >= 64 && !(uintptr_t(dst)&15);
            };
            const bool qsa = !items[0].w.raw && items[0].y == s.qg &&
                eligible(1,s.k,K) && eligible(2,s.v,K) && eligible(3,s.index,5*index_dim) &&
                !(uintptr_t(x)&15);
            static_assert(Bf16GemvBatch::max_segs >= 3);
            auto batchable = [&](unsigned i) {
                return !items[i].precise && packed_bf16(items[i].w) &&
                    !(uintptr_t(items[i].w.raw)&15) && !(items[i].w.rows&15);
            };
            kvi_tc = qsa && qsa_kvi_bf16tc_overlap() && !(hidden&63) &&
                batchable(1) && batchable(2) && batchable(3) &&
                uintptr_t(s.work.data)+s.work.bytes <= uintptr_t(s.k) &&
                uintptr_t(s.k+uint64_t(n)*K) <= uintptr_t(s.v) &&
                uintptr_t(s.v+uint64_t(n)*K) <= uintptr_t(s.index) &&
                uintptr_t(s.index+uint64_t(n)*5*index_dim) <= uintptr_t(s.qg);
            // Scratch allocates work before the phase overlay. Pack once in
            // idle Q while the other stream computes QG.
            defer_bf16 = qsa && batchable(1) && batchable(2) && batchable(3) &&
                !(uintptr_t(s.q)&15) && 2ull*hidden <= sizeof(float)*Q;
        }
#endif
#endif
        for (const auto& item : list) {
            const auto& [w,y,precise] = item;
            if (w.raw) {
#ifdef __CUDACC__
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (defer_bf16 && !kvi_tc) continue;
#endif
                if (!kvi_tc && fast && count >= 8 && (w.rows >= 64 || count >= 64) &&
                    !lease.data && !precise && bf16_eligible(w) && !((uintptr_t(x)|uintptr_t(y))&15)) {
                    if (!flush_exact() || !flush()) return false;
                    const void* input = w.cols == hidden ? packed_x : nullptr;
                    if (!input) {
                        if (!work.data || 2ull*count*w.cols > work.bytes) {
                            if (!run_exact(work.stream,count,{w,x,y,precise},work,fast,s.split)) return false;
                            continue;
                        }
                        bf16_pack(st,x,work.data,count*w.cols);
                        if (cudaGetLastError() != cudaSuccess) return false;
                        input = work.data;
                    }
                    if (!run_bf16(st,s.split.sms,count,w,input,y)) return false;
                    continue;
                }
                // The single-token MoE batch also has a one-row shared router.
                // warp1 resolves each output row independently, including the tail.
                const bool batchable = fast && count <= 32u && !precise && packed_bf16(w) && !(uintptr_t(w.raw) & 15u) &&
                    !(uintptr_t(x)&15) && !(w.cols&63) &&
                    ((w.rows >= 16u && !(w.rows&15)) ||
                     (count == 1 && list.size() == 4 && y == s.shared_scale && w.rows == 1)) &&
                    (count <= 2u ? (w.cols >= 1024u && w.cols <= 4096u) : (w.cols > 0u));
                if (batchable) {
                    if (exact_batch.count &&
                        (exact_batch.cols != w.cols || exact_batch.count == Bf16GemvBatch::max_segs)) {
                        if (!flush_exact()) return false;
                    }
                    if (!exact_batch.count) {
                        exact_batch.x = x;
                        exact_batch.cols = w.cols;
                        first_exact = &item;
                    }
                    exact_batch.segs[exact_batch.count++] = {w.raw,y,w.rows};
                    exact_batch.total_rows += w.rows;
                    continue;
                }
                if (!flush_exact()) return false;
#endif
                if (!run_exact(work.stream,count,Exact{w,x,y,precise},work,fast,s.split)) return false;
                continue;
            }
#ifdef __CUDACC__
            if (!flush_exact()) return false;
#endif
            const auto group = w.matrix.group(uintptr_t(x),0,0);
            if (table.count && group != table.group && !flush()) return false;
            if (table.append(group,fitq10::Segment{w.matrix,matrix(y,count,w.rows)}) != DispatchStatus::Ok) return false;
        }
#ifdef __CUDACC__
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (kvi_tc && exact_batch.count != 3) kvi_tc = false;
        if (kvi_tc) defer_bf16 = false;
        if (kvi_tc || defer_bf16 || (rht_bf16_overlap() && fast && count == n && n <= 32 && x == s.x && !lease.data &&
            b.aux_stream_ && !pending_weights && exact_batch.count >= 2 && table.count)) {
            const bool gdn = table.count == 2 && table.segments[1].output.data == s.z;
            const bool qsa = table.count == 1 && table.segments[0].output.data == s.qg;
            if ((defer_bf16 || kvi_tc) && !qsa) return false;
            if (gdn || qsa) {
                // Scratch places work before both attention overlays and the
                // verification journal. GDN split GEMV borrows idle recur,
                // which overlaps QSA outputs, so QSA must be workspace-free.
                Workspace gemv_work{};
                if (gdn) gemv_work = {s.recur,uint64_t(n)*G*sizeof(float),st};
                auto input = matrix(x,n,table.group.K);
                fitq10::LaunchOptions opt{options_.mode,1};
                if (n <= 16 && ceil_div(table.group.K,64) >= 8)
                    opt.splits = fitq10::sm80::decode_splits(table,s.split.sms,work.bytes);
                // Ordinary QKV/A/B follow recur. Verification writes the
                // persistent journal before z. Both counter arrays follow
                // the entire overlay, and the router is idle until the MLP.
                const bool overlap_ab = gdn && gdn_ab_decode_overlap() && n >= 2 &&
                    n <= s.capacity && exact_batch.count == 2 && s.router_split.counters &&
                    uintptr_t(s.work.data)+s.work.bytes <= uintptr_t(s.z) &&
                    uintptr_t(s.z+uint64_t(n)*G) <= uintptr_t(s.recur) &&
                    uintptr_t(s.recur+uint64_t(n)*G) <= uintptr_t(s.ordinary.qkv);
                const bool full = overlap_ab || kvi_tc;
                auto prequant_work = work;
                if (!full) prequant_work.stream = b.aux_stream_;
                fitq10::sm80::PrequantPlan pq;
                if (!b.fork_moe(st,false)) return false;
                bool ok = fitq10::sm80::launch_prequant_rht(input,table,prequant_work,opt,pq) == DispatchStatus::Ok &&
                          pq.ok && pq.splits >= 1;
                if (ok && kvi_tc) {
                    // Bypass run_exact_batch's large-row m8 heuristic.
                    // S=1 returns after direct stores, before any counter
                    // or partial access. Each plane covers up to 16 tokens.
                    const dim3 grid(exact_batch.total_rows/16u,1u,ceil_div(n,16u));
                    if (n == 8)
                        bf16_gemv::bf16_tc_split_batch_kernel<8><<<grid,128,0,b.aux_stream_>>>(
                            exact_batch,n,nullptr,nullptr);
                    else
                        bf16_gemv::bf16_tc_split_batch_kernel<16><<<grid,128,0,b.aux_stream_>>>(
                            exact_batch,n,nullptr,nullptr);
                    ok = cudaGetLastError() == cudaSuccess;
                } else if (ok && overlap_ab) {
                    gemv_work.stream = b.aux_stream_;
                    ok = run_exact_batch(b.aux_stream_,n,exact_batch,gemv_work,s.router_split);
                } else if (ok && defer_bf16) {
                    if (!packed_x) {
                        bf16_pack(st,x,reinterpret_cast<uint8_t*>(s.q),n*hidden);
                        ok = cudaGetLastError() == cudaSuccess;
                        packed_x = s.q;
                    }
                    for (auto it = list.begin()+1; ok && it != list.end(); ++it)
                        ok = run_bf16(st,s.split.sms,n,it->w,packed_x,it->y);
                } else if (ok) {
                    ok = run_exact_batch(st,n,exact_batch,gemv_work,s.split);
                }
                auto launch_dense = [&] {
                    opt.splits = pq.splits;
                    opt.prequantized = true;
                    return dense_mma(input,table,work,opt) == DispatchStatus::Ok;
                };
                if (ok && full) ok = launch_dense();
                // All paths rejoin, including errors. Only the old schedule
                // needs the auxiliary prequantization before launching MMA.
                if (!b.join_aux(st) || !ok) return false;
                return full || launch_dense();
            }
        }
#endif
        if (!flush_exact()) return false;
#endif
        return flush();
    };
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
    auto row_prefill = [&](const Mixer& m) {
#if HDLAB_FAST_FMAD
        return fast && n>32 && m.down.raw && m.up.raw && m.down.rows==hc_rank &&
            (m.down.type==Dtype::I8 || m.up.type==Dtype::I8) &&
            (m.down.type==Dtype::I8 || packed_bf16(m.down)) &&
            (m.up.type==Dtype::I8 || packed_bf16(m.up)) &&
            (!m.inject.raw || packed_bf16(m.inject)) &&
            (m.norm.type==Dtype::F32 || m.norm.type==Dtype::Bf16);
#else
        (void)m;
        return false;
#endif
    };
#if HDLAB_FAST_FMAD
    auto int_tc = [&](const Mixer& m) {
        return n>=64 && m.down.type==Dtype::I8 && m.up.type==Dtype::I8 && hc_i8tc();
    };
#endif
    auto packed_hc = [&](const Mixer& m) {
        if (row_prefill(m)) return true;
        return fast && n > 32 && hc_bf16_eligible(m) && m.norm.raw &&
            ((m.norm.type == Dtype::F32 && !(uintptr_t(m.norm.raw)&15u)) ||
             (m.norm.type == Dtype::Bf16 && !(uintptr_t(m.norm.raw)&7u))) &&
            (!m.inject.raw || (m.inject.rows == 4 && m.inject.cols == H4 && packed_bf16(m.inject))) &&
            !((uintptr_t(s.hyper)|uintptr_t(s.low)|uintptr_t(s.normalized)|uintptr_t(s.mix)|
               uintptr_t(s.x)|uintptr_t(s.block)|uintptr_t(s.shared))&15u);
    };
#endif
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    const bool fast_decode = fast && n <= 32 && decode_fast();
    // Serial reference and scaled trace consumers retain FP32 storage.
    const HcStorage hyper{s.hyper,fast && b.aux_stream_ && hyper_bf16_enabled()};
#else
    const HcStorage hyper{s.hyper};
#endif
#ifdef __CUDACC__
    [[maybe_unused]] auto row_hc = [](const Mixer& m) {
        return m.down.raw && m.up.raw && (m.down.type==Dtype::I8 || m.up.type==Dtype::I8);
    };
    auto decode_hc = [&](const Mixer& m) {
        const unsigned stride = m.inject.raw ? hc_rank+4 : hc_rank;
        const uint64_t bytes = uint64_t(n)*hc_splits*stride*sizeof(float);
#if !HDLAB_FAST_FMAD || !defined(HDLAB_QWEN38_FIXED_TILES)
        if (row_hc(m)) return false;
#endif
        return fast && n <= 32 && H4 == 32*hc_rank && m.down.raw && m.up.raw &&
            m.down.rows == hc_rank && m.down.cols == H4 && (packed_bf16(m.down) || m.down.type==Dtype::I8) &&
            m.up.rows == H4 && m.up.cols == hc_rank && (packed_bf16(m.up) || m.up.type==Dtype::I8) &&
            (!m.inject.raw || (m.inject.rows == 4 && m.inject.cols == H4 && packed_bf16(m.inject))) &&
            s.work.data && s.work.bytes >= bytes;
    };
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    // The preceding inject must choose the same format as the next mixer,
    // including when a tensor or workspace forces the FP32 fallback.
    auto packed_decode = [&](const Mixer& m) {
        return (row_hc(m) || (n > 16 && hc_down_n32_fast()) ||
                (n >= 2 && n <= 16 && hc_packed_n16_fast()) ||
                (n == 1 && hc_down_n1_fast())) && decode_hc(m) &&
            !((uintptr_t(s.normalized)|uintptr_t(s.work.data)|uintptr_t(s.low)|uintptr_t(s.inject))&15u);
    };
#endif
#endif
    auto inject_next = [&](Inject op,const Mixer* next,bool& ready) {
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
#if HDLAB_FAST_FMAD
        if (next && packed_decode(*next)) {
            ready = false;
            if (next->down.type==Dtype::I8) {
                if ((uintptr_t(op.hyper.data)|uintptr_t(op.block)|uintptr_t(op.shared))&15u)
                    hc_norm_small_kernel<Inject,true,true><<<dim3(4,n),640,0,st>>>(op,s.normalized,next->norm);
                else
                    hc_norm_inject_decode_kernel<false,true,false,true><<<dim3(4,n),640,0,st>>>(op,s.normalized,next->norm);
            }
            else if ((uintptr_t(op.hyper.data)|uintptr_t(op.block)|uintptr_t(op.shared))&15u)
                hc_norm_small_kernel<Inject,true><<<dim3(4,n),512,0,st>>>(op,s.normalized,next->norm);
            else if (n == 1 ? hc_plugin_v1() : hc_warpnorm_batch())
                hc_norm_inject_decode_kernel<false,true,true><<<dim3(4,n),640,0,st>>>(op,s.normalized,next->norm);
            else
                hc_norm_inject_decode_kernel<false,true><<<dim3(4,n),640,0,st>>>(op,s.normalized,next->norm);
            return cudaGetLastError() == cudaSuccess;
        }
#endif
        if (next && next->inject.raw && packed_hc(*next)) {
#if HDLAB_FAST_FMAD
            if (int_tc(*next))
                hc_norm_inject_prefill_kernel<true,true,true,true,true,false,false,true><<<n,256,0,st>>>(
                    op,s.normalized,next->norm,next->inject.raw,s.inject);
            else
#endif
            launch_hc_packed<true,true>(st,n,op,s.normalized,next->norm,next->inject.raw,
                                        s.inject,hc_prefill_fast());
            ready = true;
            return cudaGetLastError() == cudaSuccess;
        }
#endif
        return run_inject(stream_,n,op,s.normalized,next ? next->norm : Tensor{},next != nullptr,
                          next ? next->inject : Tensor{},s.inject,&ready);
    };
    struct MlpPack {
        const uint8_t* router{};
        void* input{};
        bool bf16{};
        const float* partial{};
    };
    auto mix = [&](const Mixer& m,const Tensor& norm,auto measure,bool normalized = false,
                   bool inject_ready = false,[[maybe_unused]] MlpPack* mlp = nullptr,
                   [[maybe_unused]] const void** attn_pack = nullptr) {
#ifdef __CUDACC__
        const unsigned stride = m.inject.raw ? hc_rank+4 : hc_rank;
        if (decode_hc(m)) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            const bool bf16_norm = packed_decode(m);
#endif
            if (!normalized && !measure(&ProfAccum::hc_n,[&] {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (m.down.type==Dtype::I8)
                    hc_norm_small_kernel<HcInput,true,true><<<dim3(4,n),640,0,st>>>(HcInput{hyper,H4},s.normalized,m.norm);
                else if (bf16_norm)
                    hc_norm_small_kernel<HcInput,true><<<dim3(4,n),512,0,st>>>(HcInput{hyper,H4},s.normalized,m.norm);
                else
#endif
                    hc_norm_small_kernel<<<dim3(4,n),512,0,st>>>(HcInput{hyper,H4},s.normalized,m.norm);
                return cudaGetLastError() == cudaSuccess;
            })) return false;
            if (!measure(&ProfAccum::hc_e,[&] {
                auto* part = static_cast<float*>(s.work.data);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (n==1 && m.down.type==Dtype::I8) {
                    hc_down_gemv_n1_i8_kernel<<<stride,640,0,st>>>(m.down.raw,m.inject.raw,s.normalized,s.low,s.inject);
                    return cudaGetLastError()==cudaSuccess;
                }
                if (n>1 && row_hc(m)) {
                    auto launch=[&]<unsigned Splits,bool W8>() {
                        hc_down_64x32_bf16_kernel<Splits,4,W8><<<dim3(m.inject.raw ? 6 : 5,Splits),128,0,st>>>(
                            reinterpret_cast<const __nv_bfloat16*>(m.down.raw),
                            reinterpret_cast<const __nv_bfloat16*>(m.inject.raw),s.normalized,part,n);
                        if (cudaGetLastError()!=cudaSuccess) return false;
                        hc_down_finish_vec_i8_kernel<Splits><<<n,384,0,st>>>(
                            part,s.low,m.inject.raw ? s.inject : nullptr,n,
                            W8 ? reinterpret_cast<const float*>(m.down.raw+H4*hc_rank) : nullptr,
                            s.normalized+n*(3*H4/4),m.up.type==Dtype::I8);
                        return cudaGetLastError()==cudaSuccess;
                    };
                    const bool full=s.work.bytes>=uint64_t(n)*20*stride*sizeof(float);
                    if(m.down.type==Dtype::I8)
                        return full ? launch.template operator()<20,true>() : launch.template operator()<16,true>();
                    return full ? launch.template operator()<20,false>() : launch.template operator()<16,false>();
                }
                if (bf16_norm && n == 1) {
                    hc_down_gemv_n1_kernel<<<stride,640,0,st>>>(m.down.raw,m.inject.raw,s.normalized,s.low,s.inject);
                    return cudaGetLastError() == cudaSuccess;
                }
                if (bf16_norm) {
                    const auto launch = s.work.bytes >= uint64_t(n)*20*stride*sizeof(float)
                        ? launch_hc_down_n32<20> : launch_hc_down_n32<16>;
                    return launch(st,n,m.down.raw,m.inject.raw,s.normalized,part,s.low,s.inject);
                }
#endif
                const dim3 grid(hc_tiles,hc_splits);
                if (n <= 16)
                    hc_down_inject_act<16><<<grid,128,0,st>>>(
                        m.down.raw,m.inject.raw,s.normalized,part,n);
                else
                    hc_down_inject_act<32><<<grid,256,0,st>>>(
                        m.down.raw,m.inject.raw,s.normalized,part,n);
                if (cudaGetLastError() != cudaSuccess) return false;
                const unsigned threads = n == 1 && tiny_decode_fast() ? 16 : 64;
                hc_down_finish<<<ceil_div(n*stride,threads),threads,0,st>>>(part,s.low,s.inject,n,stride);
                return cudaGetLastError() == cudaSuccess;
            })) return false;
            return measure(&ProfAccum::hc_m,[&] {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (fast_decode && mlp && mlp->router && !norm.raw) {
                    if (auto* packed = decode_pack(st,s,n,m.up.raw,mlp->router,bf16_norm,m.up.type==Dtype::I8)) {
                        mlp->input = packed;
                        mlp->bf16 = false; // Both decode gate paths consume the FP32 s.x.
                        mlp->partial = reinterpret_cast<const float*>(packed+n*hidden);
                        return cudaGetLastError() == cudaSuccess;
                    }
                }
#endif
                const bool aligned_low = !(uintptr_t(s.low)&15u);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (m.up.type==Dtype::I8) {
                    if (n==1) hc_up_mix_gemv_n1_i8_kernel<<<hidden/8,128,0,st>>>(m.up.raw,s.low,s.normalized,s.x);
                    else if (n<=16) hc_up_mix<16,true,true><<<hidden/8,128,0,st>>>(m.up.raw,s.low,s.normalized,s.x,n);
                    else hc_up_mix<32,true,true><<<hidden/8,256,0,st>>>(m.up.raw,s.low,s.normalized,s.x,n);
                } else
#endif
                if (n == 1 && aligned_low) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                    if (bf16_norm)
                        hc_up_mix_gemv_n1_bf16_kernel<<<hidden/4,128,0,st>>>(m.up.raw,s.low,s.normalized,s.x);
                    else
#endif
                        hc_up_mix_gemv_n1_kernel<<<hidden/4,128,0,st>>>(m.up.raw,s.low,s.normalized,s.x);
                } else if (n > 16) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                    if (bf16_norm)
                        hc_up_mix<32,true><<<hidden/8,256,0,st>>>(m.up.raw,s.low,s.normalized,s.x,n);
                    else
#endif
                        hc_up_mix<32><<<hidden/8,256,0,st>>>(m.up.raw,s.low,s.normalized,s.x,n);
                } else {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                    if (bf16_norm)
                        hc_up_mix<16,true><<<hidden/8,128,0,st>>>(m.up.raw,s.low,s.normalized,s.x,n);
                    else
#endif
                        hc_up_mix<16><<<hidden/8,128,0,st>>>(m.up.raw,s.low,s.normalized,s.x,n);
                }
                if (cudaGetLastError() != cudaSuccess) return false;
                if (!norm.raw) return true;
                hc_norm_small_kernel<<<dim3(1,n),512,0,st>>>(HcInput{s.x,hidden},s.x,norm);
                return cudaGetLastError() == cudaSuccess;
            });
        }
#ifdef HDLAB_QWEN38_FIXED_TILES
        if (packed_hc(m) && (!normalized || inject_ready)) {
            // Embedding, PLE and taps have no preceding fused inject. Produce
            // the same packed format directly from hyper in that case.
            if (!normalized && !measure(&ProfAccum::hc_n,[&] {
                const Inject input{hyper,nullptr,nullptr};
#if HDLAB_FAST_FMAD
                if (int_tc(m)) {
                    if (hc_prefill_fast() && hc_prefill_320(input,s.normalized,m.norm) &&
                        !(uintptr_t(m.inject.raw)&15u)) {
                        if (m.inject.raw)
                            hc_norm_inject_prefill_320_kernel<true,false,false,true><<<n,320,0,st>>>(
                                input,s.normalized,m.norm,m.inject.raw,s.inject);
                        else
                            hc_norm_inject_prefill_320_kernel<false,false,false,true><<<n,320,0,st>>>(
                                input,s.normalized,m.norm,nullptr,nullptr);
                    } else if (m.inject.raw)
                        hc_norm_inject_prefill_kernel<true,true,true,false,true,false,false,true><<<n,256,0,st>>>(
                            input,s.normalized,m.norm,m.inject.raw,s.inject);
                    else
                        hc_norm_inject_prefill_kernel<false,true,true,false,true,false,false,true><<<n,256,0,st>>>(
                            input,s.normalized,m.norm,nullptr,nullptr);
                } else
#endif
                if (m.inject.raw)
                    launch_hc_packed<true,false>(st,n,input,s.normalized,m.norm,
                        m.inject.raw,s.inject,hc_prefill_fast());
                else
                    launch_hc_packed<false,false>(st,n,input,s.normalized,m.norm,
                        nullptr,nullptr,hc_prefill_fast());
                return cudaGetLastError() == cudaSuccess;
            })) return false;
#if HDLAB_FAST_FMAD
            if (row_prefill(m)) {
                const bool tc=int_tc(m);
                auto launch = [&]<bool Up,bool I8,bool W8>(uint16_t* dst,const uint16_t* router) {
                    const void* input=Up ? s.mix : (I8 ? s.normalized+uint64_t(n)*H4/2 : s.normalized);
                    constexpr unsigned channels=I8 ? 64 : 32, tokens=I8 ? (Up ? 64 : 32) : 16;
                    hc_prefill_tiles_i8<Up,I8,W8><<<dim3(Up ? hidden/channels : 1,ceil_div(n,tokens)),
                                                    Up ? 4*channels : hc_rank,0,st>>>(
                        Up ? m.up.raw : m.down.raw,input,s.normalized,s.mix,s.x,n,dst,router,s.low);
                    return cudaGetLastError()==cudaSuccess;
                };
                if (!measure(&ProfAccum::hc_e,[&] {
                    if (tc) {
                        static_assert(hc_rank+1 <= hidden);
                        if (!launch_hc_down_i8(st,n,m.down.raw,s.normalized+uint64_t(n)*H4/2,
                                               reinterpret_cast<int*>(s.low+n))) return false;
                        hc_activate_fast_i8_kernel<<<ceil_div(n,4u),128,0,st>>>(
                            reinterpret_cast<const int*>(s.low+n),reinterpret_cast<const float*>(m.down.raw+H4*hc_rank),
                            s.normalized+uint64_t(n)*H4*3/4,reinterpret_cast<char4*>(s.mix),s.low,n);
                        return cudaGetLastError()==cudaSuccess;
                    }
                    if (m.down.type==Dtype::I8)
                        return launch.template operator()<false,false,true>(nullptr,nullptr);
                    return launch.template operator()<false,false,false>(nullptr,nullptr);
                })) return false;
                return measure(&ProfAccum::hc_m,[&] {
                    uint16_t* dst=nullptr;
                    const uint16_t* router=nullptr;
                    if (!norm.raw && mlp && mlp->router && hc_mix_fuse()) {
                        dst=reinterpret_cast<uint16_t*>(mup::mlp_dst(hc_packed_low(s,n),n));
                        router=reinterpret_cast<const uint16_t*>(mlp->router);
                        mlp->input=dst;
                        mlp->bf16=mlp->bf16 && mlp_bf16_x();
                    } else if (!norm.raw && attn_pack && attn_pack_fuse()) {
                        dst=reinterpret_cast<uint16_t*>(s.block);
                        *attn_pack=dst;
                    }
                    auto up_i8 = [&]<bool Pack,bool Router>() {
                        mup::hc_mup_mix_h4_n128_i8_kernel<true,Pack,Router>
                            <<<dim3(hidden/32,ceil_div(n,128u)),256,0,st>>>(
                                m.up.raw,reinterpret_cast<const uint8_t*>(s.mix),
                                reinterpret_cast<const __nv_bfloat16*>(s.normalized),
                                reinterpret_cast<const __nv_bfloat16*>(router),s.x,
                                reinterpret_cast<uint4*>(dst),s.low,n);
                        return cudaGetLastError()==cudaSuccess;
                    };
                    const bool ok=tc ? (router ? up_i8.template operator()<true,true>() :
                        dst ? up_i8.template operator()<true,false>() : up_i8.template operator()<false,false>()) :
                        m.up.type==Dtype::I8 ? launch.template operator()<true,false,true>(dst,router) :
                        launch.template operator()<true,false,false>(dst,router);
                    return ok && (!norm.raw || run_norm(stream_,n,1,Norm{s.x,s.x,hidden,hidden,norm}));
                });
            }
#endif
            auto* low = reinterpret_cast<float4*>(s.low);
            auto* packed = hc_packed_low(s,n);
            auto* up = reinterpret_cast<uint2*>(s.mix);
#if HDLAB_FAST_FMAD
            const bool use_mup = b.hc_up_tc && hc_mup_fused_h4() && n >= 64 && hidden == 2560 && hc_rank == 320 &&
                        m.up.rows == H4 && m.up.cols == hc_rank && packed_bf16(m.up) &&
                        !((uintptr_t(packed)|uintptr_t(s.normalized)|uintptr_t(s.x))&15u);
            const bool use_router = use_mup && !norm.raw && mlp && mlp->router && hc_mix_fuse();
#endif
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            const bool zero_scale = use_router && prefill_mup_zero_fuse();
#endif
            if (!measure(&ProfAccum::hc_e,[&] {
                if (!run_bf16(st,s.split.sms,n,m.down,s.normalized,s.low)) return false;
                const unsigned vectors = n*(m.down.rows/4);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (zero_scale)
                    hc_activate_fast_kernel<true,true><<<ceil_div(vectors,256u),256,0,st>>>(low,packed,vectors,n);
                else
#endif
                if (b.hc_up_tc)
                    hc_activate_fast_kernel<true><<<ceil_div(vectors,256u),256,0,st>>>(low,packed,vectors);
                else
                    hc_activate_fast_kernel<false><<<ceil_div(vectors,256u),256,0,st>>>(low,nullptr,vectors);
                return cudaGetLastError() == cudaSuccess;
            })) return false;
            return measure(&ProfAccum::hc_m,[&] {
                if (b.hc_up_tc) {
#if HDLAB_FAST_FMAD
                    if (use_mup) {
                        if (use_router) {
                            auto* dst = mup::mlp_dst(packed,n);
                            mlp->bf16 = mlp->bf16 && mlp_bf16_x();
                            mlp->input = dst;
                            auto launch = [&]<bool Float>() {
                                return mup::launch<Float,true,true>(st,n,m.up,packed,s.normalized,
                                    s.x,dst,mlp->router,s.low,mup::mup_n128_fast()
#ifdef HDLAB_QWEN38_FIXED_TILES
                                    ,zero_scale
#endif
                                    );
                            };
                            return mlp->bf16 ? launch.template operator()<false>()
                                             : launch.template operator()<true>();
                        }
                        if (attn_pack && !norm.raw && hc_prefill_fast() && attn_pack_fuse() &&
                            !(uintptr_t(s.block)&15u)) {
                            auto* dst = reinterpret_cast<uint4*>(s.block);
                            *attn_pack = dst;
                            return mup::launch<true,true,false>(st,n,m.up,packed,s.normalized,s.x,dst);
                        }
                        if (!mup::launch<true,false,false>(st,n,m.up,packed,s.normalized,s.x,nullptr))
                            return false;
                        return !norm.raw || run_norm(stream_,n,1,Norm{s.x,s.x,hidden,hidden,norm});
                    }
#endif
                    if (!run_bf16(st,s.split.sms,n,m.up,packed,reinterpret_cast<__nv_bfloat16*>(up))) return false;
#if HDLAB_FAST_FMAD
                    if (!norm.raw && mlp && mlp->router && hc_mix_fuse()) {
                        // The up projection has consumed low. Reuse its space for packed X.
                        static_assert(hidden <= H4);
                        auto* dst = reinterpret_cast<uint4*>(packed);
                        auto* gates = reinterpret_cast<const uint4*>(up);
                        auto* src = reinterpret_cast<const uint4*>(s.normalized);
                        auto* rw = reinterpret_cast<const uint4*>(mlp->router);
                        mlp->bf16 = mlp->bf16 && mlp_bf16_x();
                        if (mlp->bf16)
                            hc_sigmoid_mix_pack_mlp_kernel<false><<<n,hidden/8,0,st>>>(
                                gates,src,rw,dst,nullptr,s.low);
                        else
                            hc_sigmoid_mix_pack_mlp_kernel<true><<<n,hidden/8,0,st>>>(
                                gates,src,rw,dst,reinterpret_cast<float4*>(s.x),s.low);
                        mlp->input = dst;
                        return cudaGetLastError() == cudaSuccess;
                    }
#endif
                    // Previous inject has consumed block. Unlike normalized, block is
                    // outside the attention overlay and stays idle until l.out.
                    uint4* dst = nullptr;
                    if (attn_pack && n >= 64 && !norm.raw && hc_prefill_fast() && attn_pack_fuse()) {
                        dst = reinterpret_cast<uint4*>(s.block);
                        *attn_pack = dst;
                    }
                    launch_hc_mix(st,n,hidden,up,reinterpret_cast<const uint2*>(s.normalized),
                                  reinterpret_cast<float4*>(s.x),hc_prefill_fast(),dst);
                } else {
                    hc_up_mix_prefill_kernel<true><<<dim3(hidden/64u,ceil_div(n,64u)),512,0,st>>>(
                        m.up.raw,s.low,s.normalized,s.x,n,m.up.cols);
                }
                if (cudaGetLastError() != cudaSuccess) return false;
                return !norm.raw || run_norm(stream_,n,1,Norm{s.x,s.x,hidden,hidden,norm});
            });
        }
        const bool fused_up_prefill = fast && n > 32u && hidden == 2560u && m.up.raw &&
            m.up.rows == H4 && m.up.cols == hc_rank && packed_bf16(m.up) &&
            !(uintptr_t(s.low)&15u) && !(uintptr_t(s.normalized)&15u) && !(uintptr_t(s.x)&15u);
#else
        constexpr bool fused_up_prefill = false;
#endif
#else
        constexpr bool fused_up_prefill = false;
#endif
        if (!normalized && !measure(&ProfAccum::hc_n,[&] {
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            if (hyper.bf16) {
                hc_norm_small_kernel<<<dim3(4,n),512,0,st>>>(HcInput{hyper,H4},s.normalized,m.norm);
                return cudaGetLastError() == cudaSuccess;
            }
#endif
            return run_norm(stream_,n,4,Norm{s.hyper,s.normalized,hidden,H4,m.norm});
        })) return false;
        if (!measure(&ProfAccum::hc_e,[&] {
            bool activated = false;
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
            if (fast && n >= 64 && m.down.raw && packed_bf16(m.down) &&
                m.down.rows == hc_rank && m.down.cols == H4 &&
                !((uintptr_t(s.normalized)|uintptr_t(s.low))&15)) {
                if (!run_hc_down<true>(st,n,{m.down,s.normalized,s.low},s.work,s.split.sms)) return false;
                activated = true;
            }
#endif
            if (!activated && !project(s.normalized,{{m.down,s.low}})) return false;
            return (inject_ready || !m.inject.raw || project(s.normalized,{{m.inject,s.inject}})) &&
                (activated || run(stream_,n,m.down.rows,Activate{s.low,nullptr,m.down.rows,.25f})) &&
                (fused_up_prefill || project(s.low,{{m.up,s.mix}}));
        })) return false;
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
        if (fused_up_prefill) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            // Unpacked down and inject have retired. Fused up uses no routed scratch.
            if (attn_pack && overlap_unpack && !unpack_input(0)) return false;
#endif
            return measure(&ProfAccum::hc_m,[&] {
                hc_up_mix_prefill_kernel<false><<<dim3(hidden/64u,ceil_div(n,64u)),512,0,st>>>(
                    m.up.raw,s.low,s.normalized,s.x,n);
                if (cudaGetLastError() != cudaSuccess) return false;
                return !norm.raw || run_norm(stream_,n,1,Norm{s.x,s.x,hidden,hidden,norm});
            });
        }
#endif
        return measure(&ProfAccum::hc_m,[&] {
            return run_mix(stream_,n,Mix{s.normalized,s.mix,s.x},norm,fast);
        });
    };
#ifdef HDLAB_QWEN38_SCALED_TEST
    auto observe = [&](auto member,const float* x) {
        if (in_graph || trace.empty() || proposing) return true;
        if (trace.size() < n || !finish()) return false;
        for (unsigned r = 0; r < n; ++r) {
            auto& dst = trace[r].*member;
            if (!copy(dst,x+r*std::size(dst),sizeof(dst),Copy::Download)) return false;
        }
        return true;
    };
#endif
    auto head = [&] {
        if (!mix(final_,norm_,Untimed{})) return false;
#ifdef HDLAB_QWEN38_SCALED_TEST
        if (!observe(&TraceRow::final_hidden,s.x)) return false;
#endif
        if (!b.sampled) return true;
        float* x = s.x;
        if (b.sampled != n) {
            if (!run(stream_,n,hidden,Gather{s.meta,s.x,s.selected,true})) return false;
            x = s.selected;
        }
        if (!project(x,{{head_,s.logits}},b.sampled)) return false;
#ifdef HDLAB_QWEN38_SCALED_TEST
        if (!in_graph && !trace.empty()) {
            if (!finish()) return false;
            for (unsigned r = 0; r < n; ++r) if (b.rows[r].sample &&
                !copy(trace[r].logits,scores(b.rows[r].input),sizeof(trace[r].logits),Copy::Download))
                return false;
        }
#endif
        return true;
    };
    auto output = [&] {
        return (!b.sampled && !desc_->loader.mtp) || tick(&ProfAccum::head,head);
    };
    if (head_only) return output();
    if (!proposing && !tick(&ProfAccum::emb,[&] {
#ifdef __CUDACC__
        if (!in_graph) begin_forward(st,pinned_io_);
#endif
        return run(stream_,n,H4,Embed{s.meta,embed_.raw,s.images,hyper,H4,embed_.type==Dtype::Bf16});
    })) return false;
#ifdef HDLAB_QWEN38_SCALED_TEST
    if (!observe(&TraceRow::embedding,s.hyper)) return false;
#endif
    bool normalized = false, inject_ready = false;
    for (unsigned i = proposing ? layers : 0; i < layers+desc_->loader.mtp; ++i) {
        auto& l = layers_[i];
#ifdef HDLAB_QWEN38_SCALED_TEST
        auto log = [&](auto member,const float* x) {
            if (in_graph || trace.empty() || i == layers) return true;
            if (!finish()) return false;
            for (unsigned r = 0; r < n; ++r) {
                auto& dst = trace[r].layer[i].*member;
                if (!copy(dst,x+r*std::size(dst),sizeof(dst),Copy::Download)) return false;
            }
            return true;
        };
#endif
        if (i == layers) {
            const auto offset = proposing ? ring_bytes : hidden_offset_;
            if (!proposing && !output()) return false;
            if (!tick(&ProfAccum::emb,[&] {
                return run(stream_,n,hidden,SaveHidden{s.meta,s.x,s.previous,s.saved,offset,proposing}) &&
                    run(stream_,n,hidden,Embed{s.meta,embed_.raw,s.images,s.low,hidden,embed_.type==Dtype::Bf16}) &&
                    run_norm(stream_,n,1,Norm{s.low,s.low,hidden,hidden,norm_e_}) &&
                    run_norm(stream_,n,1,Norm{s.previous,s.previous,hidden,hidden,norm_h_}) &&
                    project(s.low,{{mtp_e_,s.x}}) && project(s.previous,{{mtp_h_,s.block}}) &&
                    run(stream_,n,H4,MergeInput{hyper,s.x,s.block});
            })) return false;
        }
        if (i == ple_layer) {
            if (!tick(&ProfAccum::ple_w,[&] {
                if (!in_graph && !wait(owner)) return false;
                if (b.compact) {
                    // Compact rows require a distinct, unpermuted source.
                    if (ple == s.ple) return false;
                    if (!tick(&ProfAccum::ple_gather,[&] {
                        return run(stream_,n,hidden,Gather{s.meta,ple,s.ple,false});
                    })) return false;
                    ple = s.ple;
                }
                return true;
            })) return false;
            if (!tick(&ProfAccum::ple_p,[&] {
                return project(ple,{{ple_key_,s.ple_key},{ple_value_,s.ple_val}});
            })) return false;
            if (!tick(&ProfAccum::ple_g,[&] {
                return run_ple(stream_,n,b.seqs,Ple{s.meta,s.ple_key,s.ple_val,hyper,
                    ple_nk_,ple_nq_,ple_nc_,ple_conv_,ple_offset_,s.companion},s.mix,s.normalized,!verify && !proposing);
            })) return false;
#ifdef HDLAB_QWEN38_SCALED_TEST
            if (!observe(&TraceRow::ple,s.hyper)) return false;
#endif
        }
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
        const unsigned mask = adapter_mask && i < layers ? adapter_mask[i] : 0;
        const bool qsa_in_lora = mask & ((1u << lora::Output)-1);
        const bool qsa_out_lora = mask & (1u << lora::Output);
        const bool gdn_in_lora = mask & ((1u << lora::Out)-(1u << lora::QKV));
        const bool gdn_out_lora = mask & (1u << lora::Out);
        const bool shared_lora = mask >> lora::Gate;
        auto adapt = [&](lora::Module m,const float* x,float* y) {
            return !(mask & (1u << m)) || lora::apply(st,s.adapters,n,i,m,x,y);
        };
#else
        [[maybe_unused]] constexpr bool qsa_out_lora=false,gdn_in_lora=false,gdn_out_lora=false,shared_lora=false;
#endif
        const void* packed_x = nullptr;
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        // Packed HC leaves routed scratch free for input unpacking.
        attention_layer = i;
        if (overlap_unpack && packed_hc(l.attn) && (!normalized || inject_ready) &&
            !unpack_input(0)) return false;
#endif
        if (!mix(l.attn,l.input_norm,tick,normalized,inject_ready,nullptr,&packed_x)) return false;
        if (tap_mode_ == TapMode::Attention) {
            for (size_t j = 0; j < b.tap.tap_layers.size(); ++j) {
                if (b.tap.tap_layers[j]+1 != i) continue;
                auto* plane = desc_->dspark ? s.capture+uint64_t(j)*n*hidden : s.capture;
                if (!run(stream_,n,hidden,Capture{s.x,plane})) return false;
                if (!desc_->dspark && !copy(b.tap.activations+j*b.tap.tap_stride,plane,
                                           2ULL*hidden*n,Copy::Download)) return false;
            }
        }
#ifdef HDLAB_QWEN38_SCALED_TEST
        if (!log(&TraceLayer::input,s.x)) return false;
#endif
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        const bool pack_output = dense_bf16 && hc_prefill_fast() && l.mlp.inject.raw && packed_hc(l.mlp);
        bool packed_block = false;
#endif
        if (i < layers && i%4 != 3) {
            const unsigned g = i-i/4;
            const Gdn v = verify ? s.journal.layer(g,s.verifying) : s.ordinary;
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            fitq10::SegTab packed_in, packed_out;
            const bool can_pack_out = !gdn_out_lora && pack_output && packed_group(packed_out,s.recur,{{l.out,s.block}});
            const uint64_t conv_bytes_needed = uint64_t(n)*channels*sizeof(uint16_t) +
                uint64_t(gdn_heads)*ceil_div(n,32u)*wy_chunk_bytes;
            bool packed_gdn = false;
            if (!gdn_in_lora && !gdn_out_lora && dense_bf16 && gdn_bf16_conv_fast() && gdn_rht_fast() && b.seqs == 1 &&
                n <= context && ceil_div(n,32u) <= 65535u && !(channels%512) &&
                s.work.bytes >= conv_bytes_needed && !((uintptr_t(s.work.data)|uintptr_t(v.qkv)|
                uintptr_t(s.recur)|uintptr_t(s.z))&15u) && state_dim == 128 && gdn_heads == 48 &&
                G == 6144 && !l.out.raw && l.out.matrix.layout.columns == G &&
                (l.out.matrix.rot_in == 2048 || l.out.matrix.rot_in == 128) &&
                std::none_of(b.rows.begin(),b.rows.begin()+n,[](const BatchRow& r) { return r.shadow || r.branches; }) &&
                packed_group(packed_in,s.x,{{l.qkv,v.qkv},{l.z,s.z}})) {
                fitq10::SegTab output;
                if (output.append(l.out.matrix.group(uintptr_t(s.recur),0,0),
                                  fitq10::Segment{l.out.matrix,matrix(s.block,n,l.out.rows)}) == DispatchStatus::Ok) {
                    auto plan = fitq10::sm80::prequant_plan(output,s.work,{options_.mode,1});
                    packed_gdn = plan.ok && plan.x.stride == G;
                }
            }
#endif
            // All four projections share one dispatch, so gdn_e stays zero.
            if (!tick(&ProfAccum::gdn_f,[&] {
#ifdef __CUDACC__
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                // FITQ owns s.work. Borrow only the
                // idle recurrent output plane, bounded by ordinary.qkv. Packed
                // X lives in s.block, outside the entire attention overlay.
                static const bool overlap_ab = [] {
                    const char* value = std::getenv("HDLAB_GDN_AB_OVERLAP");
                    return !value || *value != '0';
                }();
                const auto ab_work = (uintptr_t(s.recur)+255u)&~uintptr_t(255);
                if (overlap_ab && fast && !verify && !proposing && n >= 128 && b.aux_stream_ &&
                    !l.qkv.raw && !l.z.raw && l.a.raw && l.b.raw &&
                    bf16_eligible(l.a) && bf16_eligible(l.b) && l.a.cols == hidden && l.b.cols == hidden &&
                    !((uintptr_t(s.x)|uintptr_t(v.a)|uintptr_t(v.b))&15) &&
                    ab_work+(packed_x ? 0 : 2ull*n*hidden) <= uintptr_t(v.qkv)) {
                    if (cudaEventRecord(b.ev_moe_fork_,st) != cudaSuccess ||
                        cudaStreamWaitEvent(b.aux_stream_,b.ev_moe_fork_,0) != cudaSuccess) return false;
                    const bool ok = run_bf16_ab(b.aux_stream_,s.split.sms,n,l.a,l.b,s.x,v.a,v.b,
                                                reinterpret_cast<void*>(ab_work),uintptr_t(v.qkv)-ab_work,packed_x) &&
                        (packed_gdn ? project_packed(s.x,packed_in) : project(s.x,{{l.qkv,v.qkv},{l.z,s.z}}));
                    // Close the capture branch even if either projection failed.
                    return cudaEventRecord(b.ev_moe_join_,b.aux_stream_) == cudaSuccess &&
                           cudaStreamWaitEvent(st,b.ev_moe_join_,0) == cudaSuccess && ok;
                }
                if (packed_gdn) {
                    if (!project_packed(s.x,packed_in)) return false;
                    if (bf16_eligible(l.a) && bf16_eligible(l.b) &&
                        l.a.cols == hidden && l.b.cols == hidden &&
                        !((uintptr_t(s.x)|uintptr_t(v.a)|uintptr_t(v.b))&15) && !(uintptr_t(s.work.data)&255) &&
                        (packed_x || 2ull*n*hidden <= s.work.bytes))
                        return run_bf16_ab(st,s.split.sms,n,l.a,l.b,s.x,v.a,v.b,s.work.data,s.work.bytes,packed_x);
                    return project(s.x,{{l.a,v.a},{l.b,v.b}});
                }
#endif
                // QKV/Z retire routed scratch before a and b share its packed input.
                if (fast && n >= 64 && bf16_eligible(l.a) && bf16_eligible(l.b) &&
                    l.a.cols == hidden && l.b.cols == hidden &&
                    !((uintptr_t(s.x)|uintptr_t(v.a)|uintptr_t(v.b))&15) && !(uintptr_t(s.work.data)&255) &&
                    (packed_x || 2ull*n*hidden <= s.work.bytes)) {
                    return project(s.x,{{l.qkv,v.qkv},{l.z,s.z}}) &&
                        run_bf16_ab(st,s.split.sms,n,l.a,l.b,s.x,v.a,v.b,s.work.data,s.work.bytes,packed_x);
                }
                if (fast && n >= 64 && !(n%32) && n/32 >= s.split.sms &&
                    l.a.raw && l.b.raw && packed_bf16(l.a) && packed_bf16(l.b) &&
                    l.a.rows == 48 && l.b.rows == 48 && l.a.cols == 2560 && l.b.cols == 2560 &&
                    !((uintptr_t(s.x)|uintptr_t(v.a)|uintptr_t(v.b))&15)) {
                    if (!project(s.x,{{l.qkv,v.qkv},{l.z,s.z}})) return false;
                    exact_prefill_full_kernel<48,32,true><<<dim3(1,n/32),192,0,st>>>(
                        l.a.raw,l.b.raw,nullptr,s.x,v.a,v.b);
                    return cudaGetLastError() == cudaSuccess;
                }
#endif
                return project(s.x,{{l.qkv,v.qkv},{l.z,s.z},{l.a,v.a},{l.b,v.b}});
            })) return false;
#ifdef __CUDACC__
            // Resolve the consumer before choosing the recurrent output format.
#ifdef HDLAB_QWEN38_FIXED_TILES
            if (gdn_in_lora && !lora::apply_group(st,s.adapters,n,i,mask,s.x,
                {{lora::QKV,v.qkv},{lora::Z,s.z},{lora::A,v.a},{lora::B,v.b}})) return false;
#endif
            const bool fuse_gdn_no = options_.mode == fitq10::Mode::Fast && !l.out.raw && state_dim == 128 &&
                gdn_heads == 48 && G == 6144 && l.out.matrix.layout.columns == G &&
                ((!gdn_out_lora && l.out.matrix.rot_in == 2048u)
#if HDLAB_FAST_FMAD
                 || (l.out.matrix.rot_in == 128u && gdn_rht_fast())
#endif
                ) &&
                !(uintptr_t(s.recur) & 15u) && !(uintptr_t(s.z) & 15u)
#ifdef HDLAB_QWEN38_SCALED_TEST
                && trace.empty()
#endif
                ;
            fitq10::SegTab table;
            fitq10::LaunchOptions opt{options_.mode,1};
            fitq10::sm80::PrequantPlan pq{};
            if (fuse_gdn_no) {
                const auto group = l.out.matrix.group(uintptr_t(s.recur),0,0);
                if (table.append(group,fitq10::Segment{l.out.matrix,matrix(s.block,n,l.out.rows)})
                        == DispatchStatus::Ok) {
                    if (n <= 16) opt.splits = fitq10::sm80::decode_splits(table,s.split.sms,s.work.bytes);
                    pq = fitq10::sm80::prequant_plan(table,s.work,opt);
                }
            }
#if HDLAB_FAST_FMAD
#ifdef HDLAB_QWEN38_FIXED_TILES
            if (can_pack_out && pq.ok && pq.splits == 1 && pq.x.stride == G) {
                table = packed_out;
                packed_block = true;
            }
#endif
            bool compact_recur = false;
            bool bf16_conv = false;
#endif
            uint64_t scan_offset = 0;
#endif
            if (!tick(&ProfAccum::gdn_c,[&] {
                const Convolve conv{s.meta,v.qkv,l.conv,conv_offset_[i],s.companion,g};
#ifdef __CUDACC__
#if HDLAB_FAST_FMAD
                if (fast && state_dim == 128 && n <= 32 && n == b.seqs && gdn_decode_fuse() &&
                    std::none_of(b.rows.begin(),b.rows.begin()+n,
                        [](const BatchRow& row) { return row.shadow || row.branches; }))
                    return run_conv_prep_decode(st,n,conv,Decay{v,l.decay,l.bias});
#endif
                if (fast && state_dim == 128 && b.seqs == 1 && n <= 32) {
                    // Each channel visits chain ancestors in order. Live::add
                    // bounds every shadow row by the companion capacity.
                    const bool any_branches = std::any_of(b.rows.begin(),b.rows.begin()+n,
                        [](const BatchRow& row) { return row.branches != nullptr; });
                    if (!any_branches) return run_prep<true>(st,n,conv,Decay{v,l.decay,l.bias});
                }
#endif
                const bool any_shadow = std::any_of(b.rows.begin(),b.rows.begin()+n,
                                                    [](const BatchRow& row) { return row.shadow != nullptr; });
#if defined(__CUDACC__) && HDLAB_FAST_FMAD
                if (fast && decode_fast() && n <= 32 && n == b.seqs && !any_shadow && state_dim == 128) {
                    conv_decode<<<dim3(ceil_div(channels,128u),n),128,0,st>>>(conv);
                    return cudaGetLastError() == cudaSuccess &&
                        run_prep<false>(st,n,conv,Decay{v,l.decay,l.bias});
                }
#endif
#if defined(__CUDACC__) && HDLAB_FAST_FMAD
                // Packed QKV is valid only for the vector convolution and WY pair.
                if (fast && gdn_bf16_conv_fast() && !verify && !proposing && !any_shadow &&
                    state_dim == 128 && !(channels%512) && b.seqs == 1 && n >= 64 &&
                    n <= context && ceil_div(n,32u) <= 65535u && s.work.data &&
                    !((uintptr_t(v.qkv)|uintptr_t(s.work.data))&15u)) {
                    uint64_t prefix;
                    if (align_up(uint64_t(n)*channels*sizeof(uint16_t),16,prefix) &&
                        s.work.bytes >= prefix+uint64_t(gdn_heads)*ceil_div(n,32u)*wy_chunk_bytes) {
                        bf16_conv = true;
                        scan_offset = prefix;
#ifdef HDLAB_QWEN38_FIXED_TILES
                        if (packed_gdn)
                            return run_conv_norm_bf16(st,n,conv,Decay{v,l.decay,l.bias},static_cast<float*>(s.work.data),true);
#endif
                        return run_conv_norm_bf16(st,n,conv,Decay{v,l.decay,l.bias},
                                                  static_cast<float*>(s.work.data));
                    }
                }
#endif
                if (!verify && !proposing && !any_shadow && n > b.seqs && s.work.data &&
                    s.work.bytes >= uint64_t(n)*channels*sizeof(float)) {
                    auto* result = static_cast<float*>(s.work.data);
#ifdef __CUDACC__
                    // Reserve a prefix only if the same WY scan still fits.
                    // The raw projection stays intact for ring publication.
                    const uint64_t prefix = uint64_t(n)*channels*sizeof(float);
                    if (fast && state_dim == 128 && b.seqs == 1 && n >= 64 &&
                        s.work.bytes-prefix >= uint64_t(gdn_heads)*ceil_div(n,32)*wy_chunk_bytes) {
                        scan_offset = prefix;
                        return run_conv_norm(st,n,conv,Decay{v,l.decay,l.bias},result);
                    }
                    if (!run_conv_rows(st,n,b.seqs,conv,result)) return false;
                    if (fast && state_dim == 128)
                        return run_prep<false,true>(st,n,conv,Decay{v,l.decay,l.bias},result);
#else
                    if (!run(stream_,n,channels,ConvRows{conv,result})) return false;
#endif
                    if (!run(stream_,n,channels,ConvPublish{s.meta,v.qkv,result,conv.offset})) return false;
                } else if (!run(stream_,b.seqs,channels,conv)) return false;
#ifdef __CUDACC__
                if (fast && state_dim == 128) return run_prep<false>(st,n,conv,Decay{v,l.decay,l.bias});
#endif
                return run_norm(stream_,n,key_heads,Norm{v.qkv,v.qkv,state_dim,channels,{},nullptr,1/std::sqrt(float(state_dim))}) &&
                    run_norm(stream_,n,key_heads,Norm{v.qkv+D,v.qkv+D,state_dim,channels,{},nullptr,1.f}) &&
                    run(stream_,n,gdn_heads,Decay{v,l.decay,l.bias});
            })) return false;
#ifdef __CUDACC__
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            // Keep the convolution prefix and every possible WY slot live.
            if (overlap_unpack && !start_unpack(s.recur,{{l.out,s.block}},scan_offset+
                uint64_t(gdn_heads)*(ceil_div(n,32u)+b.seqs-1)*wy_chunk_bytes)) return false;
#endif
            if (!tick(&ProfAccum::gdn_s,[&] {
                const auto* qkv = scan_offset ? static_cast<float*>(s.work.data) : v.qkv;
                DeviceGdn scan{nullptr,s.recur,qkv,qkv+D,qkv+2*D,v.a,v.b,n};
#if HDLAB_FAST_FMAD
                if (bf16_conv) {
                    const auto* qkv_u16 = static_cast<const uint16_t*>(s.work.data);
                    scan.q = reinterpret_cast<const float*>(qkv_u16);
                    scan.k = reinterpret_cast<const float*>(qkv_u16+D);
                    scan.v = reinterpret_cast<const float*>(qkv_u16+2*D);
                }
#endif
                scan.batch = s.meta;
                scan.bf16_state = desc_->bf16_state;
                scan.fast = fast;
                scan.layer = g;
                scan.tree = s.tree;
                scan.verify_kind = verify ? VerifyKind::Chain : VerifyKind::None;
                scan.sequences = b.seqs;
                if (!verify) {
                    scan.work = scan_offset ? static_cast<uint8_t*>(s.work.data)+scan_offset : s.work.data;
                    scan.work_bytes = s.work.bytes-scan_offset;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                    if (pending_weights) scan.work_bytes = unpack_offset-scan_offset;
#endif
#if HDLAB_FAST_FMAD
                    if (!gdn_out_lora && fast && !proposing && pq.ok && pq.x.stride == G && l.gdn_norm.cols == 128)
                        return launch_gdn(scan,st,false,&compact_recur,bf16_conv) == cudaSuccess;
                    if (bf16_conv) return launch_gdn(scan,st,false,nullptr,true) == cudaSuccess;
#endif
                    if (launch_gdn(scan,st) != cudaSuccess) return false;
                } else for (unsigned seq = 0; seq < b.seqs; ++seq) {
                    scan.sequence_base = seq;
                    scan.sequences = 1;
                    scan.verify_kind = b.rows[b.rows[seq].start].branches ? VerifyKind::Tree : VerifyKind::Chain;
                    if (launch_gdn(scan,st) != cudaSuccess) return false;
                }
                return true;
            })) return false;
#else
            for (unsigned seq = 0; seq < b.seqs; ++seq) if (!scan_host(s,v,g,seq,desc_->bf16_state)) return false;
#endif
            if (!tick(&ProfAccum::gdn_no,[&] {
#ifdef __CUDACC__
                if (pq.ok && pq.x.stride == G) {
#if HDLAB_FAST_FMAD
                    if (gdn_rht_fast()) {
                        auto launch = [&]<bool Decode,bool SharedGain = false,bool Compact = false>() {
                            constexpr unsigned threads = Decode ? 768 : 384;
                            if (l.out.matrix.rot_in == 128u) {
#ifdef HDLAB_QWEN38_FIXED_TILES
                                if constexpr (!Decode) {
                                    if (packed_gdn) {
                                        gdn_norm_rht128_fast_kernel<false,SharedGain,Compact,true><<<n,384,0,st>>>(
                                            s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                                        return;
                                    }
                                }
                                if constexpr (!Compact) {
                                    if (gdn_out_lora) {
                                        gdn_norm_rht128_fast_kernel<Decode,false,false,false,true><<<n,threads,0,st>>>(
                                            s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                                        return;
                                    }
                                }
#endif
                                gdn_norm_rht128_fast_kernel<Decode,SharedGain,Compact><<<n,threads,0,st>>>(
                                    s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                                return;
                            }
#ifdef HDLAB_QWEN38_FIXED_TILES
                            if constexpr (!Decode) {
                                if (packed_gdn) {
                                    gdn_norm_rht2048_fast_kernel<false,SharedGain,Compact,true><<<n,384,0,st>>>(
                                        s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                                    return;
                                }
                            }
#endif
                            gdn_norm_rht2048_fast_kernel<Decode,SharedGain,Compact><<<n,Decode ? 768 : 384,0,st>>>(
                                s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                        };
                        if (compact_recur) launch.template operator()<false,true,true>();
                        else if (n <= 32 && decode_fast() && l.gdn_norm.cols == 128)
                            launch.template operator()<true,true>();
                        else if (n <= 32) launch.template operator()<true>();
                        else if (l.gdn_norm.cols == 128) launch.template operator()<false,true>();
                        else launch.template operator()<false>();
                    } else if (compact_recur)
                        gdn_norm_rht2048_kernel<false,true,true><<<n,384,0,st>>>(
                            s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                    else if (n <= 32 && decode_fast() && l.gdn_norm.cols == 128)
                        gdn_norm_rht2048_kernel<true,true><<<n,768,0,st>>>(
                            s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                    else
#endif
                    if (n <= 32)
                        gdn_norm_rht2048_kernel<true><<<n,768,0,st>>>(
                            s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                    else if (l.gdn_norm.cols == 128)
                        gdn_norm_rht2048_kernel<false,true><<<n,384,0,st>>>(
                            s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                    else
                        gdn_norm_rht2048_kernel<false><<<n,384,0,st>>>(
                            s.recur,s.z,l.gdn_norm,l.out.matrix,pq.x,pq.split_cnt,pq.num_cnt);
                    if (cudaGetLastError() != cudaSuccess) return false;
                    opt.splits = pq.splits;
                    opt.prequantized = true;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                    return dense_mma(matrix(s.recur,n,G),table,s.work,opt) == DispatchStatus::Ok;
#else
                    return fitq10::integer_mma(matrix(s.recur,n,G),table,s.work,opt)
                           == DispatchStatus::Ok;
#endif
                }
#endif
                return run_norm(stream_,n,gdn_heads,Norm{s.recur,s.recur,state_dim,G,l.gdn_norm,s.z}) &&
                    project(s.recur,{{l.out,s.block}});
            })) return false;
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
            if (gdn_out_lora && !adapt(lora::Out,s.recur,s.block)) return false;
#endif
#ifdef HDLAB_QWEN38_SCALED_TEST
            if (!log(&TraceLayer::qkv,v.qkv) || !log(&TraceLayer::decay,v.a) ||
                !log(&TraceLayer::beta,v.b) || !log(&TraceLayer::recurrent,s.recur)) return false;
#endif
        } else {
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            fitq10::SegTab packed_q;
            const bool packed_qsa = !(mask & (1u << lora::Query)) && dense_bf16 && fitq10::qsa_norm_rope_fuse() &&
                can_use_qsa_warp({s.meta,s.qg,s.q,s.gate,s.k,s.index},l.q_norm,l.k_norm,l.iq_norm) &&
                n <= 65535 && l.q.rows == 2*Q && packed_group(packed_q,s.x,{{l.q,s.qg}});
#endif
            if (!tick(&ProfAccum::qsa_f,[&] {
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (packed_qsa)
                    return project_packed(s.x,packed_q) &&
                           project(s.x,{{l.k,s.k},{l.v,s.v},{l.index,s.index}},n,{},packed_x);
#endif
                return project(s.x,{{l.q,s.qg},{l.k,s.k},{l.v,s.v},{l.index,s.index}},n,{},packed_x);
            })) return false;
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
            if (qsa_in_lora && !lora::apply_group(st,s.adapters,n,i,mask,s.x,
                {{lora::Query,s.qg},{lora::Key,s.k},{lora::Value,s.v}},desc_->adapters.has_full_qg)) return false;
#endif
            const bool any_shadow_qsa = std::any_of(b.rows.begin(),b.rows.begin()+n,
                                                    [](const BatchRow& row) { return row.shadow != nullptr; });
            const bool parallel_pool = !verify && !proposing && !any_shadow_qsa && n > b.seqs;
#if defined(__CUDACC__) && HDLAB_FAST_FMAD
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            const Rope rope{s.meta,s.qg,s.q,s.gate,s.k,s.index};
            const bool prefill = fast && packed_qsa && parallel_pool && n >= 64 &&
                desc_->policy.kv_format != KvFormat::Bf16 && qsa_prefill_prelude_opt() &&
                fitq10::qsa_norm_rope_fuse() && can_use_qsa_warp(rope,l.q_norm,l.k_norm,l.iq_norm);
            const bool prepared = prefill || (fast && !verify && n <= 32 && desc_->policy.kv_format != KvFormat::Bf16 &&
                qsa_prologue_v1() && fitq10::qsa_norm_rope_fuse() &&
                can_use_qsa_warp(rope,l.q_norm,l.k_norm,l.iq_norm));
            if (prepared) {
                if (!tick(&ProfAccum::qsa_e,[&] {
                    const Pool pool{s.meta,s.index,s.pooled,s.companion,i/4,proposing ? 0 : state_offset_[i]};
                    auto launch = [&]<bool Packed,bool Parallel = false>() {
                        qsa_prep_kv_prologue_kernel<Packed,Parallel><<<dim3(qsa_pool_block+1,n),128,0,st>>>(
                            rope,l.q_norm,l.k_norm,l.iq_norm,{s.pooled,s.pooled,index_dim,index_dim,l.ik_norm},
                            pool,s.v,b.seqs,rotate_v(desc_->policy));
                    };
                    if (prefill) {
                        launch.template operator()<true,true>();
                        return cudaGetLastError() == cudaSuccess && run(stream_,b.seqs,index_dim,
                            PoolPublish{s.meta,s.index,pool.offset});
                    }
                    if (packed_qsa) launch.template operator()<true>();
                    else launch.template operator()<false>();
                    return cudaGetLastError() == cudaSuccess;
                })) return false;
            } else
#endif
            if (fast && fitq10::qsa_norm_rope_fuse()) {
                if (!tick(&ProfAccum::qsa_e,[&] {
#ifdef HDLAB_QWEN38_FIXED_TILES
                    if (packed_qsa) {
                        qsa_norm_rope_warp_kernel<true><<<dim3(ceil_div(q_heads+kv_heads+4u,8u),n),256,0,st>>>(
                            {s.meta,s.qg,s.q,s.gate,s.k,s.index},l.q_norm,l.k_norm,l.iq_norm);
                        return cudaGetLastError() == cudaSuccess;
                    }
#endif
                    return launch_qsa_norm_rope(stream_,n,{s.meta,s.qg,s.q,s.gate,s.k,s.index},
                                                l.q_norm,l.k_norm,l.iq_norm);
                })) return false;
            } else
#endif
            {
                if (!tick(&ProfAccum::qsa_e,[&] {
#ifdef __CUDACC__
                    const bool fused = n > 32;
#else
                    constexpr bool fused = false;
#endif
                    return (fused || run(stream_,n,Q,Unpack{s.qg,s.q})) &&
                        run_norm(stream_,n,q_heads,Norm{fused ? s.qg : s.q,s.q,head_dim,Q,l.q_norm,nullptr,0.f,fused}) &&
                        run_norm(stream_,n,kv_heads,Norm{s.k,s.k,head_dim,K,l.k_norm}) &&
                        run_norm(stream_,n,4,Norm{s.index,s.index,index_dim,5*index_dim,l.iq_norm});
                })) return false;
                if (!tick(&ProfAccum::qsa_r,[&] {
                    return run(stream_,n,(q_heads+kv_heads+4)*Mrope::pairs,Rope{s.meta,s.qg,s.q,s.gate,s.k,s.index});
                })) return false;
            }
            const auto policy = desc_->policy;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES) && !defined(__CUDACC__)
            constexpr bool prepared = false;
#endif
            auto prepare = [&]<class P>() {
                return prepare_attention<P>(s,n,b.seqs,i/4,proposing ? 0 : state_offset_[i],l.ik_norm,
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                                            policy,b.longest,stream_,fast,parallel_pool,
                                            in_graph ? nullptr : b.rows.data(),prepared);
#else
                                            policy,b.longest,stream_,fast,parallel_pool);
#endif
            };
            if (!tick(&ProfAccum::qsa_e,[&] {
                return policy.kv_format == KvFormat::Bf16 ? prepare.template operator()<Bf16Page>() :
                    prepare.template operator()<QsaPage>();
            })) return false;
#ifdef __CUDACC__
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            // AttentionPartial scratch is decode-only (n <= 16).
            if (overlap_unpack && !start_unpack(s.attn,{{l.out,s.block}},0)) return false;
            QsaEpilogue epi{};
            // Match the graph replay key. The short graph can replay past 256 keys.
            epi.short_decode = n == 1 && b.longest/pool_ratio <= index_top_k;
            fitq10::SegTab out_table;
            fitq10::LaunchOptions out_opt{options_.mode,1};
            const auto& w = l.out.matrix;
            if (!qsa_out_lora && qsa_combine_epi_v1() && fast && n <= 16 && !pending_weights && !pack_output &&
                !l.out.raw && w.layout.columns == Q && w.rot_in == 2048 &&
                !(uintptr_t(s.gate)&15u) && !(uintptr_t(s.attn)&15u) &&
                out_table.append(w.group(uintptr_t(s.attn),0,0),
                    fitq10::Segment{w,matrix(s.block,n,l.out.rows)}) == DispatchStatus::Ok) {
                out_opt.splits = fitq10::sm80::decode_splits(out_table,s.split.sms,s.work.bytes);
                epi.plan = fitq10::sm80::prequant_plan(out_table,s.work,out_opt);
                if (epi.plan.ok && epi.plan.x.stride == Q) epi.signs = w.data+w.in_offset();
            }
#endif
            if (!tick(&ProfAccum::qsa_a,[&] {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                return launch_attention_epi(s.meta,n,i/4,s.groups,s.q,s.attn,s.gate,policy,st,
                                            s.work.data,pending_weights ? unpack_offset : s.work.bytes,
                                            fast,allow_q16,s.group_limit,
                                            in_graph ? nullptr : b.rows.data(),epi) == cudaSuccess;
#else
                return launch_attention(s.meta,n,i/4,s.groups,s.q,s.attn,s.gate,policy,st,
                                        s.work.data,s.work.bytes,fast,allow_q16,s.group_limit) == cudaSuccess;
#endif
            })) return false;
#endif
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            fitq10::SegTab packed_out;
            packed_block = !qsa_out_lora && pack_output && packed_group(packed_out,s.attn,{{l.out,s.block}});
            if (epi.produced) {
                out_opt.splits = epi.plan.splits;
                out_opt.prequantized = true;
                if (!tick(&ProfAccum::qsa_o,[&] {
                    return dense_mma(matrix(s.attn,n,Q),out_table,s.work,out_opt) == DispatchStatus::Ok;
                })) return false;
            } else if (packed_block) {
                if (!tick(&ProfAccum::qsa_o,[&] { return project_packed(s.attn,packed_out); })) return false;
            } else
#endif
            if (!tick(&ProfAccum::qsa_o,[&] { return project(s.attn,{{l.out,s.block}}); })) return false;
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
            if (qsa_out_lora && !adapt(lora::Output,s.attn,s.block)) return false;
#endif
#ifdef HDLAB_QWEN38_SCALED_TEST
            if (!log(&TraceLayer::q,s.q) || !log(&TraceLayer::k,s.k) || !log(&TraceLayer::index,s.index) ||
                !log(&TraceLayer::pool,s.pooled) || !log(&TraceLayer::gated,s.attn)) return false;
#endif
        }
#ifdef __CUDACC__
        const bool fuse_hc = fast;
#else
        constexpr bool fuse_hc = false;
#endif
        MlpPack mlp{};
#ifdef __CUDACC__
        const BatchRow* decode_meta = in_graph && !verify && n == b.seqs && n > 1 && n <= 32 ? s.meta : nullptr;
#ifdef HDLAB_MODEL_QWEN4_35B
        const bool exact_moe = l.stacked_gu.raw != nullptr;
#else
        constexpr bool exact_moe = false;
#endif
        const bool overlap = !exact_moe && b.aux_stream_ && l.router.raw &&
            (!shared_lora || l.shared_gate.type != Dtype::I8);
        const bool fuse_post = false;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        auto bf16 = [](const Tensor& w,unsigned rows,unsigned cols) {
            return w.raw && packed_bf16(w) && w.rows == rows && w.cols == cols;
        };
        const bool tiny_weights = !exact_moe && fast && n <= 4 && decode_bf16_fuse() &&
            bf16(l.shared_gate,shared_width,hidden) && bf16(l.shared_up,shared_width,hidden) &&
            bf16(l.shared_down,hidden,shared_width) && bf16(l.shared_router,1,hidden) &&
            bf16(l.router,experts,hidden) && !(uintptr_t(s.x)&15);
        const bool tiny_mlp = tiny_weights && !shared_lora;
        const bool tiny_mlp_lora = tiny_weights && shared_lora && n == 1 && route_small_input_fuse();
#else
        constexpr bool tiny_mlp = false;
#endif
        const bool shared_i8 = l.shared_gate.type == Dtype::I8 && l.shared_gate.raw &&
            l.shared_up.raw && l.shared_down.raw && l.shared_router.raw && packed_bf16(l.shared_router);
        const bool can_pack_mlp = fast && !(hidden&15) && !(shared_width&15) && l.shared_router.raw;
        const bool shared_bf16 = can_pack_mlp && n >= 3 &&
            bf16_eligible(l.shared_down) && bf16_eligible(l.shared_gate) && bf16_eligible(l.shared_up) &&
            can_run_shared_gate_up_swiglu(l.shared_gate,l.shared_up,l.shared_router,s.x,s.shared_gate,s.shared_scale);
        const bool packed_mlp = can_pack_mlp && !exact_moe && n >= 8 && bf16_eligible(l.router) &&
            (shared_bf16 || (!shared_lora && shared_i8));
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (packed_mlp) {
            mlp.router = l.shared_router.raw;
            // BF16-only mix omits s.x. LoRA needs the FP32 copy alongside mlp.input.
            mlp.bf16 = !shared_lora && overlap && !fuse_post && !verify && !proposing && i < layers &&
                       hidden%fitq10::sm80::M_CTA == 0 && expert_width%fitq10::sm80::M_CTA == 0;
        }
#endif
#endif
        bool mlp_inject_ready = false;
        if (!tick(&ProfAccum::hc_m,[&] {
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (packed_block) {
                    if (int_tc(l.mlp))
                        hc_norm_inject_prefill_kernel<true,true,true,true,true,false,true,true><<<n,256,0,st>>>(
                            {hyper,s.inject,s.block},s.normalized,l.mlp.norm,l.mlp.inject.raw,s.inject);
                    else hc_norm_inject_prefill_kernel<true,true,true,true,true,false,true><<<n,256,0,st>>>(
                        {hyper,s.inject,s.block},s.normalized,l.mlp.norm,l.mlp.inject.raw,s.inject);
                    mlp_inject_ready = true;
                    return cudaGetLastError() == cudaSuccess;
                }
#endif
                return inject_next({hyper,s.inject,s.block},fuse_hc ? &l.mlp : nullptr,mlp_inject_ready);
            }) || !mix(l.mlp,l.post_norm,tick,fuse_hc,mlp_inject_ready,&mlp)) return false;
#ifdef HDLAB_QWEN38_SCALED_TEST
        if (!log(&TraceLayer::attention,s.block) || !log(&TraceLayer::after_attention,s.hyper) ||
            !log(&TraceLayer::mlp,s.x)) return false;
#endif
        auto* shared_scale = mlp.input && !mlp.partial ? s.low : s.shared_scale;
#ifdef __CUDACC__
        auto routed_input = matrix(s.x,n,hidden);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (mlp.partial && (!overlap || n <= 8 || (uintptr_t(s.x)&15u))) {
            routed::finish_router_decode<routed::Shape><<<ceil_div(n,4u),128,0,st>>>(mlp.partial,shared_scale,n);
            if (cudaGetLastError() != cudaSuccess) return false;
            mlp.partial = nullptr;
        }
        if (mlp.input && mlp.bf16) routed_input = packed_mlp_view(mlp.input,n);
#endif
        auto pack_mlp = [&](cudaStream_t stream,float* dst) {
            exact_pack_mlp_kernel<<<ceil_div(n,4u),128,0,stream>>>(reinterpret_cast<const float4*>(s.x),
                reinterpret_cast<const uint2*>(l.shared_router.raw),reinterpret_cast<uint2*>(dst),
                s.shared_scale,n,hidden/4);
            return cudaGetLastError() == cudaSuccess;
        };
        if (packed_mlp && !mlp.input) {
            if (!pack_mlp(st,s.normalized)) return false;
            mlp.input = s.normalized;
        }
        // Publish scores and shared activations before any optional fork.
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        const auto& tc = packed_decode_flags();
        auto decode_tile = [&](bool enabled,const Tensor& w,unsigned rows,unsigned cols,
                               const void* input,const void* output) {
            if (!enabled || n < (shared_lora ? 3u : 9u) || !bf16(w,rows,cols) || !input || !output ||
                ((uintptr_t(w.raw)|uintptr_t(input)|uintptr_t(output))&15)) return 0u;
            return packed_decode_tile(n,rows,cols,s.split.sms);
        };
        if (tiny_mlp && !tiny_gate_router(st,n,l,s.x,s.shared_gate,s.scores,s.shared_scale)) return false;
#endif
        auto packed_router = [&](cudaStream_t stream) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            const bool split = tc.router_sk && packed_decode_split_k(n,experts,hidden,s.split.sms);
            const unsigned m = decode_tile(tc.router || split,l.router,experts,hidden,mlp.input,s.scores);
            if (m && split)
                return bf16_gemv::launch_split_k(stream,n,experts,hidden,mlp.input,l.router.raw,s.scores);
            if (m)
                return bf16_gemv::launch_packed<false>(stream,m,n,experts,hidden,mlp.input,
                                                       l.router.raw,nullptr,s.scores);
#endif
            return run_bf16(stream,s.split.sms,n,l.router,mlp.input,s.scores);
        };
#endif
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
        auto adapt_gate_up = [&](cudaStream_t stream) {
            return lora::apply_group(stream,s.adapters,n,i,mask,s.x,
                                     {{lora::Gate,s.shared_gate},{lora::Up,s.up}});
        };
#endif
        auto shared_expert = [&](Workspace work) {
#ifdef __CUDACC__
            const auto shared_st = static_cast<cudaStream_t>(work.stream);
#ifdef HDLAB_QWEN38_FIXED_TILES
            if (shared_lora && l.shared_gate.type != Dtype::I8) {
                auto gemm = [&](const Tensor& w,const void* x,float* y) {
#if HDLAB_FAST_FMAD
                    const bool down = &w == &l.shared_down;
                    if (unsigned m = decode_tile(down ? tc.down : tc.shared,w,down ? hidden : shared_width,
                                                 down ? shared_width : hidden,x,y))
                        return bf16_gemv::launch_packed<false>(shared_st,m,n,w.rows,w.cols,x,w.raw,nullptr,y);
#endif
                    return run_bf16(shared_st,s.split.sms,n,w,x,y);
                };
                if (shared_bf16) {
                    // Without a packed mixer, borrow the idle down output for BF16 X.
                    if (!mlp.input && !pack_mlp(shared_st,s.shared)) return false;
                    const void* input = mlp.input ? mlp.input : s.shared;
                    if (!gemm(l.shared_gate,input,s.shared_gate) || !gemm(l.shared_up,input,s.up)) return false;
                } else if (!project(s.x,{{l.shared_router,s.shared_scale},{l.shared_gate,s.shared_gate},
                                         {l.shared_up,s.up}},n,work)) return false;
                if (!adapt_gate_up(shared_st) ||
                    !run(work.stream,n,shared_width,Activate{s.shared_gate,s.up,shared_width,1.f})) return false;
                if (shared_bf16) {
                    // SwiGLU retired up. Keep the FP32 product for the Down adapter.
                    bf16_pack(shared_st,s.shared_gate,s.up,n*shared_width);
                    if (cudaGetLastError() != cudaSuccess || !gemm(l.shared_down,s.up,s.shared)) return false;
                } else if (!project(s.shared_gate,{{l.shared_down,s.shared}},n,work)) return false;
                return !(mask & (1u << lora::Down)) ||
                       lora::apply(shared_st,s.adapters,n,i,lora::Down,s.shared_gate,s.shared);
            }
#endif
            if (l.shared_gate.type==Dtype::I8) {
                if (!l.shared_gate.raw || !l.shared_up.raw || !l.shared_down.raw ||
                    !l.shared_router.raw || !packed_bf16(l.shared_router)) return false;
                auto rows=[](const Tensor& w) {
                    auto* data=reinterpret_cast<const int8_t*>(w.raw);
                    return plain8_tc::Rows{data,reinterpret_cast<const float*>(data+w.rows*w.cols)};
                };
#ifdef HDLAB_QWEN38_FIXED_TILES
                if (shared_lora) {
                    // LoRA disables overlap. Borrow shared until down, then reuse up
                    // after SwiGLU. Keep the FP32 activation live through Down.
                    static_assert(hidden + sizeof(float) <= sizeof(float)*hidden);
                    auto* input = reinterpret_cast<int8_t*>(s.shared);
                    auto* input_scale = reinterpret_cast<float*>(input+n*hidden);
                    auto* product = reinterpret_cast<int8_t*>(s.up);
                    auto* product_scale = reinterpret_cast<float*>(product+n*shared_width);
                    return shared_st == st && project(s.x,{{l.shared_router,s.shared_scale}},n,work) &&
                        plain8_tc::launch_quantize_rows_i8(st,s.x,n,hidden,input,input_scale) &&
                        plain8_tc::launch_gemm_i8(st,{input,input_scale},rows(l.shared_gate),n,shared_width,hidden,s.shared_gate) &&
                        plain8_tc::launch_gemm_i8(st,{input,input_scale},rows(l.shared_up),n,shared_width,hidden,s.up) &&
                        adapt_gate_up(shared_st) &&
                        run(st,n,shared_width,Activate{s.shared_gate,s.up,shared_width,1.f}) &&
                        plain8_tc::launch_quantize_rows_i8(st,s.shared_gate,n,shared_width,product,product_scale) &&
                        plain8_tc::launch_gemm_i8(st,{product,product_scale},rows(l.shared_down),n,hidden,shared_width,s.shared) &&
                        adapt(lora::Down,s.shared_gate,s.shared);
                }
#endif
                // Dedicated shared-stream storage. Reuse up for input bytes,
                // shared_gate for product bytes and both scales, and shared
                // for the FP32 product until down overwrites it on this stream.
                static_assert(hidden<=sizeof(float)*shared_width && shared_width<=hidden);
                static_assert(shared_width+2*sizeof(float)<=sizeof(float)*shared_width && shared_width%4==0);
                auto* x=reinterpret_cast<int8_t*>(s.up);
                auto* y=reinterpret_cast<int8_t*>(s.shared_gate);
                auto* xs=reinterpret_cast<float*>(y+n*shared_width);
                auto* ys=xs+n;
                const bool quant_ok = mlp.input
                    ? plain8_tc::launch_quantize_rows_i8(shared_st,bf16_data(mlp.input),n,hidden,x,xs)
                    : plain8_tc::launch_quantize_rows_i8(shared_st,s.x,n,hidden,x,xs);
                const plain8_tc::Router shared_router = packed_mlp
                    ? plain8_tc::Router{}
                    : plain8_tc::Router{reinterpret_cast<const __nv_bfloat16*>(l.shared_router.raw),s.x,s.shared_scale,true};
                return quant_ok &&
                    plain8_tc::launch_swiglu_i8(shared_st,{x,xs},rows(l.shared_gate),rows(l.shared_up),
                        n,shared_width,hidden,nullptr,y,ys,shared_router,s.shared) &&
                    plain8_tc::launch_gemm_i8(shared_st,{y,ys},rows(l.shared_down),n,hidden,shared_width,s.shared);
            }
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            if (tiny_mlp) return tiny_shared_down(shared_st,n,l.shared_down,s.shared_gate,s.shared);
#endif
            if (packed_mlp) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                const unsigned gate_m = decode_tile(tc.shared,l.shared_gate,shared_width,hidden,
                                                    mlp.input,s.shared_gate);
                if (gate_m && bf16(l.shared_up,shared_width,hidden) && !(uintptr_t(l.shared_up.raw)&15)) {
                    if (!bf16_gemv::launch_packed<true>(shared_st,gate_m,n,shared_width,hidden,
                            mlp.input,l.shared_gate.raw,l.shared_up.raw,
                            reinterpret_cast<__nv_bfloat16*>(s.shared_gate))) return false;
                } else
#endif
                {
                    if (!bf16_tc::launch_swiglu_bf16(shared_st,s.split.sms,bf16_data(l.shared_gate.raw),
                            bf16_data(l.shared_up.raw),bf16_data(mlp.input),n,shared_width,hidden,
                            reinterpret_cast<__nv_bfloat16*>(s.shared_gate))) return false;
                }
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (unsigned m = decode_tile(tc.down,l.shared_down,hidden,shared_width,s.shared_gate,s.shared))
                    return bf16_gemv::launch_packed<false>(shared_st,m,n,hidden,shared_width,
                                                           s.shared_gate,l.shared_down.raw,nullptr,s.shared);
#endif
                return run_bf16(shared_st,s.split.sms,n,l.shared_down,s.shared_gate,s.shared);
            }
            if (fast && n <= 2 && !(hidden&7) && !(uintptr_t(s.x)&15) &&
                packed_bf16(l.shared_gate) && packed_bf16(l.shared_up) && packed_bf16(l.shared_router)) {
                const auto* g = reinterpret_cast<const uint4*>(l.shared_gate.raw);
                const auto* u = reinterpret_cast<const uint4*>(l.shared_up.raw);
                const auto* r = reinterpret_cast<const uint4*>(l.shared_router.raw);
                if (n == 1) shared_gate_up_swiglu_bf16_kernel<1><<<shared_width+1,256,0,shared_st>>>(
                    g,u,r,s.x,s.shared_gate,s.shared_scale,n);
                else shared_gate_up_swiglu_bf16_kernel<4><<<shared_width+1,256,0,shared_st>>>(
                    g,u,r,s.x,s.shared_gate,s.shared_scale,n);
                return cudaGetLastError() == cudaSuccess &&
                       project(s.shared_gate,{{l.shared_down,s.shared}},n,work);
            }
            if (fast && n >= 3 && n <= 32 && l.shared_router.raw &&
                can_run_shared_gate_up_swiglu(l.shared_gate,l.shared_up,l.shared_router,
                                              s.x,s.shared_gate,s.shared_scale)) {
                return run_shared_gate_up_swiglu(work.stream,n,l.shared_gate,l.shared_up,l.shared_router,
                                                 s.x,s.shared_gate,s.shared_scale,work,s.split) &&
                       project(s.shared_gate,{{l.shared_down,s.shared}},n,work);
            }
            if (fast && n >= 64 && l.shared_router.raw && !(uintptr_t(s.x)&15) && !(l.shared_gate.cols&31) &&
                can_run_shared_gate_up_swiglu(l.shared_gate,l.shared_up,l.shared_router,
                                              s.x,s.shared_gate,s.shared_scale)) {
                return launch_shared_prefill(shared_st,l.shared_gate,l.shared_up,l.shared_router,
                                             s.x,s.shared_gate,s.shared_scale,n) &&
                       project(s.shared_gate,{{l.shared_down,s.shared}},n,work);
            }
#endif
            return project(s.x,{{l.shared_router,s.shared_scale},{l.shared_gate,s.shared_gate},{l.shared_up,s.up}},n,work) &&
                run(work.stream,n,shared_width,Activate{s.shared_gate,s.up,shared_width,1.f}) &&
                project(s.shared_gate,{{l.shared_down,s.shared}},n,work);
        };
#ifdef __CUDACC__
        float* down = nullptr;
        unsigned* active = nullptr;
        if constexpr (!std::is_same_v<Tick,Untimed>) {
            if (timetable::sink == expert_sink && i < layers) active = count_tail(pinned_io_)+i;
        }
        bool retain = fuse_post;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        // PLE, taps and the final layer may consume hyper without a next norm.
        // Keep their ordinary combine. The overlap fork joins before inject,
        // and the optional expert counter only reads routes and writes scores.
        if (!exact_moe && fast && n > 1 && i+1 < layers && i+1 != ple_layer &&
            (b.tap.tap_layers.empty() || tap_mode_ == TapMode::Mean) && moe_combine_fuse()) {
            const auto& next = layers_[i+1].attn;
            retain = n <= 32 || (next.inject.raw && packed_hc(next));
        }
        if (tiny_mlp_lora || (n == 1 && tiny_mlp && route_small_input_fuse())) {
            // Preserve the FP32 SwiGLU product through shared Down and its adapter.
            if (tiny_mlp_lora &&
                (!project(s.x,{{l.router,s.scores},{l.shared_router,s.shared_scale},
                               {l.shared_gate,s.shared_gate},{l.shared_up,s.up}}) ||
                 !adapt_gate_up(st) ||
                 !run(stream_,n,shared_width,Activate{s.shared_gate,s.up,shared_width,1.f}))) return false;
            if (!routed::small_moe(1,s.x,s.block,s.experts_device+i*experts,s.routes,s.queues,s.work,
                    retain ? &down : nullptr,st,st,[] { return true; },active,routed::c1_gu_parts5_fast(),
                    routed::c1_expdown_fused_fast(),routed::small_decode_p5_fits_wave_cache(),
                    {s.scores,s.routes,reinterpret_cast<const uint4*>(l.shared_down.raw),s.shared_gate,s.shared}))
                return false;
            if (tiny_mlp_lora && !adapt(lora::Down,s.shared_gate,s.shared)) return false;
        } else
#endif
        if (overlap) {
            // Fork after mix. Routing owns router_work, router_split, scores,
            // routes, queues and the work prefix. Packed shared LoRA reads X
            // and uses only shared_gate, up, shared and adapters.tmp. The
            // mixer or routed prep supplies shared_scale when mlp.input is live.
            auto shared_work = s.work;
            const bool packed = packed_bf16(l.shared_down) && packed_bf16(l.shared_gate) &&
                packed_bf16(l.shared_up) && packed_bf16(l.shared_router);
            if (spare_work && packed)
                shared_work = {static_cast<uint8_t*>(s.work.data)+shared_offset,s.work.bytes-shared_offset,st};
            bool late_join = shared_i8 && n <= 32 && b.input_stream_ && b.moe_aux();
#ifdef HDLAB_QWEN38_FIXED_TILES
            if (n >= 9 && n <= 32 && used && packed && l.shared_down.raw && l.shared_router.raw &&
                can_run_shared_gate_up_swiglu(l.shared_gate,l.shared_up,l.shared_router,
                                              s.x,s.shared_gate,s.shared_scale)) {
                // In tight arenas the legacy M8 path can reuse the retired
                // HC input until the next norm,
                // only if the gate's original split reductions are unchanged.
                Workspace retired{s.normalized,uint64_t(s.capacity)*H4*sizeof(float),b.aux_stream_};
                // Packed LoRA uses only its own buffers. Legacy projections need a disjoint tail.
                late_join = shared_lora ? (shared_bf16 || spare_work) : packed_mlp || spare_work ||
                    shared_gate_splits(n,shared_width,hidden,true,retired,s.split) ==
                    shared_gate_splits(n,shared_width,hidden,true,s.work,s.split);
                if (late_join && !spare_work && !shared_lora) shared_work = retired;
            }
#endif
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            // Packed shared projections need no routed scratch.
            if (!late_join && n >= 128 && packed_mlp && retain && b.input_stream_ &&
                b.moe_aux() && prefill_shared_late_join()) late_join = true;
#endif
            const bool parallel_input = late_join || (spare_work && packed);
            const auto route = late_join ? st : b.moe_aux();
            const auto prep = parallel_input ? b.input_stream_ : st;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            if (late_join) shared_work.stream = b.moe_aux();
#else
            if (late_join) shared_work.stream = l.shared_gate.type==Dtype::I8 ? b.moe_aux() : b.aux_stream_;
#endif
            if (!b.fork_moe(st,parallel_input)) return false;
            if ((!tiny_mlp && !(packed_mlp ? packed_router(route) :
                  run_exact(route,n,{l.router,s.x,s.scores,true},s.router_work,true,s.router_split))) ||
                forward_route(s.scores,s.routes,n,route,decode_meta) != cudaSuccess || !shared_expert(shared_work)) {
                b.join_moe(st,parallel_input);
                return false;
            }
            const bool ok = overlap_moe(b,routed_input,s.experts_device+i*experts,all_t4_[i],st,route,prep,
                                        retain ? &down : nullptr,mlp.partial,active);
            // Also close the capture fork on a failed routed launch.
            if ((late_join && !b.join_aux(st)) || !ok) return false;
        } else
#endif
        {
            if (!tick(&ProfAccum::rte,[&] {
#ifdef __CUDACC__
                if (tiny_mlp) return true;
                if (packed_mlp) return packed_router(st);
#endif
                return project(s.x,{{l.router,s.scores,true}});
            })) return false;
#ifdef __CUDACC__
            // Shared projections borrow work, so finish them before retaining down.
            if (retain && !tick(&ProfAccum::sh_e,[&] { return shared_expert(s.work); })) return false;
            if (!tick(&ProfAccum::rtk,[&] { return forward_route(s.scores,s.routes,n,st,decode_meta) == cudaSuccess; }) ||
                !tick(&ProfAccum::moe,[&] {
#ifdef HDLAB_MODEL_QWEN4_35B
                    if (exact_moe)
                        return routed::launch_bf16(n,s.x,s.block,l.stacked_gu.raw,l.stacked_down.raw,
                                                   s.routes,s.queues,s.work,st);
#endif
                    return routed::launch(n,s.x,s.block,s.experts_device+i*experts,s.routes,s.queues,s.work,
                                          all_t4_[i],options_.mode,retain ? &down : nullptr,active);
                })) return false;
#else
            if (!route({s.scores,n*experts},{s.routes,n*top_k})) return false;
            for (unsigned j = 0; j < n*top_k; ++j)
                b.selections[j] = {s.routes[j].expert,s.routes[j].weight};
            auto* table = b.expert.data()+i*experts;
            fitq10::ExpertTable expert{{table,experts},nullptr,table->gate_up.group(uintptr_t(s.x),0,0)};
            if (fitq10::routed_moe(matrix(s.x,n,hidden),expert,{b.selections.data(),n*top_k},
                    matrix(s.block,n,hidden),s.queues,s.work,options_.mode) != DispatchStatus::Ok) return false;
#endif
#ifdef __CUDACC__
            if (!retain)
#endif
                if (!tick(&ProfAccum::sh_e,[&] { return shared_expert(s.work); })) return false;
        }
#ifdef __CUDACC__
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (active && !(fast && routed::active_counted_in_moe(n)) &&
#else
        if (active && !(fast && routed::count_in_queue(n)) &&
#endif
            !launch_expert_count(s.routes,n,active,s.scores,st)) return false;
#endif
        // Mean reads post-inject hyper into capture without borrowing normalized.
        normalized = fuse_hc && i+1 < layers && i+1 != ple_layer &&
                     (b.tap.tap_layers.empty() || tap_mode_ == TapMode::Mean);
        inject_ready = false;
        if (!tick(&ProfAccum::sh_a,[&] {
#if defined(__CUDACC__) && defined(HDLAB_QWEN38_FIXED_TILES)
#if HDLAB_FAST_FMAD
            if (down && n > 1) {
                const auto& next = layers_[i+1].attn;
                if (n<=32 && packed_decode(next) && next.down.type==Dtype::I8)
                    hc_norm_inject_decode_kernel<true,true,false,true><<<dim3(4,n),640,0,st>>>(
                        {{hyper,s.inject,s.block,s.shared,shared_scale},reinterpret_cast<const uint2*>(down),s.routes},
                        s.normalized,next.norm);
                else if (int_tc(next) && hc_prefill_fast() &&
                         hc_prefill_320({hyper,s.inject,s.block,s.shared,shared_scale},s.normalized,next.norm) &&
                         !((uintptr_t(down)|uintptr_t(s.shared)|uintptr_t(next.inject.raw))&15u))
                    hc_norm_inject_prefill_320_kernel<true,true,true,true><<<n,320,0,st>>>(
                        {{hyper,s.inject,s.block,s.shared,shared_scale},reinterpret_cast<const uint2*>(down),s.routes},
                        s.normalized,next.norm,next.inject.raw,s.inject);
                else if (n>32 && int_tc(next))
                    hc_norm_inject_prefill_kernel<true,true,true,true,true,true,false,true><<<n,256,0,st>>>(
                        {{hyper,s.inject,s.block,s.shared,shared_scale},reinterpret_cast<const uint2*>(down),s.routes},
                        s.normalized,next.norm,next.inject.raw,s.inject);
                else inject_combined(st,n,{{hyper,s.inject,s.block,s.shared,shared_scale},
                                reinterpret_cast<const uint2*>(down),s.routes},
                                s.normalized,next.norm,next.inject.raw,s.inject,packed_decode(next));
                inject_ready = n > 32;
                return cudaGetLastError() == cudaSuccess;
            }
#endif
            if (down) {
                decode::post_moe<<<n,512,0,st>>>(down,s.routes,{hyper,s.inject,s.block,s.shared,shared_scale},
                    normalized ? layers_[i+1].attn.norm : Tensor{},normalized ? s.normalized : nullptr);
                return cudaGetLastError() == cudaSuccess;
            }
#endif
            return inject_next({hyper,s.inject,s.block,s.shared,shared_scale},
                               normalized ? &layers_[i+1].attn : nullptr,inject_ready);
        })) return false;
#ifdef HDLAB_QWEN38_SCALED_TEST
        if (!log(&TraceLayer::routed,s.block) || !log(&TraceLayer::shared,s.shared) ||
            !log(&TraceLayer::output,s.hyper)) return false;
        if (!in_graph && !trace.empty() && i < layers) for (unsigned r = 0; r < n; ++r) {
            Route observed[top_k];
            if (!copy(observed,s.routes+r*top_k,sizeof(observed),Copy::Download)) return false;
            for (unsigned j = 0; j < top_k; ++j) {
                trace[r].layer[i].route[j] = float(observed[j].expert);
                trace[r].layer[i].weight[j] = observed[j].weight;
            }
        }
#endif
        for (size_t j = 0; j < b.tap.tap_layers.size(); ++j) {
            if (tap_mode_ == TapMode::Attention || b.tap.tap_layers[j] != i) continue;
            auto* plane = desc_->dspark ? s.capture+uint64_t(j)*n*hidden : s.capture;
            if (!tick(&ProfAccum::head,[&] {
                if (tap_mode_ == TapMode::Mean) {
                    TapHc4Mean tap{s.hyper,plane};
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                    tap.bf16 = hyper.bf16;
#endif
                    return run(stream_,n,hidden,tap);
                }
                return mix(final_,norm_,Untimed{}) && run(stream_,n,hidden,Capture{s.x,plane});
            })) return false;
#ifdef __CUDACC__
            if (dspark_overlap_ingest && i == DSparkWeights::target_layer_ids.back() && !b.stage_verify(st,n)) return false;
#endif
            if (!desc_->dspark && (!finish() || !copy(b.tap.activations+j*b.tap.tap_stride,
                                                     plane,2ULL*hidden*n,Copy::Download))) return false;
        }
    }
    if (proposing) {
        auto* dst = reinterpret_cast<MtpHidden*>(s.draft_state+ring_bytes);
        return tick(&ProfAccum::head,[&] {
            return mix(mtp_final_,mtp_norm_,Untimed{}) && project(s.x,{{head_,s.logits}}) &&
                run(stream_,1,hidden,Capture{s.x,dst->values});
        });
    }
    if (!desc_->loader.mtp && !output()) return false;
#ifdef __CUDACC__
    // Rejoin inside capture so both eager and graph users can reuse draft scratch.
    if (dspark_overlap_ingest && cudaStreamWaitEvent(st,b.ev_dspark_join_,0) != cudaSuccess) return false;
#endif
    return true;
}

bool Live::accept(unsigned tx,std::span<const uint32_t> path) {
    auto& b = *batch_;
    const auto& seq = b.seq[tx];
    auto& s = b.s;
    if (!seq.shadow || path.empty() || path.size() > seq.count) return false;
    Accepted accepted{seq.first,unsigned(path.size()),0};
    for (unsigned i = 0; i < path.size(); ++i) {
        auto r = b.row_index[path[i]];
        if (r < seq.first || r >= seq.first+seq.count) return false;
        accepted.path |= (r-seq.first)<<(4*i);
    }
    // A full chain already owns its terminal recurrent state. For trees
    // and partial chains replay all 36 layers together, without projections.
    if (seq.branches || path.size() != seq.count) {
#ifdef __CUDACC__
        auto v = s.journal;
        DeviceGdn scan{nullptr,nullptr,nullptr,v.qkv+D,v.qkv+2*D,v.a,v.b,accepted.count};
        scan.batch = s.meta;
        scan.bf16_state = desc_->bf16_state;
        scan.fast = options_.mode == fitq10::Mode::Fast;
        scan.replay = accepted;
        scan.journal_rows = s.verifying;
        scan.verify_kind = VerifyKind::Chain;
        if (launch_gdn(scan,static_cast<cudaStream_t>(stream_)) != cudaSuccess) return false;
#else
        for (unsigned g = 0; g < gdn_layers; ++g)
            if (!scan_host(s,s.journal.layer(g,s.verifying),g,0,desc_->bf16_state,accepted)) return false;
#endif
    }
    const unsigned sources = qsa_layers+desc_->loader.mtp;
    if (!run(stream_,gdn_layers+1+sources,std::max(channels,H4),
             Restore{s.meta,s.companion,s.saved,accepted,ple_offset_,state_offset_[layers],hidden_offset_,desc_->bf16_state}))
        return false;
    if (!seq.branches) return true;
    return desc_->policy.kv_format == KvFormat::Bf16 ?
        run(stream_,accepted.count,sources*K,Publish<Bf16Page>{s.meta,accepted,sources}) :
        run(stream_,accepted.count,sources*K,Publish<QsaPage>{s.meta,accepted,sources});
}

bool Live::draft(unsigned slot,std::span<const PageRef> pages,unsigned cut,unsigned root,
                 std::span<const int32_t> allowed,std::span<int32_t> out,int64_t delta,
                 const int32_t* pool_axes) {
    if (!desc_->loader.mtp || !cut || out.empty() || out.size() > page_tokens ||
        !fits(cut,out.size(),context)) return false;
    reset_batch();
    if (!begin(slot,0,cut,VerifyKind::None,pages,{},{})) return false;
    auto& b = *batch_;
    auto& seq = b.seq[0];
    seq.state = b.s.draft_state;
    if (!copy(seq.state,current_[slot]+state_offset_[layers],ring_bytes,Copy::Local) ||
        !copy(seq.state+ring_bytes,current_[slot]+hidden_offset_,sizeof(MtpHidden),Copy::Local))
        return false;
    auto& map_ = b.maps;
    // Private pages and indexer, including a possible boundary crossing.
    const auto size = desc_->plan.page_bytes;
    const auto first = cut/page_tokens;
    if (cut%page_tokens && !copy(draft_pages_.data,map_[first],size,Copy::Local)) return false;
    map_[first] = draft_pages_.data;
    if (first+1 < max_pages) map_[first+1] = draft_pages_.data+size;
    seq.pages = b.page_count = std::min(max_pages,first+2);
    unsigned input = root;
    for (auto& id : out) {
        b.n = b.seqs = b.sampled = seq.count = 0;
        if (!(cut%pool_ratio)) pool_axes = nullptr;
        if (!add(0,0,input,cut++,no_row,true,{.pool_axes=pool_axes,.delta=delta}) ||
            !forward(nullptr,nullptr,nullptr) || !finish() ||
            !copy(draft_logits_.data(),scores(0),4*vocab,Copy::Download)) return false;
        id = -1;
        auto consider = [&](int candidate) {
            auto v = draft_logits_[candidate];
            if (!std::isfinite(v)) return false;
            if (id < 0 || v > draft_logits_[id] || (v == draft_logits_[id] && candidate < id))
                id = candidate;
            return true;
        };
        if (allowed.empty()) {
            for (unsigned j = 0; j < vocab; ++j) if (!consider(j)) return false;
        } else for (auto j : allowed) if (uint32_t(j) >= vocab || !consider(j)) return false;
        input = id;
    }
    return true;
}
} // namespace hdlab::qwen38

