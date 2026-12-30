#include "dsv41_fitq_loader.hpp"
#include "quant/fitq10/fitq10_routed_projection.cuh"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iterator>

namespace hdlab::dsv41 {
namespace {
using namespace fitq10;
using namespace fitq10::routed;
using Shape = MoeShape<5120,2304,6,384>;

// The queue core uses a warp-aligned capacity. Mask the actual rank tail
// before any shared kernel can dereference a non-local descriptor.
__global__ void mask_routes(const Route* src, Route* dst, unsigned slots, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= slots) return;
    auto r = src[i];
    if (r.expert >= count) r.expert = UINT32_MAX;
    dst[i] = r;
}

MatrixView matrix(float* data, unsigned rows, unsigned cols) {
    return {data, 4ull*rows*cols, 4ull*cols, rows, cols, 16, Dtype::F32};
}

#if HDLAB_FAST_FMAD
using Split = SplitLayout<Shape>;
constexpr unsigned tile = 16;
constexpr unsigned decode_limit = 24;
static_assert(decode_limit <= 32); // One token mask per expert.

// Device IDs beyond the cache still use their own runtime geometry.
unsigned local_sms() {
    static std::atomic<unsigned> cache[64]{};
    int dev = 0, sm = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
    auto* entry = unsigned(dev) < std::size(cache) ? &cache[dev] : nullptr;
    if (entry) {
        const unsigned cached = entry->load(std::memory_order_relaxed);
        if (cached) return cached;
    }
    if (cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev) != cudaSuccess || sm <= 0)
        return 0;
    if (entry) entry->store(unsigned(sm),std::memory_order_relaxed);
    return unsigned(sm);
}

MatrixView bf16(float* data, unsigned rows, unsigned cols) {
    return {data,2ull*rows*cols,2ull*cols,rows,cols,8,Dtype::Bf16};
}

template<Code C, bool Gate, bool Decode>
void stream_project(const ExpertDesc* table, const Route* routes, Queue* q, unsigned slots,
                    RhtRows rows, MatrixView dst, unsigned sms, cudaStream_t st) {
    static_assert(sm80::stream_code(C,true));
    constexpr unsigned chunks = (Gate ? Shape::expert_width : Shape::hidden)/M_CTA;
    const unsigned wave = Decode ? 4*ceil_div(sms,chunks) : 0;
    // At most one partial tile per expert. GU covers every job, including
    // both projections and both K halves when the queue underfills a wave.
    const unsigned active = std::min(slots,Shape::local_experts);
    unsigned jobs = active + (slots-active)/tile;
    if constexpr (Decode && Gate) {
        const unsigned split_k = std::min(4*jobs,2*wave);
        const unsigned split_gu = std::min(2*jobs,2*decode_waves*wave);
        jobs = std::max(jobs,std::max(split_k,split_gu));
    } else if constexpr (Decode)
        jobs = std::min(jobs,decode_waves*wave);
    routed_stream_kernel<Split,tile,C,Gate,Decode,true,Gate>
        <<<dim3(chunks,jobs),256,sizeof(RoutedStreamSmem<tile,Gate,true>),st>>>(
            table,routes,q,slots,rows,dst,wave,false,Decode,Decode && Gate);
}

template<bool Decode>
void fast_moe(float* x, float* y, const ExpertDesc* table, const Route* routes, Code gate_code,
              Queue* q, RhtRows in, RhtRows mid, float* scratch, unsigned sms, cudaStream_t st) {
    constexpr unsigned experts = Shape::local_experts, k = Shape::top_k;
    const unsigned slots = mid.rows;
    if constexpr (Decode)
        group_decode_routes<experts,k,tile,Shape::gu_chunks,Split::counter_bytes>
            <<<1,decode_threads<experts,k>,0,st>>>(routes,slots,q,table,nullptr);
    else
        group_routes<experts,k,tile><<<1,experts,0,st>>>(routes,slots,q,table);

    // The loader packs 128-wide rotations. No router partials share this grid.
    if (!(uintptr_t(x)&15))
        rht_gate_decode<Shape><<<in.rows,Shape::hidden/8,0,st>>>(x,table,in,nullptr,nullptr);
    else
        rht_hq<Shape,false><<<in.rows,rht_hq_threads<Shape,false>(),0,st>>>(
            matrix(x,in.rows,Shape::hidden),table,routes,in);
    // GU partials expire before down. Reuse their prefix for the BF16 result.
    constexpr unsigned prefix = Decode ? Split::partial_words : Shape::hidden/2;
    static_assert(prefix >= Shape::hidden/2);
    const auto h = bf16(scratch + slots*prefix,slots,Shape::expert_width);
    const auto down = bf16(scratch,slots,Shape::hidden);
    if (gate_code == Code::t2p5)
        stream_project<Code::t2p5,true,Decode>(table,routes,q,slots,in,h,sms,st);
    else
        stream_project<Code::t3,true,Decode>(table,routes,q,slots,in,h,sms,st);
    rht_hq<Shape,true,true><<<slots,rht_hq_threads<Shape,true>(),0,st>>>(h,table,routes,mid);
    stream_project<Code::t3,false,Decode>(table,routes,q,slots,mid,down,sms,st);
    moe_combine<Shape,true><<<dim3(ceil_div(Shape::hidden/4,256u),in.rows),256,0,st>>>(
        scratch,routes,y);
}
#endif

template<Code C, bool Gate, class Shape>
void project(const ExpertDesc* table, const Route* routes, Queue* q, unsigned slots,
             RhtRows rows, float* raw, float* dst, bool stream_weights, cudaStream_t st) {
    constexpr unsigned width = Gate ? Shape::expert_width : Shape::hidden;
    if (stream_weights && sm80::stream_code(C,true)) {
        routed_stream_kernel<Shape,8,C,Gate,false>
            <<<dim3(width/128,slots),256,sizeof(RoutedStreamSmem<8,Gate,false>),st>>>(
                table,routes,q,slots,rows,matrix(dst,slots,width),0
#if HDLAB_FAST_FMAD
                ,false,false,false
#endif
            );
    } else {
        grouped_gemv<Shape,8><<<dim3(width*(Gate?2:1)/16,slots),256,0,st>>>(
            table,routes,q,slots,rows,raw,Gate);
        finish_gemv<Shape,Gate><<<dim3(width/128,slots),128,0,st>>>(table,routes,raw,dst);
    }
}
}

uint64_t fitq_bytes(unsigned m) {
    const auto b = routed_bytes(m,Shape::top_k,Shape::hidden,Shape::expert_width);
    return b.queues ? b.queues + b.scratch + 32 + uint64_t(m)*Shape::top_k*(Shape::hidden*4 + sizeof(Route)) : 0;
}

template<class Shape>
bool fitq_impl(float* x, float* y, unsigned m, const ExpertDesc* table, const Route* routes,
              Code gate_code, Workspace ws, FitqPath path, unsigned local_experts) {
    const auto need = fitq_bytes(m);
    if (!need || ws.bytes < need || !ws.data || !table || !routes || !x || !y ||
        (uintptr_t(ws.data)&15) || (uintptr_t(y)&15) ||
        (gate_code != Code::t2p5 && gate_code != Code::t3)) return false;
    const unsigned slots = Shape::top_k*m;
    auto st = static_cast<cudaStream_t>(ws.stream);
    if (!local_experts || local_experts > Shape::local_experts) return false;
    if (local_experts < Shape::local_experts) {
        auto* filtered = static_cast<Route*>(ws.data);
        mask_routes<<<(slots + 255) / 256, 256, 0, st>>>(routes, filtered, slots, local_experts);
        routes = filtered;
        ws.data = filtered + slots;
    }
    auto* q = static_cast<Queue*>(ws.data);
    unsigned queue_bytes = slots*routed_queue_bytes_per_slot;
#if HDLAB_FAST_FMAD
    static const bool enabled = [] {
        const char* flag = std::getenv("HDLAB_DSV41_FITQ_FAST");
        return !flag || *flag != '0';
    }();
    const bool fast = enabled && path == FitqPath::StreamBoth && Shape::expert_width == Split::expert_width;
    // Account for both alignment gaps in fitq_bytes' 32-byte allowance.
    // Even one token covers the extended queue header and four GU planes.
    static_assert(sizeof(Queue) + Split::queue_stride + 4*Split::partial_words + 2*Shape::expert_width
                  <= routed_queue_bytes_per_slot + 4*(2*Shape::hidden + Shape::expert_width));
    if (fast && m <= decode_limit) queue_bytes = sizeof(Queue) + slots*Split::queue_stride;
#endif
    auto* a = static_cast<int8_t*>(ws.data)+((queue_bytes+15u)&~15u);
    auto* b = a+m*Shape::hidden;
    auto* stats = reinterpret_cast<float*>(b+slots*Shape::expert_width);
    RhtRows in{a,stats,reinterpret_cast<int*>(stats+m),Shape::hidden,m};
    RhtRows mid{b,stats+2*m,reinterpret_cast<int*>(stats+2*m+slots),Shape::expert_width,slots};
    float* h = stats+((2*(m+slots)+3u)&~3u);
#if HDLAB_FAST_FMAD
    if (fast) {
        if (m <= decode_limit) {
            const unsigned sms = local_sms();
            if (!sms) return false;
            fast_moe<true>(x,y,table,routes,gate_code,q,in,mid,h,sms,st);
        } else fast_moe<false>(x,y,table,routes,gate_code,q,in,mid,h,0,st);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    if (m == 1) q = nullptr;
    float* down = h+slots*Shape::expert_width;
    float* raw = down+slots*5120;
    // Eight-row tasks. A token has at most one route per local expert.
    if (q && m <= 8) {
        group_decode_routes<Shape::local_experts,6,8,Shape::gu_chunks><<<1,decode_threads<Shape::local_experts,6>,0,st>>>(routes,slots,q,table
#if HDLAB_FAST_FMAD
            ,nullptr
#endif
        );
    } else if (q) {
        group_routes<Shape::local_experts,6,8><<<1,decode_threads<Shape::local_experts,6>,0,st>>>(routes,slots,q,table);
    }
    rht_reference<Shape><<<m,128,0,st>>>(matrix(x,m,5120),table,routes,in,false);
    if (gate_code == Code::t2p5)
        project<Code::t2p5,true,Shape>(table,routes,q,slots,in,raw,h,path == FitqPath::StreamBoth,st);
    else
        project<Code::t3,true,Shape>(table,routes,q,slots,in,raw,h,path == FitqPath::StreamBoth,st);
    rht_reference<Shape><<<slots,128,0,st>>>(matrix(h,slots,Shape::expert_width),table,routes,mid,true);
    project<Code::t3,false,Shape>(table,routes,q,slots,mid,raw,down,path != FitqPath::Gemv,st);
    fitq10::routed::moe_combine<Shape><<<dim3(5,m),256,0,st>>>(down,routes,y);
    return cudaGetLastError() == cudaSuccess;
}

bool fitq_moe(float* x, float* y, unsigned m, const ExpertDesc* table, const Route* routes,
              Code gate_code, Workspace ws, FitqPath path, unsigned local_experts, unsigned inter) {
    auto run = [&]<unsigned TP>() {
        constexpr unsigned width = ((Shape::expert_width / 128 + TP - 1) / TP) * 128;
        using Local = MoeShape<Shape::hidden, width, Shape::top_k, Shape::local_experts>;
        return inter == width && fitq_impl<Local>(x,y,m,table,routes,gate_code,ws,path,local_experts);
    };
    return run.template operator()<1>() || run.template operator()<2>() ||
           run.template operator()<3>() || run.template operator()<4>();
}
}
