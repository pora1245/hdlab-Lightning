#include "dsv41_fitq_loader.hpp"
#include "quant/fitq10/fitq10_routed_projection.cuh"

namespace hdlab::dsv41 {
namespace {
using namespace fitq10;
using namespace fitq10::routed;
using Shape = MoeShape<5120,2304,6,128>;

MatrixView matrix(float* data, unsigned rows, unsigned cols) {
    return {data, 4ull*rows*cols, 4ull*cols, rows, cols, 16, Dtype::F32};
}

template<Code C, bool Gate>
void project(const ExpertDesc* table, const Route* routes, Queue* q, unsigned slots,
             RhtRows rows, float* raw, float* dst, bool stream_weights, cudaStream_t st) {
    constexpr unsigned width = Gate ? 2304 : 5120;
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
    const auto b = routed_bytes(m,6,5120,2304);
    return b.queues ? b.queues + b.scratch + 32 + uint64_t(m)*6*5120*4 : 0;
}

bool fitq_moe(float* x, float* y, unsigned m, const ExpertDesc* table, const Route* routes,
              Code gate_code, Workspace ws, FitqPath path) {
    const auto need = fitq_bytes(m);
    if (!need || ws.bytes < need || !ws.data || !table || !routes || !x || !y ||
        (uintptr_t(ws.data)&15) || (uintptr_t(y)&15) ||
        (gate_code != Code::t2p5 && gate_code != Code::t3)) return false;
    const unsigned slots = 6*m;
    auto st = static_cast<cudaStream_t>(ws.stream);
    auto* q = m == 1 ? nullptr : static_cast<Queue*>(ws.data);
    auto* a = static_cast<int8_t*>(ws.data)+((slots*routed_queue_bytes_per_slot+15u)&~15u);
    auto* b = a+m*5120;
    auto* stats = reinterpret_cast<float*>(b+slots*2304);
    RhtRows in{a,stats,reinterpret_cast<int*>(stats+m),5120,m};
    RhtRows mid{b,stats+2*m,reinterpret_cast<int*>(stats+2*m+slots),2304,slots};
    float* h = stats+((2*(m+slots)+3u)&~3u);
    float* down = h+slots*2304;
    float* raw = down+slots*5120;
    // Eight-row tasks. A token has at most one route per local expert.
    if (q && m <= 8) {
        group_decode_routes<128,6,8,18><<<1,decode_threads<128,6>,0,st>>>(routes,slots,q,table
#if HDLAB_FAST_FMAD
            ,nullptr
#endif
        );
    } else if (q) {
        group_routes<128,6,8><<<1,decode_threads<128,6>,0,st>>>(routes,slots,q,table);
    }
    rht_reference<Shape><<<m,128,0,st>>>(matrix(x,m,5120),table,routes,in,false);
    if (gate_code == Code::t2p5)
        project<Code::t2p5,true>(table,routes,q,slots,in,raw,h,path == FitqPath::StreamBoth,st);
    else
        project<Code::t3,true>(table,routes,q,slots,in,raw,h,path == FitqPath::StreamBoth,st);
    rht_reference<Shape><<<slots,128,0,st>>>(matrix(h,slots,2304),table,routes,mid,true);
    project<Code::t3,false>(table,routes,q,slots,mid,raw,down,path != FitqPath::Gemv,st);
    fitq10::routed::moe_combine<Shape><<<dim3(5,m),256,0,st>>>(down,routes,y);
    return cudaGetLastError() == cudaSuccess;
}
}
