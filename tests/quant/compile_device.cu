// Compile-only exercise of plugin-side epilogue and codec instantiations.
#include "quant/fitq10/fitq10_rht.cuh"
#include "quant/fitq10/fitq10_routed_projection.cuh"
#include "quant/common/dispatch.hpp"
#include "quant/fp8/fp8.hpp"
#include "quant/rht_kv/rht_kv.cuh"

#ifdef __CUDACC__
namespace hdlab::quant {

// Exercise both partial and full sets of list-owning warps without a model header.
template<unsigned Experts, unsigned TopK>
void check_route_queue(const Route* routes, fitq10::routed::Queue* queue,
                       const fitq10::ExpertDesc* table) {
    using namespace fitq10::routed;
    constexpr unsigned slots = 256 * TopK;
    route_counts<Experts,TopK><<<route_chunks<TopK>(slots),Experts>>>(routes,slots,queue);
    group_routes<Experts,TopK,32,true><<<1,Experts>>>(routes,slots,queue,table);
    route_scatter<Experts,TopK><<<(slots+127)/128,128>>>(routes,slots,queue);
    group_decode_routes<Experts,TopK,16><<<1,Experts>>>(routes,32*TopK,queue,table
#if HDLAB_FAST_FMAD
        ,nullptr
#endif
    );
}
template void check_route_queue<288,8>(const Route*,fitq10::routed::Queue*,const fitq10::ExpertDesc*);
template void check_route_queue<384,6>(const Route*,fitq10::routed::Queue*,const fitq10::ExpertDesc*);

// Read a rotated row, apply the output transform, then replace it with a
// newly rotated input. Each lane group has its own row and FP32 vector.
template<unsigned D, unsigned Slots>
__device__ __forceinline__ void check_codec(rht_kv::Planes<D, Slots>& planes, unsigned t, float* x) {
    rht_kv::Warp<D> v;
    if (!v.load_rotated(planes, t)) return;
    v.inverse();
    const unsigned offset = t * D + 16 * v.lane();
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        const float input = x[offset + j];
        x[offset + j] = v.values[j];
        v.values[j] = input;
    }
    v.rotate();
    v.store_rotated(planes, t);
}

using Window = rht_kv::Ring<128, 4096, 16>;
__global__ void check_rht_128(Window* ring, uint64_t pos, float* x) {
    check_codec(*ring, Window::slot(pos + cta_thread() / rht_kv::Warp<128>::width), x);
}
__global__ void check_rht_256(rht_kv::Page<256>* page, float* x) {
    check_codec(*page, cta_thread() / rht_kv::Warp<256>::width, x);
}
__global__ void check_rht_512(rht_kv::Page<512>* page, float* x) {
    check_codec(*page, cta_thread() / rht_kv::Warp<512>::width, x);
}

DispatchStatus check_ops(MatrixView x, std::span<const Route> routes,
                         std::span<const WeightView> w, MatrixView y, Workspace s) {
    auto result = MoE<QuantFormatId::FitqPacked>(x, routes, w, y, s, ClampedSwiGLUEpilogue{10.f});
    if (result != DispatchStatus::Ok) return result;
    return Linear<QuantFormatId::Bf16>(x, w.front(), y, s, SwiGLUEpilogue{});
}
DispatchStatus check_mixed(MatrixView x, std::span<const Route> routes,
                           std::span<const WeightView> w, MatrixView y, Workspace s) {
    return bucketed_moe(x, routes, w, y, s);
}
} // namespace hdlab::quant
#endif
