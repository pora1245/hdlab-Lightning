// Compile only. Never link this copy of the sampler into the backend.
#include "core/int8_mma.cuh"
#include "core/bf16_gemv.cuh"
#include "core/sampling_parallel.cuh"
#include "core/router_topk.cuh"
#include "quant/fitq10/fitq10_route_queue.cuh"
#include "quant/fitq10/fitq10_moe_common.cuh"

namespace hdlab::compile_test {
using namespace fitq10::routed;

template<unsigned Experts, unsigned K>
__global__ void select_row(const float* probabilities, Route* routes) {
    __shared__ detail::RouterWinner candidates[Experts/32*K];
    detail::router_select_warps<Experts,K>(probabilities[threadIdx.x],candidates,routes);
}

// Rotation sizes are descriptor fields in production. Exercise the whole-row
// transform here, including rotations wider than the decode warp-pair path.
template<unsigned In, unsigned Out>
__global__ void rotate(MatrixView x, const fitq10::ExpertDesc* table, RhtRows y, float* z) {
    __shared__ RhtTile tile;
    __shared__ float values[8][M_CTA];
    auto w = table[0].gate_up;
    w.rot_in = In;
    w.rot_out = Out;
    rht_whole_row_i8(tile,x,blockIdx.x,w,y);
    for (unsigned i = threadIdx.x; i < 8*M_CTA; i += blockDim.x)
        values[i/M_CTA][i%M_CTA] = z[i];
    smem_h_out(values,w.rot_out);
    __syncthreads();
    for (unsigned i = threadIdx.x; i < 8*M_CTA; i += blockDim.x)
        z[i] = values[i/M_CTA][i%M_CTA];
}

template<unsigned E, unsigned K, unsigned In, unsigned Out, unsigned Hidden, unsigned Width>
void check(const float* scores, Route* routes, Queue* queue, const fitq10::ExpertDesc* table,
           MatrixView input, RhtRows rows, float* output) {
    constexpr unsigned slots = 256*K;
    select_row<E,K><<<1,E>>>(scores,routes);
    router_topk_kernel<E,K,true><<<1,128>>>(scores,routes);
    router_topk_kernel<E,K,false><<<256,128>>>(scores,routes);
    route_counts<E,K><<<route_chunks<K>(slots),E>>>(routes,slots,queue);
    group_routes<E,K,32,true><<<1,E>>>(routes,slots,queue,table);
    route_scatter<E,K><<<slots/128,128>>>(routes,slots,queue);
    group_decode_routes<E,K,16><<<1,E>>>(routes,32*K,queue,table,nullptr);
    rotate<In,Out><<<1,256>>>(input,table,rows,output);
    using Shape = MoeShape<Hidden,Width,K>;
    rht_hq<Shape,false><<<1,rht_hq_threads<Shape,false>()>>>(input,table,routes,rows);
    rht_hq<Shape,true><<<1,rht_hq_threads<Shape,true>()>>>(input,table,routes,rows);
    bf16_gemv::launch_packed<false>(nullptr,8,16,E,Hidden,scores,scores,nullptr,output);
}

void compile_models() {
    check<512,10,512,128,2560,640>(nullptr,nullptr,nullptr,nullptr,{},{},nullptr);
    check<288,8,1024,128,6144,2048>(nullptr,nullptr,nullptr,nullptr,{},{},nullptr);
    check<384,6,512,128,4096,2048>(nullptr,nullptr,nullptr,nullptr,{},{},nullptr);
}
} // namespace hdlab::compile_test
