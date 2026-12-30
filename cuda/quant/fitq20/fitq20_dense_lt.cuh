// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_s8.cuh"

namespace hdlab::fitq20 {
namespace gpu {
template<Code C> struct S8Codec {
    static constexpr float centre = effective_centre(C);
    __device__ static void read(const Fitq20Weight& w, unsigned (&lo)[4], unsigned (&hi)[4]) {
        const unsigned warp = threadIdx.x/32, lane = threadIdx.x%32;
        sm80::SlicePlan<C> plan;
        plan.init(warp,32*sm80::packet_bytes<C>());
        const size_t panel = size_t(blockIdx.x)*(w.cols/64)+blockIdx.y;
        const auto* p = static_cast<const uint8_t*>(w.data) + panel*128*geometry(C).W;
        const auto s = sm80::load_slice_fast<C>(p + lane*sm80::packet_bytes<C>(),plan);
        sm80::decode_slice_mma<C>(s,warp,plan.sh,lo,hi);
    }
};

__global__ void dense_shared_activation(__nv_bfloat16* gate, const __nv_bfloat16* up,
        unsigned size, const __grid_constant__ Fitq20ExpertSlot e, float limit) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < size) gate[i] = __float2bfloat16_rn(active_column(e,i%e.gate.rows) ?
        swiglu_bf16(__bfloat162float(gate[i]),__bfloat162float(up[i]),limit) : 0.f);
}
inline DispatchStatus dense_i8(sm80::DenseBatch& batch, Workspace ws, unsigned count,
                               bool same, bool reuse, const RhtA8Rows* basis) {
    using S = DispatchStatus;
    const auto& g = batch.group[0];
    const auto& w = g.weight;
    const unsigned m = g.input.rows, n = w.rows, k = w.cols;
    if (k > 131072) return S::Unsupported;
    for (unsigned i=0; i<count; ++i)
        if (uintptr_t(batch.group[i].weight.s_row)&15) return S::Unsupported;
    const unsigned inputs = same ? 1 : count;
    const size_t ax = rht_workspace_bytes(m,k,k), pack = size_t(n)*k*count;
    if (ax*inputs+pack > ws.bytes) return S::Capacity;
    const char* flag = std::getenv("HDLAB_FITQ20_DENSE_FUSED_IMMA");
    auto* weights = static_cast<int8_t*>(ws.data)+ax*inputs;
    const auto st = static_cast<cudaStream_t>(ws.stream);
    for (unsigned i=0; i<inputs; ++i) {
        const auto& v = batch.group[i];
        Workspace part{static_cast<uint8_t*>(ws.data)+ax*i,ax,st};
        if (basis) {
            if (inputs!=1 || basis->cols!=k || basis->rows!=m || basis->b_a8!=k)
                return S::Unsupported;
            batch.a[i]=*basis;
        } else if (reuse) {
            if (!bind_rht_workspace(part,m,k,k,batch.a[i])) return S::Capacity;
        } else {
            auto rc = prequant_rht_a8(v.input,v.weight.sign_in,v.weight.rot_in,k,part,batch.a[i]);
            if (rc != S::Ok) return rc;
        }
    }
    for (unsigned i=inputs; i<count; ++i) batch.a[i] = batch.a[0];
    auto rc = dispatch_code(w.code,[&]<Code C>() {
        fitq20::prefill::dense_expand<sm80::DenseBatch,S8Codec<C>>
            <<<dim3(n/128,k/64,count),256,0,st>>>(batch,weights);
        return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
    });
    if (rc != S::Ok) return rc;
    // Both settings fuse the entire conversion. Compare double buffering
    // against the BM128 three-stage pipeline without changing precision.
    auto launch=[&]<unsigned Stages>() {
        pf::s8::dense_s8_imma<Stages,sm80::DenseBatch,DenseFinish>
            <<<dim3(n/128,(m+127)/128,count),256,0,st>>>(batch,weights);
        return cudaGetLastError()==cudaSuccess ? S::Ok : S::Invalid;
    };
    return flag && *flag=='0' ? launch.template operator()<2>() : launch.template operator()<3>();
}
} // namespace gpu

// Preserve the existing opaque enable token without any per-rank allocation.
void* create_dense_plan() {
    static unsigned enabled;
    return &enabled;
}
void destroy_dense_plan(void*) {}

DispatchStatus plan2_dense(void* handle, std::span<const DenseGroup> groups, Workspace ws,
                           bool reuse, bool allow_int8, bool* used_int8, Workspace, const RhtA8Rows* basis) {
    if (used_int8) *used_int8 = false;
    using S = DispatchStatus;
    gpu::sm80::DenseBatch batch{};
    if (!handle || groups.empty() || groups.size() > std::size(batch.group)) return S::Unsupported;
    const auto& first = groups.front();
    const auto& w = first.weight;
    const unsigned count = groups.size(), m = first.input.rows, n = w.rows, k = w.cols;
    if (m < 64 || m > 65535u*128u || !n || !k || (n|k)%128 || k/64 > 65535 || n/1024 > 65534 ||
        !ws.data || (uintptr_t(ws.data)&255)) return S::Unsupported;
    const auto addr = [](const auto& mat){ return uintptr_t(mat.data); };
    const auto stride = count == 1 ? 0 : addr(groups[1].output)-addr(first.output);
    bool same = true;
    for (unsigned i=0; i<count; ++i) {
        const auto& g = groups[i];
        const auto& v = g.weight;
        if (!v.valid() || v.rows != n || v.cols != k || v.code != w.code || v.layout != 1 ||
            ((addr(g.input)|addr(g.output)|g.input.stride_bytes|g.output.stride_bytes)&7) ||
            (uintptr_t(v.data)&15) || !v.rot_in || v.rot_in > 128 || 128%v.rot_in ||
            !v.rot_out || v.rot_out > 128 || 128%v.rot_out ||
            g.input.dtype != Dtype::Bf16 || g.output.dtype != Dtype::Bf16 ||
            !gpu::valid_matrix_view(g.input,m,k) || !gpu::valid_matrix_view(g.output,m,n) ||
            g.output.stride_bytes != first.output.stride_bytes ||
            addr(g.output) != addr(first.output) + i*stride || (stride&15) ||
            (count > 1 && stride < 2ull*n)) return S::Unsupported;
        same &= g.input.data == first.input.data && v.sign_in == w.sign_in &&
                v.rot_in == w.rot_in && g.input.stride_bytes == first.input.stride_bytes;
        batch.group[i] = g;
    }
    const auto rc=gpu::dense_i8(batch,ws,count,same,reuse && allow_int8,basis);
    if (used_int8) *used_int8=rc==S::Ok;
    return rc;
}

DispatchStatus plan2_shared(void* handle, MatrixView x, MatrixView y, const Fitq20ExpertSlot& e,
                            float limit, Workspace ws, MatrixView gate, MatrixView up, bool* used_int8, const RhtA8Rows* basis) {
    if (used_int8) *used_int8 = false;
    if (gate.stride_bytes != 2ull*gate.columns || up.stride_bytes != 2ull*up.columns ||
        e.up.code != e.gate.code || e.gate.rot_in != e.up.rot_in ||
        e.gate.sign_in != e.up.sign_in || gate.columns != e.gate.rows ||
        up.columns != gate.columns || x.columns != e.gate.cols || y.columns != e.down.rows ||
        e.down.cols != gate.columns) return DispatchStatus::Unsupported;
    const DenseGroup gu[]{{x,gate,e.gate},{x,up,e.up}};
    bool pair_i8 = false, down_i8 = false;
    auto rc = plan2_dense(handle,gu,ws,false,true,&pair_i8,{},basis);
    if (rc != DispatchStatus::Ok) return rc;
    const auto size = x.rows*gate.columns;
    gpu::dense_shared_activation<<<(size+255)/256,256,0,static_cast<cudaStream_t>(ws.stream)>>>(
        static_cast<__nv_bfloat16*>(gate.data),static_cast<__nv_bfloat16*>(up.data),size,e,limit);
    const DenseGroup down{gate,y,e.down};
    rc = plan2_dense(handle,{&down,1},ws,false,true,&down_i8);
    if (used_int8) *used_int8 = pair_i8 && down_i8;
    return rc;
}
} // namespace hdlab::fitq20
