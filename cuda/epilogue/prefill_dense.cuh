// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "epilogue/rope_dense.cuh"
#include "quant/fitq20/fitq20_prefill_concat.cuh"
#include "comm/q8_encode.cuh"
#include "comm/tp_fused.cuh"

namespace hdlab::fitq20::gpu {
inline bool dense_compatible(const DenseGroup& g) {
    const auto& w=g.weight;
    return w.valid() && w.layout==1 && g.input.rows>=64 && g.input.rows==g.output.rows &&
           w.rows==g.output.columns && w.cols==g.input.columns && !(w.rows%128 || w.cols%128) &&
           w.cols<=131072 && w.rot_in && !(128%w.rot_in) && w.rot_out && !(128%w.rot_out) &&
           g.input.dtype==Dtype::Bf16 && g.output.dtype==Dtype::Bf16 &&
           g.input.stride_bytes==2ull*w.cols && g.output.stride_bytes==2ull*w.rows &&
           !((uintptr_t(w.data)|uintptr_t(w.s_row))&15);
}

struct ConcatBatch { DenseGroup group[2]; RhtA8Rows a[1]; };
inline DispatchStatus concat_dense(const DenseGroup& q,const DenseGroup& kv,Workspace ws,const RhtA8Rows* basis) {
    using S=DispatchStatus;
    const unsigned m=q.input.rows,k=q.weight.cols,n=q.weight.rows+kv.weight.rows;
    const size_t ax=rht_workspace_bytes(m,k,k);
    if (!dense_compatible(q) || !dense_compatible(kv) || q.input.data!=kv.input.data ||
        q.weight.sign_in!=kv.weight.sign_in || q.weight.rot_in!=kv.weight.rot_in ||
        kv.input.rows!=m || kv.weight.cols!=k || !ws.data || ax+size_t(n)*k>ws.bytes) return S::Unsupported;
    ConcatBatch pair{{q,kv},{}};
    if (basis && basis->rows==m && basis->cols==k && basis->b_a8==k) pair.a[0]=*basis;
    else {
        auto rc=prequant_rht_a8(q.input,q.weight.sign_in,q.weight.rot_in,k,ws,pair.a[0]);
        if (rc!=S::Ok) return rc;
    }
    auto* weights=static_cast<int8_t*>(ws.data)+ax;
    auto st=static_cast<cudaStream_t>(ws.stream);
    size_t offset=0;
    for (const auto& g:pair.group) {
        rope::Batch b{{{g,nullptr,nullptr,0}},{}};
        if (rope::expand(g.weight.code,b,weights+offset,st)!=cudaSuccess) return S::Invalid;
        offset+=size_t(g.weight.rows)*k;
    }
    pf::s8::dense_concat<ConcatBatch,DenseFinish><<<dim3(n/128,(m+127)/128),256,0,st>>>(pair,weights);
    return cudaGetLastError()==cudaSuccess ? S::Ok : S::Invalid;
}

struct WireGroup : DenseGroup {
    unsigned *wire,offset,width;
    comm::TpFusedRing ring;
};
struct WireBatch { WireGroup group[1]; RhtA8Rows a[1]; };
struct DenseQ8Finish {
    const WireGroup* g;
    const RhtA8Rows* a;
    unsigned first,col;
    __device__ void operator()(unsigned i,int4 z,int4) const {
        const unsigned row=first+i,j=col+4*(threadIdx.x%32),d=g->offset+j;
        // Keep the BF16 store/load boundary numerically, even though y is dead.
        const auto x=epilogue::MoeSlots::rounded(s8_result(g->weight,*a,row,j,z));
        const auto packet=comm::rows::encode(x);
        const auto at=comm::rows::ce_index(a->rows,g->width,row,d);
        g->wire[at.data]=packet.data;
        if (!(d%64)) g->wire[at.scale]=__float_as_uint(packet.scale);
        if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w))
            for (unsigned p=0;p<g->ring.tp_size;++p)
                comm::rows::SystemWord<unsigned>(*g->ring.local_abort[p]).store(1,cuda::memory_order_release);
    }
};

inline DispatchStatus dense_q8_columns(const DenseGroup& g,Workspace ws,comm::Q8Columns& sender,unsigned parts) {
    using S=DispatchStatus;
    const unsigned m=g.input.rows,k=g.weight.cols,n=g.weight.rows;
    const auto columns=sender.output(parts);
    const auto st=static_cast<cudaStream_t>(ws.stream);
    const size_t ax=rht_workspace_bytes(m,k,k);
    if (!dense_compatible(g) || !columns.supported(n) || sender.ring.width!=n ||
        m>sender.ring.q8.capacity || !ws.data || ax+size_t((n/128+columns.count()-1)/columns.count())*128*k>ws.bytes)
        return S::Unsupported;
    WireBatch b{{{g,sender.wire_data(),0,n,sender.ring}},{}};
    auto rc=prequant_rht_a8(g.input,g.weight.sign_in,g.weight.rot_in,k,ws,b.a[0]);
    if (rc!=S::Ok) return rc;
    auto* weights=static_cast<int8_t*>(ws.data)+ax;
    for (unsigned i=0;i<columns.count();++i) {
        const unsigned first=columns.at(n,i),end=columns.at(n,i+1);
        auto& part=b.group[0];
        part.offset=first;
        if (!row_window(g.weight,first,end-first,part.weight)) return i ? S::Invalid : S::Unsupported;
        rope::Batch expand{{{part,nullptr,nullptr,0}},{}};
        if (rope::expand(part.weight.code,expand,weights,st)!=cudaSuccess) return S::Invalid;
        pf::s8::dense_s8_imma<3,WireBatch,DenseQ8Finish>
            <<<dim3((end-first)/128,(m+127)/128),256,0,st>>>(b,weights);
        sender.encoded=true;
        if (cudaGetLastError()!=cudaSuccess || !columns.submit(first,end)) return S::Invalid;
    }
    return S::Ok;
}

} // namespace hdlab::fitq20::gpu
