// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_reuse_types.cuh"
#include "quant/fitq20/fitq20_s8.cuh"

namespace hdlab::fitq20::gpu {
// Match the existing normalization tree and retain normalized BF16 for
// the independent indexer. Only the projection consumes the packed view.
template<unsigned Width>
__global__ __launch_bounds__(256,2) void qnorm_rht_a8(__nv_bfloat16* q,const __nv_bfloat16* norm,
        const unsigned* signs,unsigned rotation,RhtA8Rows a) {
    static_assert(Width%256==0);
    __shared__ float sums[256];
    __shared__ __align__(16) __nv_bfloat16 normalized[Width];
    __shared__ float4 rotated[Width/4];
    const unsigned t=threadIdx.x,row=blockIdx.x;
    q+=size_t(row)*Width;
    float ss=0;
    for (unsigned i=t;i<Width;i+=256) ss+=float(q[i])*float(q[i]);
    sums[t]=ss;
    for (unsigned step=128;step;step/=2) {
        __syncthreads();
        if (t<step) sums[t]+=sums[t+step];
    }
    __syncthreads();
    const float inv=rsqrtf(sums[0]/Width+1.e-20f);
    for (unsigned i=t;i<Width;i+=256) normalized[i]=q[i]=float(q[i])*inv*float(norm[i]);
    __syncthreads();
    float peak=1.e-8f;
    for (unsigned i=t;i<Width/4;i+=256) {
        float4 v=load_signed_input4({normalized,2*Width,2*Width,1,Width,16,Dtype::Bf16},0,i,signs);
        warp_fwht_128(v,t%32,rotation);
        rotated[i]=v;
        peak=fmaxf(peak,fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w))));
    }
    sums[t]=peak;
    for (unsigned step=128;step;step/=2) {
        __syncthreads();
        if (t<step) sums[t]=fmaxf(sums[t],sums[t+step]);
    }
    __syncthreads();
    peak=sums[0];
    int sum=0;
    for (unsigned i=t;i<Width/4;i+=256)
        reinterpret_cast<unsigned*>(a.xq)[size_t(row)*(Width/4)+i]=pack_a8_4(rotated[i],__fdiv_rn(127.f,peak),sum);
    __syncthreads();
    sums[t]=float(sum);
    for (unsigned step=128;step;step/=2) {
        __syncthreads();
        if (t<step) sums[t]+=sums[t+step];
    }
    if (!t) {
        const float scale=__fdiv_rn(peak,127.f);
        a.scales[row]=scale;
        a.weighted_sum[row]=scale*sums[0];
    }
}
} // namespace hdlab::fitq20::gpu

namespace hdlab::fitq20::gpu::rope {
namespace sm80 {
#include "quant/fitq20/fitq20_packets.cuh"
}
#include "quant/fitq20/fitq20_stream_codec.cuh"

struct QueryGroup : DenseGroup {
    const int* positions;
    const float* table;
    unsigned head_width;
};
struct Batch { QueryGroup group[1]; RhtA8Rows a[1]; };

template<Code C> struct Reader {
    __device__ static void read(const Fitq20Weight& w, unsigned (&lo)[4], unsigned (&hi)[4]) {
        const size_t panel = size_t(blockIdx.x)*(w.cols/64)+blockIdx.y;
        StreamCodec<C,false> codec;
        codec.unpack(static_cast<const uint8_t*>(w.data)+panel*codec.half_bytes,lo,hi);
    }
};
struct Finish {
    const QueryGroup* g;
    const RhtA8Rows* a;
    unsigned first, col;
    __device__ void operator()(unsigned i, int4 z, int4) const {
        const unsigned j = col+4*(threadIdx.x%32), row = first+i;
        auto* dst = static_cast<__nv_bfloat16*>(g->output.data)+size_t(row)*(g->output.stride_bytes/2)+j;
        auto v = s8_result(g->weight,*a,row,j,z);
        const int k = int(j%g->head_width)+64-int(g->head_width);
        if (k < 0) return pf::store_bf16x4(dst,v);
        // Preserve both BF16 boundaries of the unfused interleaved tail.
        const auto* cs = g->table + 64*g->positions[row]+k/2;
        auto pair = [&](float x, float y, int p) {
            auto xy = __bfloat1622float2(__floats2bfloat162_rn(x,y));
            const float c=cs[p], s=cs[32+p];
#if HDLAB_FAST_FMAD
            return __floats2bfloat162_rn(fmaf(xy.x,c,-xy.y*s), fmaf(xy.x,s,xy.y*c));
#else
            return __floats2bfloat162_rn(xy.x*c-xy.y*s, xy.x*s+xy.y*c);
#endif
        };
        auto* out = reinterpret_cast<__nv_bfloat162*>(dst);
        out[0] = pair(v.x,v.y,0);
        out[1] = pair(v.z,v.w,1);
    }
};

template<unsigned I=0>
inline cudaError_t expand(Code code, const Batch& b, int8_t* weights, cudaStream_t stream) {
    if constexpr (I == unsigned(Code::invalid)) return cudaErrorInvalidValue;
    else {
        if (unsigned(code)!=I) return expand<I+1>(code,b,weights,stream);
        const auto& w = b.group[0].weight;
        pf::dense_expand<Batch,Reader<Code(I)>><<<dim3(w.rows/128,w.cols/64),256,0,stream>>>(b,weights);
        return cudaGetLastError();
    }
}
inline DispatchStatus project(const DenseGroup& group, Workspace ws, const int* pos,
                              const float* table, unsigned head_width,const __nv_bfloat16* norm=nullptr) {
    using S = DispatchStatus;
    const auto& w = group.weight;
    const unsigned m=group.input.rows, n=w.rows, k=w.cols;
    const size_t ax=rht_workspace_bytes(m,k,k);
    if (!w.valid() || !pos || !table || !ws.data || !w.layout || w.layout!=1 || m<64 ||
        head_width<64 || head_width%128 || n%head_width || (n|k)%128 ||
        !w.rot_in || 128%w.rot_in || !w.rot_out || 128%w.rot_out ||
        ((uintptr_t(w.data)|uintptr_t(w.s_row))&15) || (uintptr_t(ws.data)&255) ||
        group.input.columns!=k || group.output.columns!=n || group.output.rows!=m ||
        group.input.dtype!=Dtype::Bf16 || group.output.dtype!=Dtype::Bf16 ||
        group.input.stride_bytes!=2ull*k || group.output.stride_bytes!=2ull*n ||
        ax+size_t(n)*k>ws.bytes) return S::Unsupported;
    Batch b{{{group,pos,table,head_width}},{}};
    if (norm) {
        if (k!=1280 || !bind_rht_workspace(ws,m,k,k,b.a[0])) return S::Unsupported;
        qnorm_rht_a8<1280><<<m,256,0,static_cast<cudaStream_t>(ws.stream)>>>(
            static_cast<__nv_bfloat16*>(group.input.data),norm,w.sign_in,w.rot_in,b.a[0]);
        if (cudaGetLastError()!=cudaSuccess) return S::Invalid;
    } else {
        auto rc = prequant_rht_a8(group.input,w.sign_in,w.rot_in,k,ws,b.a[0]);
        if (rc!=S::Ok) return rc;
    }
    auto* weights = static_cast<int8_t*>(ws.data)+ax;
    auto st = static_cast<cudaStream_t>(ws.stream);
    if (expand(w.code,b,weights,st)!=cudaSuccess) return S::Invalid;
    const dim3 grid(n/128,(m+127)/128);
    const char* flag = std::getenv("HDLAB_FITQ20_DENSE_FUSED_IMMA");
    if (flag && *flag=='0') pf::s8::dense_s8_imma<2,Batch,Finish><<<grid,256,0,st>>>(b,weights);
    else pf::s8::dense_s8_imma<3,Batch,Finish><<<grid,256,0,st>>>(b,weights);
    return cudaGetLastError()==cudaSuccess ? S::Ok : S::Invalid;
}
} // namespace hdlab::fitq20::gpu::rope
