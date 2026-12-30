// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_twostage_core.cuh"

namespace hdlab::fitq20::gpu {
namespace s8=pf::s8;

// Each packet has one writer. Dispatch by format here only, before GEMM.
template<bool Pair>
__global__ __launch_bounds__(256,2)
void expand_experts(PrefillRoutes routes, s8::Ring ring, unsigned first) {
    const unsigned local=blockIdx.z/(Pair ? 2 : 1), index=first+local;
    if (!ring.hot[index]) return;
    const auto& e=routes.device[index];
    const unsigned p=Pair ? blockIdx.z%2 : 2;
    const auto& w=Pair ? (p ? e.up : e.gate) : e.down;
    auto* out=ring.weights+size_t(2*local+(Pair ? p : 0))*ring.hidden*ring.width;
    dispatch_device(w.code,[&]<Code C>() {
        unsigned lo[4],hi[4];
        S8Codec<C>::read(w,lo,hi);
        pf::store_s8(lo,hi,out,w.cols);
        return DispatchStatus::Ok;
    });
}

struct HotOp {
    PrefillRoutes routes;
    RhtA8Rows compact, down;
    const unsigned* slots;
    const float* weights;
    float* exchange;
    MatrixView y;
    float limit;

    template<bool Pair> static void expand(const HotOp& op,s8::Ring ring,unsigned first,unsigned count,cudaStream_t st) {
        if constexpr (Pair) expand_experts<true><<<dim3(ring.width/128,ring.hidden/64,2*count),256,0,st>>>(op.routes,ring,first);
        else expand_experts<false><<<dim3(ring.hidden/128,ring.width/64,count),256,0,st>>>(op.routes,ring,first);
    }
    template<bool Pair>
    __device__ const int8_t* input() const { return Pair ? compact.xq : down.xq; }

    template<bool Pair,bool Gathered=false> struct Finish {
        const HotOp* op;
        const Fitq20ExpertSlot* e;
        unsigned first;
        unsigned* arrivals;

        __device__ void operator()(unsigned i,int4 z,int4 up) const {
            const unsigned lane=threadIdx.x%32, j=128*blockIdx.x+4*lane;
            const unsigned row=Gathered ? op->slots[first+i] : first+i;
            if constexpr (Pair) {
                const unsigned src=Gathered ? row/op->routes.k : row;
                float4 v=activate_pair(op->compact,op->limit,e,src,j,z,up);
                // Row A8 depends on the maximum over *all* N tiles. Only
                // post-activation rotated floats cross CTA boundaries, in
                // the expired cold partial slab. The last warp quantizes
                // the row in this kernel. No polling or grid-wide barrier.
                const unsigned blocks=op->down.cols/128;
                auto* values=reinterpret_cast<float4*>(op->exchange+size_t(row)*op->down.cols);
                values[j/4]=v;
                __syncwarp();
                unsigned last=0;
                if (!lane) {
                    cuda::atomic_ref<unsigned,cuda::thread_scope_device> counter(arrivals[row]);
                    last=counter.fetch_add(1,cuda::memory_order_acq_rel)+1==blocks;
                }
                if (!__shfl_sync(0xffffffffu,last,0)) return;
                __syncwarp();
                float peak=1.e-8f;
                for (unsigned r=0; r<blocks; ++r) {
                    float4 a=values[32*r+lane];
                    peak=fmaxf(peak,fmaxf(fmaxf(fabsf(a.x),fabsf(a.y)),fmaxf(fabsf(a.z),fabsf(a.w))));
                }
                peak=row8::warp_peak(peak);
                const float inv=__fdiv_rn(127.f,peak);
                auto* dst=reinterpret_cast<unsigned*>(op->down.xq+size_t(row)*op->down.cols);
                int sum=0;
                for (unsigned r=0; r<blocks; ++r)
                    dst[32*r+lane]=pack_a8_4(values[32*r+lane],inv,sum);
                #pragma unroll
                for (int off=16; off; off/=2) sum+=__shfl_xor_sync(0xffffffffu,sum,off);
                if (!lane) {
                    const float scale=__fdiv_rn(peak,127.f);
                    op->down.scales[row]=scale;
                    op->down.weighted_sum[row]=scale*float(sum);
                }
            } else {
                const unsigned slot=op->slots[row];
                const float4 v=s8_result(e->down,op->down,row,j,z);
                auto* dst=reinterpret_cast<float*>(static_cast<uint8_t*>(op->y.data)
                    +size_t(slot/op->routes.k)*op->y.stride_bytes)+j;
                const float p=op->weights[slot];
                auto add=[&](unsigned c,float value) {
                    atomicAdd(dst+c,p*__bfloat162float(__float2bfloat16_rn(value)));
                };
                add(0,v.x); add(1,v.y); add(2,v.z); add(3,v.w);
            }
        }
    };
    template<bool Pair>
    __device__ Finish<Pair> finish(pf::Job job,const s8::Ring& ring) const {
        return {this,routes.device+job.expert,job.first,ring.arrivals};
    }
};

// Use the existing grouped row kernel for cold jobs. Wider codes use the
// same M32 block pipeline with the full packet codec and larger panels.
template<Code C,bool Pair>
struct WideCold {
    static constexpr unsigned code=unsigned(C), codes=unsigned(Code::invalid);
    StreamOp op;
    __device__ bool accept(unsigned) const { return true; }
    template<unsigned T>
    __device__ void run(pf::Job job,const unsigned* slots,unsigned char* storage) const {
        const auto* e=op.routes.device+job.expert;
        const auto* w=Pair ? &e->gate : &e->down;
        const GatherA8 x{Pair ? op.a : op.down,job,slots,Pair ? op.routes.k : 1u,w->cols};
        const BlockCodec<C> codec(w,&e->up);
        if constexpr (Pair)
            pf::grouped_block<T,2,true>(storage,codec,x,FusedA8<true>{e,op.down,nullptr,op.limit,op.out});
        else pf::grouped_block<T,1,true>(storage,codec,x,StorePartial{w,op.out});
    }
};
struct ColdRoutes : PrefillRoutes {
    template<bool Pair> __host__ __device__ static constexpr bool wide(unsigned c) {
        return geometry(Code(c)).W<=24 && PrefillRoutes::wide<Pair>(c);
    }
};
template<bool Pair>
inline void cold_project(const StreamOp& op,pf::DeviceQueue q,pf::Schedule plan,
                         std::span<const Fitq20ExpertSlot> table,cudaStream_t st) {
    constexpr unsigned codes=unsigned(Code::invalid);
    unsigned population[codes]{};
    for (const auto& e:table) ++population[unsigned(Pair ? e.gate.code : e.down.code)];
    pf::sort_experts<ColdRoutes,Pair,codes><<<1,256,0,st>>>(ColdRoutes{op.routes},q);
    const unsigned n=(Pair ? plan.width : plan.hidden)/128;
    for (unsigned c=0; c<codes; ++c) if (population[c]) {
        dispatch_code(Code(c),[&]<Code C>() {
            if constexpr (geometry(C).W<=24) {
                // The original M64 kernel reads the prefix at code+9.
                // Remap just that list by shifting the size pointer.
                ExpertOp<C,Pair,true> tile{op.routes,Pair ? op.a : op.down,op.down,nullptr,op.limit,op.out,0};
                const unsigned workers=std::max(population[c],(8*plan.sms+n-1)/n);
                pf::expert_prefill<32><<<dim3(n,workers),256,pf::panel_bytes(32,geometry(C).W),st>>>(q,tile);
                if constexpr (ColdRoutes::wide<Pair>(unsigned(C))) {
                    auto wide=q;
                    wide.size+=codes-tile.codes;
                    pf::expert_prefill<64><<<dim3(n,workers),256,pf::panel_bytes(64,geometry(C).W),st>>>(wide,tile);
                }
            } else {
                pf::launch_tiles<Pair,false,geometry(C).W>(plan,q,WideCold<C,Pair>{op},population[c],n,st);
            }
            return DispatchStatus::Ok;
        });
    }
}

__global__ void cold_quant(StreamOp op,pf::DeviceQueue q) {
    const unsigned e=blockIdx.y,n=q.counts[e];
    for (unsigned i=blockIdx.x; i<n; i+=gridDim.x) {
        const unsigned s=q.slots[q.cursor[e]-n+i];
        auto v=op.out;
        v.data=static_cast<uint8_t*>(v.data)+size_t(s)*v.stride_bytes;
        v.rows=1;
        v.columns=op.down.cols;
        auto dst=a8_row(op.down,s,v.columns,v.columns);
        rht_a8_whole_token_row<false>(0,v,nullptr,op.routes.device[e].down.rot_in,dst,nullptr,0.f);
        __syncthreads();
    }
}
__global__ void cold_sum(StreamOp op,pf::DeviceQueue q,const float* weights,MatrixView y) {
    const unsigned r=blockIdx.y, j=4*(blockIdx.x*blockDim.x+threadIdx.x);
    if (j>=y.columns) return;
    float4 v{};
    for (unsigned t=0; t<op.routes.k; ++t) {
        const unsigned s=r*op.routes.k+t;
        const int e=op.routes.local(s);
        if (e<0 || !q.counts[e]) continue;
        const float4 x=load_signed_input4(op.out,s,j/4,nullptr);
        v=rht_add4(v,rht_mul4(x,weights[s]));
    }
    auto* dst=static_cast<uint8_t*>(y.data)+size_t(r)*y.stride_bytes;
    reinterpret_cast<float4*>(dst)[j/4]=v;
}

DispatchStatus twostage(StreamOp op,pf::DeviceQueue q,pf::Schedule schedule,
        std::span<const Fitq20ExpertSlot> table, MatrixView y,const float* weights,
        Workspace extra,cudaStream_t st,epilogue::OutputColumns columns,RoutedPath* path,bool enable) {
    using S=DispatchStatus;
    const unsigned slots=schedule.slots,h=schedule.hidden,d=schedule.width,experts=table.size();
    if (experts>32767 || y.dtype!=Dtype::F32 || ((uintptr_t(y.data)|y.stride_bytes|uintptr_t(op.out.data))&15))
        return S::Unsupported;
    for (const auto& e:table)
        if (e.gate.rows!=d || ((uintptr_t(e.gate.s_row)|uintptr_t(e.up.s_row)|uintptr_t(e.down.s_row))&15))
            return S::Unsupported;
    const size_t ax=rht_workspace_bytes(slots,h,h);
    const auto plan=s8::batches(slots,h,d,experts,extra.bytes,ax,op.out.bytes);
    const bool hot=enable && plan.batch && extra.data && !(uintptr_t(extra.data)&255);
    s8::Ring ring{};
    RhtA8Rows compact{};
    if (pf::prepare_queue(op.routes,q,slots,false,st)!=cudaSuccess) return S::Invalid;
    if (hot) {
        if (!bind_rht_workspace(extra,slots,h,h,compact)) return S::Capacity;
        auto* ptr=static_cast<uint8_t*>(extra.data)+ax;
        auto* meta=reinterpret_cast<unsigned*>(ptr);
        ring={meta,meta+experts,meta+2*experts,meta+3*experts,
              reinterpret_cast<pf::Job*>(meta+3*experts+slots),reinterpret_cast<int8_t*>(ptr+plan.queue),
              plan.batch,experts,h,d};
        const char* env=std::getenv("HDLAB_FITQ20_MOE_TWOSTAGE_MIN_M");
        const int minimum=env ? std::atoi(env) : 64;
        s8::partition<<<1,256,0,st>>>(q,ring,minimum>0 ? minimum : 64);
    }
    cold_project<true>(op,q,schedule,table,st);
    cold_quant<<<dim3(64,experts),256,0,st>>>(op,q);
    cold_project<false>(op,q,schedule,table,st);
    cold_sum<<<dim3((h+1023)/1024,y.rows),256,0,st>>>(op,q,weights,y);
    if (hot) {
        HotOp work{op.routes,compact,op.down,q.slots,weights,static_cast<float*>(op.out.data),y,op.limit};
        if (!s8::submit<HotOp>(ring,q,slots,schedule.sms,op.routes.k,op.a,compact,work,st)) return S::Invalid;
        if (path) *path=RoutedPath::TwoStage;
    }
    if (cudaGetLastError()!=cudaSuccess) return S::Invalid;
    for (unsigned i=0; i<columns.count(); ++i)
        if (!columns.submit(columns.at(h,i),columns.at(h,i+1))) return S::Invalid;
    return S::Ok;
}
} // namespace hdlab::fitq20::gpu
