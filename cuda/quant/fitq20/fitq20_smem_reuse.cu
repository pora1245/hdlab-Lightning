// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_reuse_types.cuh"
#include "quant/fitq20/fitq20_expert_prefill.cuh"
#include "quant/fitq20/fitq20_dense_lt_core.cuh"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include "quant/fitq20/fitq20_smem_reuse.cuh"

namespace hdlab::fitq20::gpu {
namespace sm80 {
#include "quant/fitq20/fitq20_packets.cuh"
}
namespace s8=pf::s8;

// The row dot uses one common activation scale across K. Carry the
// exact block peak separately and encode signed distances to it in
// 24 bits. Split planes keep every warp load/store naturally aligned.
struct RowBridge {
    unsigned* peaks;
    void* data;
    __device__ void emit(RhtA8Rows a,unsigned row,unsigned j,float4 v) const {
        const unsigned lane=threadIdx.x%32;
        const float peak=row8::warp_peak(fmaxf(1.e-8f,fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),
                                                              fmaxf(fabsf(v.z),fabsf(v.w)))));
        const size_t idx=(size_t(row)*a.cols+j)/4;
        if (a.cols==128) {
            int sum=0;
            reinterpret_cast<unsigned*>(a.xq)[idx]=pack_a8_4(v,__fdiv_rn(127.f,peak),sum);
            #pragma unroll
            for (int n=16;n;n/=2) sum+=__shfl_xor_sync(0xffffffffu,sum,n);
            if (!lane) {
                a.scales[row]=__fdiv_rn(peak,127.f);
                a.weighted_sum[row]=a.scales[row]*float(sum);
            }
            return;
        }
        if (!lane) peaks[idx/32]=__float_as_uint(peak);
        auto round=[&](float x){ return s8::pack_delta(__float_as_uint(x),__float_as_uint(peak)); };
        const unsigned x=round(v.x),y=round(v.y),z=round(v.z),w=round(v.w);
        reinterpret_cast<ushort4*>(data)[idx]=make_ushort4(x,y,z,w);
        auto* hi=reinterpret_cast<uchar4*>(static_cast<unsigned short*>(data)+size_t(a.rows)*a.cols);
        hi[idx]=make_uchar4(x>>16,y>>16,z>>16,w>>16);
    }
};

__global__ void finish_rows(PrefillRoutes routes,RowBridge src,RhtA8Rows a) {
    const unsigned row=blockIdx.x,t=threadIdx.x,lane=t%32;
    if (routes.local(row)<0) return;
    const unsigned blocks=a.cols/128;
    float peak=1.e-8f;
    for (unsigned i=lane;i<blocks;i+=32)
        peak=fmaxf(peak,__uint_as_float(src.peaks[size_t(row)*blocks+i]));
    peak=row8::warp_peak(peak);
    const float inv=__fdiv_rn(127.f,peak);
    const auto* hi=reinterpret_cast<const uchar4*>(static_cast<unsigned short*>(src.data)+size_t(a.rows)*a.cols);
    int sum=0;
    for (unsigned i=t;i<a.cols/4;i+=blockDim.x) {
        const size_t idx=size_t(row)*(a.cols/4)+i;
        const ushort4 l=reinterpret_cast<const ushort4*>(src.data)[idx];
        const uchar4 h=hi[idx];
        const unsigned base=src.peaks[idx/32];
        auto unpack=[&](unsigned lo,unsigned top){
            return __uint_as_float(s8::unpack_delta(lo|(top<<16),base));
        };
        const float4 v=make_float4(unpack(l.x,h.x),unpack(l.y,h.y),unpack(l.z,h.z),unpack(l.w,h.w));
        reinterpret_cast<unsigned*>(a.xq)[idx]=pack_a8_4(v,inv,sum);
    }
    __shared__ int sums[8];
    #pragma unroll
    for (int n=16;n;n/=2) sum+=__shfl_xor_sync(0xffffffffu,sum,n);
    if (!lane) sums[t/32]=sum;
    __syncthreads();
    if (t<32) {
        sum=lane<8 ? sums[lane] : 0;
        #pragma unroll
        for (int n=4;n;n/=2) sum+=__shfl_xor_sync(0xffffffffu,sum,n);
        if (!lane) {
            const float scale=__fdiv_rn(peak,127.f);
            a.scales[row]=scale;
            a.weighted_sum[row]=scale*float(sum);
        }
    }
}

template<Code C>
struct ReuseCodec {
    using Plan=sm80::SlicePlan<C>;
    static constexpr unsigned bytes=128*geometry(C).W;
    static constexpr unsigned block_bytes=256*geometry(reuse_cap(C)).W;
    const Fitq20Weight *first,*second;
    unsigned tile;
    __device__ const uint8_t* data(unsigned p) const {
        const auto* w=p ? second : first;
        return static_cast<const uint8_t*>(w->data)+size_t(tile)*(w->cols/64)*bytes;
    }
    __device__ static void prepare(Plan& plan,unsigned group) {
        plan.init(group,32*sm80::packet_bytes<C>());
    }
    __device__ static void unpack(const Plan& plan,const uint8_t* src,unsigned group,
                                  unsigned (&lo)[4],unsigned (&hi)[4]) {
        const auto frag=sm80::load_slice_fast<C,true>(src+(threadIdx.x%32)*sm80::packet_bytes<C>(),plan);
        sm80::decode_slice_mma<C>(frag,group,plan.sh,lo,hi);
    }
};

template<bool Pair,unsigned T>
struct ReuseOp {
    ReuseArgs op;
    RowBridge bridge;
    unsigned first_tile,tiles;
    static constexpr unsigned P=Pair ? 2 : 1,threads=P*2*T;
    template<Code C>
    using Panel=s8::ReusePanel<T,P,ReuseCodec<C>::block_bytes/2>;
    static constexpr unsigned bytes(bool wide) {
        return wide ? sizeof(Panel<Code::plain8>) : sizeof(Panel<Code::fq3>);
    }
    __device__ __forceinline__ void run(uint4* ptr,pf::Job job,unsigned n,const unsigned* slots) const {
        const auto* e=op.routes.device+job.expert;
        const auto* w=Pair ? &e->gate : &e->down;
        const GatherA8 x{Pair ? op.compact : op.down,job,slots,Pair ? op.routes.k : 1u,w->cols};
        // The CTA agrees on one code. In particular Q3/fq2p5 never
        // evaluates a device switch or recomputes packet offsets inside K.
        dispatch_device(w->code,[&]<Code C>() {
            const ReuseCodec<C> codec{w,&e->up,first_tile+n};
            auto& s=*reinterpret_cast<Panel<C>*>(ptr);
            s8::reuse_product(s,codec,x,[&](unsigned i,int4 z,int4 u) {
                const unsigned slot=x.slot(i),j=128*codec.tile+4*(threadIdx.x%32);
                if constexpr (Pair) {
                    bridge.emit(op.down,slot,j,activate_pair(op.compact,op.limit,e,slot/op.routes.k,j,z,u));
                } else {
                    auto* dst=static_cast<uint8_t*>(op.out.data)+size_t(slot)*op.out.stride_bytes;
                    pf::store_bf16x4(reinterpret_cast<__nv_bfloat16*>(dst)+j,s8_result(*w,op.down,slot,j,z));
                }
            });
            return DispatchStatus::Ok;
        });
    }
};
static_assert(ReuseOp<true,128>::bytes(false)==68*1024);
static_assert(ReuseOp<false,256>::bytes(false)==70*1024);

DispatchStatus smem_reuse(ReuseArgs op,pf::DeviceQueue q,pf::Schedule plan,
        std::span<const Fitq20ExpertSlot> table,MatrixView y,const float* weights,
        unsigned* peaks,cudaStream_t st,epilogue::OutputColumns columns,RoutedPath* path) {
    using S=DispatchStatus;
    if (3ull*plan.width*plan.slots>op.out.bytes || (uintptr_t(op.out.data)&15)) return S::Unsupported;
    bool wide[2]{};
    for (const auto& e:table) {
        wide[0]|=reuse_cap(e.gate.code)==Code::plain8;
        wide[1]|=reuse_cap(e.down.code)==Code::plain8;
        if (e.gate.rows!=plan.width || ((uintptr_t(e.gate.s_row)|uintptr_t(e.up.s_row)|uintptr_t(e.down.s_row))&15))
            return S::Unsupported;
    }
    const unsigned experts=table.size(),cap=pf::job_capacity(plan.slots,experts,128);
    if (cudaMemsetAsync(q.counts,0,4ull*experts,st)!=cudaSuccess) return S::Invalid;
    pf::bucket_slots<PrefillRoutes,false><<<(plan.slots+255)/256,256,0,st>>>(op.routes,plan.slots,q);
    s8::compact_jobs<unsigned(Code::invalid)><<<1,256,0,st>>>(op.routes,q,cap);
    pf::bucket_slots<PrefillRoutes,true><<<(plan.slots+255)/256,256,0,st>>>(op.routes,plan.slots,q);
    const RowBridge bridge{peaks,op.out.data};
    auto launch=[&]<bool Pair>(unsigned first,unsigned end) {
        const unsigned tiles=(end-first)/128;

        auto list=q;
        if constexpr (!Pair) { list.size+=3; list.jobs+=cap; }
        const unsigned workers=std::min(std::max(1u,2*plan.sms),cap*tiles);
        auto run=[&]<unsigned T>() {
            using Op=ReuseOp<Pair,T>;
            const Op tile{op,bridge,first/128,tiles};
            s8::reuse_imma<Pair,T><<<workers,Op::threads,Op::bytes(wide[!Pair]),st>>>(tile,list);
            return cudaGetLastError()==cudaSuccess;
        };
        if (!run.template operator()<128>() || !run.template operator()<64>() ||
            !run.template operator()<32>()) return false;
        if constexpr (!Pair) return run.template operator()<256>();
        return true;
    };
    if (!launch.template operator()<true>(0,plan.width)) return S::Invalid;
    if (plan.width!=128) finish_rows<<<plan.slots,256,0,st>>>(op.routes,bridge,op.down);
    if (!columns.supported(plan.hidden)) columns={};
    const bool direct=columns.publish && columns.accept_slots && path &&
        op.out.stride_bytes==2ull*plan.hidden && y.dtype==Dtype::F32;
    if (direct) *path=RoutedPath::SmemReuse;
    for (unsigned i=0;i<columns.count();++i) {
        const unsigned first=columns.at(plan.hidden,i),end=columns.at(plan.hidden,i+1);
        if (!launch.template operator()<false>(first,end)) return S::Invalid;
        if (!direct) combine_reuse(op.routes,weights,op.out,y,first,end,st);
        if (cudaGetLastError()!=cudaSuccess || !columns.submit(first,end)) return S::Invalid;
    }
    if (path) *path=RoutedPath::SmemReuse;
    return S::Ok;
}
} // namespace hdlab::fitq20::gpu

namespace hdlab::fitq20 {
bool configure_reuse() {
    using namespace gpu;
    auto configure=[&]<bool Pair,unsigned T>() {
        using Op=ReuseOp<Pair,T>;
        auto kernel=s8::reuse_imma<Pair,T,Op>;
        if (cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,Op::bytes(true))!=cudaSuccess)
            return false;
        int resident=0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,kernel,Op::threads,Op::bytes(false))!=cudaSuccess)
            return false;
        if (std::getenv("HDLAB_FITQ20_REUSE_OCCUPANCY"))
            std::fprintf(stderr,"reuse pair=%d T=%u max_smem=%u resident=%d\n",int(Pair),T,Op::bytes(false),resident);
        return resident>0;
    };
    return configure.template operator()<true,32>() && configure.template operator()<true,64>() &&
           configure.template operator()<true,128>() && configure.template operator()<false,32>() &&
           configure.template operator()<false,64>() && configure.template operator()<false,128>() &&
           configure.template operator()<false,256>();
}
} // namespace hdlab::fitq20
