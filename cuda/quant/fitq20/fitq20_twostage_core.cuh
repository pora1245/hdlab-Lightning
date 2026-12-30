// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_twostage_plan.hpp"
#include "quant/fitq20/fitq20_s8_imma.cuh"
#include "quant/fitq20/fitq20_expert_prefill.cuh"

namespace hdlab::fitq20::prefill::s8 {
// Slots are compact in q.slots. Each job references that order throughout
// gather, Gate+Up and Down. Batch offsets are computed entirely on device.
struct Ring {
    unsigned *sizes, *starts, *hot, *arrivals;
    Job* jobs;
    int8_t* weights;
    unsigned batch, experts, hidden, width;
};

static __global__ void partition(DeviceQueue q, Ring ring, unsigned minimum) {
    // The number of experts is small. A serial prefix, parallel job emit
    // avoids a host count read even for a rank that received no tokens.
    if (!threadIdx.x) {
        unsigned next=0;
        for (unsigned e=0; e<ring.experts; ++e) {
            unsigned n=q.counts[e];
            if (n<minimum) n=0;
            else q.counts[e]=0;
            ring.hot[e]=n;
            ring.starts[e]=next;
            next+=(n+63)/64;
            if ((e+1)%ring.batch==0 || e+1==ring.experts)
                ring.sizes[e/ring.batch]=next-ring.starts[e-e%ring.batch];
        }
    }
    __syncthreads();
    for (unsigned e=threadIdx.x; e<ring.experts; e+=blockDim.x) {
        const unsigned n=ring.hot[e];
        for (unsigned r=0; r<n; r+=64)
            ring.jobs[ring.starts[e]+r/64]={e,q.cursor[e]-n+r,min(64u,n-r)};
    }
}

template<class Rows>
__global__ void gather_s8(DeviceQueue q, Ring ring, Rows a, Rows compact, unsigned topk) {
    const unsigned e=blockIdx.y, n=ring.hot[e];
    for (unsigned i=blockIdx.x; i<n; i+=gridDim.x) {
        const unsigned j=q.cursor[e]-n+i, r=q.slots[j]/topk;
        for (unsigned t=threadIdx.x; t<a.cols/16; t+=blockDim.x)
            reinterpret_cast<uint4*>(compact.xq+size_t(j)*a.cols)[t]=
                reinterpret_cast<const uint4*>(a.xq+size_t(r)*a.cols)[t];
        if (!threadIdx.x) {
            compact.scales[j]=a.scales[r];
            compact.weighted_sum[j]=a.weighted_sum[r];
            ring.arrivals[j]=0;
        }
    }
}

template<bool Pair, class Op>
__global__ __launch_bounds__(256,2)
void grouped_s8_imma(const __grid_constant__ Op op, const __grid_constant__ Ring ring, unsigned first) {
    __shared__ Panel<Pair> s;
    const unsigned end=ring.sizes[first/ring.batch];
    for (unsigned j=blockIdx.y; j<end; j+=gridDim.y) {
        // Adjacent jobs of a single expert may share a Down M128 tile.
        const unsigned base=ring.starts[first];
        Job job=ring.jobs[base+j];
        if constexpr (!Pair) {
            if ((base+j-ring.starts[job.expert])%2) continue;
            if (j+1<end && ring.jobs[base+j+1].expert==job.expert)
                job.count+=ring.jobs[base+j+1].count;
        }
        const unsigned k=Pair ? ring.hidden : ring.width;
        const auto* w=ring.weights+size_t(job.expert-first)*2*ring.hidden*ring.width;
        const auto* tile=w+size_t(blockIdx.x)*128*k;
        const size_t plane=size_t(ring.hidden)*ring.width;
        auto finish=op.template finish<Pair>(job,ring);
        product(s,{op.template input<Pair>()+size_t(job.first)*k,
                   tile,Pair ? tile+plane : nullptr,k,job.count},finish);
    }
}

template<class Adapter, class Rows, class Op>
inline bool submit(Ring ring, DeviceQueue q, unsigned slots, unsigned sms, unsigned topk,
                   Rows a, Rows compact, Op op, cudaStream_t st) {
    const unsigned mean=(slots+ring.experts-1)/ring.experts;
    gather_s8<<<dim3(std::min(512u,mean),ring.experts),256,0,st>>>(q,ring,a,compact,topk);
    for (unsigned first=0; first<ring.experts; first+=ring.batch) {
        const unsigned count=std::min(ring.batch,ring.experts-first);
        auto launch=[&]<bool Pair>() {
            // Gate+Up and Down have disjoint lifetimes on this stream.
            Adapter::template expand<Pair>(op,ring,first,count,st);
            const unsigned tiles=(Pair ? ring.width : ring.hidden)/128;
            const unsigned jobs=std::min(job_capacity(slots,count,64),
                std::max(count*((mean+63)/64), (8*sms+tiles-1)/tiles));
            grouped_s8_imma<Pair><<<dim3(tiles,jobs),256,0,st>>>(op,ring,first);
        };
        launch.template operator()<true>();
        launch.template operator()<false>();
    }
    return cudaGetLastError()==cudaSuccess;
}
} // namespace hdlab::fitq20::prefill::s8
