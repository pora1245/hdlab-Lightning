// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_prefill_stream.cuh"
#include <algorithm>
#include "epilogue/output_columns.hpp"

namespace hdlab::fitq20::prefill {

static __global__ void expert_offsets(unsigned experts, DeviceQueue q) {
    for (unsigned e=threadIdx.x; e<experts; e+=blockDim.x)
        q.cursor[e] = atomicAdd(q.size,q.counts[e]);
}

// Build compact lists by code and row tile. Each job owns a single
// M strip, so skewed experts expose the same parallelism as balanced ones.
// Slot scatter leaves cursor[e] at the exclusive end of its range.
template<class Routes, bool Pair, unsigned Codes>
__global__ void sort_experts(Routes routes, DeviceQueue q) {
    constexpr unsigned lists = 2*Codes;
    __shared__ unsigned hist[lists], next[lists];
    const unsigned t = threadIdx.x;
    if (t < lists) hist[t] = 0;
    __syncthreads();
    auto visit = [&](unsigned e, bool emit) {
        const unsigned n = q.counts[e];
        if (!n) return;
        const unsigned c = routes.template code<Pair>(e);
        const bool wide = routes.template wide<Pair>(c);
        const unsigned short_jobs = wide ? unsigned(n%64 && n%64<=32) : (n+31)/32;
        const unsigned full = wide ? (n+63)/64-short_jobs : 0;
        if (!emit) {
            if (short_jobs) atomicAdd(hist+c,short_jobs);
            if (full) atomicAdd(hist+c+Codes,full);
            return;
        }
        const unsigned start = q.cursor[e]-n;
        if (full) {
            const unsigned first = atomicAdd(next+c+Codes,full);
            for (unsigned i=0; i<full; ++i)
                q.jobs[first+i] = {e,start+64*i,min(64u,n-64*i)};
        }
        if (short_jobs) {
            const unsigned first = atomicAdd(next+c,short_jobs);
            for (unsigned i=0; i<short_jobs; ++i) {
                const unsigned off = full*64+i*32;
                q.jobs[first+i] = {e,start+off,min(32u,n-off)};
            }
        }
    };
    for (unsigned e=t; e<routes.experts; e+=blockDim.x) visit(e,false);
    __syncthreads();
    if (t <= lists) {
        unsigned base = 0;
        for (unsigned i=0; i<t; ++i) base += hist[i];
        q.size[t] = base;
        if (t < lists) next[t] = base;
    }
    __syncthreads();
    for (unsigned e=t; e<routes.experts; e+=blockDim.x) visit(e,true);
}

template<unsigned T, class Adapter>
__global__ __launch_bounds__(256,2)
void expert_prefill(const __grid_constant__ DeviceQueue q, const __grid_constant__ Adapter op) {
    extern __shared__ __align__(16) unsigned char storage[];
    constexpr unsigned c = Adapter::code + (T==64 ? Adapter::codes : 0);
    const unsigned end = q.size[c+1];
    for (unsigned j=q.size[c]+blockIdx.y; j<end; j+=gridDim.y) {
        const auto job = q.jobs[j];
        if (!op.accept(job.expert)) continue;
        op.template run<T>(job,q.slots,storage);
        __syncthreads();
    }
}

// Shape and occupancy policy shared by the block-scaled codecs. The table
// gives an estimate of the local load only. All grids and allocation bounds
// still allow every slot to route to this rank on any graph replay.
struct Schedule {
    unsigned slots, width, hidden, sms, global;
    bool sparse;
    unsigned first_tile{};
    unsigned owned(unsigned experts) const {
        return global > experts ? unsigned((1ull*slots*experts+global-1)/global) : slots;
    }
    unsigned partitions(unsigned experts, bool pair) const {
        return split_parts(owned(experts),(pair ? width : hidden)/128,(pair ? hidden : width)/128,sms);
    }
};

template<class Routes>
inline cudaError_t prepare_queue(Routes routes, DeviceQueue q, unsigned slots, bool sparse, cudaStream_t st) {
    auto rc = cudaMemsetAsync(q.counts,0,4ull*routes.experts,st);
    if (rc != cudaSuccess) return rc;
    bucket_slots<Routes,false><<<(slots+255)/256,256,0,st>>>(routes,slots,q);
    if (sparse) {
        bucket_jobs<8><<<1,256,0,st>>>(routes.experts,q);
    } else {
        rc = cudaMemsetAsync(q.size,0,sizeof(unsigned),st);
        if (rc != cudaSuccess) return rc;
        expert_offsets<<<1,256,0,st>>>(routes.experts,q);
    }
    bucket_slots<Routes,true><<<(slots+255)/256,256,0,st>>>(routes,slots,q);
    return cudaGetLastError();
}

template<bool Pair, bool Wide, unsigned Words, class Adapter>
inline void launch_tiles(Schedule plan, DeviceQueue q, Adapter op, unsigned population,
                         unsigned n, cudaStream_t st) {
    auto emit = [&]<unsigned Rows>() {
        constexpr unsigned bytes = panel_bytes(Rows,Words);
        const unsigned cap = Wide && Rows==32 ? population : job_capacity(plan.slots,population,Rows);
        const unsigned workers = std::min(cap,std::max(population,(8*plan.sms+n-1)/n));
        expert_prefill<Rows,Adapter><<<dim3(n,workers),256,bytes,st>>>(q,op);
    };
    emit.template operator()<32>();
    if constexpr (Wide) if (plan.slots>32) emit.template operator()<64>();
}

template<bool Pair, unsigned Codes, class Adapter, class Table, class Finish>
inline bool project(Schedule plan, DeviceQueue q, Adapter op, Table table, int* dots, cudaStream_t st,
                    epilogue::OutputColumns columns, Finish finish) {
    if (plan.sparse) {
        const unsigned tiles = (Pair ? plan.width : plan.hidden)/128;
        const unsigned parts = dots ? std::max(1u,plan.partitions(op.routes.experts,Pair)) : 0;
        launch_stream<Pair>(op,q,plan.slots,tiles,parts,dots,st);
        return finish(0,tiles*128);
    }
    unsigned population[Codes]{}, width[Codes]{};
    for (const auto& slot : table) {
        const auto& w = Pair ? slot.gate : slot.down;
        ++population[unsigned(w.code)];
        width[unsigned(w.code)] = std::max(width[unsigned(w.code)],w.rows/128);
    }
    sort_experts<decltype(op.routes),Pair,Codes><<<1,256,0,st>>>(op.routes,q);
    // Sort just once. Each output slice sees exactly the same M32/M64 jobs.
    const unsigned n = Pair ? plan.width : plan.hidden;
    for (unsigned i=0; i<columns.count(); ++i) {
        const unsigned first = columns.at(n,i), end = columns.at(n,i+1);
        plan.first_tile = first/128;
        for (unsigned c=0; c<Codes; ++c) if (population[c] && width[c] > plan.first_tile)
            op.template launch<Pair>(plan,q,c,population[c],std::min(width[c],end/128)-plan.first_tile,st);
        if (!finish(first,end) || !columns.submit(first,end)) return false;
    }
    return true;
}
} // namespace hdlab::fitq20::prefill
