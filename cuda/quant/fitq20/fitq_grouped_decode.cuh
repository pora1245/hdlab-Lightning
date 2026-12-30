// SPDX-License-Identifier: Apache-2.0
#pragma once
// Small batches use a stable warp ballot per candidate group. Every eighth
// occurrence is a leader. Its original slot is the work ID, so replay needs
// no host-visible unique count, sorting workspace, or atomic allocation.
struct RouteGroup { unsigned rows, slots[8]; };

// Diagnostic only. Count first occurrences of mapped local IDs, not
// RouteGroup descriptors (a popular expert can span multiple M8 jobs).
__global__ void count_local_experts(DeviceRoutes routes, unsigned slots, unsigned* out) {
    __shared__ unsigned counts[8];
    const unsigned tid = threadIdx.x;
    unsigned count = 0;
    for (unsigned i=tid; i<slots; i+=256) {
        const auto* e = routes.slot(i);
        bool first = e != nullptr;
        for (unsigned j=0; j<i && first; ++j) first = routes.slot(j) != e;
        count += first;
    }
    count = __reduce_add_sync(0xffffffff,count);
    if (!(tid%32)) counts[tid/32] = count;
    __syncthreads();
    if (tid < 32) {
        count = __reduce_add_sync(0xffffffff,tid<8 ? counts[tid] : 0u);
        if (!tid) *out = count;
    }
}

__global__ void route_groups(DeviceRoutes routes, RouteGroup* groups, unsigned* size) {
    const unsigned s = blockIdx.x, lane = threadIdx.x;
    if (!size && !lane) groups[s].rows = 0;
    if (!routes.slot(s)) return;
    const int id = routes.ids[s];
    unsigned before = 0;
    for (unsigned i = 0; i < s; i += 32)
        before += __popc(__ballot_sync(0xffffffff, i + lane < s && routes.ids[i + lane] == id));
    if (before % 8) return;
    unsigned job = s;
    if (size) {
        if (!lane) job = atomicAdd(size,1u);
        job = __shfl_sync(0xffffffff,job,0);
    }
    auto& group = groups[job];
    unsigned count = 0;
    for (unsigned i = s; i < gridDim.x && count < 8; i += 32) {
        const unsigned match = __ballot_sync(0xffffffff, i + lane < gridDim.x && routes.ids[i + lane] == id);
        const unsigned dst = count + __popc(match & ((1u << lane) - 1));
        if (dst < 8 && (match & (1u << lane))) group.slots[dst] = i + lane;
        count += __popc(match);
    }
    if (!lane) group.rows = min(count, 8u);
}

// Stable binary radix passes over bounded local IDs. Invalid routes sort
// after all live keys. The last pass leaves equal keys in original order.
__global__ void route_groups_radix(DeviceRoutes routes, unsigned slots, RouteGroup* out, unsigned* size) {
    __shared__ unsigned pairs[2][256], totals[8], prefix[8], zeros, jobs;
    const unsigned t = threadIdx.x, warp = t/32, lane = t%32;
    const unsigned id = t < slots ? unsigned(local_route(routes.ids[t], routes.map, routes.count)) : ~0u;
    pairs[0][t] = (min(id,routes.count)<<8) | t;
    if (!t) jobs = 0;
    __syncthreads();
    unsigned stage = 0;
    for (unsigned bit = 1; bit <= routes.count; bit <<= 1) {
        const unsigned x = pairs[stage][t];
        const bool zero = !(x & (bit<<8));
        const unsigned mask = __ballot_sync(~0u,zero);
        if (!lane) totals[warp] = __popc(mask);
        __syncthreads();
        if (t < 8) {
            unsigned n = 0;
            for (unsigned j=0; j<t; ++j) n += totals[j];
            prefix[t] = n;
            if (t == 7) zeros = n + totals[t];
        }
        __syncthreads();
        const unsigned n = prefix[warp] + __popc(mask & ((1u<<lane)-1));
        stage ^= 1;
        pairs[stage][zero ? n : zeros+t-n] = x;
        __syncthreads();
    }
    const unsigned key = pairs[stage][t]>>8;
    if (key < routes.count && (!t || (pairs[stage][t-1]>>8) != key)) {
        unsigned job = 0;
        for (unsigned i=t; i<slots && (pairs[stage][i]>>8)==key; ++i) {
            unsigned r = (i-t)%8;
            if (!r) job = atomicAdd(&jobs,1u);
            out[job].slots[r] = pairs[stage][i]&255;
            out[job].rows = r+1;
        }
    }
    __syncthreads();
    if (!t) *size = jobs;
}

struct IndexedProjection : SingleProjection {
    const unsigned* slots;
    unsigned divisor, input_pitch;
};

struct PairProjection : IndexedProjection {
    float* partial;
    static constexpr unsigned pitch = 128;
};

// Keep both inverse rotations inside this CTA. Scatter packed A8 rows by
// original route slot so down can use the same stable group descriptors.
__global__ __launch_bounds__(256, 3)
void grouped_gate_up(DeviceRoutes routes, const RouteGroup* groups, RhtA8Rows a, RhtA8Rows down,
                     float limit, DownBasis basis, unsigned* counters) {
    const auto& group = groups[blockIdx.y];
    if (!group.rows) return;
    const auto* e = routes.slot(blockIdx.y);
    const unsigned base = blockIdx.x * 128;
    if (base >= e->gate.rows) return;
    __shared__ alignas(16) float pair[2][8][128];
    a.rows = group.rows;
#pragma unroll 1
    for (unsigned p = 0; p < 2; ++p) {
        const auto& w = p ? e->up : e->gate;
        PairProjection view{{{{{{w, {}}}}, {}}, group.slots, routes.k, a.cols}, pair[p][0]};
        dispatch_device(w.code, [&]<Code C>() {
            sm80::stream_imma_sm80_tile<C, 1, 1>(view, a);
            return DispatchStatus::Ok;
        });
        __syncthreads();
        for (unsigned j = threadIdx.x; j < group.rows * 128; j += 256) {
            const unsigned r = j / 128, c = j % 128;
            const float sum = a.weighted_sum[group.slots[r] / routes.k];
            float& v = pair[p][r][c];
            v = (v - effective_centre(w.code) * sum) * w.unit * w.s_row[base + c];
        }
        __syncthreads();
    }
    const unsigned r = threadIdx.x / 32;
    if (r < group.rows)
        gate_epilogue(pair[0][r], pair[1][r], base, group.slots[r], e, down, limit, basis, counters);
}

__global__ __launch_bounds__(256, 3)
void grouped_decode_product(DeviceRoutes routes, const RouteGroup* groups, RhtA8Rows a, float* output) {
    const auto& group = groups[blockIdx.y];
    if (!group.rows) return;
    const auto& w = routes.slot(blockIdx.y)->down;
    if (blockIdx.x * 128 >= w.rows) return;
    const unsigned pitch = routes.h;
    MatrixView out{output, 4ull * pitch * gridDim.y, 4ull * pitch,
                   gridDim.y, w.rows, 16, Dtype::F32};
    IndexedProjection view{{{{{w, out}}}, {}}, group.slots, 1u, a.cols};
    a.rows = group.rows;
    a.cols = w.cols;
    dispatch_device(w.code, [&]<Code C>() {
        sm80::stream_imma_sm80_tile<C, 1, 1>(view, a);
        return DispatchStatus::Ok;
    });
}
