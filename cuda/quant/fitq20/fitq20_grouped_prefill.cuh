// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <type_traits>
#include "quant/fitq20/fitq20_prefill_job.hpp"
#include "core/int8_mma.cuh"

namespace hdlab::fitq20::prefill {
// Runtime-sized counterpart of the static FITQ route lists. Only indices
// move. Activations are gathered directly into the K pipeline, and the
// epilogue scatters by original slot for a deterministic top-k reduction.
struct DeviceQueue {
    unsigned *counts, *cursor, *slots, *size;
    Job* jobs;
};

template<class Routes, bool Scatter>
__global__ void bucket_slots(Routes routes, unsigned slots, DeviceQueue q) {
    unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= slots) return;
    int e = routes.local(s);
    if (e < 0) return;
    if constexpr (Scatter) q.slots[atomicAdd(q.cursor + e, 1u)] = s;
    else atomicAdd(q.counts + e, 1u);
}

// One CTA scans consecutive waves of experts. Each thread emits the jobs
// for its expert. Slot and job prefixes travel together through the scan.
template<unsigned T>
__global__ void bucket_jobs(unsigned experts, DeviceQueue q) {
    __shared__ uint3 sums[256];
    const unsigned t = threadIdx.x;
    uint3 base{};
    for (unsigned first = 0; first < experts; first += 256) {
        const unsigned e = first + t;
        const unsigned n = e < experts ? q.counts[e] : 0;
        // The first experts entries hold at most one short tail per
        // expert. The remaining entries hold the long jobs in expert order.
        const unsigned tail = T == 64 && n % T && n % T <= 32;
        const unsigned jobs = (n + T - 1) / T - tail;
        uint3 a{n, jobs, tail};
        sums[t] = a;
        __syncthreads();
        #pragma unroll
        for (unsigned d = 1; d < 256; d *= 2) {
            if (t >= d) {
                a.x += sums[t-d].x;
                a.y += sums[t-d].y;
                a.z += sums[t-d].z;
            }
            __syncthreads();
            sums[t] = a;
            __syncthreads();
        }
        const unsigned start = base.x + a.x - n;
        if (e < experts) q.cursor[e] = start;
        if (tail)
            q.jobs[base.z + a.z - 1] = {e, start + jobs*T, n % T};
        const unsigned offset = T == 64 ? experts : 0;
        for (unsigned j = 0; j < jobs; ++j)
            q.jobs[offset + base.y + a.y - jobs + j] = {e, start + j*T, min(T, n - j*T)};
        base.x += sums[255].x;
        base.y += sums[255].y;
        base.z += sums[255].z;
        __syncthreads();
    }
    if (!t) { q.size[0] = base.y; q.size[1] = base.z; }
}

// Two alternating packed K128 panels. Pair mode streams gate(b), up(b),
// gate(b+1), up(b+1). Each activation panel stays live for both projections.
// One empty commit at the end drains the last real copy with wait_group 1.
inline constexpr unsigned panel_bytes(unsigned rows, unsigned words) {
    return 2 * (256 * words + 132 * rows);
}
template<unsigned T, unsigned P, bool Row = false, class Codec, class Input, class Epilogue>
__device__ __forceinline__ void grouped_block(unsigned char* storage, const Codec& codec,
                                              const Input& x, const Epilogue& finish) {
    static_assert((T == 32 || T == 64) && (P == 1 || P == 2));
    constexpr unsigned bytes = Codec::block_bytes;
    struct alignas(16) Stage {
        unsigned char w[bytes];
        uint4 a[T][8];
        float scale[T];
    };
    static_assert(2 * sizeof(Stage) == panel_bytes(T,bytes/256));
    static_assert(bytes > 24*256 || 2 * sizeof(Stage) <= 32768);
    static_assert(2 * sizeof(Stage) >= P * 8 * 132 * sizeof(float));
    auto* pipe = reinterpret_cast<Stage*>(storage);
    const unsigned tid = threadIdx.x, lane = tid % 32, g = lane / 4, t = lane % 4;
    const unsigned blocks = x.cols / 128;
    std::conditional_t<Row, int, float> acc[P][T/8][4]{};
    const unsigned scale_row = x.row(tid % T);
    unsigned src[T/32];
    #pragma unroll
    for (unsigned i = 0; i < T/32; ++i) src[i] = x.row(i*32 + tid/8);
    const unsigned active = x.job.count;
    auto issue = [&](unsigned b, unsigned p) {
        auto& weight = pipe[P == 2 ? p : b & 1].w;
        const auto* from = codec.data(p) + size_t(b)*bytes;
        #pragma unroll
        for (unsigned i = tid; i < bytes/16; i += 256) {
            const unsigned dst = __cvta_generic_to_shared(weight + 16*i);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst), "l"(from + 16*i) : "memory");
        }
        if (p == 0) {
            auto& s = pipe[b & 1];
            #pragma unroll
            for (unsigned i = 0; i < T/32; ++i) {
                const unsigned r = i*32 + tid/8, col = tid % 8;
                if (r >= ((active + 7u) & ~7u)) continue;
                const unsigned dst = __cvta_generic_to_shared(&s.a[r][col ^ (r%8)]);
                const auto* row = x.a.xq + size_t(src[i])*x.a.cols + b*128 + col*16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(dst), "l"(row) : "memory");
            }
            if constexpr (!Row) if (tid < T && tid < ((active + 7u) & ~7u)) {
                const unsigned dst = __cvta_generic_to_shared(s.scale + tid);
                const auto* scale = x.a.scales + size_t(scale_row)*x.a.num_blocks + b;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                             :: "r"(dst), "l"(scale) : "memory");
            }
        }
    };
    issue(0,0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    #pragma unroll 1
    for (unsigned b = 0; b < blocks; ++b) {
        const Stage& s = pipe[b & 1];
        #pragma unroll
        for (unsigned p = 0; p < P; ++p) {
            if (p+1 < P) issue(b,p+1);
            else if (b+1 < blocks) issue(b+1,0);
            asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            unsigned lo[4], hi[4], lo1[4], hi1[4];
            const auto* packed = pipe[P == 2 ? p : b & 1].w;
            codec.decode(packed, lo, hi);
            codec.decode(packed + bytes/2, lo1, hi1);
            #pragma unroll
            for (unsigned i = 0; i < T/8; ++i) {
                if (8*i >= x.job.count) break;
                int d[4]{};
                if constexpr (Row) {
                    #pragma unroll
                    for (unsigned j=0; j<4; ++j) d[j] = acc[p][i][j];
                }
                const uint4 a = s.a[8*i+g][t ^ g], c = s.a[8*i+g][(4+t) ^ g];
                row8::mma_m16n8k32_s8(d, lo[0], lo[1], lo[2], lo[3], a.x, a.y);
                row8::mma_m16n8k32_s8(d, hi[0], hi[1], hi[2], hi[3], a.z, a.w);
                row8::mma_m16n8k32_s8(d, lo1[0], lo1[1], lo1[2], lo1[3], c.x, c.y);
                row8::mma_m16n8k32_s8(d, hi1[0], hi1[1], hi1[2], hi1[3], c.z, c.w);
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    if constexpr (Row) acc[p][i][j] = d[j];
                    else acc[p][i][j] += s.scale[8*i + 2*t + (j&1)] * __int2float_rn(d[j]);
            }
            __syncthreads(); // all warps consumed this slot before its next copy
        }
    }
    auto z = reinterpret_cast<float (*)[8][132]>(storage);
    #pragma unroll
    for (unsigned i = 0; i < T/8; ++i) {
        if (8*i >= x.job.count) break;
        const unsigned col = g*16 + (tid/32)*2;
        #pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned r = 2*t + j;
            const unsigned src_row = x.row(8*i + r);
            const float bias = Codec::centre * x.a.weighted_sum[src_row];
            const float sx = Row ? x.a.scales[src_row] : 1.f;
            #pragma unroll
            for (unsigned p = 0; p < P; ++p) {
                z[p][r][col] = codec.scale(p, col, acc[p][i][j]*sx - bias);
                z[p][r][col+1] = codec.scale(p, col+1, acc[p][i][j+2]*sx - bias);
            }
        }
        __syncthreads();
        const unsigned row = 8*i + tid/32;
        if (row < x.job.count) finish(x.slot(row), z[0][tid/32], P == 2 ? z[1][tid/32] : nullptr);
        __syncthreads();
    }
}
} // namespace hdlab::fitq20::prefill
