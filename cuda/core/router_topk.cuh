#pragma once

#include "core/sm80_common.hpp"
#include "hdlab/quant_ops.hpp"
#include <cfloat>
#include <cmath>
#include <cstddef>

namespace hdlab {
#ifdef __CUDACC__
namespace detail {

struct RouterWinner {
    float score;
    unsigned id;
};

__device__ __forceinline__ RouterWinner router_better(RouterWinner a, RouterWinner b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id) ? a : b;
}

__device__ __forceinline__ void router_cmp_swap(RouterWinner& hi, RouterWinner& lo) {
    const auto best = router_better(hi, lo);
    const auto other = best.id == hi.id ? lo : hi;
    hi = best;
    lo = other;
}

template<unsigned K>
__device__ __forceinline__ void router_sort_desc(RouterWinner (&a)[K]) {
    static_assert(K >= 1u && K <= 4u);
    if constexpr (K == 2u) {
        router_cmp_swap(a[0], a[1]);
    } else if constexpr (K == 3u) {
        router_cmp_swap(a[0], a[1]);
        router_cmp_swap(a[1], a[2]);
        router_cmp_swap(a[0], a[1]);
    } else if constexpr (K == 4u) {
        router_cmp_swap(a[0], a[1]);
        router_cmp_swap(a[2], a[3]);
        router_cmp_swap(a[0], a[2]);
        router_cmp_swap(a[1], a[3]);
        router_cmp_swap(a[1], a[2]);
    }
}

template<bool Decode>
__device__ __forceinline__ RouterWinner router_warp_best(RouterWinner a) {
    if constexpr (Decode) {
        // Normalized probabilities are nonnegative, with NaNs already mapped
        // to zero. Signed bit order also places the -1 padding below zero.
        const float best = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(a.score)));
        const unsigned id = __reduce_min_sync(0xffffffffu, a.score == best ? a.id : UINT32_MAX);
        return {best, id};
    }
    constexpr unsigned Width = 32u;
#pragma unroll
    for (unsigned off = Width / 2u; off; off >>= 1) {
        const RouterWinner b{__shfl_xor_sync(0xffffffffu, a.score, off, Width),
                             __shfl_xor_sync(0xffffffffu, a.id, off, Width)};
        a = router_better(a, b);
    }
    return a;
}

#if HDLAB_FAST_FMAD
// One full warp per group of normalized probabilities.
template<unsigned Experts, unsigned top_k>
__device__ __forceinline__ void router_select_warps(
        float prob, RouterWinner (&candidates)[Experts/32*top_k], Route* routes) {
    static_assert(Experts && Experts % 32 == 0 && Experts <= 1024 && top_k && top_k <= 32);
    constexpr unsigned warps = Experts/32;
    // Pad each rank to a power of two so every lane consumes a sorted list.
    constexpr unsigned stride = warps <= 1 ? 1 : warps <= 2 ? 2 : warps <= 4 ? 4 :
                                warps <= 8 ? 8 : warps <= 16 ? 16 : 32;
    constexpr unsigned depth = (stride*top_k+31)/32;
    const unsigned lane = threadIdx.x%32, warp = threadIdx.x/32;
    float score = prob > 0.f ? prob : 0.f;
    // One expert per lane. The first set bit breaks ties by expert ID.
    // Stripe by rank so each final lane owns an already sorted subsequence.
#pragma unroll
    for (unsigned i = 0; i < top_k; ++i) {
        const float best = __int_as_float(__reduce_max_sync(0xffffffffu,__float_as_int(score)));
        const unsigned first = __ffs(__ballot_sync(0xffffffffu,score == best))-1;
        if (lane == i) candidates[i*warps+warp] = {best,warp*32+first};
        if (lane == first) score = -1.f;
    }
    __syncthreads();
    if (warp) return;
    RouterWinner c[depth];
#pragma unroll
    for (unsigned j = 0; j < depth; ++j) {
        const unsigned rank = (j*32+lane)/stride, source = lane%stride;
        c[j] = rank < top_k && source < warps ? candidates[rank*warps+source]
                                              : RouterWinner{-1.f,UINT32_MAX};
    }
    float mass = 0.f;
    RouterWinner mine{};
#pragma unroll
    for (unsigned i = 0; i < top_k; ++i) {
        const auto best = router_warp_best<true>(c[0]);
        mass += best.score;
        if (lane == i) mine = best;
        if (c[0].id == best.id) {
#pragma unroll
            for (unsigned j = 0; j+1 < depth; ++j) c[j] = c[j+1];
            c[depth-1] = {-1.f,UINT32_MAX};
        }
    }
    if (lane < top_k) routes[lane] = {0,mine.id,mass > 0.f ? mine.score/mass : 0.f,lane};
}
#endif

} // namespace detail

// Shared model-portable 4-warp (128-thread) softmax + Top-K router kernel.
template<unsigned Experts, unsigned TopK, bool Decode>
__device__ __forceinline__ void router_topk_row(const float* input, Route* output, unsigned row) {
    constexpr unsigned Warps = 4u;
    constexpr unsigned TotalGroups = (Experts + 31u) / 32u;
    constexpr unsigned PerWarp = (TotalGroups + Warps - 1u) / Warps;
    constexpr unsigned SumWidth = TotalGroups <= 1u ? 1u :
                                  TotalGroups <= 2u ? 2u :
                                  TotalGroups <= 4u ? 4u :
                                  TotalGroups <= 8u ? 8u : 16u;
    constexpr unsigned TotalCand = Warps * TopK;
    constexpr unsigned CandsPerLane = (TotalCand + 31u) / 32u;
    static_assert(Experts > 0u && TopK > 0u && TopK <= 32u &&
                  TotalGroups <= 16u && PerWarp >= 1u && PerWarp <= 4u &&
                  CandsPerLane >= 1u && CandsPerLane <= 4u);

    __shared__ float smax[Warps];
    __shared__ float ssum[TotalGroups];
    __shared__ detail::RouterWinner cand[TotalCand];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const float* src = input + uint64_t(row) * Experts;

    float x[PerWarp];
    float local_max = -INFINITY;
#pragma unroll
    for (unsigned g = 0; g < PerWarp; ++g) {
        const unsigned group = g * Warps + warp;
        const unsigned id = group * 32u + lane;
        const float v = id < Experts ? __ldg(src + id) : -INFINITY;
        x[g] = v;
        local_max = ::fmaxf(local_max, v);
    }
#pragma unroll
    for (unsigned off = 16u; off; off >>= 1)
        local_max = ::fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    if (!lane) smax[warp] = local_max;
    __syncthreads();

    float maximum = smax[lane & (Warps - 1u)];
#pragma unroll
    for (unsigned off = Warps / 2u; off; off >>= 1)
        maximum = ::fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, off, Warps));

    float p[PerWarp];
#pragma unroll
    for (unsigned g = 0; g < PerWarp; ++g) {
        const unsigned group = g * Warps + warp;
        if (group < TotalGroups) {
            const unsigned id = group * 32u + lane;
            const float pv = id < Experts ? ::expf(x[g] - maximum) : 0.f;
            p[g] = pv;
            float ws = pv;
#pragma unroll
            for (unsigned off = 16u; off; off >>= 1)
                ws += __shfl_xor_sync(0xffffffffu, ws, off);
            if (!lane) ssum[group] = ws;
        } else {
            p[g] = 0.f;
        }
    }
    __syncthreads();

    const unsigned sidx = lane & (SumWidth - 1u);
    float sum = sidx < TotalGroups ? ssum[sidx] : 0.f;
#pragma unroll
    for (unsigned off = SumWidth / 2u; off; off >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, off, SumWidth);

    detail::RouterWinner a[PerWarp];
#pragma unroll
    for (unsigned g = 0; g < PerWarp; ++g) {
        const unsigned group = g * Warps + warp;
        const unsigned id = group * 32u + lane;
        if (id < Experts) {
            const float pr = p[g] / sum;
            // Finite inputs always have pr >= 0.f (bit-exact); map NaN/all--inf to 0.f
            // so valid expert IDs strictly outrank sentinel slots.
            a[g] = {pr >= 0.f ? pr : 0.f, id};
        } else {
            a[g] = {-1.f, UINT32_MAX - g};
        }
    }
    detail::router_sort_desc<PerWarp>(a);

#pragma unroll 1
    for (unsigned i = 0; i < TopK; ++i) {
        const auto w = detail::router_warp_best<Decode>(a[0]);
        if (!lane) cand[warp * TopK + i] = w;
        if (a[0].id == w.id) {
#pragma unroll
            for (unsigned g = 0; g + 1u < PerWarp; ++g) a[g] = a[g + 1u];
            a[PerWarp - 1u] = {-1.f, UINT32_MAX};
        }
    }
    __syncthreads();

    if (tid < 32u) {
        detail::RouterWinner c[CandsPerLane];
#pragma unroll
        for (unsigned j = 0; j < CandsPerLane; ++j) {
            const unsigned idx = j * 32u + lane;
            c[j] = idx < TotalCand
                ? cand[idx]
                : detail::RouterWinner{-1.f, UINT32_MAX - j};
        }
        detail::router_sort_desc<CandsPerLane>(c);

        unsigned my_id = 0u;
        float my_score = 0.f;
        float mass = 0.f;
#pragma unroll 1
        for (unsigned i = 0; i < TopK; ++i) {
            const auto winner = detail::router_warp_best<Decode>(c[0]);
            if (lane == i) {
                my_id = winner.id;
                my_score = winner.score;
            }
            if (!lane) mass += winner.score;
            if (c[0].id == winner.id) {
#pragma unroll
                for (unsigned j = 0; j + 1u < CandsPerLane; ++j) c[j] = c[j + 1u];
                c[CandsPerLane - 1u] = {-1.f, UINT32_MAX};
            }
        }
        mass = __shfl_sync(0xffffffffu, mass, 0);
        if (lane < TopK) {
            const unsigned ord = row * TopK + lane;
            const unsigned safe_id = my_id < Experts ? my_id : 0u;
            const float weight = mass > 0.f ? my_score / mass : 0.f;
            auto* dst = output + ord;
            if (!(uintptr_t(dst) & 15u)) {
                static_assert(sizeof(Route) == 16 && offsetof(Route, row) == 0 &&
                              offsetof(Route, expert) == 4 && offsetof(Route, weight) == 8 &&
                              offsetof(Route, output_order) == 12);
                *reinterpret_cast<uint4*>(dst) =
                    make_uint4(row, safe_id, __float_as_uint(weight), ord);
            } else {
                *dst = {row, safe_id, weight, ord};
            }
        }
    }
}
template<unsigned Experts, unsigned TopK, bool Decode = false>
__global__ __launch_bounds__(128, 8)
void router_topk_kernel(const float* input, Route* output) {
    router_topk_row<Experts, TopK, Decode>(input, output, blockIdx.x);
}

// Decode metadata has one sequence head per row. Mark every slot of a
// missing sequence so queue builders and standalone combines can skip it.
template<unsigned Experts, unsigned TopK, bool Decode, class Row>
__global__ __launch_bounds__(128, 8)
void router_topk_decode_kernel(const float* input, Route* output, const Row* rows) {
    const unsigned r = blockIdx.x;
    if (!rows[r].count) {
        if (threadIdx.x < TopK) {
            const unsigned ord = r * TopK + threadIdx.x;
            output[ord] = {r, UINT32_MAX, 0.f, ord};
        }
        return;
    }
    router_topk_row<Experts, TopK, Decode>(input, output, r);
}
#endif
} // namespace hdlab
