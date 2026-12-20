#pragma once

#include "quant/common/projection.cuh"
#include <algorithm>
#include <tuple>

namespace hdlab::quant {
using detail::F;
using detail::Status;

// Scratch layout: stable-sorted jobs, per-output linked lists, then FP32
// partials in original route order. CUDA callers supply mapped UVA scratch
// exclusively leased to the stream through completion.
inline uint64_t moe_workspace_bytes(uint32_t routes, uint32_t rows, uint32_t cols) {
    uint64_t total, extra = uint64_t(routes) * (sizeof(detail::Job) + 4) + uint64_t(rows) * 4;
    if (!checked_mul(uint64_t(routes) * cols, sizeof(float), total) ||
        !checked_add(extra, total, total)) return UINT64_MAX;
    return total;
}

namespace detail {
template<class E>
Status check_op(MatrixView input, const WeightView& w, MatrixView output, E epi) {
    auto status = validate(w);
    if (status != Status::Ok) return status;
    if (!matrix(input, false) || !matrix(output, true) || w.columns != input.columns ||
        input.data == output.data) return Status::Invalid;
    if (w.input_rotation > chunk || w.output_rotation > max_rows) return Status::Unsupported;
    if constexpr (std::is_same_v<E, ClampedSwiGLUEpilogue>)
        if (!finite(epi.limit) || epi.limit <= 0) return Status::Invalid;
    if constexpr (gated<E>) {
        if (!epi.up.data)
            return w.rows == uint64_t(output.columns) * 2 && output.columns % w.output_rotation == 0
                ? Status::Ok : Status::Invalid;
        if (!matrix(epi.up, false) || epi.up.rows != input.rows || epi.up.columns != output.columns)
            return Status::Invalid;
    }
    return w.rows == output.columns ? Status::Ok : Status::Invalid;
}

#ifdef __CUDACC__
template<F Format, uint32_t Code, class E>
__global__ void grouped(MatrixView in, WeightView single, const Job* jobs, uint32_t n,
                        MatrixView out, E epi) {
    __shared__ Tile tile;
    for (uint64_t j = blockIdx.y; j < n; j += gridDim.y) {
        const auto& w = jobs ? jobs[j].weight : single;
        const auto route = jobs ? jobs[j].route : Route{uint32_t(j), 0, 1.f, uint32_t(j)};
        const auto index = jobs ? jobs[j].index : uint32_t(j);
        const uint32_t start = blockIdx.x * blockDim.x;
        const uint32_t left = out.columns - start;
        project<Format, Code>(in, w, out, route, index, epi, tile, start,
                              left < blockDim.x ? left : blockDim.x, threadIdx.x, blockDim.x);
    }
}

static __global__ void reduce_routes(MatrixView partial, MatrixView out,
                                     const uint32_t* head, const uint32_t* next) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= out.columns) return;
    for (uint64_t r = blockIdx.y; r < out.rows; r += gridDim.y) {
        if (head[r] == UINT32_MAX) continue;
        float sum = 0;
        for (uint32_t j = head[r]; j != UINT32_MAX; j = next[j])
            sum = __fadd_rn(sum, input_at(partial, j, c));
        write_output(out, r, c, sum);
    }
}
#endif

template<F Format, uint32_t Code, class E>
Status run(MatrixView in, const WeightView& w, const Job* jobs, uint32_t n,
           MatrixView out, [[maybe_unused]] Workspace scratch, E epi) {
    const uint32_t block = std::max(128u, w.output_rotation);
#ifdef __CUDACC__
    const dim3 grid(ceil_div(out.columns, block), std::min(n, 65535u));
    grouped<Format, Code><<<grid, block, 0, static_cast<cudaStream_t>(scratch.stream)>>>(
        in, w, jobs, n, out, epi);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
#else
    Tile tile;
    for (uint32_t j = 0; j < n; ++j) {
        const auto& weight = jobs ? jobs[j].weight : w;
        const auto route = jobs ? jobs[j].route : Route{j, 0, 1.f, j};
        const auto index = jobs ? jobs[j].index : j;
        for (uint64_t start = 0; start < out.columns; start += block)
            project<Format, Code>(in, weight, out, route, index, epi, tile, start,
                                  std::min(block, uint32_t(out.columns - start)), 0, 1);
    }
    return Status::Ok;
#endif
}

// The code switch is outside the kernel, once per compatible bucket.
template<F Format, class E>
Status bucket(MatrixView in, const WeightView& w, const Job* jobs, uint32_t n,
              MatrixView out, Workspace scratch, E epi) {
    auto launch = [&]<uint32_t C>() { return run<Format, C>(in, w, jobs, n, out, scratch, epi); };
    if constexpr (Format == F::FitqPacked || Format == F::PackedRow) {
        switch (w.code) {
        case 0: return launch.template operator()<0>();
        case 1: return launch.template operator()<1>();
        case 2: return launch.template operator()<2>();
        case 3: return launch.template operator()<3>();
        case 4: return launch.template operator()<4>();
        case 5: return launch.template operator()<5>();
        case 6: return launch.template operator()<6>();
        default: return Status::Unsupported;
        }
    } else if constexpr (Format == F::GgufCompat) {
        switch (w.code) {
        case 0: return launch.template operator()<0>();
        case 1: return launch.template operator()<1>();
        case 8: return launch.template operator()<8>();
        case 12: return launch.template operator()<12>();
        case 20: return launch.template operator()<20>();
        case 30: return launch.template operator()<30>();
        default: return Status::Unsupported;
        }
    } else return launch.template operator()<0>();
}

inline auto key(const Job& j) {
    const auto& w = j.weight;
    return std::tuple(w.format, w.code, w.data.dtype, w.scales.dtype, w.rows, w.columns,
                      w.input_rotation, w.output_rotation);
}

template<class E, class Launch>
Status route_jobs(MatrixView in, std::span<const Route> routes, std::span<const WeightView> weights,
                  MatrixView out, Workspace scratch, E epi, Launch launch) {
    if (routes.empty() || routes.size() > UINT32_MAX || weights.empty()) return Status::Invalid;
    for (const auto& w : weights) {
        auto s = check_op(in, w, out, epi);
        if (s != Status::Ok) return s;
    }
    for (auto r : routes)
        if (r.row >= in.rows || r.output_order >= out.rows || r.expert >= weights.size() ||
            !finite(r.weight)) return Status::Invalid;
    const uint32_t n = routes.size();
    const auto need = moe_workspace_bytes(n, out.rows, out.columns);
    if (need == UINT64_MAX || !scratch.data || scratch.bytes < need) return Status::Capacity;
    if (uintptr_t(scratch.data) % alignof(Job)) return Status::Invalid;
    auto* jobs = static_cast<Job*>(scratch.data);
    auto* head = reinterpret_cast<uint32_t*>(jobs + n);
    auto* next = head + out.rows;
    MatrixView partial{next + n, uint64_t(n) * out.columns * 4, uint64_t(out.columns) * 4,
                       n, out.columns, 4, Dtype::F32};
    std::fill_n(head, out.rows, UINT32_MAX);
    for (uint32_t j = n; j-- > 0;) {
        const auto r = routes[j];
        jobs[j] = {weights[r.expert], r, j};
        next[j] = head[r.output_order];
        head[r.output_order] = j;
    }
    std::sort(jobs, jobs + n, [](const Job& a, const Job& b) {
        return std::tuple(key(a), a.route.expert, a.index) < std::tuple(key(b), b.route.expert, b.index);
    });
    for (uint32_t i = 0; i < n;) {
        uint32_t end = i + 1;
        while (end < n && key(jobs[i]) == key(jobs[end])) ++end;
        const auto status = launch(jobs[i].weight, jobs + i, end - i, partial);
        if (status != Status::Ok) return status;
        i = end;
    }
#ifdef __CUDACC__
    const dim3 grid(ceil_div(out.columns, 128), std::min(out.rows, 65535u));
    reduce_routes<<<grid, 128, 0, static_cast<cudaStream_t>(scratch.stream)>>>(partial, out, head, next);
    if (cudaGetLastError() != cudaSuccess) return Status::Invalid;
#else
    for (uint32_t r = 0; r < out.rows; ++r) {
        if (head[r] == UINT32_MAX) continue;
        for (uint32_t c = 0; c < out.columns; ++c) {
            float sum = 0;
            for (uint32_t i = head[r]; i != UINT32_MAX; i = next[i])
                sum = add(sum, input_at(partial, i, c));
            write_output(out, r, c, sum);
        }
    }
#endif
    return Status::Ok;
}
} // namespace detail

// One projection per invocation. This overload allows mixed storage formats.
template<class E = IdentityEpilogue>
Status bucketed_moe(MatrixView in, std::span<const Route> routes, std::span<const WeightView> weights,
                    MatrixView out, Workspace scratch, E epi = {}) {
    static_assert(std::is_same_v<E, IdentityEpilogue> || detail::gated<E>);
    return detail::route_jobs(in, routes, weights, out, scratch, epi,
        [&](const WeightView& w, const detail::Job* jobs, uint32_t n, MatrixView partial) {
            auto call = [&]<F Format>() {
                return detail::bucket<Format>(in, w, jobs, n, partial, scratch, epi);
            };
            switch (w.format) {
            case F::Bf16: return call.template operator()<F::Bf16>();
            case F::Exact: return call.template operator()<F::Exact>();
            case F::Fp8E4M3: return call.template operator()<F::Fp8E4M3>();
#if HDLAB_ENABLE_QUANT_FITQ10
            case F::Plain8: return call.template operator()<F::Plain8>();
            case F::Int8Row: return call.template operator()<F::Int8Row>();
            case F::FitqPacked: return call.template operator()<F::FitqPacked>();
            case F::PackedRow: return call.template operator()<F::PackedRow>();
#endif
#if HDLAB_ENABLE_GGUF_CODECS
            case F::GgufCompat: return call.template operator()<F::GgufCompat>();
#endif
            default: return Status::Unsupported;
            }
        });
}
} // namespace hdlab::quant

namespace hdlab {
template<QuantFormatId Format, class E>
    requires (quant::detail::enabled<Format> &&
              (std::is_same_v<E, IdentityEpilogue> || quant::detail::gated<E>))
struct EpilogueTraits<Format, E> {
    static constexpr bool built = true;
    static DispatchStatus linear(MatrixView in, const WeightView& w, MatrixView out,
                                 Workspace scratch, E epi) {
        if (in.rows != out.rows) return DispatchStatus::Invalid;
        auto s = quant::detail::check_op(in, w, out, epi);
        if (s != DispatchStatus::Ok) return s;
        return quant::detail::bucket<Format>(in, w, nullptr, in.rows, out, scratch, epi);
    }
    static DispatchStatus moe(MatrixView in, std::span<const Route> routes,
                              std::span<const WeightView> weights, MatrixView out, Workspace scratch, E epi) {
        return quant::detail::route_jobs(in, routes, weights, out, scratch, epi,
            [&](const WeightView& w, const quant::detail::Job* jobs, uint32_t n, MatrixView partial) {
                return quant::detail::bucket<Format>(in, w, jobs, n, partial, scratch, epi);
            });
    }
};
} // namespace hdlab
