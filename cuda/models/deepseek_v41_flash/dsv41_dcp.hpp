#pragma once
#include "dsv41_page_table.hpp"
#include "quant/bf16/bf16.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace hdlab::dsv41 {

inline constexpr int dcp_max_degree = 4;
inline constexpr int dcp_top_k = 512;
static_assert(std::has_single_bit(unsigned(dcp_top_k)));

enum class DcpPath { Dense, Merge, Reuse };

constexpr DcpPath dcp_path(bool enabled, int width, bool indexer) {
    if (!enabled || width < dcp_top_k) return DcpPath::Dense;
    return indexer ? DcpPath::Merge : DcpPath::Reuse;
}

struct DcpLayout {
    const int degree;
    const int page_rows; // compressed rows per logical page, e.g. rows_per_page(ratio)

    constexpr DcpLayout(int cp_kv_degree, int tp_size, int rows = tokens_per_page)
        : degree(cp_kv_degree), page_rows(rows), shift_(std::countr_zero(unsigned(degree))) {
        if (degree < 1 || degree > dcp_max_degree || !std::has_single_bit(unsigned(degree)) ||
            degree > tp_size || rows <= 0)
            throw std::invalid_argument("invalid DCP layout");
    }

    // Same low-bit striping as hdlab_core::state::PageLayout. Page IDs are nonnegative.
    HDLAB_HD constexpr int page_owner(int logical_page) const { return logical_page & (degree - 1); }
    HDLAB_HD constexpr int local_page_index(int logical_page) const { return logical_page >> shift_; }

    // Only the owner translates a canonical compressed ID to its local dense plane.
    HDLAB_HD constexpr int dense_row(int key, int owner, int win) const {
        if (key < 0 || page_owner(key / page_rows) != owner) return -1;
        return win + local_page_index(key / page_rows) * page_rows + key % page_rows;
    }

    HDLAB_HD constexpr int local_visible_rows(int total_visible_rows, int cp_rank) const {
        if (total_visible_rows <= 0 || cp_rank < 0 || cp_rank >= degree) return 0;
        const int full = total_visible_rows / page_rows;
        const int tail_owner = page_owner(full);
        const int pages = local_page_index(full) + int(cp_rank < tail_owner);
        return pages * page_rows + (cp_rank == tail_owner ? total_visible_rows % page_rows : 0);
    }

private:
    const int shift_;
};

struct DcpCandidate {
    float score;
    int global_row_id;
};
static_assert(sizeof(DcpCandidate) == 8);

HDLAB_HD void publish_dcp_candidate(DcpCandidate *out, int *top, size_t index, DcpCandidate item) {
    out[index] = item;
    if (top) top[index] = item.global_row_id;
}

// Convert local online softmax state to an exchangeable FP32 log mass. Near
// large logits, subtracting a common origin before adding log(sum_exp) keeps
// small differences between ranks. Use the same origin for every rank and sink.
HDLAB_HD float dcp_partial_lse(float peak, float sum_exp, float origin = 0.f) {
    return sum_exp > 0.f ? (peak - origin) + logf(sum_exp) : -INFINITY;
}

namespace dcp_detail {
HDLAB_HD DcpCandidate canonical(DcpCandidate x) {
    // Padding always loses, even to a real row with score -infinity.
    return x.global_row_id < 0 || x.score != x.score ? DcpCandidate{-INFINITY, -1} : x;
}

HDLAB_HD bool better(DcpCandidate a, DcpCandidate b) {
    if (a.global_row_id < 0 || b.global_row_id < 0) return a.global_row_id > b.global_row_id;
    return a.score > b.score || (a.score == b.score && a.global_row_id < b.global_row_id);
}

// Bitonic sort for a power-of-two number of candidates. Each stage assigns
// each pair to one thread. The CPU reference runs all pairs serially.
HDLAB_HD void sort_candidates(DcpCandidate* items, int count, int first, int step) {
    for (int width = 2; width <= count; width *= 2) {
        for (int gap = width / 2; gap; gap /= 2) {
            for (int pair = first; pair < count / 2; pair += step) {
                const int lo = 2 * pair - (pair & (gap - 1));
                const int hi = lo + gap;
                const auto a = items[lo], b = items[hi];
                const bool reverse = (lo & width) != 0;
                if (reverse ? better(a, b) : better(b, a)) {
                    items[lo] = b;
                    items[hi] = a;
                }
            }
#ifdef __CUDA_ARCH__
            __syncthreads();
#endif
        }
    }
}

inline bool valid_shape(int degree, int m, int heads, int dim) {
    return m > 0 && heads > 0 && dim > 0 && m <= INT_MAX / heads &&
           size_t(m) * heads <= SIZE_MAX / sizeof(float) / degree / dim;
}

HDLAB_HD float mass(float x, float peak) {
    if (x == -INFINITY) return 0.f;
    return x == peak ? 1.f : expf(x - peak); // also avoids +inf - +inf
}

// Partials exclude the sink. Add its zero-valued key exactly once to the denominator.
HDLAB_HD void weights(float* w, const float* lse, size_t stride, int degree, float sink) {
    float peak = sink;
    for (int r = 0; r < degree; ++r) peak = fmaxf(peak, lse[r * stride]);
    float z = mass(sink, peak);
    for (int r = 0; r < degree; ++r) {
        w[r] = mass(lse[r * stride], peak);
        z += w[r];
    }
    if (z > 0.f)
        for (int r = 0; r < degree; ++r) w[r] /= z;
}

template<class T>
HDLAB_HD T merge_value(const T* partial, size_t stride, int degree, const float* w) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, uint16_t>);
    float value = 0.f;
    for (int r = 0; r < degree; ++r) {
        if (!w[r]) continue; // an empty rank need not initialize its output
        if constexpr (std::is_same_v<T, float>) value += w[r] * partial[r * stride];
        else value += w[r] * quant::from_bf16(partial[r * stride]);
    }
    if constexpr (std::is_same_v<T, float>) return value;
    else return quant::to_bf16(value);
}
} // namespace dcp_detail

// Rank-major input [degree,m,512], disjoint global IDs, arbitrary local order.
// Output [m,512] is best first, padded with (-inf,-1).
inline void dcp_merge_topk_host(DcpLayout layout, const DcpCandidate* local, DcpCandidate* out, int m, int *top = nullptr) {
    if (!local || !out || m <= 0) throw std::invalid_argument("invalid DCP top-k inputs");
    std::array<DcpCandidate, dcp_max_degree * dcp_top_k> candidates;
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < layout.degree; ++r) {
            const auto* src = local + (size_t(r) * m + i) * dcp_top_k;
            std::transform(src, src + dcp_top_k, candidates.begin() + r * dcp_top_k, dcp_detail::canonical);
        }
        dcp_detail::sort_candidates(candidates.data(), layout.degree * dcp_top_k, 0, 1);
        for (int j = 0; j < dcp_top_k; ++j)
            publish_dcp_candidate(out, top, size_t(i) * dcp_top_k + j, candidates[j]);
    }
}

// Rank-major partial[degree,m,heads,dim], natural-log lse[degree,m,heads],
// optional attn_sink[heads], output[m,heads,dim]. T is FP32 or raw BF16 bits.
template<class T>
inline void dcp_merge_lse_host(DcpLayout layout, const T* partial, const float* lse, T* out,
                               int m, int heads, int dim, const float* attn_sink = nullptr) {
    if (!partial || !lse || !out || !dcp_detail::valid_shape(layout.degree, m, heads, dim))
        throw std::invalid_argument("invalid DCP attention inputs");
    const size_t n = size_t(m) * heads;
    for (size_t i = 0; i < n; ++i) {
        float w[dcp_max_degree];
        dcp_detail::weights(w, lse + i, n, layout.degree, attn_sink ? attn_sink[i % heads] : -INFINITY);
        for (int d = 0; d < dim; ++d) {
            const size_t j = i * dim + d;
            out[j] = dcp_detail::merge_value(partial + j, n * dim, layout.degree, w);
        }
    }
}

#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
// Asynchronous launchers with the same shapes as the CPU references.
cudaError_t dsv41_dcp_merge_topk(DcpLayout layout, const DcpCandidate* local, DcpCandidate* out,
                                 int m, cudaStream_t stream, int *top = nullptr);

template<class T>
cudaError_t dsv41_dcp_merge_lse(DcpLayout layout, const T* partial, const float* lse, T* out,
                                int m, int heads, int dim, const float* attn_sink, cudaStream_t stream);
#endif

} // namespace hdlab::dsv41
