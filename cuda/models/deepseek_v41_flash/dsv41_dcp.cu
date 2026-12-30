#include "dsv41_dcp.hpp"

namespace hdlab::dsv41 {
namespace {

// One block per query. A bitonic network accepts unsorted local selections,
// including padding anywhere in the input. Each pair has just one writer.
__global__ void dsv41_dcp_merge_topk_kernel(int degree, const DcpCandidate* local, DcpCandidate* out, int *top) {
    extern __shared__ DcpCandidate items[];
    const int count = degree * dcp_top_k;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const size_t row = size_t(i / dcp_top_k) * gridDim.x + blockIdx.x;
        items[i] = dcp_detail::canonical(local[row * dcp_top_k + i % dcp_top_k]);
    }
    __syncthreads();
    dcp_detail::sort_candidates(items, count, threadIdx.x, blockDim.x);
    for (int i = threadIdx.x; i < dcp_top_k; i += blockDim.x)
        publish_dcp_candidate(out, top, size_t(blockIdx.x) * dcp_top_k + i, items[i]);
}

template<class T>
__global__ void dsv41_dcp_merge_lse_kernel(int degree, const T* partial, const float* lse, T* out,
                                         int heads, int dim, const float* sink) {
    __shared__ float w[dcp_max_degree];
    const size_t i = blockIdx.x, n = gridDim.x;
    if (threadIdx.x == 0)
        dcp_detail::weights(w, lse + i, n, degree, sink ? sink[i % heads] : -INFINITY);
    __syncthreads();
    for (size_t d = threadIdx.x; d < size_t(dim); d += blockDim.x) {
        const size_t j = i * dim + d;
        out[j] = dcp_detail::merge_value(partial + j, n * dim, degree, w);
    }
}

} // namespace

cudaError_t dsv41_dcp_merge_topk(DcpLayout layout, const DcpCandidate* local, DcpCandidate* out,
                                 int m, cudaStream_t stream, int *top) {
    if (!local || !out || m <= 0) return cudaErrorInvalidValue;
    const size_t bytes = layout.degree * dcp_top_k * sizeof(DcpCandidate);
    dsv41_dcp_merge_topk_kernel<<<m, 256, bytes, stream>>>(layout.degree, local, out, top);
    return cudaGetLastError();
}

template<class T>
cudaError_t dsv41_dcp_merge_lse(DcpLayout layout, const T* partial, const float* lse, T* out,
                                int m, int heads, int dim, const float* attn_sink, cudaStream_t stream) {
    if (!partial || !lse || !out || !dcp_detail::valid_shape(layout.degree, m, heads, dim))
        return cudaErrorInvalidValue;
    dsv41_dcp_merge_lse_kernel<<<m * heads, 256, 0, stream>>>(
        layout.degree, partial, lse, out, heads, dim, attn_sink);
    return cudaGetLastError();
}

template cudaError_t dsv41_dcp_merge_lse<float>(DcpLayout, const float*, const float*, float*,
                                                 int, int, int, const float*, cudaStream_t);
template cudaError_t dsv41_dcp_merge_lse<uint16_t>(DcpLayout, const uint16_t*, const float*, uint16_t*,
                                                    int, int, int, const float*, cudaStream_t);

} // namespace hdlab::dsv41

#include "dsv41_forward.hpp"

namespace hdlab::dsv41 {
namespace {
__global__ void stripe_pages(DcpLayout layout, int owner, const int *pages, int width, int *table, int *length) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) *length = layout.local_visible_rows(width, owner);
    if (i * layout.page_rows < width && layout.page_owner(i) == owner)
        table[layout.local_page_index(i)] = pages[i];
}

// One CTA per query and head. Window keys occur on just one rank. The
// compressed dense plane contains only this rank's logical page stripe.
__global__ void stripe_mla(DcpLayout layout, int owner, const BFloat *queries, const BFloat *dense,
                           const int *window, int win, const int *top, uint16_t *out, float *lse) {
    __shared__ int ids[640];
    __shared__ float scores[640];
    __shared__ float peak, mass;
    int row = blockIdx.y, head = row * 8 + blockIdx.x, t = threadIdx.x;
    if (t < 128) ids[t] = owner ? -1 : window[row * 128 + t];
    for (int j = t; j < dcp_top_k; j += 256)
        ids[128 + j] = layout.dense_row(top[row * dcp_top_k + j], owner, win);
    __syncthreads();
    for (int j = t / 32; j < 640; j += 8) {
        float dot = 0;
        if (ids[j] >= 0)
            for (int col = t % 32; col < 512; col += 32)
                dot += float(queries[head * 512 + col]) * float(dense[ids[j] * 512 + col]);
        for (int d = 16; d; d >>= 1) dot += __shfl_down_sync(~0u, dot, d);
        if (!(t % 32)) scores[j] = ids[j] >= 0 ? dot * rsqrtf(512.f) : -INFINITY;
    }
    __syncthreads();
    if (!t) {
        peak = -INFINITY;
        for (float x : scores) peak = fmaxf(peak, x);
        mass = 0;
        for (float &x : scores) {
            x = x == -INFINITY ? 0.f : expf(x - peak);
            mass += x;
        }
        lse[head] = dcp_partial_lse(peak, mass);
    }
    __syncthreads();
    float a = 0, b = 0;
    for (int j = 0; j < 640; ++j) {
        if (ids[j] < 0) continue;
        int col = ids[j] * 512 + t;
        a += scores[j] * float(dense[col]);
        b += scores[j] * float(dense[col + 256]);
    }
    out[head * 512 + t] = quant::to_bf16(mass ? a / mass : 0.f);
    out[head * 512 + t + 256] = quant::to_bf16(mass ? b / mass : 0.f);
}
} // namespace

void Rank::dcp_attention(int degree, int layer, const AttnStepPlan &step, const BFloat *queries, BFloat *output,
                         int stride, int offset, const float *sink, const uint8_t *view, int win, const int *window_ids,
                         Pages cache, int width, const DcpCandidate *local, int count, int *canonical_top) {
    DcpLayout layout(degree, plan.tp, cache.size);
    // Do not change the lease table: subsequent DP passes and prefix snapshots
    // still need the replicated backing pages. Compact just the active view.
    auto table = reinterpret_cast<int *>(ws);
    int pages = (width + cache.size - 1) / cache.size;
    stripe_pages<<<(pages + 255) / 256, 256, 0, st>>>(layout, id, cache.table, width, table, table + pages);
    cache.table = table;
    if (prepare_sparse_attention_kv(view, win, cache, table + pages, layout.local_visible_rows(width, id), mla, st))
        throw std::runtime_error("context stripe preparation");

    // Bound scratch independently of prompt length. Send a group of eight
    // heads at a time, including for uneven TP head partitions.
    for (int base = 0; base < count; base += 256) {
        unsigned n = std::min(256, count - base);
        const size_t group = size_t(n) * 8 * 512;
        auto selected = reinterpret_cast<DcpCandidate *>(ws);
        auto qbuf = reinterpret_cast<BFloat *>(selected + n * 512);
        auto qgroup = qbuf + group;
        auto part = reinterpret_cast<uint16_t *>(qgroup + group * plan.tp);
        auto parts = part + group;
        auto logs = reinterpret_cast<float *>(parts + group * plan.tp);
        auto all_logs = logs + n * 8;
        auto merged = reinterpret_cast<uint16_t *>(all_logs + n * 8 * plan.tp);
        if (reinterpret_cast<uint8_t *>(merged + group) > ws + bytes)
            throw std::logic_error("context stripe workspace");
        auto gather = [&](auto *source, auto *dest, unsigned columns) {
            size_t size = size_t(n) * columns;
            if (!comm.hdlab_comm_allgather_bytes({1, seq++, unsigned(43 + layer), n, columns},
                    {reinterpret_cast<const std::byte *>(source), size},
                    {reinterpret_cast<std::byte *>(dest), size * plan.tp}, ticket, st))
                throw std::runtime_error("context stripe exchange");
        };
        auto top = canonical_top + size_t(base) * dcp_top_k;
        // Only indexers publish new logical IDs. Reuse layers still exchange
        // queries and merge the attention partials for their own window.
        if (local) {
            auto gathered = reinterpret_cast<DcpCandidate *>(qgroup);
            gather(local + base * dcp_top_k, gathered, dcp_top_k * sizeof(DcpCandidate));
            check(dsv41_dcp_merge_topk(layout, gathered, selected, n, st, top));
        }
        for (int owner = 0; owner < plan.tp; ++owner) {
            auto slice = step.ranks[owner];
            for (int h = 0; h < slice.head_count; h += 8) {
                if (id == owner)
                    check(cudaMemcpy2DAsync(qbuf, 8192, queries + base * stride + h * 512, stride * 2,
                                            8192, n, cudaMemcpyDeviceToDevice, st));
                else check(cudaMemsetAsync(qbuf, 0, group * 2, st));
                gather(qbuf, qgroup, 8192);
                stripe_mla<<<dim3(8, n), 256, 0, st>>>(layout, id, qgroup + owner * group, mla.dense,
                    window_ids + base * 128, win, top, part, logs);
                gather(part, parts, 8192);
                gather(logs, all_logs, 8 * sizeof(float));
                if (id == owner) {
                    check(dsv41_dcp_merge_lse(layout, parts, all_logs, merged, n, 8, 512, sink + offset + h, st));
                    check(cudaMemcpy2DAsync(output + base * stride + h * 512, stride * 2, merged, 8192,
                                            8192, n, cudaMemcpyDeviceToDevice, st));
                }
            }
        }
    }
}
} // namespace hdlab::dsv41
