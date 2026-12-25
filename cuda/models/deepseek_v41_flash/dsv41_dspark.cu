#include "dsv41_forward.hpp"
#include "dsv41_kernels.cuh"
#include "dsv41_plan.hpp"
#include "core/bf16_tc_gemm.cuh"

namespace hdlab::dsv41 {
namespace {
constexpr int H = 5120;
__global__ void concat(const BFloat *taps, BFloat *dst, int stride) {
    int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    dst[r * 3 * H + j] = taps[(j / H * stride + r) * H + j % H];
}
__global__ void normalize(BFloat *x, const BFloat *weight) {
    __shared__ float sums[256];
    int t = threadIdx.x;
    x += blockIdx.x * H;
    float sum = 0;
    for (int i = t; i < H; i += 256)
        sum += float(x[i]) * float(x[i]);
    sums[t] = sum;
    for (int d = 128; d; d /= 2) {
        __syncthreads();
        if (t < d)
            sums[t] += sums[t + d];
    }
    __syncthreads();
    for (int i = t; i < H; i += 256)
        x[i] = float(x[i]) * rsqrtf(sums[0] / H + 1.e-20f) * float(weight[i]);
}
__global__ void lookup_confidence(const BFloat *hidden, const int *tokens, const int64_t *chain,
                                  const BFloat *table, BFloat *embeddings, const float *projection,
                                  float *prob, int step) {
    int r = blockIdx.x, t = threadIdx.x, row = r * 5 + step;
    auto prev = step ? chain[(step - 1) * gridDim.x + r] : tokens[r * 5];
    BFloat value = table[prev * 256 + t];
    embeddings[r * 256 + t] = value;
    float sum = 0;
    for (int i = t; i < H; i += 256)
        sum += float(hidden[row * H + i]) * projection[i];
    __shared__ float sums[256];
    sums[t] = sum + float(value) * projection[H + t];
    for (int d = 128; d; d /= 2) {
        __syncthreads();
        if (t < d)
            sums[t] += sums[t + d];
    }
    if (!t)
        prob[row] = 1.f / (1.f + expf(-sums[0]));
}
__global__ void add_base(float *bias, const float *base, int step, int width, uint64_t *bad) {
    int r = blockIdx.y, j = blockIdx.x * 128 + threadIdx.x;
    float v = bias[r * width + j] + base[(5 * r + step) * width + j];
    bias[r * width + j] = v;
    if (!isfinite(v))
        atomicOr(reinterpret_cast<unsigned long long *>(bad), 1ull);
}
} // namespace
namespace {
__global__ void draft_mask(const int *len, int *ids, int *offsets) {
    int r = blockIdx.x, j = threadIdx.x;
    if (j < 133)
        ids[r * 133 + j] = draft_index(*len, j);
    if (!j)
        offsets[r] = 133 * r;
    if (!r && !j)
        offsets[5] = 665;
}
} // namespace
void Rank::draft_attention(const Segment &seg, int layer, const float *sink) {
    auto &w = mtp[seg.slot][layer];
    unpack_rows(w.ring, mla.dense, 192, st);
    unpack_rows(packed_kv + seg.row * 584, mla.dense + 192 * 512, 5, st);
    // Additional eager proposals already have their validated length in the anchor position.
    auto len = seg.row ? pos + seg.row : d_mtp_len + layer;
    draft_mask<<<5, 160, 0, st>>>(len, mla.indices, mla.offsets);
    check(cudaGetLastError());
    if (dsv41_mla64(reinterpret_cast<const uint16_t *>(q + seg.row * 32768), mla.dense, mla.indices,
                    mla.offsets, sink, reinterpret_cast<uint16_t *>(o + seg.row * 32768), 5, 197,
                    1.f / sqrtf(512.f), false, nullptr, 0, st))
        throw std::runtime_error("DSpark attention");
}
void Rank::ingest(const Segment &seg, int committed, int stride) {
    // Only the last 192 committed tokens can survive this write.
    int m = std::min(committed, 192), end = seg.start + committed, row = seg.row + committed - m;
    concat<<<dim3(60, m), 256, 0, st>>>(taps + row * H, q, stride);
    activation(q, m * 3 * H, st);
    auto project = [&](BFloat *src, MX w, BFloat *dst, int n, int k) {
        if (dsv41_linear(src, w.w, w.s, dst, m, n, k, 0, n, ws, bytes, st))
            throw std::runtime_error("MTP projection");
    };
    project(q, weights.main_proj, x, H, 3 * H);
    normalize<<<m, 256, 0, st>>>(x, weights.main_norm);
    activation(x, m * H, st);
    for (int l = 0; l < 3; l++) {
        auto &w = mtp[seg.slot][l];
        auto &layer = weights.mtp[l];
        project(x, layer.kv, kv, 512, H);
        if (pack_window(kv, layer.kvn, positions + row, rope[0], packed_kv, m, st))
            throw std::runtime_error("MTP KV");
        int first = (end - m) % 192, n = std::min(m, 192 - first);
        check(cudaMemcpyAsync(w.ring + first * 584, packed_kv, n * 584, cudaMemcpyDeviceToDevice, st));
        if (m > n)
            check(cudaMemcpyAsync(w.ring, packed_kv + n * 584, (m - n) * 584, cudaMemcpyDeviceToDevice, st));
        w.len = end;
    }
    check(cudaGetLastError());
}
void Rank::argmax(const float *data, int n) {
    auto v = plan.head[id];
    if (sm80_tp_local_argmax_pack(data, send, n, v.rows, 4 * v.rows, v.offset, 0, st) ||
        !comm.hdlab_comm_allgather_bytes({1, seq++, 41, unsigned(n), 16}, {send, size_t(n) * 16},
                                         {recv, size_t(n) * 48}, ticket, st))
        throw std::runtime_error("argmax exchange");
    for (int r = 0; r < 3; r++)
        check(cudaMemcpy2DAsync(ws + 16 * r, 48, recv + 16 * r * n, 16, 16, n, cudaMemcpyDeviceToDevice, st));
    if (sm80_tp_ag_reduce_argmax(ws, result, n, 3, st))
        throw std::runtime_error("argmax reduce");
}
void Rank::draft_head(int n) {
    auto v = plan.head[id];
    int m = n * 5;
    if (hdlab_mhc_post_collapse_rmsnorm(nullptr, h, nullptr, nullptr, pre, nullptr, nullptr, final_hidden,
                                        inv, m, H, 0, 1, 0, 1e-20f, 1e-20f, st))
        throw std::runtime_error("MTP final collapse");
    check(cudaMemcpyAsync(x, final_hidden, m * H * 2, cudaMemcpyDeviceToDevice, st));
    normalize<<<m, 256, 0, st>>>(x, weights.draft_norm);
    if (!bf16_tc::launch_gemm(st, local_sm, weights.head, x, m, v.rows, H, logits))
        throw std::runtime_error("MTP base head");
    auto chain = reinterpret_cast<int64_t *>(o);
    for (int i = 0; i < 5; i++) {
        lookup_confidence<<<n, 256, 0, st>>>(final_hidden, tokens, chain, weights.markov_embed, y,
                                             weights.confidence, prob, i);
        if (!bf16_tc::launch_gemm(st, local_sm, weights.markov_head, y, n, v.rows, 256, bias_logits))
            throw std::runtime_error("MTP Markov head");
        add_base<<<dim3(v.rows / 128, n), 128, 0, st>>>(bias_logits, logits, i, v.rows, hashes + 120);
        argmax(bias_logits, n);
        check(cudaMemcpyAsync(chain + i * n, result, n * 8, cudaMemcpyDeviceToDevice, st));
    }
}
void Rank::read_draft(int n) {
    int m = 5 * n;
    auto chain = reinterpret_cast<int64_t *>(o);
    std::vector<int64_t> ids(m);
    out.confidence.resize(m);
    check(cudaMemcpyAsync(ids.data(), chain, m * 8, cudaMemcpyDeviceToHost, st));
    check(cudaMemcpyAsync(out.confidence.data(), prob, m * 4, cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    for (int r = 0; r < n; r++)
        for (int i = 0; i < 5; i++) {
            if (!std::isfinite(out.confidence[r * 5 + i]) || unsigned(ids[i * n + r]) >= 129280)
                throw std::runtime_error("invalid draft");
            out.tokens.push_back(ids[i * n + r]);
        }
}
int Rank::sample(const float *row, Sampling s, int capacity) {
    auto v = plan.head[id];
    std::vector<float> local(v.rows);
    check(cudaMemcpyAsync(local.data(), row, v.rows * 4, cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    return distributed_draw(local, id, s, plan, [&](const void *src, void *dst, size_t total) {
        for (size_t offset = 0; offset < total;) {
            size_t size = std::min(total - offset, size_t(capacity) * 64);
            unsigned width = size >= 64 ? 64 : unsigned(size);
            unsigned rows = size / width;
            size = rows * width;
            check(cudaMemcpyAsync(send, static_cast<const std::byte *>(src) + offset, size,
                                  cudaMemcpyHostToDevice, st));
            if (!comm.hdlab_comm_allgather_bytes({1, seq++, 42, rows, width}, {send, size}, {recv, 3 * size},
                                                 ticket, st))
                throw std::runtime_error("sampling exchange");
            check(cudaMemcpy2DAsync(static_cast<std::byte *>(dst) + offset, total, recv, size, size, 3,
                                    cudaMemcpyDeviceToHost, st));
            offset += size;
        }
        check(cudaStreamSynchronize(st));
    });
}
} // namespace hdlab::dsv41
