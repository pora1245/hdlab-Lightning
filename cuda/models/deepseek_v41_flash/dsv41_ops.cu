#include "dsv41_dspark.hpp"
#include <cfloat>
#include <climits>
#include "dsv41_ops.hpp"
#include "dsv41_kernels.cuh"
#include "dsv41_plan.hpp"
#include "core/bf16_tc_gemm.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>

extern "C" int hdlab_rope_quant_insert_fp4_sm80(const void*, const void*, const void*, void*, const void*,
                                                int64_t, int64_t, int, int, int, int, int, cudaStream_t);
extern "C" int dsv41_paged_logits(const void*, const uint8_t*, const float*, const int*, const int*, float*,
                                  int, int, int, int, cudaStream_t);
extern "C" int hdlab_topk_per_row_sm80(const void*, const void*, const void*, void*, int, int, int, int,
                                       void*);

namespace hdlab::dsv41 {
namespace {
int status() { return cudaGetLastError() == cudaSuccess ? 0 : -2; }
// Keep the same K reduction tree for tiny verification batches and long prefills.
template <class T>
bool project(cudaStream_t st, const BFloat* w, const BFloat* x, int m, int n, int k, T* y) {
    if (!w || !x || !y) return false;
    if (m > 32) return bf16_tc::launch_gemm(st, min_sm_count, w, x, m, n, k, y);
    bf16_tc::detail::prefill<64, 64, 256, T, false><<<(n + 63) / 64, 256, 0, st>>>(w, nullptr, x, m, n, k, y);
    return status() == 0;
}
bool valid(Pages p) { return p.data && p.table && p.size > 0 && p.size <= max_position && p.count > 0 && p.count <= INT_MAX / p.size; }
struct Frequencies {
    float f[2][32];
};
__global__ void generate(float* a, float* b, Frequencies freq, int n) {
    int i = blockIdx.x * 256 + threadIdx.x, p = i / 32, j = i % 32;
    if (p >= n) return;
    for (int t = 0; t < 2; t++) {
        float* row = (t ? b : a) + 64 * p;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        double x = double(p * freq.f[t][j]) * 0.318309886183790671537767526745028724;
        float s, c;
        sincospif(float(x - rint(x * 0.5) * 2.0), &s, &c);
        row[j] = c;
        row[32 + j] = s;
#else
        sincosf(p * freq.f[t][j], row + 32 + j, row + j);
#endif
    }
}
__global__ void rotation(BFloat* x, int heads, int dim, const int* pos, const float* table, bool inverse,
                         int vectors) {
    int v = blockIdx.x * 8 + threadIdx.x / 32, j = threadIdx.x % 32;
    if (v >= vectors) return;
    auto cs = table + 64 * pos[v / heads];
    auto y = x + size_t(v + 1) * dim - 64 + 2 * j;
    float a = float(y[0]), b = float(y[1]), c = cs[j], s = inverse ? -cs[j + 32] : cs[j + 32];
    y[0] = a * c - b * s;
    y[1] = a * s + b * c;
}
template <int N> __device__ void norm(float x, const BFloat* w, BFloat* out) {
    __shared__ float r[N];
    int i = threadIdx.x;
    r[i] = x * x;
    for (int d = N / 2; d; d /= 2) {
        __syncthreads();
        if (i < d) r[i] += r[i + d];
    }
    __syncthreads();
    out[i] = x * rsqrtf(r[0] / N + 1e-20f) * float(w[i]);
}
__global__ void pool(CompressionScratch s, const BFloat* w, Compressor state) {
    int g = blockIdx.x, d = threadIdx.x;
    int first = g * state.ratio - state.len % state.ratio;
    float v;
    if (state.ratio == 1)
        v = s.kv[first * 512 + d];
    else {
        int i = first * 512 + d;
        float a = first < 0 ? state.carry_score[d] : s.score[i], b = s.score[i + 512];
        float x = first < 0 ? state.carry_kv[d] : s.kv[i], y = s.kv[i + 512];
        float peak = fmaxf(a, b);
        a = expf(a - peak);
        b = expf(b - peak);
        float inv = 1 / (a + b);
        v = x * (a * inv) + y * (b * inv);
    }
    norm<512>(float(BFloat(v)), w, s.latent + g * 512);
}
__global__ void key_norm(BFloat* keys, const BFloat* w) {
    auto row = keys + blockIdx.x * 128;
    norm<128>(float(row[threadIdx.x]), w, row);
}
__global__ void metadata(CompressionScratch s, int len, int m, int ratio) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < m) {
        s.visible[i] = (len + i + 1) / ratio;
        s.positions[i] = (len / ratio + i) * ratio;
    }
}
__device__ int physical(Pages p, int row) {
    int page = p.table[row / p.size];
    return unsigned(page) < unsigned(p.count) ? page * p.size + row % p.size : -1;
}
__device__ int encode(float v) {
    float a = fabsf(v);
    return (signbit(v) ? 8 : 0) |
           ((a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5));
}
__device__ float decode(int c) {
    int m = c & 7;
    float v = m < 4 ? m * .5f : m < 6 ? m - 2.f : 2.f * m - 8.f;
    return c & 8 ? -v : v;
}
__device__ float peak32(float x) {
    float a = fabsf(x);
    for (int d = 16; d; d /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, d));
    return a;
}
__global__ void insert_keys(CompressionScratch s, int base, int ratio, Pages kv, Pages index) {
    int i = blockIdx.x, d = threadIdx.x, j = base + i;
    if (!d) {
        s.slots[i] = physical(kv, j);
        // Existing fused insert takes the position of the group's last token.
        s.positions[i] = j * ratio + ratio - 1;
    }
    int slot = physical(index, j);
    if (slot < 0) return;
    auto page = index.data + int64_t(slot / index.size) * index.size * 68;
    float v = float(s.key[i * 128 + d]);
    int e = int(ceilf(log2f(fmaxf(peak32(v), 6 * 0x1p-126f) * (1.f / 6))));
    int code = encode(ldexpf(v, -e));
    int other = __shfl_xor_sync(0xffffffff, code, 1);
    if (!(d & 1)) page[64 * (slot % index.size) + d / 2] = code | (other << 4);
    if (!(d % 32)) page[64 * index.size + 4 * (slot % index.size) + d / 32] = 127 + e;
}
template <bool FP8> __global__ void quant(const BFloat* x, int groups, BFloat* out) {
    int g = blockIdx.x * 8 + threadIdx.x / 32;
    if (g >= groups) return;
    auto p = x + g * 32 + threadIdx.x % 32;
    float v = float(*p);
    float a = peak32(v);
    float scale =
        exp2f(ceilf(log2f(FP8 ? fmaxf(a, 1e-4f) * (1.f / 448) : fmaxf(a, 6 * 0x1p-126f) * (1.f / 6))));
    float y = v / scale;
    out[p - x] = scale * (FP8 ? float(__nv_fp8_e4m3(y)) : decode(encode(y)));
}
__global__ void scale_weights(float* w, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) w[i] = float(BFloat(w[i])) / 64.f;
}
} // namespace
void activation(const BFloat* x, BFloat* out, int n, cudaStream_t st) {
    quant<true><<<(n+255)/256,256,0,st>>>(x, n/32, out);
}
void activation(BFloat* x, int n, cudaStream_t st) { activation(x, x, n, st); }
int rope_tables(float* a, float* b, int n, cudaStream_t st) {
    if (!a || !b || n <= 0 || n > max_position) return -1;
    Frequencies freq;
    auto corrected = [](double r) { return 32 * log(65536 / (r * 2 * M_PI)) / log(160000.); };
    int lo = floor(corrected(32)), hi = ceil(corrected(1));
    for (int i = 0; i < 32; ++i) {
        freq.f[0][i] = 1.f / powf(10000.f, i / 32.f);
        float f = 1.f / powf(160000.f, i / 32.f);
        float smooth = 1 - std::clamp(float(i - lo) / (hi - lo), 0.f, 1.f);
        freq.f[1][i] = f / 16 * (1 - smooth) + f * smooth;
    }
    generate<<<(n + 7) / 8, 256, 0, st>>>(a, b, freq, n);
    return status();
}
int rotate(BFloat* x, int m, int h, int d, const int* pos, const float* t, bool inv, cudaStream_t st) {
    if (!x || !pos || !t || d < 64 || m <= 0 || m > max_position || h <= 0 || h > 256) return -1;
    rotation<<<(m * h + 7) / 8, 256, 0, st>>>(x, h, d, pos, t, inv, m * h);
    return status();
}
int Compressor::prepare(const BFloat* x, int m, CompressionWeights w, CompressionScratch s,
                        const float* table, cudaStream_t st) {
    if (pending || m <= 0 || len < 0 || m > max_position - len || (ratio != 1 && ratio != 2) || !s.visible ||
        !s.positions || !s.latent || !s.key || !w.norm || !w.k_norm || !table ||
        (ratio == 2 && (!carry_kv || !carry_score)))
        return -1;
    if (!project(st, w.kv, x, m, 512, 5120, s.kv) ||
        (ratio == 2 && !project(st, w.gate, x, m, 512, 5120, s.score)))
        return -2;
    metadata<<<(m + 255) / 256, 256, 0, st>>>(s, len, m, ratio);
    int groups = (m + len) / ratio - len / ratio;
    if (groups) {
        pool<<<groups, 512, 0, st>>>(s, w.norm, *this);
        if (!project(st, w.wk, s.latent, groups, 128, 512, s.key)) return -2;
        key_norm<<<groups, 128, 0, st>>>(s.key, w.k_norm);
        if (rotate(s.key, groups, 1, 128, s.positions, table, false, st)) return -2;
    }
    if (status()) return -2;
    pending = m;
    return 0;
}
int Compressor::preview(CompressionScratch s, Pages kv, Pages index, const float* t, cudaStream_t st) const {
    if (!pending) return -1;
    int groups = (len + pending) / ratio - len / ratio;
    if (groups) {
        if (!valid(kv) || !valid(index) || !s.slots || !t) return -1;
        insert_keys<<<groups, 128, 0, st>>>(s, len / ratio, ratio, kv, index);
        if (status() || hdlab_rope_quant_insert_fp4_sm80(s.latent, s.positions, t, kv.data, s.slots, 64,
                                                         384LL * kv.size, kv.size, ratio, groups, 1, 1, st))
            return -2;
    }
    return 0;
}
int Compressor::commit_or_rollback(int end, CompressionScratch s, Pages kv, Pages index, const float* t,
                                   cudaStream_t st) {
    if (!pending || end < len || end > len + pending) return -1;
    int groups = end / ratio - len / ratio;
    if (groups) {
        Compressor prefix = *this;
        prefix.pending = end - len;
        int rc = prefix.preview(s, kv, index, t, st);
        if (rc) return rc;
    }
    if (int row = carry_row(ratio, len, end); row >= 0) {
        int i = row * 512;
        if (cudaMemcpyAsync(carry_kv, s.kv + i, 2048, cudaMemcpyDeviceToDevice, st) ||
            cudaMemcpyAsync(carry_score, s.score + i, 2048, cudaMemcpyDeviceToDevice, st))
            return -2;
    }
    len = end;
    pending = 0;
    return 0;
}
int index_queries(const BFloat* x, BFloat* qr, QueryWeights w, const int* pos, const float* t, BFloat* q,
                  float* weights, int m, cudaStream_t st) {
    if (!qr || !q || !pos || !t || !w.marlin || !w.scales || m <= 0 || m > max_position) return -1;
    if (!project(st, w.weights_proj, x, m, 32, 5120, weights)) return -2;
    scale_weights<<<(m + 7) / 8, 256, 0, st>>>(weights, m * 32);
    quant<true><<<(m * 40 + 7) / 8, 256, 0, st>>>(qr, m * 40, qr);
    for (int i = 0; i < m; i += 128)
        if (dsv41_linear(qr + i * 1280, w.marlin, w.scales, q + i * 4096, std::min(m - i, 128), 4096, 1280, 0,
                         4096, nullptr, 0, st))
            return -2;
    if (rotate(q, m, 32, 128, pos, t, false, st)) return -2;
    quant<false><<<m * 16, 256, 0, st>>>(q, m * 128, q);
    return status();
}
namespace {
__global__ void block_scores(const float* logits, const int* visible, float* scores, int* counts, int width,
                             int blocks) {
    int row = blockIdx.x, n = min(visible[row], width), count = (n + 7) / 8;
    if (!threadIdx.x) counts[row] = count;
    for (int j = threadIdx.x; j < count; j += 256) {
        float best = -INFINITY;
        for (int k = j * 8; k < min(n, j * 8 + 8); ++k) best = fmaxf(best, logits[row * width + k]);
        // The radix selector rejects infinities. Reserve the largest finite
        // value for the newest block, including a partially populated block.
        scores[row * blocks + j] = j == count - 1 ? FLT_MAX : best;
    }
}
// Radix selection fixes the set. Restore position order independently of
// the order in which warps appended the chosen IDs.
__global__ void sort_blocks(int* ids, const int* counts) {
    if (counts[blockIdx.x] <= 2048) return;
    __shared__ int values[2048];
    ids += blockIdx.x * 2048;
    for (int i = threadIdx.x; i < 2048; i += 256) values[i] = ids[i];
    __syncthreads();
    for (int n = 2; n <= 2048; n *= 2)
        for (int d = n / 2; d; d /= 2) {
            for (int i = threadIdx.x; i < 1024; i += 256) {
                int j = 2 * i - (i & (d - 1));
                int a = values[j], b = values[j + d];
                if ((a > b) == !(j & n)) {
                    values[j] = b;
                    values[j + d] = a;
                }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < 2048; i += 256) ids[i] = values[i];
}
__global__ void restrict_scores(float* logits, int width, const int* visible, const int* candidates) {
    int r = blockIdx.x, n = min(width, visible[r]);
    if (n <= 16384) return;
    __shared__ int ids[2048];
    for (int i = threadIdx.x; i < 2048; i += 256) ids[i] = candidates[r * 2048 + i];
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += 256) {
        int lo = 0, hi = 2048;
        while (lo < hi) {
            int m = (lo + hi) / 2;
            if (ids[m] < i / 8)
                lo = m + 1;
            else
                hi = m;
        }
        if (lo == 2048 || ids[lo] != i / 8) logits[r * width + i] = -INFINITY;
    }
}
__global__ void shift_ids(int* top, int offset) {
    int i = blockIdx.x * 512 + threadIdx.x;
    if (top[i] >= 0) top[i] += offset;
}
// A zero visible length gives zero blocks. Both radix passes then pad the
// entire row with -1 without loading any of its unwritten scores.
int select_rows(float* logits, const int* visible, int* zero, int n, int width, int blocks,
                int* top, int* candidates, const int* restrict_to, cudaStream_t st) {
    auto scores = logits + n * width;
    auto counts = zero + n;
    if (candidates) {
        block_scores<<<n, 256, 0, st>>>(logits, visible, scores, counts, width, blocks);
        if (hdlab_topk_per_row_sm80(scores, zero, counts, candidates, n, blocks, blocks, 2048, st)) return -2;
        sort_blocks<<<n, 256, 0, st>>>(candidates, counts);
    }
    if (restrict_to && width > 16384)
        restrict_scores<<<n, 256, 0, st>>>(logits, width, visible, restrict_to);
    if (hdlab_topk_per_row_sm80(logits, zero, visible, top, n, width, width, 512, st)) return -2;
    return status();
}
__global__ void prepare_batch(const int* slots, int cols, int pages, int kv_stride, int* table,
                              int* offsets, int* zero, const int* starts, int ratio, int* lengths) {
    int r = blockIdx.x, slot = slots[r];
    if (!threadIdx.x) {
        offsets[r] = slot * kv_stride;
        zero[r] = 0;
        if (starts) lengths[r] = (starts[r] + 1) / ratio;
    }
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
        table[r * cols + j] = slot * pages + j;
}
__global__ void shift_ids_batched(int* top, const int* offsets) {
    int i = blockIdx.x * 512 + threadIdx.x;
    if (top[i] >= 0) top[i] += offsets[blockIdx.x];
}
__global__ void prepare_window_rows(const uint8_t* packed, uint8_t* ring, int* ids,
                                    const int* slots, const int* starts) {
    int r = blockIdx.x, j = threadIdx.x, p = starts[r], base = slots[r] * Window::slots;
    if (j < Window::bytes / 8)
        reinterpret_cast<uint64_t*>(ring + (base + p % Window::slots) * Window::bytes)[j] =
            reinterpret_cast<const uint64_t*>(packed + r * Window::bytes)[j];
    int id = max(0, p - 127) + j;
    ids[r * 128 + j] = id > p ? -1 : base + id % Window::slots;
}
} // namespace
int index_select(const BFloat* q, const float* w, Pages p, const int* visible, int m, int width,
                 Selection out, void* scratch, size_t bytes, cudaStream_t st) {
    if (!out.top || m <= 0 || m > max_position || width < 0 || width > max_position || out.offset < 0 ||
        (out.candidates && out.restrict_to))
        return -1;
    if (!width) {
        if (out.candidates && cudaMemsetAsync(out.candidates, -1, size_t(m) * 8192, st)) return -2;
        return cudaMemsetAsync(out.top, -1, size_t(m) * 2048, st) ? -2 : 0;
    }
    if (!q || !w || !valid(p) || !visible || !scratch) return -1;
    int blocks = out.candidates ? (width + 7) / 8 : 0;
    int step = std::min<size_t>(512, std::min(bytes, logits_cap) / (4 * (width + blocks + 2)));
    if (!step) return -1;
    for (int i = 0; i < m; i += step) {
        int n = std::min(m - i, step);
        auto logits = static_cast<float*>(scratch);
        auto scores = logits + n * width;
        auto zero = reinterpret_cast<int*>(scores + n * blocks);
        if (cudaMemsetAsync(zero, 0, n * 4, st) ||
            dsv41_paged_logits(q + i * 4096, p.data, w + i * 32, visible + i, p.table, logits, n, width,
                               p.size, p.count, st))
            return -2;
        auto top = out.top + i * 512;
        if (select_rows(logits, visible + i, zero, n, width, blocks, top,
                        out.candidates ? out.candidates + i * 2048 : nullptr,
                        out.restrict_to ? out.restrict_to + i * 2048 : nullptr, st)) return -2;
        if (out.offset) shift_ids<<<n, 512, 0, st>>>(top, out.offset);
        if (status()) return -2;
    }
    return 0;
}
int batched_prepare_window(const uint8_t* packed_kv, uint8_t* layer_ring_base, int* win_ids,
                           const int* slots, const int* starts, int m, cudaStream_t st) {
    if (!packed_kv || !layer_ring_base || !win_ids || !slots || !starts || m <= 0) return -1;
    prepare_window_rows<<<m, 128, 0, st>>>(packed_kv, layer_ring_base, win_ids, slots, starts);
    return status();
}
int index_select_batched(const BFloat* q, const float* w, const uint8_t* index_data, int total_pages,
                         int page_size, int pages_per_slot, int kv_pages_per_slot, const int* slots,
                         const int* visible, int m, int max_width, int* top, int* candidates,
                         const int* restrict_to, int* page_table_scratch, int* kv_offsets_scratch,
                         void* scratch, size_t bytes, cudaStream_t st) {
    return index_select_batched(q, w, index_data, total_pages, page_size, pages_per_slot, kv_pages_per_slot,
                                slots, BatchLengths{nullptr, 0, nullptr, visible}, m, max_width, top, candidates, restrict_to,
                                page_table_scratch, kv_offsets_scratch, scratch, bytes, st);
}
int index_select_batched(const BFloat* q, const float* w, const uint8_t* index_data, int total_pages,
                         int page_size, int pages_per_slot, int kv_pages_per_slot, const int* slots,
                         BatchLengths lengths, int m, int max_width, int* top, int* candidates,
                         const int* restrict_to, int* page_table_scratch, int* kv_offsets_scratch,
                         void* scratch, size_t bytes, cudaStream_t st) {
    if (!top || m <= 0 || m > 65535 || max_width < 0 || max_width > max_position ||
        (candidates && restrict_to)) return -1;
    if (!max_width) {
        if (candidates && cudaMemsetAsync(candidates, -1, size_t(m) * 8192, st)) return -2;
        return cudaMemsetAsync(top, -1, size_t(m) * 2048, st) ? -2 : 0;
    }
    const int* visible = lengths.starts ? lengths.output : lengths.prepared;
    const int blocks = candidates ? (max_width + 7) / 8 : 0;
    if (!q || !w || !index_data || !slots || !page_table_scratch || !kv_offsets_scratch ||
        !scratch || size_t(m) * (max_width + blocks + 2) * sizeof(float) > std::min(bytes, logits_cap) ||
        page_size <= 0 || pages_per_slot > total_pages || kv_pages_per_slot <= 0 ||
        !visible || (lengths.starts && lengths.ratio <= 0)) return -1;
    int cols = 1 + (max_width - 1) / page_size;
    if (cols > pages_per_slot) return -1;
    auto logits = static_cast<float*>(scratch);
    auto zero = reinterpret_cast<int*>(logits + m * (max_width + blocks));
    prepare_batch<<<m, 128, 0, st>>>(slots, cols, pages_per_slot, kv_pages_per_slot * page_size,
                                     page_table_scratch, kv_offsets_scratch, zero,
                                     lengths.starts, lengths.ratio, lengths.output);
    if (status() || dsv41_paged_logits_batched(q, index_data, w, visible, page_table_scratch,
                                                logits, m, max_width, page_size, cols, total_pages, st))
        return -2;
    if (select_rows(logits, visible, zero, m, max_width, blocks, top, candidates, restrict_to, st))
        return -2;
    shift_ids_batched<<<m, 512, 0, st>>>(top, kv_offsets_scratch);
    return status();
}
extern "C" int hdlab_dequantize_gather_k_fp4_sm80(void*, int64_t, int64_t, const void*, int64_t, const void*,
                                                  const void*, const void*, int64_t, int, int, int, int,
                                                  cudaStream_t);
namespace {
__global__ void unpack_window(const uint8_t* packed, BFloat* dense) {
    auto row = packed + blockIdx.x * 584;
    int d = threadIdx.x;
    __nv_fp8_e4m3 x;
    x.__x = row[d];
    dense[blockIdx.x * 512 + d] = ldexpf(float(x), int(row[512 + d / 32]) - 127);
}
__global__ void join_indices(const int* window, const int* top, int* ids, int* offsets) {
    int r = blockIdx.x, d = threadIdx.x;
    if (d < 128) ids[r * 640 + d] = window[r * 128 + d];
    ids[r * 640 + 128 + d] = top ? top[r * 512 + d] : -1;
    if (!d) {
        offsets[r] = 640 * r;
        if (r == gridDim.x - 1) offsets[r + 1] = 640 * (r + 1);
    }
}
} // namespace
void unpack_rows(const uint8_t* packed, BFloat* dense, int rows, cudaStream_t st) {
    unpack_window<<<rows, 512, 0, st>>>(packed, dense);
}
int sparse_attention(const BFloat* q, const uint8_t* window, int window_rows, const int* window_ids,
                     Pages cache, const int* length, int width, const int* top, const float* sink,
                     MlaScratch s, BFloat* out, int m, cudaStream_t st) {
    if (!q || !out || !window_ids || !s.indices || !s.offsets || m <= 0 || m > max_position ||
        (width && !top)) return -1;
    int rc = prepare_sparse_attention_kv(window, window_rows, cache, length, width, s, st);
    return rc ? rc : sparse_attention_prepared(q, window_rows, window_ids, width, top, sink, s, out, m, st);
}
int prepare_sparse_attention_kv(const uint8_t* window, int window_rows, Pages cache, const int* length,
                                int width, MlaScratch s, cudaStream_t st) {
    if (!window || !s.dense || window_rows <= 0 || window_rows > max_position + 127 ||
        width < 0 || width > max_position || (width && (!valid(cache) || !length)))
        return -1;
    unpack_window<<<window_rows, 512, 0, st>>>(window, s.dense);
    if (width && hdlab_dequantize_gather_k_fp4_sm80(s.dense, int64_t(window_rows + width) * 512, 512,
                                                    cache.data, 384LL * cache.size, length, nullptr,
                                                    cache.table, 0, 1, width, cache.size, window_rows, st))
        return -2;
    return status() ? -2 : 0;
}
int sparse_attention_prepared(const BFloat* q, int window_rows, const int* window_ids, int width,
                              const int* top, const float* sink, MlaScratch s, BFloat* out, int m,
                              cudaStream_t st) {
    if (!q || !out || !window_ids || !s.indices || !s.offsets || !s.dense || m <= 0 || m > max_position ||
        window_rows <= 0 || window_rows > max_position + 127 || width < 0 || width > max_position ||
        (width && !top)) return -1;
    join_indices<<<m, 512, 0, st>>>(window_ids, width ? top : nullptr, s.indices, s.offsets);
    if (status()) return -2;
    return dsv41_mla64(reinterpret_cast<const uint16_t*>(q), s.dense, s.indices, s.offsets, sink,
                       reinterpret_cast<uint16_t*>(out), m, window_rows + width, 1.f / sqrtf(512.f), false,
                       nullptr, 0, st);
}
namespace {
__global__ void copy_window(uint8_t* dst, int to, int dst_mod, const uint8_t* src, int from, int src_mod) {
    int t = threadIdx.x;
    if (t < Window::bytes / 8)
        reinterpret_cast<uint64_t*>(dst + ((to + blockIdx.x) % dst_mod) * Window::bytes)[t] =
            reinterpret_cast<const uint64_t*>(src + ((from + blockIdx.x) % src_mod) * Window::bytes)[t];
}
__global__ void causal(int* indices, int len, int hist, bool direct, int slot_offset) {
    int i = blockIdx.x, p = len + i, j = threadIdx.x, start = max(0, p - 127), id = start + j;
    indices[i * 128 + j] = id > p ? -1 : direct ? (id % 192) + slot_offset : id - len + hist;
}
} // namespace
int Window::prepare(const uint8_t* packed, int m, uint8_t* scratch, uint8_t*& view, int* ids,
                    cudaStream_t st, int slot_offset) {
    if (pending || !ring || !packed || !ids || m < 1 || len < 0 || m > max_position - len) return -1;
    int hist = std::min(len, 127);
    if (m <= 65) {
        view = ring;
        copy_window<<<m, 96, 0, st>>>(ring, len, slots, packed, 0, m);
    } else {
        if (!scratch || scratch == ring) return -1;
        view = scratch;
        if (hist) copy_window<<<hist, 96, 0, st>>>(view, 0, hist, ring, len - hist, slots);
        if (cudaMemcpyAsync(view + hist * bytes, packed, size_t(m) * bytes, cudaMemcpyDeviceToDevice, st))
            return -2;
    }
    causal<<<m, 128, 0, st>>>(ids, len, hist, m <= 65, slot_offset);
    if (status()) return -2;
    pending = m;
    return 0;
}
int Window::commit(int accepted, const uint8_t* view, cudaStream_t st) {
    if (!pending || accepted < 0 || accepted > pending || (pending > 6 && accepted != pending)) return -1;
    if (pending > 65) {
        if (!view || view == ring) return -1;
        int hist = std::min(len, 127), n = std::min(accepted, slots);
        copy_window<<<n, 96, 0, st>>>(ring, len + accepted - n, slots, view, hist + accepted - n,
                                      hist + pending);
        if (status()) return -2;
    }
    len += accepted;
    pending = 0;
    return 0;
}
int Window::verify(int drafts, cudaStream_t st) {
    if (pending > 6 || drafts < 0 || drafts >= pending) return -1;
    return commit(drafts + 1, ring, st);
}
} // namespace hdlab::dsv41
