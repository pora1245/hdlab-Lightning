#include <bit>
#include "dsv41_yarn.hpp"
#if HDLAB_DSV41_QUANT_FITQ20
#include "dsv41_fitq20_ops.cuh"
#endif
#include "dsv41_sampling.hpp"
#include <cfloat>
#include <cstdlib>
#include <climits>
#include "dsv41_ops.hpp"
#if HDLAB_DSV41_EXPERIMENTAL
#include "dsv41_dcp.hpp"
#endif
#include "dsv41_kernels.cuh"
#include "dsv41_plan.hpp"
#include "dsv41_sm80_common.cuh"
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

extern "C" int hdlab_topk_per_row_sm80_ws(const void*, const void*, const void*, void*, int, int, int, int,
                                          void*, void*, size_t);

namespace hdlab::dsv41 {
namespace {
int status() { return cudaGetLastError() == cudaSuccess ? 0 : -2; }
// Keep the same K reduction tree for tiny verification batches and long prefills.
template <class T>
bool project(cudaStream_t st, const BFloat* w, const BFloat* x, int m, int n, int k, T* y) {
    if (!w || !x || !y) return false;
    if (m > 32) return bf16_tc::launch_gemm(st, runtime_group_min_sm(), w, x, m, n, k, y);
    bf16_tc::detail::prefill<64, 64, 256, T, false><<<(n + 63) / 64, 256, 0, st>>>(w, nullptr, x, m, n, k, y);
    return status() == 0;
}
bool valid(Pages p) { return p.data && p.table && p.size > 0 && p.size <= max_position && p.count > 0 && p.count <= INT_MAX / p.size; }

struct Frequencies { float f[2][32]; };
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
__device__ __forceinline__ __nv_bfloat162 rotate_pair(__nv_bfloat162 xy, float c, float s) {
    float2 v = __bfloat1622float2(xy);
#if HDLAB_FAST_FMAD
    return __floats2bfloat162_rn(fmaf(v.x, c, -v.y * s), fmaf(v.x, s, v.y * c));
#else
    return __floats2bfloat162_rn(v.x * c - v.y * s, v.x * s + v.y * c);
#endif
}

// One pair per lane keeps RMSNorm and the interleaved RoPE tail in
// registers. Each half warp emits one 32-element MX group.
__global__ void pack_pairs(const __nv_bfloat162* x, const __nv_bfloat162* norm,
                           const int64_t* pos, const float* table, uint8_t* packed) {
    int t = blockIdx.x, i = threadIdx.x, lane = i % 32;
    int64_t p = pos[t];
    if (p < 0 || p >= max_position) return;
    float2 v = __bfloat1622float2(x[t * 256 + i]);
    float2 w = __bfloat1622float2(norm[i]);
    float sq = v.x * v.x + v.y * v.y;
    for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, d);
    __shared__ float sums[8];
    if (!lane) sums[i / 32] = sq;
    __syncthreads();
    sq = sums[lane % 8];
    for (int d = 4; d; d >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, d);
    float inv = rsqrtf(sq * (1.f / 512) + 1e-20f);
    auto pair = __floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y);
    if (i >= 224) {
        const float* cs = table + p * 64 + lane;
        pair = rotate_pair(pair, cs[0], cs[32]);
    }
    v = __bfloat1622float2(pair);
    float peak = fmaxf(1e-4f, fmaxf(fabsf(v.x), fabsf(v.y)));
    for (int d = 8; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d, 16));
    int e = int(ceilf(log2f(peak * (1.f / 448))));
    float scale = exp2f(float(-e));
    auto* row = packed + t * 584;
    reinterpret_cast<__nv_fp8x2_storage_t*>(row)[i] =
        __nv_cvt_float2_to_fp8x2(make_float2(v.x * scale, v.y * scale), __NV_SATFINITE, __NV_E4M3);
    if (!(i % 16)) row[512 + i / 16] = 127 + e;
    if (i < 56) row[528 + i] = 0;
}

template <bool Packed>
__global__ void rotation(BFloat* x, int heads, int dim, const int* pos, const float* table, bool inverse,
                         int vectors) {
    int v = blockIdx.x * 8 + threadIdx.x / 32, j = threadIdx.x % 32;
    if (v >= vectors) return;
    auto cs = table + 64 * pos[v / heads];
    auto y = x + size_t(v + 1) * dim - 64 + 2 * j;
    if constexpr (Packed) {
        auto* pair = reinterpret_cast<__nv_bfloat162*>(y);
        *pair = rotate_pair(*pair, cs[j], inverse ? -cs[j + 32] : cs[j + 32]);
        return;
    }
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
// Short index queries have only 32 output columns. One CTA per
// (token, column) avoids a single mostly-empty 64x64 prefill tile.
__global__ void index_weight_rows(const BFloat* x, const BFloat* w, int k, float* out) {
    const unsigned t = threadIdx.x, lane = t % 32;
    const auto* a = reinterpret_cast<const uint4*>(x + blockIdx.y * k);
    const auto* b = reinterpret_cast<const uint4*>(w + blockIdx.x * k);
    float sum = 0.f;
    for (unsigned i=t; i<unsigned(k)/8; i+=blockDim.x) {
        const uint4 av=a[i], bv=b[i];
#pragma unroll
        for (int j=0; j<4; ++j) {
            const float2 u=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&av)[j]);
            const float2 v=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&bv)[j]);
            sum=__fmaf_rn(u.x,v.x,sum);
            sum=__fmaf_rn(u.y,v.y,sum);
        }
    }
    __shared__ float part[8];
#pragma unroll
    for (int s=16; s; s>>=1) sum+=__shfl_down_sync(0xffffffff,sum,s);
    if (!lane) part[t/32]=sum;
    __syncthreads();
    if (t<32) {
        sum=t<8 ? part[t] : 0.f;
#pragma unroll
        for (int s=4; s; s>>=1) sum+=__shfl_down_sync(0xffffffff,sum,s);
        if (!t) out[blockIdx.y*gridDim.x+blockIdx.x]=float(BFloat(sum))/64.f;
    }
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
// One warp per live row. Absolute positions are graph inputs. Consumers
// use stable compact row indices, including non-contiguous slot batches.
__global__ void build_live_rope(float* base, float* compressed, float* paired, YarnFrequencies freq,
                                const int* pos, int* ids, int64_t* wide_ids, int n) {
    int r = blockIdx.x * 8 + threadIdx.x / 32, j = threadIdx.x % 32;
    if (r >= n) return;
    int p = pos[r], i = r * 64 + j;
    if (!j) ids[r] = wide_ids[r] = r;
    yarn_pair(freq.f[0][j], p, base[i], base[i + 32]);
    yarn_pair(freq.f[1][j], p, compressed[i], compressed[i + 32]);
    // An odd absolute position completes a pair, possibly across chunks.
    if (p & 1) yarn_pair(freq.f[1][j], p - 1, paired[i], paired[i + 32]);
}
int live_rope(float* a, float* b, float* paired, const int* pos, int* ids, int64_t* wide_ids,
              int n, cudaStream_t st) {
    static const auto freq = yarn_frequencies();
    build_live_rope<<<(n + 7) / 8, 256, 0, st>>>(a, b, paired, freq, pos, ids, wide_ids, n);
    return status();
}
int rope_tables(float* a, float* b, int n, cudaStream_t st) {
    if (!a || !b || n <= 0 || n > max_position) return -1;
    auto freq = std::bit_cast<Frequencies>(yarn_frequencies());
    generate<<<(n + 7) / 8, 256, 0, st>>>(a, b, freq, n);
    return status();
}
int pack_window(BFloat* x, const BFloat* norm, const int64_t* pos, const float* table,
                uint8_t* packed, int m, cudaStream_t st) {
    if (!fast_projection() || ((uintptr_t(x) | uintptr_t(norm)) & 3) || (uintptr_t(packed) & 1))
        return pack_window(static_cast<const BFloat*>(x), norm, pos, table, packed, m, st);
    if (!x || !norm || !pos || !table || !packed || m < 1 || m > max_position) return -1;
    pack_pairs<<<m, 256, 0, st>>>(reinterpret_cast<const __nv_bfloat162*>(x),
                                 reinterpret_cast<const __nv_bfloat162*>(norm), pos, table, packed);
    return status();
}
int rotate(BFloat* x, int m, int h, int d, const int* pos, const float* t, bool inv, cudaStream_t st) {
    if (!x || !pos || !t || d < 64 || m <= 0 || m > max_position || h <= 0 || h > 256) return -1;
    if (fast_projection() && !(d & 1) && !(uintptr_t(x) & 3))
        rotation<true><<<(m * h + 7) / 8, 256, 0, st>>>(x, h, d, pos, t, inv, m * h);
    else
        rotation<false><<<(m * h + 7) / 8, 256, 0, st>>>(x, h, d, pos, t, inv, m * h);
    return status();
}
__global__ void group_positions(int *dst, int start, int n, int ratio) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) dst[j] = group_end_row(start, j, ratio);
}
int Compressor::prepare(const BFloat* x, int m, CompressionWeights w, CompressionScratch s,
                        const float* table, cudaStream_t st, bool compact) {
    if (pending || m <= 0 || len < 0 || m > max_position - len || (ratio != 1 && ratio != 2) || !s.visible ||
        !s.positions || !s.latent || !s.key || !w.norm || !w.k_norm || !table ||
        (ratio == 2 && (!carry_kv || !carry_score)))
        return -1;
    if (ratio == 2 && m <= 32 && w.kv && w.gate && s.kv && s.score && x) {
        bf16_tc::detail::prefill_pair<<<dim3(8,2),256,0,st>>>(w.kv, w.gate, x, m, 512, 5120, s.kv, s.score);
        if (status()) return -2;
    } else if (!project(st, w.kv, x, m, 512, 5120, s.kv) ||
        (ratio == 2 && !project(st, w.gate, x, m, 512, 5120, s.score)))
        return -2;
    metadata<<<(m + 255) / 256, 256, 0, st>>>(s, len, m, ratio);
    int groups = (m + len) / ratio - len / ratio;
    if (groups) {
        pool<<<groups, 512, 0, st>>>(s, w.norm, *this);
        if (!project(st, w.wk, s.latent, groups, 128, 512, s.key)) return -2;
        key_norm<<<groups, 128, 0, st>>>(s.key, w.k_norm);
        if (compact) group_positions<<<(groups+255)/256,256,0,st>>>(s.positions, len, groups, ratio);
        if (rotate(s.key, groups, 1, 128, s.positions, table, false, st)) return -2;
    }
    if (status()) return -2;
    pending = m;
    return 0;
}
int Compressor::preview(CompressionScratch s, Pages kv, Pages index, const float* t, cudaStream_t st, bool compact) const {
    if (!pending) return -1;
    int groups = (len + pending) / ratio - len / ratio;
    if (groups) {
        if (!valid(kv) || !valid(index) || !s.slots || !t) return -1;
        insert_keys<<<groups, 128, 0, st>>>(s, len / ratio, ratio, kv, index);
        if (compact) group_positions<<<(groups+255)/256,256,0,st>>>(s.positions, len, groups, ratio);
        if (status() || hdlab_rope_quant_insert_fp4_sm80(s.latent, s.positions, t, kv.data, s.slots, 64,
                                                         384LL * kv.size, kv.size, compact ? 1 : ratio, groups, 1, 1, st))
            return -2;
    }
    return 0;
}
int Compressor::commit_or_rollback(int end, CompressionScratch s, Pages kv, Pages index, const float* t,
                                   cudaStream_t st, bool compact) {
    if (!pending || end < len || end > len + pending) return -1;
    int groups = end / ratio - len / ratio;
    if (groups) {
        Compressor prefix = *this;
        prefix.pending = end - len;
        int rc = prefix.preview(s, kv, index, t, st, compact);
        if (rc) return rc;
    }
    if (int row = carry_row(ratio, len, end); row >= 0) {
        int i = row * 512;
        if (cudaMemcpyAsync(carry_kv, s.kv + i, 512 * sizeof(float), cudaMemcpyDeviceToDevice, st) ||
            cudaMemcpyAsync(carry_score, s.score + i, 512 * sizeof(float), cudaMemcpyDeviceToDevice, st))
            return -2;
    }
    len = end;
    pending = 0;
    return 0;
}
int index_queries(const BFloat* x, BFloat* qr, QueryWeights w, const int* pos, const float* t, BFloat* q,
                  float* weights, int m, cudaStream_t st) {
    if (!qr || !q || !pos || !t || (!w.fq && (!w.marlin || !w.scales)) || m <= 0 || m > max_position) return -1;
    if (!x || !w.weights_proj || !weights) return -1;
    if (w.fq && m <= 8 && !((uintptr_t(w.weights_proj) | uintptr_t(x)) & 15)) {
        index_weight_rows<<<dim3(32,m),256,0,st>>>(x,w.weights_proj,5120,weights);
    } else {
        if (!project(st, w.weights_proj, x, m, 32, 5120, weights)) return -2;
        scale_weights<<<(m + 7) / 8, 256, 0, st>>>(weights, m * 32);
    }
#if HDLAB_DSV41_QUANT_FITQ20
    if (w.fq) {
        const int panel = fitq_panel(*w.fq, m, w.bytes);
        for (int i = 0; i < m; i += panel) {
            int n = std::min(m - i, panel);
            if (project_fitq20(matrix_view(qr + i * 1280, n, 1280), *w.fq, matrix_view(q + i * 4096, n, 4096),
                               {w.scratch, w.bytes, st}, runtime_group_min_sm())) return -2;
        }
    }
#endif
#if HDLAB_DSV41_QUANT_MXFP
    if (!w.fq) {
        quant<true><<<(m * 40 + 7) / 8, 256, 0, st>>>(qr, m * 40, qr);
        for (int i = 0; i < m; i += 128)
            if (dsv41_linear(qr + i * 1280, w.marlin, w.scales, q + i * 4096, std::min(m - i, 128), 4096, 1280, 0,
                             4096, nullptr, 0, st))
                return -2;
#endif
#if HDLAB_DSV41_QUANT_MXFP
    }
#endif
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
    if (counts[blockIdx.x] <= candidate_blocks) return;
    __shared__ int values[candidate_blocks];
    ids += blockIdx.x * candidate_blocks;
    for (int i = threadIdx.x; i < candidate_blocks; i += 256) values[i] = ids[i];
    __syncthreads();
    for (int n = 2; n <= candidate_blocks; n *= 2)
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
    for (int i = threadIdx.x; i < candidate_blocks; i += 256) ids[i] = values[i];
}
// Unlike the dense key-stationary kernel, each query has its own sorted
// L20 block list. Gather eight-key blocks directly from the paged FP4 cache.
__device__ __forceinline__ unsigned candidate_pair(unsigned byte, unsigned scale) {
    auto nibble = [](unsigned v) {
        const unsigned m = v & 7u;
        const unsigned h = m < 4 ? (0xfffefc00u >> (8*m)) & 255u : 252u+m;
        return (h << 6) | ((v & 8u) << 12);
    };
    unsigned pair = nibble(byte) | (nibble(byte>>4)<<16);
    unsigned s = scale == 255 ? 0x7fc0u : scale ? min(scale,231u)<<7 : 64u;
    unsigned v;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(v) : "r"(pair), "r"(s|(s<<16)), "r"(0u));
    return v;
}
// Each query owns a different sparse key list. The M axis is 16
// heads, not a broadcast scalar. Keep BF16 through both full M tiles.
__global__ __launch_bounds__(256,2) void candidate_logits(
        const BFloat* q, const float* weights, Pages p, const int* visible,
        int width, const int* candidates, float* scores, int rows) {
    const int lane=threadIdx.x%32, g=lane/4;
    #pragma unroll 1
    for (int pass=0;pass<2;++pass) {
        const int r=candidate_query(blockIdx.y,threadIdx.x/32,pass);
        if (r>=rows) return;
        const int n=min(width,visible[r]);
        const auto* query=reinterpret_cast<const unsigned*>(q+r*4096);
        #pragma unroll 1
        for (int block=int(blockIdx.x)*8;block<int(blockIdx.x+1)*8;++block) {
            const int key = candidate_key(candidates+r*candidate_blocks,n,8*block+g);
            const int page = key < 0 ? -1 : p.table[key/p.size];
            const bool valid_key = unsigned(page)<unsigned(p.count);
            const unsigned mask = __ballot_sync(~0u,valid_key);
            const auto* base = p.data + (valid_key ? size_t(page)*p.size*68 : 0);
            const int row = valid_key ? key%p.size : 0;
            const auto* k = base + row*64 + lane%4;
            const auto* scale = base + p.size*64 + row*4;
            float acc[2][4]{};
            #pragma unroll
            for (int d=0; d<8; ++d) {
                const unsigned s = valid_key ? scale[d/2] : 0;
                const unsigned b0 = valid_key ? candidate_pair(k[8*d],s) : 0;
                const unsigned b1 = valid_key ? candidate_pair(k[8*d+4],s) : 0;
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    // BF16 A fragment: heads g,g+8, depths 2*lane4 and +8.
                    unsigned a[4];
                    #pragma unroll
                    for (int j=0;j<4;++j) a[j]=query[candidate_fragment(lane,h,d,j)];
                    auto& c = acc[h];
                    sm80_common::mma_m16n8k16_bf16(c[0],c[1],c[2],c[3],a[0],a[1],a[2],a[3],b0,b1);
                }
            }
            // Preserve the reference's weighted ReLU rounding and XOR tree.
            const float* w = weights+r*32+g;
            #pragma unroll
            for (int j=0; j<2; ++j) {
                float v = __fmul_rn(fmaxf(acc[0][j+2],0.f),w[8]);
                v = __fmaf_rn(fmaxf(acc[0][j],0.f),w[0],v);
                v = __fmaf_rn(fmaxf(acc[1][j],0.f),w[16],v);
                v = __fmaf_rn(fmaxf(acc[1][j+2],0.f),w[24],v);
                for (int d=16; d>=4; d/=2) v = __fadd_rn(v,__shfl_xor_sync(~0u,v,d));
                const int col = (lane%4)*2+j;
                if (lane<4) scores[r*candidate_keys+block*8+col] = (mask & (1u<<(4*col))) ? v : -INFINITY;
            }
        }
    }
}
__global__ void restore_candidates(int* top, const int* candidates, const int* visible,
                                    int width, int offset) {
    int r = blockIdx.x, i = r*512+threadIdx.x;
    const int col = top[i];
    if (col >= 0) {
        const int key = candidate_key(candidates+r*candidate_blocks,min(width,visible[r]),col);
        top[i] = key < 0 ? -1 : key+offset;
    }
}
// Reference, DCP and decode still consume the original logical score plane.
__global__ void restrict_scores(float* logits, int width, const int* visible, const int* candidates) {
    int r = blockIdx.x, n = min(width, visible[r]);
    if (n <= 16384) return;
    __shared__ int ids[candidate_blocks];
    for (int i = threadIdx.x; i < candidate_blocks; i += 256) ids[i] = candidates[r * candidate_blocks + i];
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += 256) {
        int lo = 0, hi = candidate_blocks;
        while (lo < hi) {
            int m = (lo + hi) / 2;
            if (ids[m] < i / 8)
                lo = m + 1;
            else
                hi = m;
        }
        if (lo == candidate_blocks || ids[lo] != i / 8) logits[r * width + i] = -INFINITY;
    }
}
__global__ void shift_ids(int* top, int offset) {
    int i = blockIdx.x * 512 + threadIdx.x;
    if (top[i] >= 0) top[i] += offset;
}
#if HDLAB_DSV41_EXPERIMENTAL
__global__ void owned_scores(float *logits, const int *visible, int width, DcpLayout layout, int owner) {
    int r = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < min(width, visible[r]) && layout.page_owner(j / layout.page_rows) != owner)
        logits[r * width + j] = -INFINITY;
}
__global__ void scored_ids(const float *logits, const int *ids, int width, DcpCandidate *out) {
    int j = blockIdx.x * 512 + threadIdx.x, id = ids[j];
    float score = id >= 0 ? logits[blockIdx.x * width + id] : -INFINITY;
    out[j] = {score, isfinite(score) ? id : -1};
}
#endif
// A zero visible length gives zero blocks. Both radix passes then pad the
// entire row with -1 without loading any of its unwritten scores.
int select_rows(float* logits, const int* visible, int* zero, int n, int width, int blocks,
                int* top, int* candidates, const int* restrict_to, cudaStream_t st,
                void* ws, size_t ws_bytes, const Selection *split = nullptr, int page_rows = 0) {
    auto scores = logits + n * width;
    auto counts = zero + n;
    if (candidates) {
        block_scores<<<n, 256, 0, st>>>(logits, visible, scores, counts, width, blocks);
        if (hdlab_topk_per_row_sm80(scores, zero, counts, candidates, n, blocks, blocks, candidate_blocks, st)) return -2;
        sort_blocks<<<n, 256, 0, st>>>(candidates, counts);
    }
    if (restrict_to && width > 16384)
        restrict_scores<<<n, 256, 0, st>>>(logits, width, visible, restrict_to);
#if HDLAB_DSV41_EXPERIMENTAL
    // L20 block candidates must remain global for subsequent layers.
    if (split && split->local) {
        DcpLayout layout(split->degree, split->degree, page_rows);
        owned_scores<<<dim3((width + 255) / 256, n), 256, 0, st>>>(logits, visible, width, layout, split->owner);
    }
#else
    (void)split; (void)page_rows;
#endif
    if (hdlab_topk_per_row_sm80_ws(logits, zero, visible, top, n, width, width, 512, st, ws, ws_bytes)) return -2;
    return status();
}
__global__ void prepare_batch(const int* slots, int cols, int pages, int kv_stride, int* table,
                              int* offsets, int* zero, const int* starts, int ratio, int* lengths) {
    int r = blockIdx.x, slot = slots[r];
    if (!threadIdx.x) {
        offsets[r] = slot * kv_stride;
        zero[r] = 0;
        if (starts) lengths[r] = slot < 0 ? 0 : (starts[r] + 1) / ratio;
    }
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
        table[r * cols + j] = slot * pages + j;
}
__global__ void shift_ids_batched(int* top, const int* offsets) {
    int i = blockIdx.x * 512 + threadIdx.x;
    if (top[i] >= 0) top[i] += offsets[blockIdx.x];
}
// Only live columns are leased. Keep the score and candidate axes logical
// until the final gather so physical placement cannot affect reduction order.
__global__ void prepare_batch(const int* slots, int cols, int page_size, DevicePageTable master,
                              int* table, int* zero, BatchLengths lengths) {
    int r = blockIdx.x;
    int visible = slots[r] < 0 ? 0 : lengths.starts ? (lengths.starts[r] + 1) / lengths.ratio : lengths.prepared[r];
    if (!threadIdx.x) {
        zero[r] = 0;
        if (lengths.starts) lengths.output[r] = visible;
    }
    int slot = slots[r];
    const int* pages = unsigned(slot) < unsigned(max_resident_slots) ? master[slot] : nullptr;
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
        table[r * cols + j] = pages && j * page_size < visible ? pages[j] : -1;
}
template <int Rows>
__global__ void shift_ids_batched(int* top, const int* table, int cols) {
    int i = blockIdx.x * 512 + threadIdx.x;
    top[i] = physical_row<Rows>(table + blockIdx.x * cols, top[i]);
}
__global__ void prepare_window_rows(const uint8_t* packed, uint8_t* ring, int* ids,
                                    const int* slots, const int* starts) {
    int r = blockIdx.x, j = threadIdx.x, p = starts[r], base = slots[r] * Window::slots;
    if (slots[r] < 0) {
        if (ids) ids[r * 128 + j] = -1;
        return;
    }
    if (j < Window::bytes / 8)
        reinterpret_cast<uint64_t*>(ring + (base + p % Window::slots) * Window::bytes)[j] =
            reinterpret_cast<const uint64_t*>(packed + r * Window::bytes)[j];
    int id = max(0, p - 127) + j;
    if (ids) ids[r * 128 + j] = id > p ? -1 : base + id % Window::slots;
}
} // namespace
int index_select(const BFloat* q, const float* w, Pages p, const int* visible, int m, int width,
                 Selection out, void* scratch, size_t bytes, cudaStream_t st) {
    if (!out.top || m <= 0 || m > max_position || width < 0 || width > max_position || out.offset < 0 ||
        (out.candidates && out.restrict_to))
        return -1;
    if (!width) {
        if (out.candidates && cudaMemsetAsync(out.candidates, -1, size_t(m) * 8192, st)) return -2;
        return cudaMemsetAsync(out.top, -1, size_t(m) * 512 * sizeof(int), st) ? -2 : 0;
    }
    if (!q || !w || !valid(p) || !visible || !scratch || (uintptr_t(scratch) & 3)) return -1;
    int blocks = out.candidates ? (width + 7) / 8 : 0;
    const char* prune_flag = std::getenv("HDLAB_DSV41_MQA_PRUNE");
    const bool prune = m > 1 && out.restrict_to && !out.local && width > candidate_keys &&
                       (!prune_flag || *prune_flag != '0');
    const int columns = prune ? candidate_keys : width;
    const size_t row_bytes = index_row_bytes(columns, blocks);
    int step = std::min<size_t>(512, std::min(bytes, logits_cap) / row_bytes);
    if (!step) return -1;
    for (int i = 0; i < m; i += step) {
        int n = std::min(m - i, step);
        auto logits = static_cast<float*>(scratch);
        auto scores = logits + n * columns;
        auto zero = reinterpret_cast<int*>(scores + n * blocks);
        if (cudaMemsetAsync(zero, 0, n * 4, st)) return -2;
        if (prune) {
            auto ids = out.restrict_to+i*candidate_blocks;
            auto top = out.top+i*512;
            candidate_logits<<<dim3(candidate_blocks/8,(n+candidate_queries-1)/candidate_queries),256,0,st>>>(
                q+i*4096,w+i*32,p,visible+i,width,ids,logits,n);
            if (status() || hdlab_topk_per_row_sm80_ws(logits,zero,visible+i,top,n,columns,columns,
                                                       512,st,zero+2*n,bytes-n*row_bytes)) return -2;
            restore_candidates<<<n,512,0,st>>>(top,ids,visible+i,width,out.offset);
            if (status()) return -2;
            continue;
        }
        const char* flag = std::getenv("HDLAB_DSV41_MQA_TC_PREFILL");
        const bool tc = m > 1 && (!flag || flag[0] != '0');
        int rc = tc ? hdlab_mqa_tc_prefill::sm80_dsv41_paged_mqa_logits_tc_h32_d128(
                            q + i*4096, p.data, w + i*32, zero, visible+i, p.table, logits,
                            n, width, p.size, p.count, st)
                    : dsv41_paged_logits(q + i*4096, p.data, w + i*32, visible+i, p.table, logits,
                                         n, width, p.size, p.count, st);
        if (rc) return -2;
        auto top = out.top + i * 512;
        if (select_rows(logits, visible + i, zero, n, width, blocks, top,
                        out.candidates ? out.candidates + i * candidate_blocks : nullptr,
                        out.restrict_to ? out.restrict_to + i * candidate_blocks : nullptr, st,
                        zero + 2 * n, bytes - n * row_bytes, &out, p.size)) return -2;
#if HDLAB_DSV41_EXPERIMENTAL
        if (out.local) scored_ids<<<n, 512, 0, st>>>(logits, top, width, out.local + i * 512);
#endif
        if (out.offset) shift_ids<<<n, 512, 0, st>>>(top, out.offset);
        if (status()) return -2;
    }
    return 0;
}
int batched_prepare_window(const uint8_t* packed_kv, uint8_t* layer_ring_base, int* win_ids,
                           const int* slots, const int* starts, int m, cudaStream_t st) {
    if (!packed_kv || !layer_ring_base || !slots || !starts || m <= 0) return -1;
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
extern "C" int dsv41_decode_index(const void*,const float*,const uint8_t*,int,int,const int*,const int*,
        int,int,int,const int*,int,int*,const int*,int*,int,cudaStream_t);
static int select_batch(const BFloat* q, const float* w, const uint8_t* index_data, int total_pages,
                         int page_size, int pages_per_slot, int kv_pages_per_slot, const int* slots,
                         BatchLengths lengths, int m, int max_width, int* top, int* candidates,
                         const int* restrict_to, int* page_table_scratch, int* kv_offsets_scratch,
                         void* scratch, size_t bytes, cudaStream_t st, DevicePageTable master) {
    if (!top || m <= 0 || m > 65535 || max_width < 0 || max_width > max_position ||
        (candidates && restrict_to)) return -1;
    if (!max_width) {
        if (candidates && cudaMemsetAsync(candidates, -1, size_t(m) * 8192, st)) return -2;
        return cudaMemsetAsync(top, -1, size_t(m) * 512 * sizeof(int), st) ? -2 : 0;
    }
    const int* visible = lengths.starts ? lengths.output : lengths.prepared;
    const int blocks = candidates ? (max_width + 7) / 8 : 0;
    const size_t used = m * index_row_bytes(max_width, blocks);
    if (!q || !w || !index_data || !slots || !page_table_scratch || (!master.data && !kv_offsets_scratch) ||
        !scratch || (uintptr_t(scratch) & 3) || used > std::min(bytes, logits_cap) ||
        page_size <= 0 || (!master.data && (pages_per_slot > total_pages || kv_pages_per_slot <= 0)) ||
        !visible || (lengths.starts && lengths.ratio <= 0)) return -1;
    int cols = 1 + (max_width - 1) / page_size;
    if (cols > pages_per_slot) return -1;
    // The candidate-producing layer also needs a second, block-level top-k.
    // Restriction only applies above 16384 so all other short rows are eligible.
    if (!candidates && m <= 32 && max_width <= 4096 && (page_size==32 || page_size==64) &&
        enabled_by_default("HDLAB_DSV41_FUSED_INDEX"))
        return dsv41_decode_index(q,w,index_data,total_pages,page_size,slots,master.data,
            master.data ? master.logical_stride : pages_per_slot,kv_pages_per_slot*page_size,max_width,
            lengths.starts,lengths.ratio,lengths.output,lengths.prepared,top,m,st);
    auto logits = static_cast<float*>(scratch);
    auto zero = reinterpret_cast<int*>(logits + m * (max_width + blocks));
    if (master.data)
        prepare_batch<<<m, 128, 0, st>>>(slots, cols, page_size, master, page_table_scratch, zero, lengths);
    else
        prepare_batch<<<m, 128, 0, st>>>(slots, cols, pages_per_slot, kv_pages_per_slot * page_size,
                                         page_table_scratch, kv_offsets_scratch, zero,
                                         lengths.starts, lengths.ratio, lengths.output);
    if (status() || dsv41_paged_logits_batched(q, index_data, w, visible, page_table_scratch,
                                                logits, m, max_width, page_size, cols, total_pages, st))
        return -2;
    if (select_rows(logits, visible, zero, m, max_width, blocks, top, candidates, restrict_to, st,
                    zero + 2 * m, bytes - used))
        return -2;
    if (!master.data)
        shift_ids_batched<<<m, 512, 0, st>>>(top, kv_offsets_scratch);
    else if (page_size == 32)
        shift_ids_batched<32><<<m, 512, 0, st>>>(top, page_table_scratch, cols);
    else
        shift_ids_batched<64><<<m, 512, 0, st>>>(top, page_table_scratch, cols);
    return status();
}
int index_select_batched(const BFloat* q, const float* w, const uint8_t* index_data, int total_pages,
                         int page_size, int pages_per_slot, int kv_pages_per_slot, const int* slots,
                         BatchLengths lengths, int m, int max_width, int* top, int* candidates,
                         const int* restrict_to, int* page_table_scratch, int* kv_offsets_scratch,
                         void* scratch, size_t bytes, cudaStream_t st) {
    return select_batch(q, w, index_data, total_pages, page_size, pages_per_slot, kv_pages_per_slot,
                        slots, lengths, m, max_width, top, candidates, restrict_to, page_table_scratch,
                        kv_offsets_scratch, scratch, bytes, st, {});
}
int index_select_batched(const BFloat* q, const float* w, const uint8_t* index_data, int total_pages,
                         DevicePageTable master, const int* slots,
                         BatchLengths lengths, int m, int max_width, int* top, int* candidates,
                         const int* restrict_to, int* page_table_scratch,
                         void* scratch, size_t bytes, cudaStream_t st) {
    int rows = rows_per_page(lengths.ratio);
    if (!master.data || !rows || total_pages <= 0 || total_pages > max_physical_pages) return -1;
    return select_batch(q, w, index_data, total_pages, rows, std::min(master.logical_stride, total_pages),
                        0, slots, lengths, m, max_width, top, candidates, restrict_to, page_table_scratch,
                        nullptr, scratch, bytes, st, master);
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
                              cudaStream_t st, int heads, int stride, const int* pos, const float* table) {
    if (!q || !out || !window_ids || !s.indices || !s.offsets || !s.dense || m <= 0 || m > max_position ||
        window_rows <= 0 || window_rows > max_position + 127 || width < 0 || width > max_position ||
        (width && !top)) return -1;
    join_indices<<<m, 512, 0, st>>>(window_ids, width ? top : nullptr, s.indices, s.offsets);
    if (status()) return -2;
    return dsv41_mla_heads(reinterpret_cast<const uint16_t*>(q), s.dense, s.indices, s.offsets, sink,
                           reinterpret_cast<uint16_t*>(out), m, window_rows + width, heads, stride, st, pos, table);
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
                    cudaStream_t st, int slot_offset, int floor) {
    if (pending || !ring || !packed || !ids || m < 1 || len < 0 || m > max_position - len) return -1;
    if (floor < 0 || floor > len) return -1;
    int hist = std::min(len-floor, 127);
    pending_hist = hist;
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
    causal<<<m, 128, 0, st>>>(ids, m <= 65 ? len : len-floor, hist, m <= 65, slot_offset);
    if (status()) return -2;
    pending = m;
    return 0;
}
int Window::commit(int accepted, const uint8_t* view, cudaStream_t st) {
    if (!pending || accepted < 0 || accepted > pending || (pending > tokens_per_page && accepted != pending)) return -1;
    if (pending > 65) {
        if (!view || view == ring) return -1;
        int hist = pending_hist, n = std::min(accepted, slots);
        copy_window<<<n, 96, 0, st>>>(ring, len + accepted - n, slots, view, hist + accepted - n,
                                      hist + pending);
        if (status()) return -2;
    }
    len += accepted;
    pending = 0;
    return 0;
}
int Window::verify(int drafts, cudaStream_t st) {
    if (pending > tokens_per_page || drafts < 0 || drafts >= pending) return -1;
    return commit(drafts + 1, ring, st);
}
} // namespace hdlab::dsv41
