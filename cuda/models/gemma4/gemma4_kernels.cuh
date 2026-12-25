#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace hdlab::gemma4 {
using B = __nv_bfloat16;
constexpr unsigned H = 5376, I = 21504, V = 262144;
__device__ inline float rounded(float x) {
    return float(__float2bfloat16_rn(x));
}
__device__ inline float block_sum(float x) {
    __shared__ float sums[8];
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int i = 16; i; i /= 2)
        x += __shfl_down_sync(0xffffffff, x, i);
    if (!lane) sums[warp] = x;
    __syncthreads();
    x = lane < blockDim.x / 32 ? sums[lane] : 0.f;
    __syncthreads();
    for (int i = 4; i; i /= 2)
        x += __shfl_down_sync(0xffffffff, x, i);
    return __shfl_sync(0xffffffff, x, 0);
}
__global__ void gemma4_embed_scale_kernel(const B* w, const int32_t* ids, B* h) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    h[blockIdx.y * H + i] = float(w[size_t(ids[blockIdx.y]) * H + i]) * rounded(sqrtf(float(H)));
}
__device__ inline float rms(const B* x) {
    float sum = 0;
    for (unsigned i = threadIdx.x; i < H; i += 256)
        sum += float(x[i]) * float(x[i]);
    return rsqrtf(block_sum(sum) / H + 1e-6f);
}
__device__ inline void norm(const B* x, const B* w, B* y) {
    float a = rms(x);
    for (unsigned i = threadIdx.x; i < H; i += 256)
        y[i] = float(x[i]) * a * float(w[i]);
}
__global__ void gemma4_rmsnorm_kernel(const B* x, const B* w, B* y, const unsigned* rows) {
    norm(x + (rows ? rows[blockIdx.x] : blockIdx.x) * H, w, y + blockIdx.x * H);
}
__device__ inline void residual(B* h, const B* x, const B* post, const B* scalar, const B* pre, B* n) {
    unsigned off = blockIdx.x * H;
    h += off;
    x += off;
    float a = rms(x);
    for (unsigned i = threadIdx.x; i < H; i += 256) {
        float v = rounded(float(h[i]) + rounded(float(x[i]) * a * float(post[i])));
        h[i] = scalar ? v * float(*scalar) : v;
    }
    if (pre) {
        __syncthreads();
        norm(h, pre, n + off);
    }
}
__global__ void gemma4_postnorm_res_prenorm_kernel(B* h, const B* x, const B* post, const B* pre, B* n) {
    residual(h, x, post, nullptr, pre, n);
}
__global__ void gemma4_postffn_res_scalar_prenorm_kernel(B* h, const B* x, const B* post, const B* scalar,
                                                         const B* pre, B* n) {
    residual(h, x, post, scalar, pre, n);
}

// Each layer has separate contiguous K and V planes inside a slot or page.
struct Cache {
    B* base;
    const int32_t* pages;
    const unsigned *slots, *positions;
    size_t stride, plane;
    unsigned width, capacity;
    template <unsigned D> __device__ B* key(unsigned slot, unsigned pos, unsigned head) const {
        if constexpr (D == 256)
            return base + slot * stride + (pos % capacity * 16 + head) * D;
        else
            return base + size_t(pages[slot * width + pos / 64]) * stride + (pos % 64 * 4 + head) * D;
    }
};
template <uint32_t HeadDim, bool KEqV, bool Proportional>
__global__ void gemma4_qk_norm_rope_store_kv_kernel(B* q, const B* k, const B* v, const B* qw, const B* kw,
                                                    Cache cache) {
    constexpr unsigned D = HeadDim, half = D / 2, heads = D == 256 ? 16 : 4;
    unsigned i = threadIdx.x, row = blockIdx.y, pos = cache.positions[row], head = blockIdx.x;
    bool query = head < 32;
    size_t idx = (row * heads + head - 32) * D;
    B* dst = query ? q + (row * 32 + head) * D : cache.key<D>(cache.slots[row], pos, head - 32);
    const B* src = query ? dst : k + idx;
    const B* w = query ? qw : kw;
    float x = src[i], y = src[i + half];
    float inv = rsqrtf(block_sum(x * x + y * y) / D + 1e-6f);
    if (!query) {
        const B* raw = (KEqV ? k : v) + idx;
        float a = raw[i], b = raw[i + half];
        float vinv = KEqV ? inv : rsqrtf(block_sum(a * a + b * b) / D + 1e-6f);
        dst[cache.plane + i] = a * vinv;
        dst[cache.plane + i + half] = b * vinv;
    }
    x = rounded(x * inv * float(w[i]));
    y = rounded(y * inv * float(w[i + half]));
    if (!Proportional || i < 64) {
        constexpr double log2_base = Proportional ? 19.9315685693241740872226641709767
                                                  : 13.2877123795494493914817761139845;
        float freq = float(exp2(-double(float(2 * i) / D) * log2_base));
        double ax = double(pos * freq) * 0.318309886183790671537767526745028724;
        float s, c;
        sincospif(float(ax - rint(ax * 0.5) * 2.0), &s, &c);
        s = rounded(s);
        c = rounded(c);
        dst[i] = rounded(x * c) - rounded(y * s);
        dst[i + half] = rounded(y * c) + rounded(x * s);
    } else {
        dst[i] = x;
        dst[i + half] = y;
    }
}

struct AttentionPartial {
    float peak, sum, acc[512];
};
template <unsigned D> constexpr unsigned group_size = D == 256 ? 2 : 8;
template <unsigned D> constexpr unsigned tile_rows = D == 256 ? 8 : 2;

template <unsigned D> __device__ unsigned window_start(unsigned end) {
    return D == 256 && end > 1024 ? end - 1024 : 0;
}
template <unsigned D> __device__ unsigned active_splits(unsigned end, unsigned limit) {
    return min(limit, (end - window_start<D>(end) + 255) / 256);
}

// One warp per (row, query head). All warps cooperate on eight KV rows,
// including warps without a query in a short tile or mixed-slot batch.
template <unsigned D, unsigned R>
__device__ inline void attention(const B* q, Cache cache, B* out, AttentionPartial* partials, unsigned rows) {
    constexpr unsigned G = group_size<D>, T = 8, N = D / 32;
    __shared__ float keys[T][D], values[T][D];
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned head = blockIdx.x * G + warp % G;
    unsigned begin = blockIdx.y * R, stop = min(begin + R, rows);
    unsigned row = begin + warp / G;
    unsigned base = (row * 32 + head) * D + lane;
    float x[N], acc[N] = {}, peak = -INFINITY, sum = 0;
    unsigned end = row < stop ? cache.positions[row] + 1 : 0;
    unsigned first = window_start<D>(end);
    if constexpr (R == 1) {
        unsigned splits = active_splits<D>(end, gridDim.z);
        if (blockIdx.z >= splits) return;
        unsigned span = (end - first + splits - 1) / splits;
        first += blockIdx.z * span;
        end = min(end, first + span);
    }
#pragma unroll
    for (unsigned i = 0; i < N; ++i)
        x[i] = row < stop ? float(q[base + i * 32]) : 0.f;

    while (begin < stop) {
        unsigned slot = cache.slots[begin], next = begin + 1;
        unsigned lo = first, hi = end;
        if constexpr (R > 1) {
            // Form a CTA-uniform range even for non-monotone standalone inputs.
            lo = hi = cache.positions[begin] + 1;
            while (next < stop && cache.slots[next] == slot) {
                unsigned limit = cache.positions[next++] + 1;
                lo = min(lo, limit);
                hi = max(hi, limit);
            }
            lo = window_start<D>(lo);
        }
        for (unsigned j = lo; j < hi; j += T) {
            __syncthreads();
            for (unsigned t = threadIdx.x; t < T * D; t += R * G * 32) {
                unsigned k = t / D, d = t % D;
                if (j + k < hi) {
                    const B* src = cache.key<D>(slot, j + k, blockIdx.x) + d;
                    keys[k][d] = float(*src);
                    values[k][d] = float(src[cache.plane]);
                }
            }
            __syncthreads();
            if (row >= begin && row < next) {
#pragma unroll 1
                for (unsigned key = max(first, j); key < min(end, j + T); ++key) {
                    float score = 0.f;
#pragma unroll
                    for (unsigned i = 0; i < N; ++i)
                        score += x[i] * keys[key - j][lane + i * 32];
                    for (int delta = 16; delta; delta /= 2)
                        score += __shfl_xor_sync(0xffffffff, score, delta);
                    float m = fmaxf(peak, score), decay = expf(peak - m), p = expf(score - m);
#pragma unroll
                    for (unsigned i = 0; i < N; ++i)
                        acc[i] = acc[i] * decay + p * values[key - j][lane + i * 32];
                    sum = sum * decay + p;
                    peak = m;
                }
            }
        }
        begin = next;
    }
    if (row >= stop) return;
    if constexpr (R == 1) {
        auto& part = partials[(row * 32 + head) * gridDim.z + blockIdx.z];
        if (!lane) {
            part.peak = peak;
            part.sum = sum;
        }
#pragma unroll
        for (unsigned i = 0; i < N; ++i)
            part.acc[lane + i * 32] = acc[i];
    } else {
#pragma unroll
        for (unsigned i = 0; i < N; ++i)
            out[base + i * 32] = acc[i] / sum;
    }
}
template <uint32_t D> __global__ void gemma4_attn_decode_split_kernel(const B* q, Cache c, AttentionPartial* p) {
    attention<D, 1>(q, c, nullptr, p, gridDim.y);
}
template <uint32_t D> __global__ void gemma4_attn_prefill_kernel(const B* q, Cache c, B* out, unsigned rows) {
    attention<D, tile_rows<D>>(q, c, out, nullptr, rows);
}
template <uint32_t D>
__global__ void gemma4_attn_merge_kernel(const AttentionPartial* p, const unsigned* positions, unsigned limit, B* out) {
    unsigned t = threadIdx.x;
    unsigned splits = active_splits<D>(positions[blockIdx.x / 32] + 1, limit);
    p += blockIdx.x * limit;
    out += blockIdx.x * D;
    float a = 0, b = 0, sum = 0, peak = p->peak;
    for (unsigned j = 1; j < splits; j++)
        peak = fmaxf(peak, p[j].peak);
    for (unsigned j = 0; j < splits; j++) {
        float scale = expf(p[j].peak - peak);
        a += scale * p[j].acc[t];
        b += scale * p[j].acc[t + D / 2];
        sum += scale * p[j].sum;
    }
    out[t] = a / sum;
    out[t + D / 2] = b / sum;
}
__global__ void gemma4_geglu_tanh_kernel(B* gate, const B* up) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    float x = gate[i];
    gate[i] = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))) * float(up[i]);
}
__global__ void gemma4_logit_softcap_kernel(float* logits) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    logits[i] = 30.f * tanhf(logits[i] / 30.f);
}
__global__ void gemma4_argmax_kernel(const float* logits, int32_t* out) {
    __shared__ unsigned ids[256];
    logits += blockIdx.x * V;
    unsigned t = threadIdx.x, best = t;
    for (unsigned i = t + 256; i < V; i += 256)
        if (logits[i] > logits[best]) best = i;
    ids[t] = best;
    for (unsigned step = 128; step; step /= 2) {
        __syncthreads();
        if (t < step) {
            unsigned other = ids[t + step];
            if (logits[other] > logits[best] || (logits[other] == logits[best] && other < best)) best = other;
            ids[t] = best;
        }
    }
    if (!t) out[blockIdx.x] = best;
}
} // namespace hdlab::gemma4
