#include "dsv41_mxfp4_int8.hpp"
#include "dsv41_sm80_common.cuh"

namespace hdlab::dsv41 {
namespace {
constexpr unsigned mask = 0xffffffffu;
__device__ __forceinline__ unsigned unpack(unsigned sel) {
    unsigned sign = __byte_perm(0x0000ff00u, 0u, (sel >> 3) & 0x1111u);
    sel &= 0x7777u;
    unsigned pos = __byte_perm(q8::lut_pos_lo, q8::lut_pos_hi, sel);
    unsigned neg = __byte_perm(q8::lut_neg_lo, q8::lut_neg_hi, sel);
    unsigned result;
    asm("lop3.b32 %0,%1,%2,%3,0xca;" : "=r"(result) : "r"(sign), "r"(neg), "r"(pos));
    return result;
}

// A Marlin word is shared by adjacent N fragments. Low and high halves
// contain the first and second elements of each K pair respectively.
template <int Odd> __device__ __forceinline__ unsigned reorder(unsigned w, int t) {
    unsigned pairs = __byte_perm(unpack(w), unpack(w >> 16), q8::pair_selector(Odd));
    unsigned a = __shfl_sync(mask, pairs, q8::source(t), 4);
    unsigned b = __shfl_sync(mask, pairs, q8::source(t) + 1, 4);
    return __byte_perm(a, b, q8::selector(t));
}

__device__ __forceinline__ void quantize(float x, Q8 dst, int index) {
    bool bad = __any_sync(mask, !isfinite(x));
    float peak = fabsf(x);
#pragma unroll
    for (int i = 16; i; i /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, i));
    float half_scale = bad ? NAN : peak / 254.f;
    if (!(index & 31))
        dst.s[index / 32] = half_scale;
    dst.q[index] = !bad && peak > 0 ? __float2int_rn((x / peak) * 127.f) : 0;
}
__global__ void quantize_input(const __nv_bfloat16 *x, Q8 dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        quantize(float(x[i]), dst, i);
}
__device__ __forceinline__ float mul_rn_f32_noftz(float x, float y) {
    float v;
    asm("mul.rn.f32 %0,%1,%2;" : "=f"(v) : "f"(x), "f"(y));
    return v;
}

template <int BM, bool Fuse>
__global__ __launch_bounds__(BM *(Fuse ? 4 : 2)) void project(Q8 input, const uint4 *w, const uint8_t *scales,
                                                              Q8 mid, __nv_bfloat16 *out,
                                                              AlignedRoutes routes, int n, int k,
                                                              const float *weights) {
    int block = blockIdx.y;
    if (!q8::live_block(block, BM, *routes.padded))
        return;
    int e = routes.experts[block];
    if (!q8::valid(e, routes.local))
        return;

    constexpr int warps = BM / 16;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, t = lane % 4, lo = lane / 4;
    int row = warp % warps * 16 + lo;
    int base = blockIdx.x * 64;
    int column = base + (warp / warps) * n;
    int stride = Fuse ? n * 2 : n;
    const int *slots = routes.sorted + block * BM;
    int slot[2] = {slots[row], slots[row + 8]};
    int src[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        int id = q8::valid(slot[r], routes.pairs) ? slot[r] : 0;
        src[r] = Fuse ? id / routes.topk : id;
    }
    // Marlin uses 32 uint4 words per [64,16] and 64 bytes per [64,32] scale group.
    w += size_t(e) * stride * (k / 32) + column / 2 + lane;
    scales += size_t(e) * stride * (k / 32) + column + 16 * t;
    float acc[8][4] = {};
#pragma unroll 1
    for (int b = 0; b < k / 32; b++) {
        uint4 first = w[b * stride], second = w[b * stride + stride / 2];
        unsigned low[] = {first.x, first.y, first.z, first.w};
        unsigned high[] = {second.x, second.y, second.z, second.w};
        uint4 sc = *reinterpret_cast<const uint4 *>(scales + b * stride);
        unsigned sw[] = {sc.x, sc.y, sc.z, sc.w};
        unsigned a[4];
        float half_scale[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int index = src[r] * (k / 32) + b;
            auto p = reinterpret_cast<const unsigned *>(input.q + index * 32);
            a[r] = p[t];
            a[r + 2] = p[t + 4];
            half_scale[r] = input.s[index];
        }
#pragma unroll
        for (int h = 0; h < 8; h++) {
            unsigned b0 = (h & 1) ? reorder<1>(low[h / 2], t) : reorder<0>(low[h / 2], t);
            unsigned b1 = (h & 1) ? reorder<1>(high[h / 2], t) : reorder<0>(high[h / 2], t);
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned j = q8::scale_index(h) + 8 * (i & 1);
                float scale = sm80_common::e8m0_to_fp32((sw[j / 4] >> (8 * (j % 4))) & 255);
                acc[h][i] = fmaf(mul_rn_f32_noftz(float(d[i]), scale), half_scale[i / 2], acc[h][i]);
            }
        }
    }
    if constexpr (Fuse) {
        __shared__ float values[2][BM][64];
#pragma unroll
        for (int h = 0; h < 8; h++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                values[warp / warps][row + 8 * (i / 2)][h * 8 + 2 * t + (i & 1)] = acc[h][i];
        __syncthreads();
        // One warp quantizes one 32-column group. The slot guard is warp-uniform.
        for (int j = warp; j < 2 * BM; j += 2 * warps) {
            int id = slots[j / 2];
            if (!q8::valid(id, routes.pairs))
                continue;
            int col = (j % 2) * 32 + lane;
            float g = values[0][j / 2][col], u = values[1][j / 2][col];
            g = g > 10 ? 10 : g;
            u = u > 10 ? 10 : u < -10 ? -10 : u;
            quantize(g / (1 + expf(-g)) * u, mid, id * n + base + col);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int id = slot[r];
            if (!q8::valid(id, routes.pairs))
                continue;
            float weight = weights ? weights[id] : 1.f;
#pragma unroll
            for (int h = 0; h < 8; h++)
                *reinterpret_cast<__nv_bfloat162 *>(out + id * n + base + h * 8 + 2 * t) =
                    __floats2bfloat162_rn(acc[h][r * 2] * weight, acc[h][r * 2 + 1] * weight);
        }
    }
}

template <bool Fuse>
int launch(Q8 x, const void *w, const uint8_t *s, Q8 mid, __nv_bfloat16 *out, AlignedRoutes r, int n, int k,
           const float *weights, cudaStream_t st) {
    if (!x.q || !x.s || !w || !s || !r.sorted || !r.experts || !r.padded || r.blocks < 1 || r.topk < 1 ||
        n <= 0 || k <= 0 || n % 64 || k % 32 || (Fuse ? !mid.q || !mid.s : !out))
        return -1;
    dim3 grid(n / 64, r.blocks);
    auto data = static_cast<const uint4 *>(w);
    if (r.bm == 16)
        project<16, Fuse><<<grid, Fuse ? 64 : 32, 0, st>>>(x, data, s, mid, out, r, n, k, weights);
    else if (r.bm == 32)
        project<32, Fuse><<<grid, Fuse ? 128 : 64, 0, st>>>(x, data, s, mid, out, r, n, k, weights);
    else
        return -1;
    return int(cudaGetLastError());
}
} // namespace
int dsv41_quantize_bf16_to_q8_32(const __nv_bfloat16 *x, Q8 dst, int m, int k, cudaStream_t st) {
    if (!x || !dst.q || !dst.s || m <= 0 || k <= 0 || k % 32)
        return -1;
    quantize_input<<<(m * k + 255) / 256, 256, 0, st>>>(x, dst, m * k);
    return int(cudaGetLastError());
}
int dsv41_mxfp4_int8_w13_swiglu_quant(Q8 x, const void *w, const uint8_t *s, Q8 mid, AlignedRoutes r,
                                      int hidden, int inter, cudaStream_t st) {
    return launch<true>(x, w, s, mid, nullptr, r, inter, hidden, nullptr, st);
}
int dsv41_mxfp4_int8_w2_gemm(Q8 mid, const void *w, const uint8_t *s, __nv_bfloat16 *out, AlignedRoutes r,
                             int hidden, int inter, const float *weights, int mul, cudaStream_t st) {
    if (mul && !weights)
        return -1;
    return launch<false>(mid, w, s, {}, out, r, hidden, inter, mul ? weights : nullptr, st);
}
} // namespace hdlab::dsv41
