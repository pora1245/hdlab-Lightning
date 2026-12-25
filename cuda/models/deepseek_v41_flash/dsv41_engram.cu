#include "dsv41_engram.hpp"
#include <algorithm>
#include "dsv41_kernels.cuh"
#include <cuda_fp8.h>
namespace hdlab::dsv41 {
namespace {
using BF = __nv_bfloat16;
__global__ void unpack_rows(const uint8_t* rows, BF* out) {
    auto row = rows + size_t(blockIdx.x) * 264;
    int i = threadIdx.x;
    __nv_fp8_e4m3 x;
    x.__x = row[i];
    float value = float(BF(ldexpf(float(x), int(row[256 + i / 32]) - 127)));
    // Apply the activation scale floor even for unusually small embeddings.
    float peak = fmaxf(fabsf(value), 1e-4f);
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float step = exp2f(ceilf(log2f(peak * (1.f / 448))));
    out[blockIdx.x * 256 + i] = float(__nv_fp8_e4m3(value / step)) * step;
}
__global__ void apply_gate(BF* h, const BF* kv, const BF* q, const BF* k, const uint8_t* mask) {
    int row = blockIdx.x / 4, copy = blockIdx.x % 4, t = threadIdx.x;
    if (mask && !mask[row]) return;
    h += blockIdx.x * 5120;
    auto key = kv + row * 25600 + copy * 5120;
    auto value = kv + row * 25600 + 20480;
    __shared__ float sums[3][256];
    float a = 0, b = 0, c = 0;
    for (int i = t; i < 5120; i += 256) {
        int j = copy * 5120 + i;
        float x = float(h[i]), y = float(key[i]);
        a += x * x;
        b += y * y;
        c += x * (float(q[j]) * float(k[j])) * y;
    }
    sums[0][t] = a;
    sums[1][t] = b;
    sums[2][t] = c;
    for (int d = 128; d; d /= 2) {
        __syncthreads();
        if (t < d)
            for (int j = 0; j < 3; ++j) sums[j][t] += sums[j][t + d];
    }
    __syncthreads();
    float rstd = rsqrtf(sums[0][0] / 5120 + 1e-20f) * rsqrtf(sums[1][0] / 5120 + 1e-20f);
    float dot = sums[2][0] * rstd * rsqrtf(5120.f);
    float gate = 1 / (1 + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot)));
    for (int i = t; i < 5120; i += 256) h[i] = float(h[i]) + gate * float(value[i]);
}
} // namespace
int engram(const uint8_t* rows, const uint8_t* mask, EngramWeights w, BF* h, BF* e, BF* kv, int m,
           cudaStream_t stream) {
    if (!rows || !h || !e || !kv || !w.q || !w.k || !w.marlin || !w.scales || m < 1 || m > 262144) return -1;
    // Bound each projection to the same workspace-free replicated decode plan.
    for (int i = 0; i < m; i += 128) {
        int n = std::min(m - i, 128);
        unpack_rows<<<n * 24, 256, 0, stream>>>(rows + size_t(i) * 6336, e);
        if (cudaGetLastError() != cudaSuccess) return -2;
        int rc = dsv41_linear(e, w.marlin, w.scales, kv, n, 25600, 6144, 0, 25600, nullptr, 0, stream);
        if (rc) return rc;
        apply_gate<<<n * 4, 256, 0, stream>>>(h + size_t(i) * 20480, kv, w.q, w.k, mask ? mask + i : nullptr);
        if (cudaGetLastError() != cudaSuccess) return -2;
        e += n * 6144;
        kv += n * 25600;
    }
    return 0;
}
} // namespace hdlab::dsv41
