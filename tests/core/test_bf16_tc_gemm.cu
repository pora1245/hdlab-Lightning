#include "core/bf16_tc_gemm.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using BF = __nv_bfloat16;
namespace tc = hdlab::bf16_tc;

void check(cudaError_t code) {
    if (code == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
    std::exit(1);
}

template<class T>
struct Buffer {
    T* ptr{};
    explicit Buffer(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { check(cudaFree(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

constexpr unsigned rows = 256, cols = 769;
struct Ref {
    float dot, glu;
};

template<class T>
void compare(const char* name, bool launched, const T* y, unsigned M, unsigned N, unsigned K,
             const std::vector<Ref>& ref, unsigned start = 0, bool glu = false) {
    if (!launched) {
        std::fprintf(stderr, "%s launch failed for %u %u %u\n", name, M, N, K);
        std::exit(1);
    }
    std::vector<T> result(M * N);
    check(cudaMemcpy(result.data(), y, result.size() * sizeof(T), cudaMemcpyDeviceToHost));
    constexpr bool bf = std::is_same_v<T, BF>;
    double ab = 0, aa = 0, bb = 0, max_abs = 0;
    for (unsigned i = 0; i < M * N; ++i) {
        const auto& r = ref[(i / N) * cols + start + i % N];
        const double a = float(result[i]), b = glu ? r.glu : r.dot;
        const double err = std::abs(a - b);
        if (!std::isfinite(a) || !std::isfinite(b) ||
            err > (bf ? 0.004 * std::abs(b) + 1e-5 : 1e-5)) {
            std::fprintf(stderr, "%s M=%u N=%u K=%u i=%u got %.9g expected %.9g\n",
                         name, M, N, K, i, a, b);
            std::exit(1);
        }
        max_abs = std::max(max_abs, err);
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    const double cosine = ab / std::sqrt(aa * bb);
    if (!(cosine >= (bf ? 0.99999 : 0.999999))) {
        std::fprintf(stderr, "%s M=%u N=%u K=%u cos=%.9f max_abs=%g\n", name, M, N, K, cosine, max_abs);
        std::exit(1);
    }
}

void run(unsigned K, unsigned offset) {
    std::mt19937 rng(1234 + K);
    // Dyadic inputs keep the FP32 reference exact across different K reductions.
    auto input = [&](unsigned n, BF* dst) {
        std::vector<float> values(n);
        std::vector<BF> data(n);
        for (unsigned i = 0; i < n; ++i) {
            values[i] = (int(rng() % 33) - 16) / 64.f;
            data[i] = __float2bfloat16_rn(values[i]);
        }
        check(cudaMemcpy(dst, data.data(), n * sizeof(BF), cudaMemcpyHostToDevice));
        return values;
    };
    Buffer<BF> dx(rows * K + offset), dw(cols * K + offset), du(cols * K + offset);
    auto *x = dx.ptr + offset, *w = dw.ptr + offset, *up = du.ptr + offset;
    const auto a = input(rows * K, x), b = input(cols * K, w), c = input(cols * K, up);
    std::vector<Ref> ref(rows * cols);
    for (unsigned m = 0; m < rows; ++m) {
        for (unsigned n = 0; n < cols; ++n) {
            float g = 0, u = 0;
            for (unsigned k = 0; k < K; ++k) {
                g += a[m * K + k] * b[n * K + k];
                u += a[m * K + k] * c[n * K + k];
            }
            ref[m * cols + n] = {g, (g / (1.f + std::exp(-g))) * u};
        }
    }

    Buffer<BF> dy(rows * cols + offset);
    Buffer<float> df(rows * cols);
    auto* y = dy.ptr + offset;
    // Force both prefill sizes even on devices with many SMs.
    constexpr unsigned sms = 1;
    for (unsigned M : {1, 2, 3, 4, 7, 8, 15, 16, 17, 32, 33, 64, 65, 128, 129, 256}) {
        for (unsigned N : {16, 48, 64, 77, 320, 512, 640, 769}) {
            check(cudaMemset(y, 0xff, M * N * sizeof(BF)));
            compare("bf16", tc::launch_gemm(nullptr, sms, w, x, M, N, K, y), y, M, N, K, ref);
            check(cudaMemset(df.ptr, 0xff, M * N * sizeof(float)));
            compare("fp32", tc::launch_gemm(nullptr, sms, w, x, M, N, K, df.ptr), df.ptr, M, N, K, ref);
            check(cudaMemset(y, 0xff, M * N * sizeof(BF)));
            compare("swiglu", tc::launch_swiglu_bf16(nullptr, sms, w, up, x, M, N, K, y),
                    y, M, N, K, ref, 0, true);
        }
        if (M > 16) continue;
        for (unsigned count : {2, 3, 4}) {
            const unsigned widths[] = {256, 16, count == 3 ? 77u : 16u, 256};
            tc::MultiSeg segs[4]{};
            unsigned total = 0;
            check(cudaMemset(y, 0xff, M * cols * sizeof(BF)));
            for (unsigned i = 0; i < count; ++i) {
                segs[i] = {w + total * K, widths[i], y + M * total};
                total += widths[i];
            }
            const bool ok = tc::launch_multi_bf16(nullptr, sms, segs, count, total, K, x, M);
            unsigned start = 0;
            for (unsigned i = 0; i < count; ++i) {
                compare("multi", ok, segs[i].out, M, widths[i], K, ref, start);
                start += widths[i];
            }
        }
    }
}
} // namespace

int main() {
    for (unsigned k : {15, 16, 24, 32, 48, 64, 128, 640, 2560}) run(k, 0);
    run(64, 1);
    std::puts("BF16 Tensor Core GEMM passed");
}
