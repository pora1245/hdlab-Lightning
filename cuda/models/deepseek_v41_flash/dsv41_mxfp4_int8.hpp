#pragma once
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hdlab::dsv41 {
struct Int8Options {
    bool enabled = false;
    int min_m = 225;
    static Int8Options parse(const char *flag, const char *threshold) {
        Int8Options result;
        if (flag && *flag) {
            std::string_view v(flag);
            if (v != "0" && v != "1")
                throw std::invalid_argument("invalid HDLAB_DSV41_MXFP4_INT8");
            result.enabled = v == "1";
        }
        if (threshold && *threshold) {
            auto end = threshold + std::char_traits<char>::length(threshold);
            auto [ptr, ec] = std::from_chars(threshold, end, result.min_m);
            if (ptr != end || ec != std::errc{} || result.min_m < 16 || result.min_m > 512)
                throw std::invalid_argument("invalid HDLAB_DSV41_MXFP4_INT8_MIN_M");
        }
        return result;
    }
};
constexpr size_t dsv41_mxfp4_int8_workspace_bytes(int m, int topk, int hidden, int inter) {
    size_t elements = size_t(m) * (hidden + topk * inter);
    return elements + elements / 32 * sizeof(float);
}
struct Q8 {
    int8_t *q;
    float *s;
};
struct Q8Workspace {
    Q8 input, mid;
    Q8Workspace(void *ptr, int m, int topk, int hidden, int inter) {
        auto q = static_cast<int8_t *>(ptr);
        auto middle = q + size_t(m) * hidden;
        auto scales = reinterpret_cast<float *>(middle + size_t(m) * topk * inter);
        input = {q, scales};
        mid = {middle, scales + size_t(m) * hidden / 32};
    }
};
struct AlignedRoutes {
    const int *sorted, *experts, *padded;
    int blocks, bm, pairs, topk, local;
};
namespace q8 {
constexpr int fp4x2(unsigned q) {
    constexpr int lut[]{0, 1, 2, 3, 4, 6, 8, 12};
    return (q & 8 ? -1 : 1) * lut[q & 7];
}
constexpr float scale(uint8_t e) {
    return std::bit_cast<float>(e == 255 ? 0x7fc00000u : e ? unsigned(e) << 23 : 0x00400000u);
}
#ifdef __CUDACC__
#define DSV41_HD __host__ __device__
#else
#define DSV41_HD
#endif
// Use the same selectors in the host layout oracle and in the device PRMTs.
constexpr unsigned lut_pos_lo = 0x03020100u, lut_pos_hi = 0x0c080604u;
constexpr unsigned lut_neg_lo = 0xfdfeff00u, lut_neg_hi = 0xf4f8fafcu;
DSV41_HD constexpr unsigned pair_selector(bool odd) {
    return odd ? 0x7362 : 0x5140;
}
DSV41_HD constexpr unsigned scale_index(unsigned hi) {
    return (hi & 4) + (hi & 1) * 2 + (hi & 2) / 2;
}
DSV41_HD constexpr unsigned source(int t) {
    return 2 * (t & 1);
}
DSV41_HD constexpr unsigned selector(int t) {
    return t < 2 ? 0x5410 : 0x7632;
}
DSV41_HD constexpr bool valid(int id, int count) {
    return unsigned(id) < unsigned(count);
}
DSV41_HD constexpr bool live_block(int block, int bm, int padded) {
    return block * bm < padded;
}
#undef DSV41_HD
} // namespace q8
#ifdef __CUDACC__
int dsv41_quantize_bf16_to_q8_32(const __nv_bfloat16 *, Q8, int m, int k, cudaStream_t);
int dsv41_mxfp4_int8_w13_swiglu_quant(Q8, const void *, const uint8_t *, Q8, AlignedRoutes, int hidden,
                                      int inter, cudaStream_t);
int dsv41_mxfp4_int8_w2_gemm(Q8, const void *, const uint8_t *, __nv_bfloat16 *, AlignedRoutes, int hidden,
                             int inter, const float *, int mul_topk_weights, cudaStream_t);
#endif
} // namespace hdlab::dsv41
