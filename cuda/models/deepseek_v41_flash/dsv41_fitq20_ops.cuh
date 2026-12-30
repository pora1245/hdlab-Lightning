#pragma once
#include "dsv41_fitq20.hpp"
#include "dsv41_ops.hpp"
#include "dsv41_plan.hpp"

namespace hdlab::dsv41 {
template<class T>
inline MatrixView matrix_view(T *p, unsigned rows, unsigned cols, unsigned stride = 0) {
    if (!stride) stride = cols;
    return {const_cast<std::remove_const_t<T> *>(p), size_t(rows) * stride * sizeof(T),
            size_t(stride) * sizeof(T), rows, cols, 16, sizeof(T) == 2 ? Dtype::Bf16 : Dtype::F32};
}

// Consume the existing arena. Wide inverse rotations also need FP32 staging.
inline int fitq_panel(const fitq20::Fitq20Weight &w, int count, size_t bytes) {
    if (count <= 512 || !w.layout || w.a8_block_size != 128) return 512;
    while (count > 512) {
        const auto needed = fitq20::rht_workspace_bytes(count, w.cols, w.a8_block_size)
            + (w.rot_out > 128 ? 4ull*count*w.rows : 0);
        if (needed <= bytes) return count;
        count /= 2;
    }
    return 512;
}

inline int project_fitq20(MatrixView input, const fitq20::Fitq20Weight &w, MatrixView out,
                          Workspace scratch, unsigned sms) {
#if HDLAB_ENABLE_QUANT_FITQ20
    if (input.columns != w.cols || out.columns != w.rows || input.rows != out.rows) return -1;
    if (w.rot_in == 1)
        return int(fitq20::linear_a16(input, w, out, scratch.stream, sms, scratch.data, scratch.bytes));
    fitq20::RhtA8Rows a{};
    auto rc = fitq20::prequant_rht_a8(input, w.sign_in, w.rot_in, w.a8_block_size, scratch, a);
    if (rc != DispatchStatus::Ok) return int(rc);
    auto used = fitq20::rht_workspace_bytes(input.rows, w.cols, w.a8_block_size);
    return int(fitq20::linear_prequant(a, w, out, scratch.stream, sms,
                                      static_cast<uint8_t *>(scratch.data) + used, scratch.bytes - used));
#else
    return int(DispatchStatus::Unsupported);
#endif
}
} // namespace hdlab::dsv41
