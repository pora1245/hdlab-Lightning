// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "quant/fitq20/fitq20_device.cuh"
#include "quant/fitq20/fitq20_loader.hpp"
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hdlab::fitq20 {

// Sealed workspace bytes required for prequantizing `rows` activations of width `cols`
// with block size `b_a8`. Zero dynamic allocations after seal.
inline uint64_t rht_workspace_bytes(uint32_t rows, uint32_t cols, uint32_t b_a8 = 128u) {
    const auto align256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
    const uint32_t nb = (b_a8 && cols) ? (cols / b_a8) : 1u;
    const uint64_t xq_b = align256(uint64_t(rows) * cols);
    const uint64_t sc_b = align256(uint64_t(rows) * nb * sizeof(float));
    const uint64_t ws_b = align256(uint64_t(rows) * sizeof(float));
    return xq_b + sc_b + ws_b;
}

// Carve an RhtA8Rows view out of a 256-byte aligned scratch workspace.
inline bool bind_rht_workspace(Workspace ws, uint32_t rows, uint32_t cols, uint32_t b_a8,
                               RhtA8Rows& out) {
    if (!ws.data || !rows || !cols || !b_a8 || (cols % b_a8) != 0u) return false;
    const auto align256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
    const uint32_t nb = cols / b_a8;
    const uint64_t xq_b = align256(uint64_t(rows) * cols);
    const uint64_t sc_b = align256(uint64_t(rows) * nb * sizeof(float));
    const uint64_t ws_b = align256(uint64_t(rows) * sizeof(float));
    if (ws.bytes < xq_b + sc_b + ws_b) return false;
    auto* base = static_cast<uint8_t*>(ws.data);
    out.xq = reinterpret_cast<int8_t*>(base);
    out.scales = reinterpret_cast<float*>(base + xq_b);
    out.weighted_sum = reinterpret_cast<float*>(base + xq_b + sc_b);
    out.rows = rows;
    out.cols = cols;
    out.b_a8 = b_a8;
    out.num_blocks = nb;
    return true;
}

// Compute GPU VRAM bytes needed to stage one FITQ 2.0 linear tensor (Packed or Plain8)
// into a sealed weight arena W (256-byte aligned per part, zero CPU repacking).
struct StagePlan {
    uint64_t total_bytes{};
    uint64_t data_off{};
    uint64_t s_row_off{};
    uint64_t out_signs_off{};
    uint64_t data_bytes{};
    uint64_t s_row_bytes{};
    uint64_t out_signs_bytes{};
};

inline StagePlan plan_weight_stage(const Tensor& t) {
    const auto align256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
    StagePlan p{};
    if (t.kind == Kind::Packed) {
        p.data_bytes = t.part("streams").nbytes;
    } else if (t.kind == Kind::Plain8) {
        p.data_bytes = t.part("u8").nbytes;
    } else {
        return p;
    }
    p.s_row_bytes = t.part("s_row").nbytes;
    p.data_off = 0ull;
    p.s_row_off = align256(p.data_bytes);
    uint64_t end = align256(p.s_row_off + p.s_row_bytes);
    if (t.rot_out > 1u) {
        p.out_signs_bytes = t.part("out_signs").nbytes;
        p.out_signs_off = end;
        end = align256(p.out_signs_off + p.out_signs_bytes);
    }
    p.total_bytes = end;
    return p;
}

inline bool can_repack_sm80(Code c, uint32_t rows, uint32_t cols) {
    return c != Code::invalid && rows >= 64u && (rows % 64u) == 0u &&
           cols >= 64u && (cols % 64u) == 0u;
}

// Device API (implemented in fitq20_kernels.cu).
DispatchStatus init_gpu();

DispatchStatus repack_packed_kstrip_sm80(const void* src_strip, void* dst_sm80,
                                         Code code, uint32_t rows, uint32_t cols,
                                         uint32_t kc_start, uint32_t kc_count, void* stream);

DispatchStatus repack_plain8_nstrip_sm80(const void* src_strip, void* dst_sm80,
                                         uint32_t rows, uint32_t cols,
                                         uint32_t nc_start, uint32_t nc_count, void* stream);

DispatchStatus repack_to_sm80(const void* src_canonical, void* dst_sm80,
                              Code code, uint32_t rows, uint32_t cols, void* stream);

DispatchStatus prequant_rht_a8(MatrixView input, const uint32_t* sign_in, uint32_t rot_in,
                               uint32_t b_a8, Workspace scratch, RhtA8Rows& out);

DispatchStatus prequant_swiglu_rht_a8(const void* gate_bf16, const void* up_bf16,
                                      uint32_t rows, uint32_t cols,
                                      const uint32_t* sign_in, uint32_t rot_in,
                                      uint32_t b_a8, Workspace scratch, RhtA8Rows& out);

DispatchStatus linear_prequant(const RhtA8Rows& x, const Fitq20Weight& w, MatrixView output,
                               void* stream, unsigned sms = 0u,
                               void* f32_out_scratch = nullptr, uint64_t f32_out_scratch_bytes = 0u);

DispatchStatus linear_a16(MatrixView input, const Fitq20Weight& w, MatrixView output,
                          void* stream, unsigned sms = 0u,
                          void* f32_out_scratch = nullptr, uint64_t f32_out_scratch_bytes = 0u);

DispatchStatus linear(MatrixView input, const Fitq20Weight& w, MatrixView output,
                      Workspace scratch, unsigned sms = 0u,
                      void* f32_out_scratch = nullptr, uint64_t f32_out_scratch_bytes = 0u);

DispatchStatus linear_group(MatrixView input, const SegTab& tab, Workspace scratch,
                            unsigned sms = 0u,
                            void* f32_out_scratch = nullptr, uint64_t f32_out_scratch_bytes = 0u);

DispatchStatus linear_group_prequant(const RhtA8Rows& x, const SegTab& tab,
                                     void* stream, unsigned sms = 0u,
                                     void* f32_out_scratch = nullptr, uint64_t f32_out_scratch_bytes = 0u);

} // namespace hdlab::fitq20

namespace hdlab::fitq20_lin {

struct WeightView {
    fitq20::Fitq20Weight w{};

    uint32_t N() const noexcept { return w.rows; }
    uint32_t K() const noexcept { return w.cols; }
    bool valid() const noexcept { return w.valid(); }
};

} // namespace hdlab::fitq20_lin
