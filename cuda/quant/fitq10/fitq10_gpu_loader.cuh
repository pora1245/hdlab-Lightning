#pragma once

#include "quant/fitq10/fitq10_decode.hpp"
#include <cstdint>
#include <cstring>
#include <span>

namespace hdlab::fitq10::gpu_loader {

enum GpuAction : uint8_t {
    GPU_ACTION_VERIFY_ONLY = 0,
    GPU_ACTION_COPY_RAW = 1,
    GPU_ACTION_REPACK_SM80 = 2,
};

enum GpuVerifyErr : uint32_t {
    GPU_ERR_OK = 0,
    GPU_ERR_NONZERO_GAP = 1,
    GPU_ERR_DIGEST_MISMATCH = 2,
    GPU_ERR_INVALID_SCALE = 3,
    GPU_ERR_SIGN_PAD = 4,
    GPU_ERR_NONFINITE = 5,
};

struct alignas(16) GpuTensorDesc {
    uint64_t part_off[3];
    uint64_t part_len[3];
    uint64_t gap_off[3];
    uint32_t gap_len[3];
    uint32_t expected[8];
    uint8_t* dst_ptr;
    uint64_t input_signs_off;
    uint32_t input_signs_bytes;
    uint32_t output_signs_bytes;
    uint32_t rows;
    uint32_t cols;
    uint32_t stride_bytes;
    uint8_t data_part_idx;
    uint8_t scale_part_idx;
    uint8_t out_sign_part_idx;
    uint8_t num_parts;
    uint8_t num_gaps;
    uint8_t action;
    uint8_t code;
    uint8_t format;
    uint8_t exact_dtype;
    uint8_t has_row_sum;
    uint8_t check_exact_finite;
    uint8_t expected_hex_valid;
};

namespace detail {

// Descriptor offsets are relative to the device slot. The host slab holds
// only the subread starting at slot_off.
GpuVerifyErr verify_gaps_and_sha256_one(const GpuTensorDesc& d, std::span<const uint8_t> slab,
                                        uint64_t slot_off = 0);

HDLAB_HD void copy_16b(uint8_t* dst, const uint8_t* src) {
#ifdef __CUDA_ARCH__
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#else
    std::memcpy(dst, src, 16);
#endif
}

HDLAB_HD void zero_16b(uint8_t* dst) {
#ifdef __CUDA_ARCH__
    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
#else
    std::memset(dst, 0, 16);
#endif
}

// Exact match to CPU valid_f16_scales(): quant::finite(from_fp16(h)) && from_fp16(h) != 0,
// i.e. 0x0001 <= (h & 0x7FFF) <= 0x7BFF (rejects +/-0, +/-Inf, NaN; accepts +/-finite incl. subnormals).
HDLAB_HD constexpr bool valid_f16_scale_bits(uint16_t h) {
    const uint16_t mag = h & 0x7FFFu;
    return uint16_t(mag - 1u) < 0x7BFFu;
}

HDLAB_HD int32_t compute_row_sum_one(const uint8_t* src, uint32_t stride_bytes,
                                     uint32_t cols, Code code, uint32_t r) {
    if (code == Code::plain8) {
        const uint8_t* rp = src + size_t(r) * stride_bytes;
        int32_t sum = 0;
        for (uint32_t c = 0; c < cols; ++c) sum += int32_t(rp[c]);
        return sum;
    }
    const Geometry g = geometry(code);
    const uint32_t col_tiles = cols / 16u;
    const size_t tile_bytes = size_t(g.words) * 4u;
    const uint32_t tr = r / 16u, rr = r % 16u;
    const uint8_t* rp = src + size_t(tr) * stride_bytes;
    int32_t sum = 0;
    for (uint32_t tc = 0; tc < col_tiles; ++tc) {
        const uint8_t* tile = rp + size_t(tc) * tile_bytes;
        const uint32_t v0 = decode_four(g, tile, 64u, rr * 4u + 0u);
        const uint32_t v1 = decode_four(g, tile, 64u, rr * 4u + 1u);
        const uint32_t v2 = decode_four(g, tile, 64u, rr * 4u + 2u);
        const uint32_t v3 = decode_four(g, tile, 64u, rr * 4u + 3u);
        sum += int32_t((v0 & 255u) + ((v0 >> 8) & 255u) + ((v0 >> 16) & 255u) + (v0 >> 24));
        sum += int32_t((v1 & 255u) + ((v1 >> 8) & 255u) + ((v1 >> 16) & 255u) + (v1 >> 24));
        sum += int32_t((v2 & 255u) + ((v2 >> 8) & 255u) + ((v2 >> 16) & 255u) + (v2 >> 24));
        sum += int32_t((v3 & 255u) + ((v3 >> 8) & 255u) + ((v3 >> 16) & 255u) + (v3 >> 24));
    }
    return sum;
}

HDLAB_HD GpuVerifyErr repack_and_validate_slice(const GpuTensorDesc& d,
                                                       const uint8_t* raw_base,
                                                       const uint8_t* all_signs,
                                                       uint32_t tid, uint32_t stride_threads) {
    GpuVerifyErr err = GPU_ERR_OK;
    auto flag_err = [&](GpuVerifyErr e) {
        if (err == GPU_ERR_OK) err = e;
    };

    if (d.action == GPU_ACTION_VERIFY_ONLY) {
        if (d.scale_part_idx < d.num_parts) {
            const uint8_t* sp = raw_base + d.part_off[d.scale_part_idx];
            for (uint32_t r = tid; r < d.rows; r += stride_threads) {
                if (!valid_f16_scale_bits(quant::load16(sp + size_t(r) * 2u)))
                    flag_err(GPU_ERR_INVALID_SCALE);
            }
        }
        if (d.out_sign_part_idx < d.num_parts && (d.rows % 32u) && tid == 0u) {
            const uint8_t* os = raw_base + d.part_off[d.out_sign_part_idx];
            if (quant::load32(os + d.part_len[d.out_sign_part_idx] - 4u) >> (d.rows % 32u))
                flag_err(GPU_ERR_SIGN_PAD);
        }
        return err;
    }

    if (d.action == GPU_ACTION_COPY_RAW) {
        uint64_t dst_off = 0;
        for (uint8_t pi = 0; pi < d.num_parts; ++pi) {
            const uint8_t* sp = raw_base + d.part_off[pi];
            uint8_t* dp = d.dst_ptr + dst_off;
            const uint64_t len = d.part_len[pi];
            // Validate scale or exact finiteness while copying.
            if (pi == d.scale_part_idx) {
                for (uint32_t r = tid; r < d.rows; r += stride_threads) {
                    const uint16_t h = quant::load16(sp + size_t(r) * 2u);
                    if (!valid_f16_scale_bits(h)) flag_err(GPU_ERR_INVALID_SCALE);
                    quant::store16(dp + size_t(r) * 2u, h);
                }
            } else {
                if (d.check_exact_finite) {
                    const Dtype dt = static_cast<Dtype>(d.exact_dtype);
                    if (dt == Dtype::F32) {
                        const uint64_t cnt = len / 4ULL;
                        for (uint64_t i = tid; i < cnt; i += stride_threads) {
                            const uint32_t u = quant::load32(sp + i * 4ULL);
                            if ((u & 0x7F800000u) == 0x7F800000u) flag_err(GPU_ERR_NONFINITE);
                            quant::store16(dp + i * 4ULL, uint16_t(u));
                            quant::store16(dp + i * 4ULL + 2ULL, uint16_t(u >> 16));
                        }
                    } else {
                        const uint16_t mask16 = dt == Dtype::Bf16 ? 0x7F80u : 0x7C00u;
                        const uint64_t cnt = len / 2ULL;
                        for (uint64_t i = tid; i < cnt; i += stride_threads) {
                            const uint16_t h = quant::load16(sp + i * 2ULL);
                            if ((h & mask16) == mask16) flag_err(GPU_ERR_NONFINITE);
                            quant::store16(dp + i * 2ULL, h);
                        }
                    }
                } else {
                    const bool aligned16 = ((uintptr_t(sp) | uintptr_t(dp)) & 15u) == 0u;
                    const uint64_t vec_n = aligned16 ? (len / 16ULL) : 0ULL;
                    for (uint64_t i = tid; i < vec_n; i += stride_threads)
                        copy_16b(dp + i * 16ULL, sp + i * 16ULL);
                    for (uint64_t i = vec_n * 16ULL + tid; i < len; i += stride_threads)
                        dp[i] = sp[i];
                }
            }
            dst_off += len;
        }
        return err;
    }

    // GPU_ACTION_REPACK_SM80
    const Code code = static_cast<Code>(d.code);
    const Sm80Chunk128x64 l{d.rows, d.cols, code};
    const uint32_t words = tile_words(code);
    const uint32_t packets = words / 4u;
    const uint32_t col_tiles = d.cols / 16u;
    const size_t tile_bytes = size_t(words) * 4u;
    const size_t stride = d.stride_bytes;
    const uint8_t* src = raw_base + d.part_off[d.data_part_idx];
    uint8_t* dst = d.dst_ptr;

    // 1. SM80 128x64 chunk swizzle (16-byte aligned uint4 copies).
    const uint32_t n_tiles = l.n_tiles();
    const uint32_t k_tiles = l.k_tiles();
    for (uint32_t n = 0; n < n_tiles; ++n) {
        const uint32_t lanes = l.lanes(n);
        const uint32_t pl = packets * lanes;
        const uint64_t n_pkts = uint64_t(k_tiles) * pl;
        for (uint64_t idx = tid; idx < n_pkts; idx += stride_threads) {
            const uint32_t k = static_cast<uint32_t>(idx / pl);
            const uint32_t rem = static_cast<uint32_t>(idx % pl);
            const uint32_t p = rem / lanes;
            const uint32_t lane = rem % lanes;
            const uint32_t tr = lane / 4u;
            const uint32_t tc = lane % 4u;
            uint8_t* dp = dst + l.offset(n, k, p, lane);
            if (4u * k + tc >= col_tiles) {
                zero_16b(dp);
            } else if (code == Code::plain8) {
                copy_16b(dp, src + size_t(128u * n + 16u * tr + p) * stride + size_t(64u * k + 16u * tc));
            } else {
                copy_16b(dp, src + size_t(8u * n + tr) * stride +
                             size_t(4u * k + tc) * tile_bytes + size_t(p) * 16u);
            }
        }
    }

    // 2. s_row F16 validation + copy.
    uint64_t tail_off = l.bytes();
    const uint8_t* srow = raw_base + d.part_off[d.scale_part_idx];
    for (uint32_t r = tid; r < d.rows; r += stride_threads) {
        const uint16_t h = quant::load16(srow + size_t(r) * 2u);
        if (!valid_f16_scale_bits(h)) flag_err(GPU_ERR_INVALID_SCALE);
        quant::store16(dst + tail_off + size_t(r) * 2u, h);
    }
    tail_off += 2ULL * d.rows;

    // 3. input_signs copy from verified d_all_signs.
    if (d.input_signs_bytes) {
        const uint8_t* is = all_signs + d.input_signs_off;
        const uint32_t wcnt = d.input_signs_bytes / 4u;
        for (uint32_t i = tid; i < wcnt; i += stride_threads) {
            const uint32_t u = quant::load32(is + size_t(i) * 4u);
            quant::store16(dst + tail_off + size_t(i) * 4u, uint16_t(u));
            quant::store16(dst + tail_off + size_t(i) * 4u + 2u, uint16_t(u >> 16));
        }
        tail_off += d.input_signs_bytes;
    }

    // 4. output_signs pad check + copy.
    if (d.output_signs_bytes) {
        const uint8_t* os = raw_base + d.part_off[d.out_sign_part_idx];
        if ((d.rows % 32u) && tid == 0u) {
            if (quant::load32(os + d.output_signs_bytes - 4u) >> (d.rows % 32u))
                flag_err(GPU_ERR_SIGN_PAD);
        }
        const uint32_t wcnt = d.output_signs_bytes / 4u;
        for (uint32_t i = tid; i < wcnt; i += stride_threads) {
            const uint32_t u = quant::load32(os + size_t(i) * 4u);
            quant::store16(dst + tail_off + size_t(i) * 4u, uint16_t(u));
            quant::store16(dst + tail_off + size_t(i) * 4u + 2u, uint16_t(u >> 16));
        }
        tail_off += d.output_signs_bytes;
    }

    // 5. Bit-exact weight_row_sums (when has_row_sum == 1).
    if (d.has_row_sum) {
        for (uint32_t r = tid; r < d.rows; r += stride_threads) {
            const uint32_t u = static_cast<uint32_t>(compute_row_sum_one(src, d.stride_bytes, d.cols, code, r));
            quant::store16(dst + tail_off + size_t(r) * 4u, uint16_t(u));
            quant::store16(dst + tail_off + size_t(r) * 4u + 2u, uint16_t(u >> 16));
        }
    }
    return err;
}

} // namespace detail

#ifdef __CUDACC__
static __global__ void gpu_repack_sm80_and_validate_kernel(const uint8_t* __restrict__ raw_base,
                                                    const uint8_t* __restrict__ all_signs,
                                                    const GpuTensorDesc* __restrict__ descs,
                                                    uint32_t count,
                                                    uint32_t* __restrict__ err_out) {
    const uint32_t bi = blockIdx.x;
    if (bi >= count) return;
    const GpuVerifyErr err = detail::repack_and_validate_slice(descs[bi], raw_base, all_signs,
                                                               threadIdx.x, blockDim.x);
    if (err != GPU_ERR_OK) atomicCAS(err_out, 0u, static_cast<uint32_t>(err));
}
#endif

} // namespace hdlab::fitq10::gpu_loader
