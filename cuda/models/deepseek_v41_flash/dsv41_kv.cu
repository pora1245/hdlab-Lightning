#include "dsv41_yarn.hpp"
// SPDX-License-Identifier: Apache-2.0
// Clean-room SM80+ CUDA vectorized paged FP8-E4M3FN + UE8M0 KV-cache
// dequantize-and-gather kernel for DeepSeek-V4.1 sparse MLA & SWA prefill.
//
// Layout per paged block (block_stride bytes):
//   [0 .. cache_block_size * 576): token data, 576 B/token (448 B OCP FP8 E4M3FN + 128 B BF16)
//   [cache_block_size * 576 .. +cache_block_size * 8): UE8M0 scales, 8 B/token (7 active + 1 pad)
// Output per token: 512 BF16 (1024 B).
//
// Mapping: 1 warp (32 lanes) per token, 8 warps (256 threads) per CTA. Lane l owns output BF16
// [16*l, 16*l + 16) (32 B) of its token:
//   lanes  0..27: one 16 B FP8 chunk (quant block = l / 4, 1 scale byte) -> 16 BF16
//   lanes 28..31: 32 B of the 128 B BF16 tail, copied verbatim
// so a token is one 448 B + one 128 B coalesced warp load and one 1024 B coalesced warp store,
// as 16 B (uint4) accesses when every address is 16 B aligned, else 8 B loads + 4 B stores.
// Dequantization is integer-only (no FP32 multiply), so --use_fast_math / FTZ cannot flush the
// e == 0 (2^-127, FP32 subnormal) scale or subnormal products to zero.
// Zero host-device synchronization: seq_lens / gather_lens stay on device.

#include "dsv41_kv_batch.hpp"
#include "core/bf16_tc_gemm.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <cstdint>

namespace {

// ---------------------------------------------------------------------------
// OCP FP4 E2M1 + FP8 E4M3FN (16-channel micro-block) exact helpers
// Layout per paged block (block_stride >= cache_block_size * 384 bytes):
//   [0 .. cache_block_size * 352): token data, 352 B/token
//     [0   .. 224): 224 B packed OCP FP4 E2M1 (448 NoPE dims, low nibble = even, high = odd)
//     [224 .. 352): 128 B BF16 (64 RoPE dims)
//   [cache_block_size * 352 .. +cache_block_size * 32): scales, 32 B/token
//     [0 .. 28): 28 B unsigned OCP FP8 E4M3FN scales (1 per 16 NoPE channels)
//     [28 .. 32): 4 B zero pad
// ---------------------------------------------------------------------------

// Decode unsigned OCP FP8 E4M3FN scale byte (0..126 -> 0.0 .. 448.0) to exact FP32.
// Non-negative scales only; sign bit & NaN (0x7F) are masked/clamped safely.
__device__ __forceinline__ float kvd_e4m3fn_pos_to_f32(uint32_t b) {
    const uint32_t mag = b & 0x7Fu;
    if (__builtin_expect(mag >= 8u && mag < 0x7Fu, 1)) {
        // Normal: e4 in 1..15, m3 in 0..7 -> biased FP32 exp = e4 + 120, mantissa = m3 << 20.
        return __uint_as_float((mag + 960u) << 20);
    }
    if (mag == 0u || mag == 0x7Fu) return 0.0f;
    // Subnormal: mag in 1..7 -> mag * 2^-9.
    return static_cast<float>(mag) * (1.0f / 512.0f);
}

// Encode non-negative FP32 scale to unsigned OCP FP8 E4M3FN byte [0x00..0x7E] (RNE).
__device__ __forceinline__ uint32_t kvd_f32_pos_to_e4m3fn(float v) {
    if (!(v > 0.0f)) return 0u;  // catches <= 0 and NaN
    if (v >= 448.0f) return 0x7Eu;
    if (v < (1.0f / 64.0f)) {
        // Subnormal [0 .. 2^-6): step = 2^-9, rounds into 0..8 (8 == 0x08 = 2^-6).
        const int q = __float2int_rn(v * 512.0f);
        return static_cast<uint32_t>(q < 0 ? 0 : (q > 8 ? 8 : q));
    }
    const uint32_t bits = __float_as_uint(v);
    const uint32_t u = bits - (120u << 23);
    uint32_t q = u >> 20;
    const uint32_t rem = u & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) != 0u)) ++q;
    return (q > 0x7Eu) ? 0x7Eu : q;
}

// Branchless exact IEEE round-to-nearest-even FP32 -> 4-bit OCP FP4 E2M1 nibble.
// Magnitudes: 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0.
// NaN yields 0 (all comparisons false).
__device__ __forceinline__ uint32_t kvd_f32_to_e2m1(float x) {
    const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
    const float a = fabsf(x);
    const uint32_t mag = static_cast<uint32_t>(a > 0.25f) +
                         static_cast<uint32_t>(a >= 0.75f) +
                         static_cast<uint32_t>(a > 1.25f) +
                         static_cast<uint32_t>(a >= 1.75f) +
                         static_cast<uint32_t>(a > 2.50f) +
                         static_cast<uint32_t>(a >= 3.50f) +
                         static_cast<uint32_t>(a > 5.00f);
    return sign | mag;
}

// Decode one E2M1 nibble with pre-halved FP32 scale (hs = scale * 0.5f).
// Table 2*{0,0.5,1,1.5,2,3,4,6} = {0,1,2,3,4,6,8,12} packed in 0xC8643210u.
__device__ __forceinline__ float kvd_e2m1_nib_to_f32(uint32_t nib, float hs) {
    const uint32_t q2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = static_cast<float>(q2) * hs;
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28));
}

// Decode 8 nibbles (1 uint32 word = 4 bytes) -> 8 BF16 packed as 4 uint32 words.
__device__ __forceinline__ void kvd_dequant_fp4_word(uint32_t w, float hs, uint32_t* out4) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t byte_v = (w >> (k * 8)) & 0xFFu;
        const float f0 = kvd_e2m1_nib_to_f32(byte_v & 0xFu, hs);
        const float f1 = kvd_e2m1_nib_to_f32(byte_v >> 4, hs);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f0, f1);
        out4[k] = *reinterpret_cast<const uint32_t*>(&b2);
    }
}

__device__ __forceinline__ void kvd_unpack_bf16x2(uint32_t packed, float& a, float& b) {
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    const float2 f = __bfloat1622float2(v);
    a = f.x;
    b = f.y;
}

// Exact (OCP FP8 E4M3FN value of byte b) x 2^(e - 127) as BF16 bits, round-to-nearest-even.
//   FP8:   NaN = S.1111.111; subnormal (exp4 == 0) = m * 2^-9; normal = (8 + m) * 2^(exp4 - 10); no Inf.
//   UE8M0: e in 0..254 -> 2^(e - 127) (e == 0 is 2^-127), e == 255 -> NaN scale (OCP MX) -> NaN out.
//   Product = sig * 2^(ee - 137) with a <= 4-bit integer sig, so it is exact in FP32 for every
//   byte pair and the only rounding is the final one into BF16 (overflow -> +-Inf, tiny values
//   -> correctly rounded BF16 subnormals / signed zero). For e in 0..254 this is bit-identical
//   to a non-FTZ IEEE mul.rn.f32 followed by cvt.rn to BF16.
__device__ __forceinline__ uint32_t kvd_fp8_ue8m0_to_bf16_bits(uint32_t b, uint32_t e) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t mag = b & 0x7Fu;
    // Fast path: normal FP8 code (exp4 >= 1, not NaN) and 7 <= e <= 246 always lands on a normal
    // BF16 with biased exponent exp4 + e - 7 (1..254) and mantissa m << 4, i.e. one shift + add.
    if (__builtin_expect((mag - 8u) < 0x77u && (e - 7u) <= 239u, 1)) {
        return sign | ((mag << 4) + ((e - 7u) << 7));
    }
    if (mag == 0x7Fu || e == 0xFFu) return sign | 0x7FC0u;      // FP8 NaN or NaN scale
    const uint32_t exp4 = mag >> 3;
    const uint32_t sig = (mag & 7u) | (exp4 != 0u ? 8u : 0u);   // value = sig * 2^(max(exp4, 1) - 10)
    if (sig == 0u) return sign;                                  // +-0
    const int ee = (int)(exp4 != 0u ? exp4 : 1u) + (int)e;       // value * scale = sig * 2^(ee - 137)
    const int hb = 31 - __clz((int)sig);                         // leading-one position, 0..3
    const int bexp = ee + hb - 10;                               // biased BF16 exponent of the product
    if (bexp >= 255) return sign | 0x7F80u;                      // >= 2^128 -> +-Inf
    if (bexp >= 1) return sign | ((uint32_t)bexp << 7) | ((sig << (7 - hb)) & 0x7Fu);
    // BF16 subnormal (quantum 2^-133): mantissa field = RNE(sig * 2^(ee - 4)), always < 128.
    const int sh = ee - 4;                                       // -3 .. 6
    if (sh >= 0) return sign | (sig << sh);
    const uint32_t r = (uint32_t)(-sh);                          // 1..3 dropped bits
    const uint32_t q = sig >> r;
    const uint32_t rem = sig & ((1u << r) - 1u);
    const uint32_t half = 1u << (r - 1u);
    return sign | (q + (uint32_t)(rem > half || (rem == half && (q & 1u) != 0u)));
}

// 4 FP8 bytes (little-endian word) -> 4 BF16 as two packed uint32 words.
__device__ __forceinline__ void kvd_dequant_word(uint32_t w, uint32_t e, uint32_t& lo, uint32_t& hi) {
    lo = kvd_fp8_ue8m0_to_bf16_bits(w & 0xFFu, e) | (kvd_fp8_ue8m0_to_bf16_bits((w >> 8) & 0xFFu, e) << 16);
    hi = kvd_fp8_ue8m0_to_bf16_bits((w >> 16) & 0xFFu, e) | (kvd_fp8_ue8m0_to_bf16_bits(w >> 24, e) << 16);
}

// 16 B load as 4 words: one uint4 when the address is 16 B aligned (VEC16), else two 8 B loads.
template <bool VEC16>
__device__ __forceinline__ void kvd_load16(const uint8_t* p, uint32_t* w) {
    if constexpr (VEC16) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    } else {
        const uint2 a = reinterpret_cast<const uint2*>(p)[0];
        const uint2 c = reinterpret_cast<const uint2*>(p)[1];
        w[0] = a.x; w[1] = a.y; w[2] = c.x; w[3] = c.y;
    }
}

// 32 B store of 8 words: two uint4 when the address is 16 B aligned (VEC16), else eight 4 B stores.
template <bool VEC16>
__device__ __forceinline__ void kvd_store32(uint32_t* dst, const uint32_t* o) {
    if constexpr (VEC16) {
        reinterpret_cast<uint4*>(dst)[0] = make_uint4(o[0], o[1], o[2], o[3]);
        reinterpret_cast<uint4*>(dst)[1] = make_uint4(o[4], o[5], o[6], o[7]);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[k] = o[k];
    }
}

// VEC16 = true requires out, k_cache, block_stride and both out strides to be 16 B aligned
// (checked on the host); VEC16 = false only needs the 8 B input / 4 B output alignment.
template <bool VEC16>
__global__ void hdlab_dequantize_gather_k_sm80_kernel(
    uint16_t* __restrict__ out,               // BF16 bits
    int64_t out_stride0,
    int64_t out_stride1,
    const uint8_t* __restrict__ k_cache,
    int64_t block_stride,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ gather_lens,  // nullable -> gather_len = seq_len
    const int32_t* __restrict__ block_table,
    int64_t bt_stride0,
    int max_tokens,                           // remaining output capacity: out_seq_len - offset
    int cache_block_size,
    int offset,
    const uint8_t* __restrict__ hot_cache,    // nullable: GPU HBM hot pool for KV Burger
    const int32_t* __restrict__ blk_map,      // nullable: >=0 hot slot, <0 cold
    int hot_blocks,
    int cold_blocks
) {
    const int batch_idx = static_cast<int>(blockIdx.y);
    const int seq_len = seq_lens[batch_idx];
    int gather_len = (gather_lens != nullptr) ? gather_lens[batch_idx] : seq_len;
    // Device-side clamps (the lengths never visit the host):
    //   gather_len <= seq_len    -> start_pos >= 0, so block_in_seq is never negative
    //   gather_len <= max_tokens -> offset + i never passes the caller's output rows
    if (gather_len > seq_len) gather_len = seq_len;
    if (gather_len > max_tokens) gather_len = max_tokens;
    if (gather_len <= 0) return;  // also covers seq_len <= 0

    const int start_pos = seq_len - gather_len;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int warp_id = static_cast<int>(blockIdx.x) * warps_per_cta + warp_in_cta;
    const int total_warps = static_cast<int>(gridDim.x) * warps_per_cta;

    const int32_t* bt_row = block_table + static_cast<int64_t>(batch_idx) * bt_stride0;
    uint16_t* out_batch = out + static_cast<int64_t>(batch_idx) * out_stride0;
    const int64_t scales_base_off = static_cast<int64_t>(cache_block_size) * 576LL;

    for (int64_t i = warp_id; i < gather_len; i += total_warps) {
        const int pos = start_pos + i;  // 0 <= pos < seq_len
        const int block_in_seq = pos / cache_block_size;
        const int pos_in_block = pos - block_in_seq * cache_block_size;

        // One block-table load per warp, broadcast to the 32 lanes.
        int32_t phys_blk = 0;
        if (lane == 0) {
            phys_blk = bt_row[block_in_seq];
        }
        phys_blk = __shfl_sync(0xffffffffu, phys_blk, 0);

        uint16_t* out_row = out_batch + (static_cast<int64_t>(offset) + i) * out_stride1;
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_row + lane * 16);
        uint32_t o[8];

        if (phys_blk < 0 || (cold_blocks > 0 && phys_blk >= cold_blocks)) {
            // Unmapped / invalid page id: never form a k_cache address from it. The token is still
            // written (zeros) so the output row does not keep stale data.
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[k] = 0u;
        } else {
            const uint8_t* blk_ptr;
            if (hot_cache != nullptr && blk_map != nullptr) {
                int32_t mapped = 0;
                if (lane == 0) {
                    mapped = __ldg(blk_map + phys_blk);
                }
                mapped = __shfl_sync(0xffffffffu, mapped, 0);
                const bool use_hot =
                    (static_cast<uint32_t>(mapped) < static_cast<uint32_t>(hot_blocks));
                blk_ptr = use_hot
                    ? (hot_cache + static_cast<int64_t>(mapped) * block_stride)
                    : (k_cache + static_cast<int64_t>(phys_blk) * block_stride);
            } else {
                blk_ptr = k_cache + static_cast<int64_t>(phys_blk) * block_stride;
            }
            const uint8_t* tok_ptr = blk_ptr + static_cast<int64_t>(pos_in_block) * 576LL;
            if (lane < 28) {
                // FP8 bytes [16*lane, 16*lane + 16) -> BF16 [16*lane, 16*lane + 16); 4 lanes per
                // 64-value quant block share one UE8M0 scale byte.
                const uint32_t e = blk_ptr[scales_base_off + static_cast<int64_t>(pos_in_block) * 8LL + (lane >> 2)];
                uint32_t w[4];
                kvd_load16<VEC16>(tok_ptr + lane * 16, w);
                #pragma unroll
                for (int k = 0; k < 4; ++k) kvd_dequant_word(w[k], e, o[2 * k], o[2 * k + 1]);
            } else {
                // BF16 tail: bytes [448 + 32*j, 448 + 32*j + 32) -> BF16 [448 + 16*j, 448 + 16*j + 16)
                const uint8_t* tail = tok_ptr + 448 + (lane - 28) * 32;
                kvd_load16<VEC16>(tail, o);
                kvd_load16<VEC16>(tail + 16, o + 4);
            }
        }
        kvd_store32<VEC16>(dst, o);
    }
}

}  // namespace

static int hdlab_dequantize_gather_k_sm80_impl(
    void* out,
    int64_t out_stride0,
    int64_t out_stride1,
    const void* k_cache,
    int64_t block_stride,
    const void* seq_lens,
    const void* gather_lens,
    const void* block_table,
    int64_t bt_stride0,
    int num_reqs,
    int max_tokens,
    int cache_block_size,
    int offset,
    const void* hot_cache,
    const void* blk_map,
    int hot_blocks,
    int cold_blocks,
    cudaStream_t stream
) {
    if ((hot_cache == nullptr) != (blk_map == nullptr)) return -1;
    if (hot_cache != nullptr && (hot_blocks <= 0 || cold_blocks <= 0)) return -1;
    if (num_reqs <= 0 || max_tokens <= 0 || cache_block_size <= 0) return 0;
    const uintptr_t out_u = reinterpret_cast<uintptr_t>(out);
    const uintptr_t kc_u = reinterpret_cast<uintptr_t>(k_cache);
    const uintptr_t hc_u = reinterpret_cast<uintptr_t>(hot_cache);
    if (out == nullptr || k_cache == nullptr || seq_lens == nullptr || block_table == nullptr ||
        num_reqs > 65535 || bt_stride0 < 0 || out_stride0 < 0 || out_stride1 < 512 ||
        block_stride < int64_t(cache_block_size) * 584 ||
        ((reinterpret_cast<uintptr_t>(seq_lens) | reinterpret_cast<uintptr_t>(gather_lens) |
          reinterpret_cast<uintptr_t>(block_table) | reinterpret_cast<uintptr_t>(blk_map)) & 3u) != 0) {
        return -1;
    }
    if (offset < 0 ||
        (out_u & 3u) != 0u ||
        (kc_u & 7u) != 0u ||
        (hot_cache != nullptr && (hc_u & 7u) != 0u) ||
        (block_stride & 7LL) != 0LL ||
        (out_stride0 & 1LL) != 0LL ||
        (out_stride1 & 1LL) != 0LL) {
        return -1;
    }
    // 16 B (uint4) loads + stores only when every token / row address is 16 B aligned.
    const bool vec16 = ((out_u | kc_u | hc_u) & 15u) == 0u &&
                       (block_stride & 15LL) == 0LL &&
                       (out_stride0 & 7LL) == 0LL &&
                       (out_stride1 & 7LL) == 0LL;
    constexpr int kThreads = 256;
    constexpr int kWarpsPerCta = kThreads / 32;  // 8 tokens/CTA
    int grid_x = 1 + (max_tokens - 1) / kWarpsPerCta;
    if (grid_x > 2048) grid_x = 2048;
    if (grid_x < 1) grid_x = 1;
    dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(num_reqs), 1u);
    if (vec16) {
        hdlab_dequantize_gather_k_sm80_kernel<true><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<uint16_t*>(out),
            out_stride0,
            out_stride1,
            reinterpret_cast<const uint8_t*>(k_cache),
            block_stride,
            reinterpret_cast<const int32_t*>(seq_lens),
            reinterpret_cast<const int32_t*>(gather_lens),
            reinterpret_cast<const int32_t*>(block_table),
            bt_stride0,
            max_tokens,
            cache_block_size,
            offset,
            reinterpret_cast<const uint8_t*>(hot_cache),
            reinterpret_cast<const int32_t*>(blk_map),
            hot_blocks,
            cold_blocks
        );
    } else {
        hdlab_dequantize_gather_k_sm80_kernel<false><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<uint16_t*>(out),
            out_stride0,
            out_stride1,
            reinterpret_cast<const uint8_t*>(k_cache),
            block_stride,
            reinterpret_cast<const int32_t*>(seq_lens),
            reinterpret_cast<const int32_t*>(gather_lens),
            reinterpret_cast<const int32_t*>(block_table),
            bt_stride0,
            max_tokens,
            cache_block_size,
            offset,
            reinterpret_cast<const uint8_t*>(hot_cache),
            reinterpret_cast<const int32_t*>(blk_map),
            hot_blocks,
            cold_blocks
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int hdlab_dequantize_gather_k_sm80(
    void* out,
    int64_t out_stride0,
    int64_t out_stride1,
    const void* k_cache,
    int64_t block_stride,
    const void* seq_lens,
    const void* gather_lens,
    const void* block_table,
    int64_t bt_stride0,
    int num_reqs,
    int max_tokens,
    int cache_block_size,
    int offset,
    cudaStream_t stream
) {
    return hdlab_dequantize_gather_k_sm80_impl(
        out, out_stride0, out_stride1, k_cache, block_stride,
        seq_lens, gather_lens, block_table, bt_stride0,
        num_reqs, max_tokens, cache_block_size, offset,
        nullptr, nullptr, 0, 0, stream);
}

extern "C" int hdlab_dequantize_gather_k_hybrid_sm80(
    void* out,
    int64_t out_stride0,
    int64_t out_stride1,
    const void* k_cache,
    int64_t block_stride,
    const void* seq_lens,
    const void* gather_lens,
    const void* block_table,
    int64_t bt_stride0,
    int num_reqs,
    int max_tokens,
    int cache_block_size,
    int offset,
    const void* hot_cache,
    const void* blk_map,
    int hot_blocks,
    int cold_blocks,
    cudaStream_t stream
) {
    if (hot_cache == nullptr || blk_map == nullptr || hot_blocks <= 0 || cold_blocks <= 0) return -1;
    return hdlab_dequantize_gather_k_sm80_impl(
        out, out_stride0, out_stride1, k_cache, block_stride,
        seq_lens, gather_lens, block_table, bt_stride0,
        num_reqs, max_tokens, cache_block_size, offset,
        hot_cache, blk_map, hot_blocks, cold_blocks, stream);
}

// ===========================================================================
// Global FP4 KV Cache (384 B/token) Kernels:
//   1. hdlab_rope_quant_insert_fp4_sm80  : Fused GPT-J RoPE + 16-ch E4M3FN FP4 quant + paged insert
//   2. hdlab_dequantize_gather_k_fp4_sm80: Vectorized paged FP4 KV dequantize + gather (prefill)
// ===========================================================================
namespace {

// One full warp per group, shared by scalar and multi-slot insert paths.
template <bool HYBRID>
__device__ __forceinline__ void insert_fp4_warp(
    const uint16_t* latent, int t, int lane, int64_t slot, int64_t pos,
    const float* cos_sin, int64_t cos_stride, uint8_t* kv_cache, int64_t cache_stride,
    int cache_block_size, int compress_ratio, uint8_t* hot_cache = nullptr,
    const int32_t* blk_map = nullptr, int write_cold = 1, int hot_blocks = 0, int cold_blocks = 0) {
    const int64_t blk = slot / cache_block_size;
    if constexpr (HYBRID) {
        if (cold_blocks > 0 && blk >= static_cast<int64_t>(cold_blocks)) return;
    }
    const int32_t pos_in_blk = static_cast<int32_t>(slot - blk * cache_block_size);

    // Load & broadcast blk_map[blk] early (1 reg); bounds-clamp mapped against hot_blocks
    // so corrupted blk_map entries never write OOB into hot_cache (fall back safely to Cold).
    int32_t mapped = -1;
    if constexpr (HYBRID) {
        if (lane == 0) {
            int32_t m = __ldg(blk_map + blk);
            mapped = (static_cast<uint32_t>(m) < static_cast<uint32_t>(hot_blocks)) ? m : -1;
        }
        mapped = __shfl_sync(0xffffffffu, mapped, 0);
    }

    // 16 BF16 per lane -> 32 B coalesced load across all 32 lanes (total 1024 B = 512 BF16).
    const uint16_t* src_lane = latent + static_cast<int64_t>(t) * 512LL + lane * 16;
    const uint4 raw0 = *reinterpret_cast<const uint4*>(src_lane);
    const uint4 raw1 = *reinterpret_cast<const uint4*>(src_lane + 8);
    uint32_t w[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};

    if (lane < 28) {
        // Lanes 0..27: 16 NoPE dims per lane -> 16-ch FP8 E4M3FN scale + 8 B packed OCP FP4 E2M1.
        float v[16];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float a, b;
            kvd_unpack_bf16x2(w[k], a, b);
            a = (a == a) ? a : 0.0f;
            b = (b == b) ? b : 0.0f;
            v[2 * k] = a;
            v[2 * k + 1] = b;
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        }
        const uint32_t sc_u8 = kvd_f32_pos_to_e4m3fn(fmaxf(amax, 6.f / 512) / 6.f);
        const float sc_f = kvd_e4m3fn_pos_to_f32(sc_u8);

        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t nib = kvd_f32_to_e2m1(v[k] / sc_f);
            p0 |= (nib << (k * 4));
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t nib = kvd_f32_to_e2m1(v[8 + k] / sc_f);
            p1 |= (nib << (k * 4));
        }
        const int64_t d_off = static_cast<int64_t>(pos_in_blk) * 352LL + lane * 8;
        const int64_t s_off =
            static_cast<int64_t>(cache_block_size) * 352LL + static_cast<int64_t>(pos_in_blk) * 32LL + lane;
        if constexpr (HYBRID) {
            if (mapped >= 0) {
                uint8_t* hpage = hot_cache + static_cast<int64_t>(mapped) * cache_stride;
                *reinterpret_cast<uint2*>(hpage + d_off) = make_uint2(p0, p1);
                hpage[s_off] = static_cast<uint8_t>(sc_u8);
            }
            // B1 single-writer invariant: ONLY rank 0 (write_cold != 0) writes shared Cold UVA;
            // ranks 1..3 never concurrently overwrite Cold MXFP4 scale/nibble bytes.
            if (write_cold != 0) {
                uint8_t* cpage = kv_cache + blk * cache_stride;
                *reinterpret_cast<uint2*>(cpage + d_off) = make_uint2(p0, p1);
                cpage[s_off] = static_cast<uint8_t>(sc_u8);
            }
        } else {
            uint8_t* page = kv_cache + blk * cache_stride;
            *reinterpret_cast<uint2*>(page + d_off) = make_uint2(p0, p1);
            page[s_off] = static_cast<uint8_t>(sc_u8);
        }
    } else {
        // Lanes 28..31: 16 RoPE dims (8 pairs) per lane -> GPT-J forward RoPE -> 32 B BF16.
        const int j = lane - 28;  // 0..3
        const int64_t rope_pos = (pos / compress_ratio) * compress_ratio;
        const float* cs = cos_sin + rope_pos * cos_stride;
        uint32_t out_w[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float ev, od;
            kvd_unpack_bf16x2(w[k], ev, od);
            const int freq = j * 8 + k;
            const float c = __ldg(cs + freq);
            const float s = __ldg(cs + 32 + freq);
            float re = ev * c - od * s;
            float ro = od * c + ev * s;
            re = (re == re) ? re : 0.0f;
            ro = (ro == ro) ? ro : 0.0f;
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(re, ro);
            out_w[k] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        // model.py quantizes all 512 channels. Keep the physical BF16
        // tail for the existing gather path, with the FP4 rounding applied.
        float peak = 6.f / 512;
        for (int k = 0; k < 8; ++k) {
            float a, b;
            kvd_unpack_bf16x2(out_w[k], a, b);
            peak = fmaxf(peak, fmaxf(fabsf(a), fabsf(b)));
        }
        const float scale = kvd_e4m3fn_pos_to_f32(kvd_f32_pos_to_e4m3fn(peak / 6.f));
        for (int k = 0; k < 8; ++k) {
            float a, b;
            kvd_unpack_bf16x2(out_w[k], a, b);
            a = kvd_e2m1_nib_to_f32(kvd_f32_to_e2m1(a / scale), scale * .5f);
            b = kvd_e2m1_nib_to_f32(kvd_f32_to_e2m1(b / scale), scale * .5f);
            auto pair = __floats2bfloat162_rn(a, b);
            out_w[k] = *reinterpret_cast<const uint32_t*>(&pair);
        }
        const int64_t r_off = static_cast<int64_t>(pos_in_blk) * 352LL + 224 + j * 32;
        const int64_t s_off =
            static_cast<int64_t>(cache_block_size) * 352LL + static_cast<int64_t>(pos_in_blk) * 32LL + 28 + j;
        if constexpr (HYBRID) {
            if (mapped >= 0) {
                uint8_t* hpage = hot_cache + static_cast<int64_t>(mapped) * cache_stride;
                reinterpret_cast<uint4*>(hpage + r_off)[0] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                reinterpret_cast<uint4*>(hpage + r_off)[1] = make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
                hpage[s_off] = 0u;
            }
            // B1 single-writer invariant: ONLY rank 0 (write_cold != 0) writes shared Cold UVA.
            if (write_cold != 0) {
                uint8_t* cpage = kv_cache + blk * cache_stride;
                reinterpret_cast<uint4*>(cpage + r_off)[0] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                reinterpret_cast<uint4*>(cpage + r_off)[1] = make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
                cpage[s_off] = 0u;
            }
        } else {
            uint8_t* page = kv_cache + blk * cache_stride;
            reinterpret_cast<uint4*>(page + r_off)[0] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
            reinterpret_cast<uint4*>(page + r_off)[1] = make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
            page[s_off] = 0u;
        }
    }
}

template <bool POS_I32, bool SLOT_I32, bool HYBRID = false>
__global__ void hdlab_rope_quant_insert_fp4_sm80_kernel(
    const uint16_t* __restrict__ latent,     // BF16 [num_tokens, 512]
    const void* __restrict__ positions,      // [num_tokens] int64 or int32
    const float* __restrict__ cos_sin,       // FP32 [max_pos, cos_stride]
    uint8_t* __restrict__ kv_cache,          // uint8 [num_blocks, cache_block_size, 384]
    const void* __restrict__ slot_mapping,   // [num_tokens] int64 or int32
    int64_t cos_stride,
    int64_t cache_stride,
    int cache_block_size,
    int compress_ratio,
    int num_tokens,
    uint8_t* __restrict__ hot_cache = nullptr,
    const int32_t* __restrict__ blk_map = nullptr,
    int write_cold = 1,
    int hot_blocks = 0,
    int cold_blocks = 0
) {
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int t = static_cast<int>(blockIdx.x) * warps_per_cta + warp_in_cta;
    if (t >= num_tokens) return;

    int64_t slot = -1;
    int64_t pos = -1;
    if (lane == 0) {
        slot = SLOT_I32
            ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(slot_mapping)[t])
            : reinterpret_cast<const int64_t*>(slot_mapping)[t];
        pos = POS_I32
            ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions)[t])
            : reinterpret_cast<const int64_t*>(positions)[t];
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);
    pos = __shfl_sync(0xffffffffu, pos, 0);
    if (slot < 0 || ((pos + 1LL) % compress_ratio) != 0LL) return;

    insert_fp4_warp<HYBRID>(latent, t, lane, slot, pos, cos_sin, cos_stride, kv_cache, cache_stride,
                            cache_block_size, compress_ratio, hot_cache, blk_map, write_cold,
                            hot_blocks, cold_blocks);
}

template <bool VEC16>
__global__ void hdlab_dequantize_gather_k_fp4_sm80_kernel(
    uint16_t* __restrict__ out,               // BF16 [num_reqs, max_seq, 512]
    int64_t out_stride0,
    int64_t out_stride1,
    const uint8_t* __restrict__ k_cache,      // uint8 [num_blocks, cache_block_size, 384]
    int64_t block_stride,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ gather_lens,  // nullable -> gather_len = seq_len
    const int32_t* __restrict__ block_table,
    int64_t bt_stride0,
    int max_tokens,
    int cache_block_size,
    int offset,
    const uint8_t* __restrict__ hot_cache,    // nullable: GPU HBM hot pool for KV Burger
    const int32_t* __restrict__ blk_map,      // nullable: >=0 hot slot, <0 cold
    int hot_blocks,
    int cold_blocks
) {
    const int batch_idx = static_cast<int>(blockIdx.y);
    const int seq_len = seq_lens[batch_idx];
    int gather_len = (gather_lens != nullptr) ? gather_lens[batch_idx] : seq_len;
    if (gather_len > seq_len) gather_len = seq_len;
    if (gather_len > max_tokens) gather_len = max_tokens;
    if (gather_len <= 0) return;

    const int start_pos = seq_len - gather_len;
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int warp_id = static_cast<int>(blockIdx.x) * warps_per_cta + warp_in_cta;
    const int total_warps = static_cast<int>(gridDim.x) * warps_per_cta;

    const int32_t* bt_row = block_table + static_cast<int64_t>(batch_idx) * bt_stride0;
    uint16_t* out_batch = out + static_cast<int64_t>(batch_idx) * out_stride0;
    const int64_t scales_base_off = static_cast<int64_t>(cache_block_size) * 352LL;

    for (int64_t i = warp_id; i < gather_len; i += total_warps) {
        const int pos = start_pos + static_cast<int>(i);
        const int block_in_seq = pos / cache_block_size;
        const int pos_in_block = pos - block_in_seq * cache_block_size;

        int32_t phys_blk = 0;
        if (lane == 0) {
            phys_blk = bt_row[block_in_seq];
        }
        phys_blk = __shfl_sync(0xffffffffu, phys_blk, 0);

        uint16_t* out_row = out_batch + (static_cast<int64_t>(offset) + i) * out_stride1;
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_row + lane * 16);
        uint32_t o[8];

        if (phys_blk < 0 || (cold_blocks > 0 && phys_blk >= cold_blocks)) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) o[k] = 0u;
        } else {
            const uint8_t* blk_ptr;
            if (hot_cache != nullptr && blk_map != nullptr) {
                int32_t mapped = 0;
                if (lane == 0) {
                    mapped = __ldg(blk_map + phys_blk);
                }
                mapped = __shfl_sync(0xffffffffu, mapped, 0);
                const bool use_hot =
                    (static_cast<uint32_t>(mapped) < static_cast<uint32_t>(hot_blocks));
                blk_ptr = use_hot
                    ? (hot_cache + static_cast<int64_t>(mapped) * block_stride)
                    : (k_cache + static_cast<int64_t>(phys_blk) * block_stride);
            } else {
                blk_ptr = k_cache + static_cast<int64_t>(phys_blk) * block_stride;
            }
            const uint8_t* tok_ptr = blk_ptr + static_cast<int64_t>(pos_in_block) * 352LL;
            if (lane < 28) {
                const uint32_t sc_u8 = __ldg(
                    blk_ptr + scales_base_off + static_cast<int64_t>(pos_in_block) * 32LL + lane);
                const float hs = kvd_e4m3fn_pos_to_f32(sc_u8) * 0.5f;
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(tok_ptr + lane * 8));
                kvd_dequant_fp4_word(raw.x, hs, o);
                kvd_dequant_fp4_word(raw.y, hs, o + 4);
            } else {
                const uint8_t* tail = tok_ptr + 224 + (lane - 28) * 32;
                kvd_load16<VEC16>(tail, o);
                kvd_load16<VEC16>(tail + 16, o + 4);
            }
        }
        kvd_store32<VEC16>(dst, o);
    }
}

}  // namespace

extern "C" int hdlab_rope_quant_insert_fp4_sm80(
    const void* latent,
    const void* positions,
    const void* cos_sin_cache,
    void* kv_cache,
    const void* slot_mapping,
    int64_t cos_stride,
    int64_t cache_stride,
    int cache_block_size,
    int compress_ratio,
    int num_tokens,
    int pos_is_i32,
    int slot_is_i32,
    cudaStream_t stream
) {
    if (num_tokens <= 0) return 0;
    if (latent == nullptr || positions == nullptr || cos_sin_cache == nullptr ||
        kv_cache == nullptr || slot_mapping == nullptr ||
        cache_block_size <= 0 || (compress_ratio != 1 && compress_ratio != 2) ||
        cos_stride < 64 || cache_stride < static_cast<int64_t>(cache_block_size) * 384LL) {
        return -1;
    }
    const uintptr_t lat_u = reinterpret_cast<uintptr_t>(latent);
    const uintptr_t kv_u = reinterpret_cast<uintptr_t>(kv_cache);
    const uintptr_t cs_u = reinterpret_cast<uintptr_t>(cos_sin_cache);
    if ((lat_u & 15u) != 0u || (kv_u & 15u) != 0u || (cache_stride & 15LL) != 0LL || (cs_u & 3u) != 0u) {
        return -1;
    }
    constexpr int kThreads = 256;
    constexpr int kWarpsPerCta = kThreads / 32;
    const int grid_x = (num_tokens + kWarpsPerCta - 1) / kWarpsPerCta;
    if (pos_is_i32) {
        if (slot_is_i32) {
            hdlab_rope_quant_insert_fp4_sm80_kernel<true, true, false><<<grid_x, kThreads, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(latent), positions,
                reinterpret_cast<const float*>(cos_sin_cache),
                reinterpret_cast<uint8_t*>(kv_cache), slot_mapping,
                cos_stride, cache_stride, cache_block_size, compress_ratio, num_tokens);
        } else {
            hdlab_rope_quant_insert_fp4_sm80_kernel<true, false, false><<<grid_x, kThreads, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(latent), positions,
                reinterpret_cast<const float*>(cos_sin_cache),
                reinterpret_cast<uint8_t*>(kv_cache), slot_mapping,
                cos_stride, cache_stride, cache_block_size, compress_ratio, num_tokens);
        }
    } else {
        if (slot_is_i32) {
            hdlab_rope_quant_insert_fp4_sm80_kernel<false, true, false><<<grid_x, kThreads, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(latent), positions,
                reinterpret_cast<const float*>(cos_sin_cache),
                reinterpret_cast<uint8_t*>(kv_cache), slot_mapping,
                cos_stride, cache_stride, cache_block_size, compress_ratio, num_tokens);
        } else {
            hdlab_rope_quant_insert_fp4_sm80_kernel<false, false, false><<<grid_x, kThreads, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(latent), positions,
                reinterpret_cast<const float*>(cos_sin_cache),
                reinterpret_cast<uint8_t*>(kv_cache), slot_mapping,
                cos_stride, cache_stride, cache_block_size, compress_ratio, num_tokens);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int hdlab_rope_quant_insert_fp4_hybrid_sm80(
    const void* latent,
    const void* positions,
    const void* cos_sin_cache,
    void* kv_cache,
    const void* slot_mapping,
    int64_t cos_stride,
    int64_t cache_stride,
    int cache_block_size,
    int compress_ratio,
    int num_tokens,
    int pos_is_i32,
    int slot_is_i32,
    void* hot_cache,
    const void* blk_map,
    int write_cold,
    int hot_blocks,
    int cold_blocks,
    cudaStream_t stream
) {
    if (hot_cache == nullptr || blk_map == nullptr || hot_blocks <= 0 || cold_blocks <= 0) return -1;
    if (num_tokens <= 0) return 0;
    if (latent == nullptr || positions == nullptr || cos_sin_cache == nullptr ||
        kv_cache == nullptr || slot_mapping == nullptr ||
        cache_block_size <= 0 || (compress_ratio != 1 && compress_ratio != 2) ||
        cos_stride < 64 || cache_stride < static_cast<int64_t>(cache_block_size) * 384LL) {
        return -1;
    }
    const uintptr_t lat_u = reinterpret_cast<uintptr_t>(latent);
    const uintptr_t kv_u = reinterpret_cast<uintptr_t>(kv_cache);
    const uintptr_t hot_u = reinterpret_cast<uintptr_t>(hot_cache);
    const uintptr_t cs_u = reinterpret_cast<uintptr_t>(cos_sin_cache);
    const uintptr_t bm_u = reinterpret_cast<uintptr_t>(blk_map);
    const uintptr_t pos_u = reinterpret_cast<uintptr_t>(positions);
    const uintptr_t slot_u = reinterpret_cast<uintptr_t>(slot_mapping);
    if ((lat_u & 15u) != 0u || (kv_u & 15u) != 0u || (hot_u & 15u) != 0u ||
        (cache_stride & 15LL) != 0LL || (cs_u & 3u) != 0u || (bm_u & 3u) != 0u ||
        (pos_u & (pos_is_i32 ? 3u : 7u)) != 0u || (slot_u & (slot_is_i32 ? 3u : 7u)) != 0u) {
        return -1;
    }
    constexpr int kThreads = 256;
    constexpr int kWarpsPerCta = kThreads / 32;
    const int grid_x = (num_tokens + kWarpsPerCta - 1) / kWarpsPerCta;
    const int wc = write_cold ? 1 : 0;
    if (pos_is_i32) {
        if (slot_is_i32) {
            hdlab_rope_quant_insert_fp4_sm80_kernel<true, true, true><<<grid_x, kThreads, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(latent), positions,
                reinterpret_cast<const float*>(cos_sin_cache),
                reinterpret_cast<uint8_t*>(kv_cache), slot_mapping,
                cos_stride, cache_stride, cache_block_size, compress_ratio, num_tokens,
                reinterpret_cast<uint8_t*>(hot_cache), reinterpret_cast<const int32_t*>(blk_map), wc,
                hot_blocks, cold_blocks);
        } else {
            hdlab_rope_quant_insert_fp4_sm80_kernel<true, false, true><<<grid_x, kThreads, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(latent), positions,
                reinterpret_cast<const float*>(cos_sin_cache),
                reinterpret_cast<uint8_t*>(kv_cache), slot_mapping,
                cos_stride, cache_stride, cache_block_size, compress_ratio, num_tokens,
                reinterpret_cast<uint8_t*>(hot_cache), reinterpret_cast<const int32_t*>(blk_map), wc,
                hot_blocks, cold_blocks);
        }
    } else {
        if (slot_is_i32) {
            hdlab_rope_quant_insert_fp4_sm80_kernel<false, true, true><<<grid_x, kThreads, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(latent), positions,
                reinterpret_cast<const float*>(cos_sin_cache),
                reinterpret_cast<uint8_t*>(kv_cache), slot_mapping,
                cos_stride, cache_stride, cache_block_size, compress_ratio, num_tokens,
                reinterpret_cast<uint8_t*>(hot_cache), reinterpret_cast<const int32_t*>(blk_map), wc,
                hot_blocks, cold_blocks);
        } else {
            hdlab_rope_quant_insert_fp4_sm80_kernel<false, false, true><<<grid_x, kThreads, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(latent), positions,
                reinterpret_cast<const float*>(cos_sin_cache),
                reinterpret_cast<uint8_t*>(kv_cache), slot_mapping,
                cos_stride, cache_stride, cache_block_size, compress_ratio, num_tokens,
                reinterpret_cast<uint8_t*>(hot_cache), reinterpret_cast<const int32_t*>(blk_map), wc,
                hot_blocks, cold_blocks);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

static int hdlab_dequantize_gather_k_fp4_sm80_impl(
    void* out,
    int64_t out_stride0,
    int64_t out_stride1,
    const void* k_cache,
    int64_t block_stride,
    const void* seq_lens,
    const void* gather_lens,
    const void* block_table,
    int64_t bt_stride0,
    int num_reqs,
    int max_tokens,
    int cache_block_size,
    int offset,
    const void* hot_cache,
    const void* blk_map,
    int hot_blocks,
    int cold_blocks,
    cudaStream_t stream
) {
    if ((hot_cache == nullptr) != (blk_map == nullptr)) return -1;
    if (hot_cache != nullptr && (hot_blocks <= 0 || cold_blocks <= 0)) return -1;
    if (num_reqs <= 0 || max_tokens <= 0 || cache_block_size <= 0) return 0;
    const uintptr_t out_u = reinterpret_cast<uintptr_t>(out);
    const uintptr_t kc_u = reinterpret_cast<uintptr_t>(k_cache);
    const uintptr_t hc_u = reinterpret_cast<uintptr_t>(hot_cache);
    if (out == nullptr || k_cache == nullptr || seq_lens == nullptr || block_table == nullptr ||
        num_reqs > 65535 || bt_stride0 < 0 || out_stride0 < 0 || out_stride1 < 512 ||
        block_stride < int64_t(cache_block_size) * 384 ||
        ((reinterpret_cast<uintptr_t>(seq_lens) | reinterpret_cast<uintptr_t>(gather_lens) |
          reinterpret_cast<uintptr_t>(block_table) | reinterpret_cast<uintptr_t>(blk_map)) & 3u) != 0) {
        return -1;
    }
    if (offset < 0 ||
        (out_u & 3u) != 0u ||
        (kc_u & 7u) != 0u ||
        (hot_cache != nullptr && (hc_u & 7u) != 0u) ||
        (block_stride & 7LL) != 0LL ||
        (out_stride0 & 1LL) != 0LL ||
        (out_stride1 & 1LL) != 0LL) {
        return -1;
    }
    const bool vec16 = ((out_u | kc_u | hc_u) & 15u) == 0u &&
                       (block_stride & 15LL) == 0LL &&
                       (out_stride0 & 7LL) == 0LL &&
                       (out_stride1 & 7LL) == 0LL;
    constexpr int kThreads = 256;
    constexpr int kWarpsPerCta = kThreads / 32;
    int grid_x = 1 + (max_tokens - 1) / kWarpsPerCta;
    if (grid_x > 2048) grid_x = 2048;
    if (grid_x < 1) grid_x = 1;
    dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(num_reqs), 1u);
    if (vec16) {
        hdlab_dequantize_gather_k_fp4_sm80_kernel<true><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<uint16_t*>(out), out_stride0, out_stride1,
            reinterpret_cast<const uint8_t*>(k_cache), block_stride,
            reinterpret_cast<const int32_t*>(seq_lens),
            reinterpret_cast<const int32_t*>(gather_lens),
            reinterpret_cast<const int32_t*>(block_table), bt_stride0,
            max_tokens, cache_block_size, offset,
            reinterpret_cast<const uint8_t*>(hot_cache),
            reinterpret_cast<const int32_t*>(blk_map),
            hot_blocks, cold_blocks);
    } else {
        hdlab_dequantize_gather_k_fp4_sm80_kernel<false><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<uint16_t*>(out), out_stride0, out_stride1,
            reinterpret_cast<const uint8_t*>(k_cache), block_stride,
            reinterpret_cast<const int32_t*>(seq_lens),
            reinterpret_cast<const int32_t*>(gather_lens),
            reinterpret_cast<const int32_t*>(block_table), bt_stride0,
            max_tokens, cache_block_size, offset,
            reinterpret_cast<const uint8_t*>(hot_cache),
            reinterpret_cast<const int32_t*>(blk_map),
            hot_blocks, cold_blocks);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int hdlab_dequantize_gather_k_fp4_sm80(
    void* out,
    int64_t out_stride0,
    int64_t out_stride1,
    const void* k_cache,
    int64_t block_stride,
    const void* seq_lens,
    const void* gather_lens,
    const void* block_table,
    int64_t bt_stride0,
    int num_reqs,
    int max_tokens,
    int cache_block_size,
    int offset,
    cudaStream_t stream
) {
    return hdlab_dequantize_gather_k_fp4_sm80_impl(
        out, out_stride0, out_stride1, k_cache, block_stride,
        seq_lens, gather_lens, block_table, bt_stride0,
        num_reqs, max_tokens, cache_block_size, offset,
        nullptr, nullptr, 0, 0, stream);
}

extern "C" int hdlab_dequantize_gather_k_fp4_hybrid_sm80(
    void* out,
    int64_t out_stride0,
    int64_t out_stride1,
    const void* k_cache,
    int64_t block_stride,
    const void* seq_lens,
    const void* gather_lens,
    const void* block_table,
    int64_t bt_stride0,
    int num_reqs,
    int max_tokens,
    int cache_block_size,
    int offset,
    const void* hot_cache,
    const void* blk_map,
    int hot_blocks,
    int cold_blocks,
    cudaStream_t stream
) {
    if (hot_cache == nullptr || blk_map == nullptr || hot_blocks <= 0 || cold_blocks <= 0) return -1;
    return hdlab_dequantize_gather_k_fp4_sm80_impl(
        out, out_stride0, out_stride1, k_cache, block_stride,
        seq_lens, gather_lens, block_table, bt_stride0,
        num_reqs, max_tokens, cache_block_size, offset,
        hot_cache, blk_map, hot_blocks, cold_blocks, stream);
}

// SPDX-License-Identifier: Apache-2.0
// HDLAB v10.2 ([R-2](b) Surgery 2): Fused SM80 DSpark context KV RMSNorm + GPT-J RoPE +
// OCP FP8 E4M3FN / UE8M0 quantization + SWA paged cache insert (zero dummy_q allocation).
// Compiled WITHOUT --use_fast_math (strict IEEE-754, 0 B register spill).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace hdlab_window_kv_sm80 {
namespace {

constexpr int kThreads = 64;  // 2 warps per token

// Exact IEEE-754 FP32 -> signed OCP FP8 E4M3FN byte with round-to-nearest-even (SM80 native).
__device__ __forceinline__ uint8_t f32_to_e4m3fn_rne(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    const float a = __uint_as_float(abs_bits);
    if (a >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (a < (1.0f / 64.0f)) {
        const uint32_t q = static_cast<uint32_t>(__float2int_rn(a * 512.0f));
        return static_cast<uint8_t>(sign | (q > 8u ? 8u : q));
    }
    const uint32_t u = abs_bits - (120u << 23);
    uint32_t q = u >> 20;
    const uint32_t rem = u & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) != 0u)) {
        ++q;
    }
    if (q > 0x7Eu) {
        q = 0x7Eu;
    }
    return static_cast<uint8_t>(sign | q);
}

template <bool FUSE_RMSNORM, bool FULL_MX = false>
__global__ __launch_bounds__(kThreads) void window_kv_norm_rope_fp8_insert_kernel(
    const __nv_bfloat16* __restrict__ kv_in_bf16,
    int64_t kv_row_stride_elems,
    const __nv_bfloat16* __restrict__ kv_norm_w_bf16,
    uint8_t* __restrict__ swa_cache_u8,
    const int64_t* __restrict__ slot_mapping_i64,
    const int64_t* __restrict__ positions_i64,
    const float* __restrict__ cos_sin_cache_fp32,
    int block_size,
    int num_blocks,
    int64_t block_stride_bytes,
    int max_cos_pos,
    float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;  // 0..63
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0 or 1

    const int64_t slot = FULL_MX ? t : slot_mapping_i64[t];
    if (slot < 0) return;
    const int64_t block_idx = slot / int64_t(block_size);
    if (block_idx >= int64_t(num_blocks)) return;
    const int64_t pos = positions_i64[t];
    if (pos < 0 || pos >= int64_t(max_cos_pos)) return;

    __shared__ float s_kv[512];
    __shared__ float s_warp[2];

    const __nv_bfloat16* row = kv_in_bf16 + int64_t(t) * kv_row_stride_elems;

    if constexpr (FUSE_RMSNORM) {
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = tid + k * 64;
            const float x = __bfloat162float(row[idx]);
            s_kv[idx] = x;
            sum_sq += x * x;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
        }
        if (lane == 0) s_warp[warp] = sum_sq;
        __syncthreads();

        const float total_sq = s_warp[0] + s_warp[1];
        const float inv_rms = rsqrtf(total_sq * (1.0f / 512.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = tid + k * 64;
            const float w = __bfloat162float(kv_norm_w_bf16[idx]);
            const float y = __bfloat162float(__float2bfloat16_rn(s_kv[idx] * inv_rms * w));
            s_kv[idx] = y;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = tid + k * 64;
            s_kv[idx] = __bfloat162float(row[idx]);
        }
    }
    __syncthreads();

    const int64_t pos_in_block = slot - block_idx * int64_t(block_size);
    uint8_t* cache_block_ptr = swa_cache_u8 + block_idx * block_stride_bytes;
    uint8_t* token_data_ptr = cache_block_ptr + pos_in_block * 576;
    uint8_t* token_scale_ptr = cache_block_ptr + int64_t(block_size) * 576 + pos_in_block * 8;

    // One row per page in the 192-slot ring. The reference quantizes
    // all 512 channels in groups of 32, including the rotated tail.
    if constexpr (FULL_MX) {
        if (tid < 32) {
            const float* cs = cos_sin_cache_fp32 + pos * 64;
            float* pair = s_kv + 448 + tid * 2;
            const float a = pair[0], b = pair[1];
            pair[0] = __bfloat162float(__float2bfloat16_rn(a * cs[tid] - b * cs[tid+32]));
            pair[1] = __bfloat162float(__float2bfloat16_rn(a * cs[tid+32] + b * cs[tid]));
        }
        __syncthreads();
        for (int i = tid; i < 512; i += 64) {
            float v = s_kv[i], peak = fmaxf(fabsf(v), 1e-4f);
            for (int d = 16; d; d >>= 1)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
            int e = int(ceilf(log2f(peak * (1.f / 448))));
            token_data_ptr[i] = f32_to_e4m3fn_rne(ldexpf(v, -e));
            if (!lane) token_data_ptr[512 + i/32] = 127 + e;
        }
        if (tid < 56) token_data_ptr[528 + tid] = 0;
        return;
    }

    // Step 2: GPT-J interleaved RoPE on dims [448..511] -> 64 BF16 (128 B) at token_data_ptr + 448.
    if (tid < 32) {
        const float* cs = cos_sin_cache_fp32 + pos * 64;
        const float c = cs[tid];
        const float s = cs[32 + tid];
        const float x0 = s_kv[448 + 2 * tid];
        const float x1 = s_kv[448 + 2 * tid + 1];
        float r0 = x0 * c - x1 * s;
        float r1 = x0 * s + x1 * c;
        if (!isfinite(r0)) r0 = 0.0f;
        if (!isfinite(r1)) r1 = 0.0f;
        __nv_bfloat162 out_pair = __floats2bfloat162_rn(r0, r1);
        reinterpret_cast<__nv_bfloat162*>(token_data_ptr + 448)[tid] = out_pair;
    }

    // Step 3: UE8M0 FP8 E4M3FN quantization of NoPE dims [0..447] (7 blocks of 64 elements).
    #pragma unroll
    for (int qb = 0; qb < 7; ++qb) {
        float val = s_kv[qb * 64 + tid];
        if (!isfinite(val)) val = 0.0f;
        float amax = fabsf(val);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
        }
        if (lane == 0) s_warp[warp] = amax;
        __syncthreads();

        amax = fmaxf(s_warp[0], s_warp[1]);
        amax = fmaxf(amax, 1e-4f);
        const float raw_scale = amax * (1.0f / 448.0f);
        float exp_f = ceilf(log2f(raw_scale));
        exp_f = fminf(fmaxf(exp_f, -127.0f), 127.0f);
        const float inv_scale = exp2f(-exp_f);
        const float q_f = fminf(fmaxf(val * inv_scale, -448.0f), 448.0f);
        token_data_ptr[qb * 64 + tid] = f32_to_e4m3fn_rne(q_f);
        if (tid == 0) {
            int e_i = static_cast<int>(exp_f) + 127;
            if (e_i < 0) e_i = 0;
            if (e_i > 254) e_i = 254;
            token_scale_ptr[qb] = static_cast<uint8_t>(e_i);
        }
        __syncthreads();
    }
    if (tid == 0) {
        token_scale_ptr[7] = 0u;
    }
}

}  // namespace

} // namespace hdlab_window_kv_sm80
namespace hdlab::dsv41 {
using hdlab_window_kv_sm80::window_kv_norm_rope_fp8_insert_kernel;
int pack_window(const __nv_bfloat16* x, const __nv_bfloat16* norm, const int64_t* pos,
                const float* table, uint8_t* packed, int m, cudaStream_t stream) {
    if (!x || !norm || !pos || !table || !packed || m < 1 || m > max_position) return -1;
    window_kv_norm_rope_fp8_insert_kernel<true, true><<<m, 64, 0, stream>>>(
        x, 512, norm, packed, nullptr, pos, table, 1, m, 584, max_position, 1e-20f);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
}

#if HDLAB_DSV41_DRAFTER
namespace hdlab_window_kv_sm80 {
extern "C" int sm80_dspark_kv_norm_rope_fp8_insert(
    const void* kv_in_bf16,
    int64_t kv_row_stride_elems,
    const void* kv_norm_w_bf16_opt,
    void* swa_cache_u8,
    const void* slot_mapping_i64,
    const void* positions_i64,
    const void* cos_sin_cache_fp32,
    int n_ctx,
    int block_size,
    int num_blocks,
    int64_t block_stride_bytes,
    int max_cos_pos,
    float eps,
    void* stream_ptr) {
    if (n_ctx < 0 || block_size <= 0 || num_blocks < 0 || max_cos_pos < 0 ||
        kv_row_stride_elems < 512 ||
        block_stride_bytes < int64_t(block_size) * 584) {
        return -1;
    }
    if (n_ctx == 0 || num_blocks == 0 || max_cos_pos == 0) return 0;
    if (!kv_in_bf16 || !swa_cache_u8 || !slot_mapping_i64 ||
        !positions_i64 || !cos_sin_cache_fp32) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (kv_norm_w_bf16_opt != nullptr) {
        window_kv_norm_rope_fp8_insert_kernel<true><<<n_ctx, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(kv_in_bf16),
            kv_row_stride_elems,
            static_cast<const __nv_bfloat16*>(kv_norm_w_bf16_opt),
            static_cast<uint8_t*>(swa_cache_u8),
            static_cast<const int64_t*>(slot_mapping_i64),
            static_cast<const int64_t*>(positions_i64),
            static_cast<const float*>(cos_sin_cache_fp32),
            block_size,
            num_blocks,
            block_stride_bytes,
            max_cos_pos,
            eps);
    } else {
        window_kv_norm_rope_fp8_insert_kernel<false><<<n_ctx, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(kv_in_bf16),
            kv_row_stride_elems,
            nullptr,
            static_cast<uint8_t*>(swa_cache_u8),
            static_cast<const int64_t*>(slot_mapping_i64),
            static_cast<const int64_t*>(positions_i64),
            static_cast<const float*>(cos_sin_cache_fp32),
            block_size,
            num_blocks,
            block_stride_bytes,
            max_cos_pos,
            eps);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace hdlab_window_kv_sm80
#endif

// SPDX-License-Identifier: Apache-2.0
// HDLAB v10.1 (OPT-2): Fused SM80 TP-local greedy argmax + 16B packet pack + post-AllGather reduce.
// Compiled WITHOUT --use_fast_math (strict IEEE-754 NaN/Inf/tie semantics, 0 B register spill).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>

namespace hdlab_argmax_sm80 {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float sanitize_logit(float x) {
    return isnan(x) ? -INFINITY : x;
}

__device__ __forceinline__ void update_best(
    float& best_val, int& best_idx, float val, int idx) {
    if (val > best_val || (val == best_val && idx < best_idx)) {
        best_val = val;
        best_idx = idx;
    }
}

template <int DTYPE>
__device__ __forceinline__ void scan_row(
    const void* __restrict__ row_ptr,
    int valid,
    int tid,
    float& best_val,
    int& best_idx) {
    if constexpr (DTYPE == 0) {
        // float32
        const float* p = static_cast<const float*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 2) : 0;
        if (vec_n > 0) {
            const float4* pv = reinterpret_cast<const float4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                float4 x = pv[v];
                int base = v << 2;
                update_best(best_val, best_idx, sanitize_logit(x.x), base);
                update_best(best_val, best_idx, sanitize_logit(x.y), base + 1);
                update_best(best_val, best_idx, sanitize_logit(x.z), base + 2);
                update_best(best_val, best_idx, sanitize_logit(x.w), base + 3);
            }
        }
        for (int i = (vec_n << 2) + tid; i < valid; i += kThreads) {
            update_best(best_val, best_idx, sanitize_logit(p[i]), i);
        }
    } else if constexpr (DTYPE == 1) {
        // bfloat16
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 3) : 0;
        if (vec_n > 0) {
            const uint4* pv = reinterpret_cast<const uint4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                uint4 raw = pv[v];
                int base = v << 3;
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.x & 0xFFFFu))), base);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.x >> 16))), base + 1);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.y & 0xFFFFu))), base + 2);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.y >> 16))), base + 3);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.z & 0xFFFFu))), base + 4);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.z >> 16))), base + 5);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.w & 0xFFFFu))), base + 6);
                update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.w >> 16))), base + 7);
            }
        }
        for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
            update_best(best_val, best_idx, sanitize_logit(__bfloat162float(p[i])), i);
        }
    } else {
        // float16
        const __half* p = static_cast<const __half*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 3) : 0;
        if (vec_n > 0) {
            const uint4* pv = reinterpret_cast<const uint4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                uint4 raw = pv[v];
                int base = v << 3;
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.x & 0xFFFFu))), base);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.x >> 16))), base + 1);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.y & 0xFFFFu))), base + 2);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.y >> 16))), base + 3);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.z & 0xFFFFu))), base + 4);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.z >> 16))), base + 5);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.w & 0xFFFFu))), base + 6);
                update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.w >> 16))), base + 7);
            }
        }
        for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
            update_best(best_val, best_idx, sanitize_logit(__half2float(p[i])), i);
        }
    }
}

template <int DTYPE>
__global__ __launch_bounds__(kThreads) void tp_local_argmax_pack_kernel(
    const void* __restrict__ logits,
    float* __restrict__ pkt_out,
    int valid,
    int64_t row_stride_bytes,
    int vocab_start) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_val = -INFINITY;
    int best_idx = INT_MAX;

    if (valid > 0) {
        const uint8_t* row_ptr = static_cast<const uint8_t*>(logits) + int64_t(row) * row_stride_bytes;
        scan_row<DTYPE>(row_ptr, valid, tid, best_val, best_idx);
    }

    // Warp reduction: exact max with smallest-index tie breaking
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
        int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
        update_best(best_val, best_idx, ov, oi);
    }

    __shared__ float smem_val[kWarps];
    __shared__ int smem_idx[kWarps];
    if (lane == 0) {
        smem_val[warp] = best_val;
        smem_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kWarps) ? smem_val[lane] : -INFINITY;
        int wi = (lane < kWarps) ? smem_idx[lane] : INT_MAX;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, offset);
            int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            update_best(wv, wi, ov, oi);
        }
        if (lane == 0) {
            int local_id = (wi == INT_MAX) ? 0 : wi;
            int global_id = vocab_start + local_id;
            float4 pkt = make_float4(wv, __int_as_float(global_id), 0.0f, 0.0f);
            reinterpret_cast<float4*>(pkt_out)[row] = pkt;
        }
    }
}

__global__ __launch_bounds__(128) void tp_ag_reduce_argmax_kernel(
    const float* __restrict__ gathered,
    int64_t* __restrict__ out_ids,
    int M,
    int tp) {
    const int m = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (m >= M) return;
    const float* base = gathered + int64_t(m) * tp * 4;
    float best_v = base[0];
    int best_id = __float_as_int(base[1]);
    for (int r = 1; r < tp; ++r) {
        float v = base[r * 4];
        if (v > best_v) {
            best_v = v;
            best_id = __float_as_int(base[r * 4 + 1]);
        }
    }
    out_ids[m] = int64_t(best_id);
}

// ===========================================================================
// HDLAB v10.2 helpers: exact Triton-compatible Philox-4x32-10, Gumbel, online LSE
// ===========================================================================
__device__ __forceinline__ int64_t load_idx(const void* ptr, int idx, int is_i64) {
    return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                  : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ int64_t load_draft_tok(const void* ptr, int idx, int is_i32) {
    return is_i32 ? static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx])
                  : static_cast<const int64_t*>(ptr)[idx];
}

__device__ __forceinline__ float load_elem_dyn(const void* row_ptr, int col, int dtype_code) {
    if (dtype_code == 0) {
        return static_cast<const float*>(row_ptr)[col];
    } else if (dtype_code == 1) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(row_ptr)[col]);
    } else {
        return __half2float(static_cast<const __half*>(row_ptr)[col]);
    }
}


__device__ __forceinline__ uint32_t philox4x32_10_first(uint64_t seed, uint64_t offset) {
    uint32_t c0 = static_cast<uint32_t>(offset);
    uint32_t c1 = static_cast<uint32_t>(offset >> 32);
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t A = 0xD2511F53u;
    constexpr uint32_t B = 0xCD9E8D57u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t oc0 = c0;
        uint32_t oc2 = c2;
        c0 = __umulhi(B, oc2) ^ c1 ^ k0;
        c2 = __umulhi(A, oc0) ^ c3 ^ k1;
        c1 = B * oc2;
        c3 = A * oc0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

__device__ __forceinline__ float philox_u32_to_uniform_f32(uint32_t raw) {
    // Two's complement: ~raw == -int32(raw) - 1 for all negative int32 values including INT32_MIN.
    uint32_t x = (raw & 0x80000000u) ? (~raw) : raw;
    return fmaxf(static_cast<float>(x) * 4.6566127342e-10f, 4.6566127342e-10f);
}

__device__ __forceinline__ float gumbel_noise_f32(uint64_t gumbel_seed_u64, uint32_t global_tok_id) {
    float u = philox_u32_to_uniform_f32(
        philox4x32_10_first(gumbel_seed_u64, static_cast<uint64_t>(global_tok_id)));
    return -logf(-log1pf(-u));
}

__device__ __forceinline__ uint64_t make_gumbel_seed(int64_t seed_i64, int64_t pos_i64, int is_drafting) {
    int64_t off = pos_i64 + (is_drafting ? (1LL << 30) : 0LL);
    int32_t gs_i32 = static_cast<int32_t>(
        philox4x32_10_first(static_cast<uint64_t>(seed_i64), static_cast<uint64_t>(off)));
    return static_cast<uint64_t>(static_cast<int64_t>(gs_i32));
}

__device__ __forceinline__ void online_lse_add(float& mx, float& se, float x) {
    if (x == -INFINITY) return;
    if (mx == -INFINITY) {
        mx = x;
        se = 1.0f;
    } else if (isinf(mx) && mx > 0.0f) {
        se = 1.0f;
    } else if (x > mx) {
        se = se * expf(mx - x) + 1.0f;
        mx = x;
    } else {
        se += expf(x - mx);
    }
}

__device__ __forceinline__ void online_lse_merge(float& mx, float& se, float omx, float ose) {
    if (omx == -INFINITY) return;
    if (mx == -INFINITY) {
        mx = omx;
        se = ose;
    } else if (isinf(mx) && mx > 0.0f) {
        se = 1.0f;
    } else if (isinf(omx) && omx > 0.0f) {
        mx = omx;
        se = 1.0f;
    } else if (omx > mx) {
        se = se * expf(mx - omx) + ose;
        mx = omx;
    } else {
        se += ose * expf(omx - mx);
    }
}

__device__ __forceinline__ float cta_reduce_lse(float mx, float se, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float omx = __shfl_xor_sync(0xffffffffu, mx, offset);
        float ose = __shfl_xor_sync(0xffffffffu, se, offset);
        online_lse_merge(mx, se, omx, ose);
    }
    __shared__ float smem_mx[kWarps];
    __shared__ float smem_se[kWarps];
    if (lane == 0) {
        smem_mx[warp] = mx;
        smem_se[warp] = se;
    }
    __syncthreads();
    float out_lse = -INFINITY;
    if (warp == 0) {
        float wmx = (lane < kWarps) ? smem_mx[lane] : -INFINITY;
        float wse = (lane < kWarps) ? smem_se[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float omx = __shfl_xor_sync(0xffffffffu, wmx, offset);
            float ose = __shfl_xor_sync(0xffffffffu, wse, offset);
            online_lse_merge(wmx, wse, omx, ose);
        }
        if (lane == 0) {
            out_lse = (wmx == -INFINITY) ? -INFINITY : (isinf(wmx) ? wmx : (wmx + logf(wse)));
        }
    }
    __syncthreads();
    return out_lse;
}

template <int DTYPE>
__device__ __forceinline__ void scan_lse_row(
    const void* __restrict__ row_ptr,
    int valid,
    int tid,
    float temp,
    float& mx,
    float& se) {
    if constexpr (DTYPE == 0) {
        const float* p = static_cast<const float*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 2) : 0;
        if (vec_n > 0) {
            const float4* pv = reinterpret_cast<const float4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                float4 x = pv[v];
                float a0 = sanitize_logit(x.x);
                if (a0 != -INFINITY) online_lse_add(mx, se, a0 / temp);
                float a1 = sanitize_logit(x.y);
                if (a1 != -INFINITY) online_lse_add(mx, se, a1 / temp);
                float a2 = sanitize_logit(x.z);
                if (a2 != -INFINITY) online_lse_add(mx, se, a2 / temp);
                float a3 = sanitize_logit(x.w);
                if (a3 != -INFINITY) online_lse_add(mx, se, a3 / temp);
            }
        }
        for (int i = (vec_n << 2) + tid; i < valid; i += kThreads) {
            float a = sanitize_logit(p[i]);
            if (a != -INFINITY) online_lse_add(mx, se, a / temp);
        }
    } else if constexpr (DTYPE == 1) {
        const __nv_bfloat16* p = static_cast<const __nv_bfloat16*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 3) : 0;
        if (vec_n > 0) {
            const uint4* pv = reinterpret_cast<const uint4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                uint4 raw = pv[v];
                #pragma unroll 1
                for (int k = 0; k < 4; ++k) {
                    uint32_t w = (k == 0) ? raw.x : ((k == 1) ? raw.y : ((k == 2) ? raw.z : raw.w));
                    float a0 = sanitize_logit(__bfloat162float(__ushort_as_bfloat16(w & 0xFFFFu)));
                    if (a0 != -INFINITY) online_lse_add(mx, se, a0 / temp);
                    float a1 = sanitize_logit(__bfloat162float(__ushort_as_bfloat16(w >> 16)));
                    if (a1 != -INFINITY) online_lse_add(mx, se, a1 / temp);
                }
            }
        }
        for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
            float a = sanitize_logit(__bfloat162float(p[i]));
            if (a != -INFINITY) online_lse_add(mx, se, a / temp);
        }
    } else {
        const __half* p = static_cast<const __half*>(row_ptr);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
        const int vec_n = aligned16 ? (valid >> 3) : 0;
        if (vec_n > 0) {
            const uint4* pv = reinterpret_cast<const uint4*>(p);
            for (int v = tid; v < vec_n; v += kThreads) {
                uint4 raw = pv[v];
                #pragma unroll 1
                for (int k = 0; k < 4; ++k) {
                    uint32_t w = (k == 0) ? raw.x : ((k == 1) ? raw.y : ((k == 2) ? raw.z : raw.w));
                    float a0 = sanitize_logit(__half2float(__ushort_as_half(w & 0xFFFFu)));
                    if (a0 != -INFINITY) online_lse_add(mx, se, a0 / temp);
                    float a1 = sanitize_logit(__half2float(__ushort_as_half(w >> 16)));
                    if (a1 != -INFINITY) online_lse_add(mx, se, a1 / temp);
                }
            }
        }
        for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
            float a = sanitize_logit(__half2float(p[i]));
            if (a != -INFINITY) online_lse_add(mx, se, a / temp);
        }
    }
}

__device__ __forceinline__ int64_t reduce_ag_row_greedy(
    const float* __restrict__ gathered, int row, int tp) {
    const float* base = gathered + int64_t(row) * tp * 4;
    float best_v = base[0];
    int best_id = __float_as_int(base[1]);
    for (int rk = 1; rk < tp; ++rk) {
        float v = base[rk * 4];
        if (v > best_v) {
            best_v = v;
            best_id = __float_as_int(base[rk * 4 + 1]);
        }
    }
    return int64_t(best_id);
}

// ===========================================================================
// (A) [OPT-R2-2] Fused post-AG reduce + greedy verify
// ===========================================================================
__global__ __launch_bounds__(128) void tp_ag_reduce_and_greedy_verify_kernel(
    const float* __restrict__ gathered,
    const void* __restrict__ draft_sampled,
    int draft_is_i32,
    const int32_t* __restrict__ cu_num_logits,
    int64_t* __restrict__ sampled_out,
    int32_t* __restrict__ num_sampled_out,
    int num_reqs,
    int tp,
    int width) {
    const int r = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (r >= num_reqs) return;

    int64_t* out_row = sampled_out + int64_t(r) * width;
    for (int k = 0; k < width; ++k) {
        out_row[k] = -1LL;
    }

    const int start_idx = cu_num_logits[r];
    const int end_idx = cu_num_logits[r + 1];
    if (end_idx <= start_idx) {
        num_sampled_out[r] = 0;
        return;
    }

    const int num_draft = end_idx - start_idx - 1;
    int accepted = 0;
    bool verifying = true;
    const int limit = (num_draft < width) ? num_draft : width;
    for (int i = 0; i < limit; ++i) {
        const int64_t t_tok = reduce_ag_row_greedy(gathered, start_idx + i, tp);
        const int64_t d_tok = load_draft_tok(draft_sampled, start_idx + i + 1, draft_is_i32);
        out_row[i] = t_tok;
        if (d_tok >= 0 && t_tok == d_tok) {
            ++accepted;
        } else {
            verifying = false;
            break;
        }
    }
    if (verifying && num_draft >= 0 && num_draft < width) {
        out_row[num_draft] = reduce_ag_row_greedy(gathered, start_idx + num_draft, tp);
    }
    num_sampled_out[r] = accepted + 1;
}

// ===========================================================================
// (B) [R-1] Single-CTA adaptive budget ranker + offsets
// ===========================================================================
__global__ __launch_bounds__(256) void adaptive_budget_and_offsets_kernel(
    const float* __restrict__ conf_probs,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const int32_t* __restrict__ packed_meta,
    int32_t* __restrict__ out_capacities,
    int32_t* __restrict__ out_cu_num_logits,
    int32_t* __restrict__ out_query_start_loc,
    int num_reqs,
    int max_num_reqs,
    int num_steps,
    int draft_budget,
    int num_bonus_tokens,
    int num_tokens_total) {
    __shared__ float s_surv[256];
    __shared__ uint8_t s_admit[256];
    const int tid = threadIdx.x;
    const int total_slots = num_reqs * num_steps;

    float my_val = -INFINITY;
    if (tid < total_slots) {
        const int r = tid / num_steps;
        const int s = tid - r * num_steps;
        const int cap = packed_meta[r];
        if (s < cap && draft_budget > 0) {
            const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
            if (st >= 0) {
                float prod = 1.0f;
                const float* row = conf_probs + st * int64_t(num_steps);
                for (int k = 0; k <= s; ++k) {
                    prod *= row[k];
                }
                my_val = isnan(prod) ? INFINITY : prod;
            }
        }
    }
    s_surv[tid] = my_val;
    __syncthreads();

    if (tid < total_slots) {
        if (draft_budget > 0 && my_val > -INFINITY) {
            int rank = 0;
            for (int j = 0; j < total_slots; ++j) {
                const float vj = s_surv[j];
                if (vj > my_val || (vj == my_val && j < tid)) {
                    ++rank;
                }
            }
            s_admit[tid] = (rank < draft_budget) ? 1u : 0u;
        } else {
            s_admit[tid] = 0u;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t cu_log = 0;
        int32_t q_loc = 0;
        out_cu_num_logits[0] = 0;
        out_query_start_loc[0] = 0;
        for (int r = 0; r < num_reqs; ++r) {
            int adm = 0;
            const int base = r * num_steps;
            for (int s = 0; s < num_steps; ++s) {
                adm += static_cast<int>(s_admit[base + s]);
            }
            const int non_draft = packed_meta[num_reqs + r];
            out_capacities[r] = adm;
            cu_log += adm + num_bonus_tokens;
            q_loc += adm + non_draft;
            out_cu_num_logits[r + 1] = cu_log;
            out_query_start_loc[r + 1] = q_loc;
        }
    }
    __syncthreads();

    const int32_t tail_val = num_tokens_total;
    for (int i = num_reqs + 1 + tid; i <= max_num_reqs; i += 256) {
        out_query_start_loc[i] = tail_val;
    }
}

// ===========================================================================
// (C.1) [R-2](a) TP-Local Gumbel Argmax + optional raw logits cache copy
// ===========================================================================
__device__ __forceinline__ float score_gumbel_elem(
    float x,
    int local_col,
    bool use_gumbel,
    float temp,
    int apply_temperature,
    uint64_t gumbel_seed_u64,
    int vocab_start) {
    const float sx = sanitize_logit(x);
    if (!use_gumbel) return sx;
    if (sx == -INFINITY) return -INFINITY;
    const float v = apply_temperature ? (sx / temp) : sx;
    return v + gumbel_noise_f32(gumbel_seed_u64, static_cast<uint32_t>(vocab_start + local_col));
}

template <int DTYPE>
__global__ __launch_bounds__(kThreads) void tp_local_gumbel_argmax_pack_kernel(
    const void* __restrict__ logits,
    float* __restrict__ pkt_out,
    void* __restrict__ logits_cache_opt,
    int64_t cache_stride0_elems,
    int64_t cache_stride1_elems,
    int cache_col,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const float* __restrict__ temp,
    const int64_t* __restrict__ seeds,
    const int64_t* __restrict__ pos,
    int valid,
    int64_t row_stride_bytes,
    int vocab_start,
    int is_drafting,
    int apply_temperature) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t st = load_idx(idx_mapping, row, idx_is_i64);
    const float t = (st >= 0) ? temp[st] : 0.0f;
    const bool use_gumbel = (t > 0.0f);
    uint64_t gumbel_seed_u64 = 0ULL;
    if (use_gumbel) {
        const int64_t seed_i64 = seeds[st];
        const int64_t pos_i64 = pos[row];
        gumbel_seed_u64 = make_gumbel_seed(seed_i64, pos_i64, is_drafting);
    }

    float best_val = -INFINITY;
    int best_idx = INT_MAX;

    if (valid > 0) {
        const uint8_t* row_ptr = static_cast<const uint8_t*>(logits) + int64_t(row) * row_stride_bytes;
        uint8_t* cache_ptr = nullptr;
        if (logits_cache_opt != nullptr && st >= 0) {
            const int64_t elem_b = (DTYPE == 0) ? 4LL : 2LL;
            cache_ptr = static_cast<uint8_t*>(logits_cache_opt) +
                (st * cache_stride0_elems + int64_t(cache_col) * cache_stride1_elems) * elem_b;
        }

        if constexpr (DTYPE == 0) {
            const float* p = reinterpret_cast<const float*>(row_ptr);
            float* cp = reinterpret_cast<float*>(cache_ptr);
            const bool p_aligned = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
            const bool cp_aligned = (cp != nullptr) && ((reinterpret_cast<uintptr_t>(cp) & 15) == 0);
            const int vec_n = p_aligned ? (valid >> 2) : 0;
            if (vec_n > 0) {
                const float4* pv = reinterpret_cast<const float4*>(p);
                float4* cpv = cp_aligned ? reinterpret_cast<float4*>(cp) : nullptr;
                for (int v = tid; v < vec_n; v += kThreads) {
                    float4 x = pv[v];
                    int base = v << 2;
                    if (cpv != nullptr) {
                        cpv[v] = x;
                    } else if (cp != nullptr) {
                        cp[base] = x.x;
                        cp[base + 1] = x.y;
                        cp[base + 2] = x.z;
                        cp[base + 3] = x.w;
                    }
                    if (!use_gumbel) {
                        update_best(best_val, best_idx, sanitize_logit(x.x), base);
                        update_best(best_val, best_idx, sanitize_logit(x.y), base + 1);
                        update_best(best_val, best_idx, sanitize_logit(x.z), base + 2);
                        update_best(best_val, best_idx, sanitize_logit(x.w), base + 3);
                    } else {
                        #pragma unroll 1
                        for (int k = 0; k < 4; ++k) {
                            float xv = (k == 0) ? x.x : ((k == 1) ? x.y : ((k == 2) ? x.z : x.w));
                            float sv = score_gumbel_elem(
                                xv, base + k, true, t, apply_temperature, gumbel_seed_u64, vocab_start);
                            update_best(best_val, best_idx, sv, base + k);
                        }
                    }
                }
            }
            for (int i = (vec_n << 2) + tid; i < valid; i += kThreads) {
                float xv = p[i];
                if (cp != nullptr) cp[i] = xv;
                float sv = score_gumbel_elem(
                    xv, i, use_gumbel, t, apply_temperature, gumbel_seed_u64, vocab_start);
                update_best(best_val, best_idx, sv, i);
            }
        } else if constexpr (DTYPE == 1) {
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(row_ptr);
            __nv_bfloat16* cp = reinterpret_cast<__nv_bfloat16*>(cache_ptr);
            const bool p_aligned = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
            const bool cp_aligned = (cp != nullptr) && ((reinterpret_cast<uintptr_t>(cp) & 15) == 0);
            const int vec_n = p_aligned ? (valid >> 3) : 0;
            if (vec_n > 0) {
                const uint4* pv = reinterpret_cast<const uint4*>(p);
                uint4* cpv = cp_aligned ? reinterpret_cast<uint4*>(cp) : nullptr;
                for (int v = tid; v < vec_n; v += kThreads) {
                    uint4 raw = pv[v];
                    int base = v << 3;
                    if (cpv != nullptr) {
                        cpv[v] = raw;
                    } else if (cp != nullptr) {
                        cp[base + 0] = __ushort_as_bfloat16(raw.x & 0xFFFFu);
                        cp[base + 1] = __ushort_as_bfloat16(raw.x >> 16);
                        cp[base + 2] = __ushort_as_bfloat16(raw.y & 0xFFFFu);
                        cp[base + 3] = __ushort_as_bfloat16(raw.y >> 16);
                        cp[base + 4] = __ushort_as_bfloat16(raw.z & 0xFFFFu);
                        cp[base + 5] = __ushort_as_bfloat16(raw.z >> 16);
                        cp[base + 6] = __ushort_as_bfloat16(raw.w & 0xFFFFu);
                        cp[base + 7] = __ushort_as_bfloat16(raw.w >> 16);
                    }
                    if (!use_gumbel) {
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.x & 0xFFFFu))), base);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.x >> 16))), base + 1);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.y & 0xFFFFu))), base + 2);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.y >> 16))), base + 3);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.z & 0xFFFFu))), base + 4);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.z >> 16))), base + 5);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.w & 0xFFFFu))), base + 6);
                        update_best(best_val, best_idx, sanitize_logit(__bfloat162float(__ushort_as_bfloat16(raw.w >> 16))), base + 7);
                    } else {
                        #pragma unroll 1
                        for (int k = 0; k < 4; ++k) {
                            uint32_t w = (k == 0) ? raw.x : ((k == 1) ? raw.y : ((k == 2) ? raw.z : raw.w));
                            float x0 = __bfloat162float(__ushort_as_bfloat16(w & 0xFFFFu));
                            float x1 = __bfloat162float(__ushort_as_bfloat16(w >> 16));
                            update_best(best_val, best_idx,
                                score_gumbel_elem(x0, base + 2 * k, true, t, apply_temperature, gumbel_seed_u64, vocab_start),
                                base + 2 * k);
                            update_best(best_val, best_idx,
                                score_gumbel_elem(x1, base + 2 * k + 1, true, t, apply_temperature, gumbel_seed_u64, vocab_start),
                                base + 2 * k + 1);
                        }
                    }
                }
            }
            for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
                __nv_bfloat16 b = p[i];
                if (cp != nullptr) cp[i] = b;
                float sv = score_gumbel_elem(
                    __bfloat162float(b), i, use_gumbel, t, apply_temperature, gumbel_seed_u64, vocab_start);
                update_best(best_val, best_idx, sv, i);
            }
        } else {
            const __half* p = reinterpret_cast<const __half*>(row_ptr);
            __half* cp = reinterpret_cast<__half*>(cache_ptr);
            const bool p_aligned = (reinterpret_cast<uintptr_t>(p) & 15) == 0;
            const bool cp_aligned = (cp != nullptr) && ((reinterpret_cast<uintptr_t>(cp) & 15) == 0);
            const int vec_n = p_aligned ? (valid >> 3) : 0;
            if (vec_n > 0) {
                const uint4* pv = reinterpret_cast<const uint4*>(p);
                uint4* cpv = cp_aligned ? reinterpret_cast<uint4*>(cp) : nullptr;
                for (int v = tid; v < vec_n; v += kThreads) {
                    uint4 raw = pv[v];
                    int base = v << 3;
                    if (cpv != nullptr) {
                        cpv[v] = raw;
                    } else if (cp != nullptr) {
                        cp[base + 0] = __ushort_as_half(raw.x & 0xFFFFu);
                        cp[base + 1] = __ushort_as_half(raw.x >> 16);
                        cp[base + 2] = __ushort_as_half(raw.y & 0xFFFFu);
                        cp[base + 3] = __ushort_as_half(raw.y >> 16);
                        cp[base + 4] = __ushort_as_half(raw.z & 0xFFFFu);
                        cp[base + 5] = __ushort_as_half(raw.z >> 16);
                        cp[base + 6] = __ushort_as_half(raw.w & 0xFFFFu);
                        cp[base + 7] = __ushort_as_half(raw.w >> 16);
                    }
                    if (!use_gumbel) {
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.x & 0xFFFFu))), base);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.x >> 16))), base + 1);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.y & 0xFFFFu))), base + 2);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.y >> 16))), base + 3);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.z & 0xFFFFu))), base + 4);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.z >> 16))), base + 5);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.w & 0xFFFFu))), base + 6);
                        update_best(best_val, best_idx, sanitize_logit(__half2float(__ushort_as_half(raw.w >> 16))), base + 7);
                    } else {
                        #pragma unroll 1
                        for (int k = 0; k < 4; ++k) {
                            uint32_t w = (k == 0) ? raw.x : ((k == 1) ? raw.y : ((k == 2) ? raw.z : raw.w));
                            float x0 = __half2float(__ushort_as_half(w & 0xFFFFu));
                            float x1 = __half2float(__ushort_as_half(w >> 16));
                            update_best(best_val, best_idx,
                                score_gumbel_elem(x0, base + 2 * k, true, t, apply_temperature, gumbel_seed_u64, vocab_start),
                                base + 2 * k);
                            update_best(best_val, best_idx,
                                score_gumbel_elem(x1, base + 2 * k + 1, true, t, apply_temperature, gumbel_seed_u64, vocab_start),
                                base + 2 * k + 1);
                        }
                    }
                }
            }
            for (int i = (vec_n << 3) + tid; i < valid; i += kThreads) {
                __half h = p[i];
                if (cp != nullptr) cp[i] = h;
                float sv = score_gumbel_elem(
                    __half2float(h), i, use_gumbel, t, apply_temperature, gumbel_seed_u64, vocab_start);
                update_best(best_val, best_idx, sv, i);
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
        int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
        update_best(best_val, best_idx, ov, oi);
    }

    __shared__ float smem_val[kWarps];
    __shared__ int smem_idx[kWarps];
    if (lane == 0) {
        smem_val[warp] = best_val;
        smem_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kWarps) ? smem_val[lane] : -INFINITY;
        int wi = (lane < kWarps) ? smem_idx[lane] : INT_MAX;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, offset);
            int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
            update_best(wv, wi, ov, oi);
        }
        if (lane == 0) {
            int local_id = (wi == INT_MAX) ? 0 : wi;
            int global_id = vocab_start + local_id;
            reinterpret_cast<float4*>(pkt_out)[row] = make_float4(
                wv, __int_as_float(global_id), 0.0f, 0.0f);
        }
    }
}

// ===========================================================================
// (C.2) [R-2](a) TP-Sharded Leviathan Rejection Verify Pack (16B/row)
// ===========================================================================
template <int T_DTYPE>
__global__ __launch_bounds__(kThreads) void tp_prob_verify_pack_kernel(
    const void* __restrict__ target_logits,
    int64_t t_row_stride_bytes,
    const void* __restrict__ draft_logits,
    int64_t d_stride0_bytes,
    int64_t d_stride1_bytes,
    int d_dtype_code,
    const void* __restrict__ draft_sampled,
    int draft_is_i32,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const float* __restrict__ temp,
    const uint8_t* __restrict__ suffix_override_u8_opt,
    float* __restrict__ pkt_out,
    int num_reqs,
    int valid,
    int vocab_start) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (num_reqs <= 0 || m >= cu_num_logits[num_reqs]) {
        if (tid == 0) {
            reinterpret_cast<float4*>(pkt_out)[m] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        }
        return;
    }

    // Binary search largest r in [0, num_reqs) such that cu_num_logits[r] <= m.
    int lo = 0;
    int hi = num_reqs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_num_logits[mid] <= m) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const int r = lo;
    const int start_r = cu_num_logits[r];
    const int end_r = cu_num_logits[r + 1];
    const int num_draft = end_r - start_r - 1;
    const int step_i = m - start_r;

    const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
    const float t = (st >= 0) ? temp[st] : 0.0f;
    const uint8_t* target_row = static_cast<const uint8_t*>(target_logits) + int64_t(m) * t_row_stride_bytes;

    if (!(t > 0.0f)) {
        float best_val = -INFINITY;
        int best_idx = INT_MAX;
        if (valid > 0) {
            scan_row<T_DTYPE>(target_row, valid, tid, best_val, best_idx);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);
            int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
            update_best(best_val, best_idx, ov, oi);
        }
        __shared__ float smem_val[kWarps];
        __shared__ int smem_idx[kWarps];
        if (lane == 0) {
            smem_val[warp] = best_val;
            smem_idx[warp] = best_idx;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < kWarps) ? smem_val[lane] : -INFINITY;
            int wi = (lane < kWarps) ? smem_idx[lane] : INT_MAX;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, offset);
                int oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                update_best(wv, wi, ov, oi);
            }
            if (lane == 0) {
                int local_id = (wi == INT_MAX) ? 0 : wi;
                reinterpret_cast<float4*>(pkt_out)[m] = make_float4(
                    wv, __int_as_float(vocab_start + local_id), 0.0f, 0.0f);
            }
        }
        return;
    }

    const bool has_draft = (step_i < num_draft);
    const int64_t d_tok = (has_draft && draft_sampled != nullptr)
        ? load_draft_tok(draft_sampled, m + 1, draft_is_i32)
        : -1LL;
    const bool is_suffix = (suffix_override_u8_opt != nullptr && st >= 0 && suffix_override_u8_opt[st] != 0u);
    const bool use_q = has_draft && (d_tok >= 0) && !is_suffix && (draft_logits != nullptr) && (st >= 0);

    float mx_p = -INFINITY;
    float se_p = 0.0f;
    if (valid > 0) {
        scan_lse_row<T_DTYPE>(target_row, valid, tid, t, mx_p, se_p);
    }
    const float local_lse_p = cta_reduce_lse(mx_p, se_p, tid);

    float local_lse_q = -INFINITY;
    const uint8_t* draft_row = nullptr;
    if (use_q) {
        draft_row = static_cast<const uint8_t*>(draft_logits) +
            st * d_stride0_bytes + int64_t(step_i) * d_stride1_bytes;
        float mx_q = -INFINITY;
        float se_q = 0.0f;
        if (valid > 0) {
            if (d_dtype_code == 0) {
                scan_lse_row<0>(draft_row, valid, tid, t, mx_q, se_q);
            } else if (d_dtype_code == 1) {
                scan_lse_row<1>(draft_row, valid, tid, t, mx_q, se_q);
            } else {
                scan_lse_row<2>(draft_row, valid, tid, t, mx_q, se_q);
            }
        }
        local_lse_q = cta_reduce_lse(mx_q, se_q, tid);
    }

    if (tid == 0) {
        float zp_at_d = -INFINITY;
        float zq_at_d = -INFINITY;
        if (has_draft && d_tok >= int64_t(vocab_start) && d_tok < int64_t(vocab_start + valid)) {
            const int c = static_cast<int>(d_tok - int64_t(vocab_start));
            const float zp_raw = sanitize_logit(load_elem_dyn(target_row, c, T_DTYPE));
            zp_at_d = (zp_raw == -INFINITY) ? -INFINITY : (zp_raw / t);
            if (is_suffix || !use_q) {
                zq_at_d = 0.0f;
            } else {
                const float zq_raw = sanitize_logit(load_elem_dyn(draft_row, c, d_dtype_code));
                zq_at_d = (zq_raw == -INFINITY) ? -INFINITY : (zq_raw / t);
            }
        }
        reinterpret_cast<float4*>(pkt_out)[m] = make_float4(local_lse_p, local_lse_q, zp_at_d, zq_at_d);
    }
}

// ===========================================================================
// (C.3) [R-2](a) TP-Sharded Leviathan Rejection Decision (post-AG)
// ===========================================================================
__device__ __forceinline__ float reduce_ag_lse(
    const float* __restrict__ gathered_pkt, int row, int tp, int col) {
    const float* base = gathered_pkt + int64_t(row) * tp * 4;
    float mx = -INFINITY;
    for (int rk = 0; rk < tp; ++rk) {
        float v = base[rk * 4 + col];
        if (v > mx) mx = v;
    }
    if (mx == -INFINITY) return -INFINITY;
    if (isinf(mx)) return mx;
    float sum_e = 0.0f;
    for (int rk = 0; rk < tp; ++rk) {
        float v = base[rk * 4 + col];
        if (v > -INFINITY) {
            sum_e += expf(v - mx);
        }
    }
    return mx + logf(sum_e);
}

__device__ __forceinline__ float reduce_ag_owner_val(
    const float* __restrict__ gathered_pkt, int row, int tp, int col) {
    const float* base = gathered_pkt + int64_t(row) * tp * 4;
    float mx = -INFINITY;
    for (int rk = 0; rk < tp; ++rk) {
        float v = base[rk * 4 + col];
        if (v > mx) mx = v;
    }
    return mx;
}

__global__ __launch_bounds__(128) void tp_prob_verify_decide_kernel(
    const float* __restrict__ gathered_pkt,
    const void* __restrict__ draft_sampled,
    int draft_is_i32,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const float* __restrict__ temp,
    const int64_t* __restrict__ seeds,
    const int64_t* __restrict__ pos,
    const uint8_t* __restrict__ suffix_override_u8_opt,
    int64_t* __restrict__ sampled_out,
    int32_t* __restrict__ num_sampled_out,
    int32_t* __restrict__ rejected_step_out,
    float* __restrict__ target_lse_out,
    float* __restrict__ draft_lse_out,
    int num_reqs,
    int tp,
    int width) {
    const int r = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (r >= num_reqs) return;

    int64_t* out_row = sampled_out + int64_t(r) * width;
    for (int k = 0; k < width; ++k) {
        out_row[k] = -1LL;
    }

    const int start_r = cu_num_logits[r];
    const int end_r = cu_num_logits[r + 1];
    if (end_r <= start_r) {
        num_sampled_out[r] = 0;
        rejected_step_out[r] = -1;
        target_lse_out[r] = 0.0f;
        draft_lse_out[r] = 0.0f;
        return;
    }

    const int num_draft = end_r - start_r - 1;
    const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
    const float t = (st >= 0) ? temp[st] : 0.0f;

    if (!(t > 0.0f)) {
        int accepted = 0;
        bool verifying = true;
        const int limit = (num_draft < width) ? num_draft : width;
        for (int i = 0; i < limit; ++i) {
            const int64_t t_tok = reduce_ag_row_greedy(gathered_pkt, start_r + i, tp);
            const int64_t d_tok = (draft_sampled != nullptr)
                ? load_draft_tok(draft_sampled, start_r + i + 1, draft_is_i32)
                : -1LL;
            out_row[i] = t_tok;
            if (d_tok >= 0 && t_tok == d_tok) {
                ++accepted;
            } else {
                verifying = false;
                break;
            }
        }
        if (verifying && num_draft >= 0 && num_draft < width) {
            out_row[num_draft] = reduce_ag_row_greedy(gathered_pkt, start_r + num_draft, tp);
        }
        num_sampled_out[r] = accepted + 1;
        rejected_step_out[r] = -1;
        target_lse_out[r] = 0.0f;
        draft_lse_out[r] = 0.0f;
        return;
    }

    const bool is_suffix = (suffix_override_u8_opt != nullptr && st >= 0 && suffix_override_u8_opt[st] != 0u);
    const int64_t seed = (st >= 0) ? seeds[st] : 0LL;

    int accepted = 0;
    float rej_tlse = 0.0f;
    float rej_dlse = 0.0f;

    for (int i = 0; i < num_draft; ++i) {
        const int m = start_r + i;
        const int64_t d_tok = (draft_sampled != nullptr)
            ? load_draft_tok(draft_sampled, m + 1, draft_is_i32)
            : -1LL;
        const float tlse = reduce_ag_lse(gathered_pkt, m, tp, 0);
        if (d_tok < 0) {
            rej_tlse = tlse;
            rej_dlse = 0.0f;
            break;
        }
        const float raw_dlse = is_suffix ? -INFINITY : reduce_ag_lse(gathered_pkt, m, tp, 1);
        const bool one_hot_q = is_suffix || (raw_dlse == -INFINITY);
        const float dlse = one_hot_q ? 0.0f : raw_dlse;
        const float zp = reduce_ag_owner_val(gathered_pkt, m, tp, 2);
        const float zq = one_hot_q ? 0.0f : reduce_ag_owner_val(gathered_pkt, m, tp, 3);
        const float log_p = (zp == -INFINITY || tlse == -INFINITY) ? -INFINITY : (zp - tlse);
        const float log_q = one_hot_q ? 0.0f : ((zq == -INFINITY) ? -INFINITY : (zq - dlse));
        const float u = philox_u32_to_uniform_f32(
            philox4x32_10_first(static_cast<uint64_t>(seed), static_cast<uint64_t>(pos[m])));
        if (log_p > logf(u) + log_q) {
            if (i < width) out_row[i] = d_tok;
            ++accepted;
        } else {
            rej_tlse = tlse;
            rej_dlse = one_hot_q ? -INFINITY : dlse;
            break;
        }
    }

    if (accepted == num_draft) {
        rej_tlse = reduce_ag_lse(gathered_pkt, start_r + num_draft, tp, 0);
        rej_dlse = -INFINITY;
    }

    rejected_step_out[r] = accepted;
    target_lse_out[r] = rej_tlse;
    draft_lse_out[r] = rej_dlse;
    num_sampled_out[r] = accepted + 1;
}

// ===========================================================================
// (C.4) [R-2](a) TP-Sharded Residual/Bonus Resample Pack (1 CTA per request)
// ===========================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__global__ __launch_bounds__(kThreads, 1) void tp_prob_resample_pack_kernel(
#else
__global__ __launch_bounds__(kThreads) void tp_prob_resample_pack_kernel(
#endif
    const void* __restrict__ target_logits,
    int64_t t_row_stride_bytes,
    int t_dtype_code,
    const void* __restrict__ draft_logits,
    int64_t d_stride0_bytes,
    int64_t d_stride1_bytes,
    int d_dtype_code,
    const void* __restrict__ draft_sampled,
    int draft_is_i32,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    const int32_t* __restrict__ rejected_step,
    const float* __restrict__ target_lse,
    const float* __restrict__ draft_lse,
    const float* __restrict__ temp,
    const int64_t* __restrict__ seeds,
    const int64_t* __restrict__ pos,
    const uint8_t* __restrict__ suffix_override_u8_opt,
    float* __restrict__ pkt_out,
    int valid,
    int vocab_start) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int tau = rejected_step[r];
    if (tau < 0) {
        if (tid == 0) {
            reinterpret_cast<float4*>(pkt_out)[r] = make_float4(
                -INFINITY, __int_as_float(vocab_start),
                -INFINITY, __int_as_float(vocab_start));
        }
        return;
    }

    const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
    const float t = (st >= 0) ? temp[st] : 0.0f;
    if (st < 0 || !(t > 0.0f)) {
        if (tid == 0) {
            reinterpret_cast<float4*>(pkt_out)[r] = make_float4(
                -INFINITY, __int_as_float(vocab_start),
                -INFINITY, __int_as_float(vocab_start));
        }
        return;
    }

    const int start_r = cu_num_logits[r];
    const int end_r = cu_num_logits[r + 1];
    const int num_draft = end_r - start_r - 1;
    const int m_star = start_r + tau;
    const int64_t seed = seeds[st];
    const int64_t p_pos = pos[m_star];
    const bool is_bonus = (tau >= num_draft);
    const int64_t d_tok = (!is_bonus && draft_sampled != nullptr)
        ? load_draft_tok(draft_sampled, m_star + 1, draft_is_i32)
        : -1LL;
    const bool is_suffix = (suffix_override_u8_opt != nullptr && suffix_override_u8_opt[st] != 0u);
    const uint64_t gumbel_seed_u64 = make_gumbel_seed(seed, p_pos, /*is_drafting=*/0);

    const float tlse = target_lse[r];
    const float dlse = draft_lse[r];
    const uint8_t* target_row = static_cast<const uint8_t*>(target_logits) + int64_t(m_star) * t_row_stride_bytes;
    const uint8_t* draft_row = (!is_bonus && d_tok >= 0 && !is_suffix && draft_logits != nullptr && dlse > -INFINITY)
        ? (static_cast<const uint8_t*>(draft_logits) + st * d_stride0_bytes + int64_t(tau) * d_stride1_bytes)
        : nullptr;

    float best_res_val = -INFINITY;
    int best_res_idx = INT_MAX;
    float best_tgt_val = -INFINITY;
    int best_tgt_idx = INT_MAX;

    for (int c = tid; c < valid; c += kThreads) {
        const float zp_raw = sanitize_logit(load_elem_dyn(target_row, c, t_dtype_code));
        const float zpt = (zp_raw == -INFINITY) ? -INFINITY : (zp_raw / t);
        if (zpt > -INFINITY) {
            const float g = gumbel_noise_f32(gumbel_seed_u64, static_cast<uint32_t>(vocab_start + c));
            update_best(best_tgt_val, best_tgt_idx, zpt + g, c);
            float s_v;
            if (is_bonus || d_tok < 0) {
                s_v = zpt;
            } else if (draft_row == nullptr) {
                s_v = (int64_t(vocab_start + c) == d_tok) ? -INFINITY : zpt;
            } else {
                const float log_p = zpt - tlse;
                const float zq_raw = sanitize_logit(load_elem_dyn(draft_row, c, d_dtype_code));
                if (zq_raw == -INFINITY) {
                    s_v = log_p;
                } else {
                    const float log_q = (zq_raw / t) - dlse;
                    const float ratio = expf(log_q - log_p);
                    s_v = (ratio < 1.0f) ? (log_p + log1pf(-ratio)) : -INFINITY;
                }
            }
            if (s_v > -INFINITY) {
                update_best(best_res_val, best_res_idx, s_v + g, c);
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov_r = __shfl_xor_sync(0xffffffffu, best_res_val, offset);
        int oi_r = __shfl_xor_sync(0xffffffffu, best_res_idx, offset);
        update_best(best_res_val, best_res_idx, ov_r, oi_r);
        float ov_t = __shfl_xor_sync(0xffffffffu, best_tgt_val, offset);
        int oi_t = __shfl_xor_sync(0xffffffffu, best_tgt_idx, offset);
        update_best(best_tgt_val, best_tgt_idx, ov_t, oi_t);
    }

    __shared__ float smem_res_val[kWarps];
    __shared__ int smem_res_idx[kWarps];
    __shared__ float smem_tgt_val[kWarps];
    __shared__ int smem_tgt_idx[kWarps];
    if (lane == 0) {
        smem_res_val[warp] = best_res_val;
        smem_res_idx[warp] = best_res_idx;
        smem_tgt_val[warp] = best_tgt_val;
        smem_tgt_idx[warp] = best_tgt_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wv_r = (lane < kWarps) ? smem_res_val[lane] : -INFINITY;
        int wi_r = (lane < kWarps) ? smem_res_idx[lane] : INT_MAX;
        float wv_t = (lane < kWarps) ? smem_tgt_val[lane] : -INFINITY;
        int wi_t = (lane < kWarps) ? smem_tgt_idx[lane] : INT_MAX;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov_r = __shfl_xor_sync(0xffffffffu, wv_r, offset);
            int oi_r = __shfl_xor_sync(0xffffffffu, wi_r, offset);
            update_best(wv_r, wi_r, ov_r, oi_r);
            float ov_t = __shfl_xor_sync(0xffffffffu, wv_t, offset);
            int oi_t = __shfl_xor_sync(0xffffffffu, wi_t, offset);
            update_best(wv_t, wi_t, ov_t, oi_t);
        }
        if (lane == 0) {
            int id_res = (wi_r == INT_MAX) ? 0 : wi_r;
            int id_tgt = (wi_t == INT_MAX) ? 0 : wi_t;
            reinterpret_cast<float4*>(pkt_out)[r] = make_float4(
                wv_r, __int_as_float(vocab_start + id_res),
                wv_t, __int_as_float(vocab_start + id_tgt));
        }
    }
}

// ===========================================================================
// (C.5) [R-2](a) Post-AG Resample Insert
// ===========================================================================
__global__ __launch_bounds__(128) void tp_prob_resample_insert_kernel(
    const float* __restrict__ gathered_pkt,
    const int32_t* __restrict__ rejected_step,
    int64_t* __restrict__ sampled_out,
    int num_reqs,
    int tp,
    int width) {
    const int r = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (r >= num_reqs) return;
    const int tau = rejected_step[r];
    if (tau >= 0 && tau < width) {
        const float* base = gathered_pkt + int64_t(r) * tp * 4;
        float best_v_res = base[0];
        int best_id_res = __float_as_int(base[1]);
        for (int rk = 1; rk < tp; ++rk) {
            float v = base[rk * 4];
            if (v > best_v_res) {
                best_v_res = v;
                best_id_res = __float_as_int(base[rk * 4 + 1]);
            }
        }
        if (best_v_res > -INFINITY) {
            sampled_out[int64_t(r) * width + tau] = int64_t(best_id_res);
        } else {
            float best_v_tgt = base[2];
            int best_id_tgt = __float_as_int(base[3]);
            for (int rk = 1; rk < tp; ++rk) {
                float v = base[rk * 4 + 2];
                if (v > best_v_tgt) {
                    best_v_tgt = v;
                    best_id_tgt = __float_as_int(base[rk * 4 + 3]);
                }
            }
            sampled_out[int64_t(r) * width + tau] = int64_t(best_id_tgt);
        }
    }
}

// ===========================================================================
// (D) [R-3] GPU/UVA Suffix / PLD Override Kernel (1 CTA per request)
// ===========================================================================
__global__ __launch_bounds__(kThreads) void pld_suffix_override_kernel(
    const int32_t* __restrict__ all_token_ids,
    int64_t all_tok_stride,
    const int32_t* __restrict__ total_len,
    const void* __restrict__ idx_mapping,
    int idx_is_i64,
    int64_t* __restrict__ draft_tokens,
    float* __restrict__ conf_probs,
    uint8_t* __restrict__ override_flags_u8_opt,
    int max_scan_window,
    float min_conf_for_4gram) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t st = load_idx(idx_mapping, r, idx_is_i64);
    if (st < 0) return;

    const int L = total_len[st];
    if (L < 10 || int64_t(L) > all_tok_stride) {
        if (tid == 0 && override_flags_u8_opt != nullptr) {
            override_flags_u8_opt[st] = 0u;
        }
        return;
    }

    const int32_t* seq = all_token_ids + st * all_tok_stride;
    const int32_t p0 = seq[L - 4];
    const int32_t p1 = seq[L - 3];
    const int32_t p2 = seq[L - 2];
    const int32_t p3 = seq[L - 1];

    const int search_end = L - 6;
    const int win = (max_scan_window > 0) ? max_scan_window : 4096;
    const int search_beg = (L - win > 3) ? (L - win) : 3;

    uint32_t best_score = 0u;
    for (int pos = search_end - tid; pos >= search_beg; pos -= kThreads) {
        if (seq[pos] == p3 && seq[pos - 1] == p2 && seq[pos - 2] == p1 && seq[pos - 3] == p0) {
            int mlen = 4;
            while (mlen < 8 && (pos - mlen) >= 0 && (L - 1 - mlen) >= 0 &&
                   seq[pos - mlen] == seq[L - 1 - mlen]) {
                ++mlen;
            }
            const uint32_t sc = (static_cast<uint32_t>(mlen) << 24) | (static_cast<uint32_t>(pos) & 0x00FFFFFFu);
            if (sc > best_score) best_score = sc;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t ov = __shfl_xor_sync(0xffffffffu, best_score, offset);
        if (ov > best_score) best_score = ov;
    }

    __shared__ uint32_t smem_sc[kWarps];
    if (lane == 0) smem_sc[warp] = best_score;
    __syncthreads();

    if (warp == 0) {
        uint32_t ws = (lane < kWarps) ? smem_sc[lane] : 0u;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            uint32_t ov = __shfl_xor_sync(0xffffffffu, ws, offset);
            if (ov > ws) ws = ov;
        }
        if (lane == 0) {
            const int best_mlen = static_cast<int>(ws >> 24);
            const int best_pos = static_cast<int>(ws & 0x00FFFFFFu);
            const bool do_override = (best_mlen >= 6) ||
                (best_mlen >= 4 && conf_probs[int64_t(r) * 5] < min_conf_for_4gram);
            if (do_override && (best_pos + 5 < L)) {
                int64_t* dt_row = draft_tokens + int64_t(r) * 5;
                float* cp_row = conf_probs + int64_t(r) * 5;
                const float c = (best_mlen >= 6) ? 0.92f : 0.84f;
                #pragma unroll
                for (int k = 0; k < 5; ++k) {
                    dt_row[k] = static_cast<int64_t>(seq[best_pos + 1 + k]);
                    cp_row[k] = c;
                }
                if (override_flags_u8_opt != nullptr) {
                    override_flags_u8_opt[st] = 1u;
                }
            } else {
                if (override_flags_u8_opt != nullptr) {
                    override_flags_u8_opt[st] = 0u;
                }
            }
        }
    }
}

}  // namespace

extern "C" int sm80_tp_local_argmax_pack(
    const void* logits,
    void* pkt_out,
    int M,
    int valid,
    int64_t row_stride_bytes,
    int vocab_start,
    int dtype_code,
    void* stream_ptr) {
    if (M < 0 || valid < 0 || row_stride_bytes < 0) return -1;
    if (M == 0) return 0;
    if (!pkt_out || (valid > 0 && !logits) || (reinterpret_cast<uintptr_t>(pkt_out) & 15)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_code == 0) {
        tp_local_argmax_pack_kernel<0><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), valid, row_stride_bytes, vocab_start);
    } else if (dtype_code == 1) {
        tp_local_argmax_pack_kernel<1><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), valid, row_stride_bytes, vocab_start);
    } else if (dtype_code == 2) {
        tp_local_argmax_pack_kernel<2><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), valid, row_stride_bytes, vocab_start);
    } else {
        return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_ag_reduce_argmax(
    const void* gathered,
    void* out_ids,
    int M,
    int tp,
    void* stream_ptr) {
    if (M < 0 || tp <= 0) return -1;
    if (M == 0) return 0;
    if (!gathered || !out_ids) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (M + 127) / 128;
    tp_ag_reduce_argmax_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const float*>(gathered), static_cast<int64_t*>(out_ids), M, tp);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_ag_reduce_and_greedy_verify(
    const void* gathered,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    void* sampled_out,
    void* num_sampled_out,
    int num_reqs,
    int tp,
    int width,
    void* stream_ptr) {
    if (num_reqs < 0 || tp <= 0 || width < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!gathered || !draft_sampled || !cu_num_logits || !sampled_out || !num_sampled_out) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (num_reqs + 127) / 128;
    tp_ag_reduce_and_greedy_verify_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const float*>(gathered),
        draft_sampled,
        draft_is_i32,
        static_cast<const int32_t*>(cu_num_logits),
        static_cast<int64_t*>(sampled_out),
        static_cast<int32_t*>(num_sampled_out),
        num_reqs,
        tp,
        width);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_adaptive_budget_and_offsets(
    const void* conf_probs,
    const void* idx_mapping,
    int idx_is_i64,
    const void* packed_meta,
    void* out_capacities,
    void* out_cu_num_logits,
    void* out_query_start_loc,
    int num_reqs,
    int max_num_reqs,
    int num_steps,
    int draft_budget,
    int num_bonus_tokens,
    int num_tokens_total,
    void* stream_ptr) {
    if (num_reqs < 0 || num_steps <= 0 || num_reqs * num_steps > 256 || max_num_reqs < num_reqs) return -1;
    if (!out_cu_num_logits || !out_query_start_loc) return -1;
    if (num_reqs > 0 && (!conf_probs || !idx_mapping || !packed_meta || !out_capacities)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    adaptive_budget_and_offsets_kernel<<<1, 256, 0, stream>>>(
        static_cast<const float*>(conf_probs),
        idx_mapping,
        idx_is_i64,
        static_cast<const int32_t*>(packed_meta),
        static_cast<int32_t*>(out_capacities),
        static_cast<int32_t*>(out_cu_num_logits),
        static_cast<int32_t*>(out_query_start_loc),
        num_reqs,
        max_num_reqs,
        num_steps,
        draft_budget,
        num_bonus_tokens,
        num_tokens_total);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_local_gumbel_argmax_pack(
    const void* logits,
    void* pkt_out,
    void* logits_cache_opt,
    int64_t cache_stride0_elems,
    int64_t cache_stride1_elems,
    int cache_col,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* seeds,
    const void* pos,
    int M,
    int valid,
    int64_t row_stride_bytes,
    int vocab_start,
    int dtype_code,
    int is_drafting,
    int apply_temperature,
    void* stream_ptr) {
    if (M < 0 || valid < 0 || row_stride_bytes < 0) return -1;
    if (M == 0) return 0;
    if (!pkt_out || (valid > 0 && !logits) || (reinterpret_cast<uintptr_t>(pkt_out) & 15)) return -1;
    if (!idx_mapping || !temp || !seeds || !pos) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_code == 0) {
        tp_local_gumbel_argmax_pack_kernel<0><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), logits_cache_opt,
            cache_stride0_elems, cache_stride1_elems, cache_col,
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp), static_cast<const int64_t*>(seeds),
            static_cast<const int64_t*>(pos),
            valid, row_stride_bytes, vocab_start, is_drafting, apply_temperature);
    } else if (dtype_code == 1) {
        tp_local_gumbel_argmax_pack_kernel<1><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), logits_cache_opt,
            cache_stride0_elems, cache_stride1_elems, cache_col,
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp), static_cast<const int64_t*>(seeds),
            static_cast<const int64_t*>(pos),
            valid, row_stride_bytes, vocab_start, is_drafting, apply_temperature);
    } else if (dtype_code == 2) {
        tp_local_gumbel_argmax_pack_kernel<2><<<M, kThreads, 0, stream>>>(
            logits, static_cast<float*>(pkt_out), logits_cache_opt,
            cache_stride0_elems, cache_stride1_elems, cache_col,
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp), static_cast<const int64_t*>(seeds),
            static_cast<const int64_t*>(pos),
            valid, row_stride_bytes, vocab_start, is_drafting, apply_temperature);
    } else {
        return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_prob_verify_pack(
    const void* target_logits,
    int64_t t_row_stride_bytes,
    int t_dtype_code,
    const void* draft_logits,
    int64_t d_stride0_bytes,
    int64_t d_stride1_bytes,
    int d_dtype_code,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* suffix_override_u8_opt,
    void* pkt_out,
    int M,
    int num_reqs,
    int valid,
    int vocab_start,
    void* stream_ptr) {
    if (M < 0 || num_reqs < 0 || valid < 0 || t_row_stride_bytes < 0) return -1;
    if (M == 0) return 0;
    if (!pkt_out || (valid > 0 && !target_logits) || (reinterpret_cast<uintptr_t>(pkt_out) & 15)) return -1;
    if (!cu_num_logits || !idx_mapping || !temp) return -1;
    if (draft_logits != nullptr && (d_dtype_code < 0 || d_dtype_code > 2)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (t_dtype_code == 0) {
        tp_prob_verify_pack_kernel<0><<<M, kThreads, 0, stream>>>(
            target_logits, t_row_stride_bytes,
            draft_logits, d_stride0_bytes, d_stride1_bytes, d_dtype_code,
            draft_sampled, draft_is_i32,
            static_cast<const int32_t*>(cu_num_logits),
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp),
            static_cast<const uint8_t*>(suffix_override_u8_opt),
            static_cast<float*>(pkt_out),
            num_reqs, valid, vocab_start);
    } else if (t_dtype_code == 1) {
        tp_prob_verify_pack_kernel<1><<<M, kThreads, 0, stream>>>(
            target_logits, t_row_stride_bytes,
            draft_logits, d_stride0_bytes, d_stride1_bytes, d_dtype_code,
            draft_sampled, draft_is_i32,
            static_cast<const int32_t*>(cu_num_logits),
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp),
            static_cast<const uint8_t*>(suffix_override_u8_opt),
            static_cast<float*>(pkt_out),
            num_reqs, valid, vocab_start);
    } else if (t_dtype_code == 2) {
        tp_prob_verify_pack_kernel<2><<<M, kThreads, 0, stream>>>(
            target_logits, t_row_stride_bytes,
            draft_logits, d_stride0_bytes, d_stride1_bytes, d_dtype_code,
            draft_sampled, draft_is_i32,
            static_cast<const int32_t*>(cu_num_logits),
            idx_mapping, idx_is_i64,
            static_cast<const float*>(temp),
            static_cast<const uint8_t*>(suffix_override_u8_opt),
            static_cast<float*>(pkt_out),
            num_reqs, valid, vocab_start);
    } else {
        return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_prob_verify_decide(
    const void* gathered_pkt,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    const void* idx_mapping,
    int idx_is_i64,
    const void* temp,
    const void* seeds,
    const void* pos,
    const void* suffix_override_u8_opt,
    void* sampled_out,
    void* num_sampled_out,
    void* rejected_step_out,
    void* target_lse_out,
    void* draft_lse_out,
    int num_reqs,
    int tp,
    int width,
    void* stream_ptr) {
    if (num_reqs < 0 || tp <= 0 || width < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!gathered_pkt || !cu_num_logits || !idx_mapping || !temp || !seeds || !pos ||
        !sampled_out || !num_sampled_out || !rejected_step_out || !target_lse_out || !draft_lse_out) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (num_reqs + 127) / 128;
    tp_prob_verify_decide_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const float*>(gathered_pkt),
        draft_sampled, draft_is_i32,
        static_cast<const int32_t*>(cu_num_logits),
        idx_mapping, idx_is_i64,
        static_cast<const float*>(temp),
        static_cast<const int64_t*>(seeds),
        static_cast<const int64_t*>(pos),
        static_cast<const uint8_t*>(suffix_override_u8_opt),
        static_cast<int64_t*>(sampled_out),
        static_cast<int32_t*>(num_sampled_out),
        static_cast<int32_t*>(rejected_step_out),
        static_cast<float*>(target_lse_out),
        static_cast<float*>(draft_lse_out),
        num_reqs, tp, width);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_prob_resample_pack(
    const void* target_logits,
    int64_t t_row_stride_bytes,
    int t_dtype_code,
    const void* draft_logits,
    int64_t d_stride0_bytes,
    int64_t d_stride1_bytes,
    int d_dtype_code,
    const void* draft_sampled,
    int draft_is_i32,
    const void* cu_num_logits,
    const void* idx_mapping,
    int idx_is_i64,
    const void* rejected_step,
    const void* target_lse,
    const void* draft_lse,
    const void* temp,
    const void* seeds,
    const void* pos,
    const void* suffix_override_u8_opt,
    void* pkt_out,
    int num_reqs,
    int valid,
    int vocab_start,
    void* stream_ptr) {
    if (num_reqs < 0 || valid < 0 || t_row_stride_bytes < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!pkt_out || (valid > 0 && !target_logits) || (reinterpret_cast<uintptr_t>(pkt_out) & 15)) return -1;
    if (!cu_num_logits || !idx_mapping || !rejected_step || !target_lse || !draft_lse ||
        !temp || !seeds || !pos) {
        return -1;
    }
    if (t_dtype_code < 0 || t_dtype_code > 2) return -1;
    if (draft_logits != nullptr && (d_dtype_code < 0 || d_dtype_code > 2)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    tp_prob_resample_pack_kernel<<<num_reqs, kThreads, 0, stream>>>(
        target_logits, t_row_stride_bytes, t_dtype_code,
        draft_logits, d_stride0_bytes, d_stride1_bytes, d_dtype_code,
        draft_sampled, draft_is_i32,
        static_cast<const int32_t*>(cu_num_logits),
        idx_mapping, idx_is_i64,
        static_cast<const int32_t*>(rejected_step),
        static_cast<const float*>(target_lse),
        static_cast<const float*>(draft_lse),
        static_cast<const float*>(temp),
        static_cast<const int64_t*>(seeds),
        static_cast<const int64_t*>(pos),
        static_cast<const uint8_t*>(suffix_override_u8_opt),
        static_cast<float*>(pkt_out),
        valid, vocab_start);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_tp_prob_resample_insert(
    const void* gathered_pkt,
    const void* rejected_step,
    void* sampled_out,
    int num_reqs,
    int tp,
    int width,
    void* stream_ptr) {
    if (num_reqs < 0 || tp <= 0 || width < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!gathered_pkt || !rejected_step || !sampled_out) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int grid = (num_reqs + 127) / 128;
    tp_prob_resample_insert_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const float*>(gathered_pkt),
        static_cast<const int32_t*>(rejected_step),
        static_cast<int64_t*>(sampled_out),
        num_reqs, tp, width);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm80_pld_suffix_override(
    const void* all_token_ids,
    int64_t all_tok_stride,
    const void* total_len,
    const void* idx_mapping,
    int idx_is_i64,
    void* draft_tokens,
    void* conf_probs,
    void* override_flags_u8_opt,
    int num_reqs,
    int max_scan_window,
    float min_conf_for_4gram,
    void* stream_ptr) {
    if (num_reqs < 0 || all_tok_stride < 0) return -1;
    if (num_reqs == 0) return 0;
    if (!all_token_ids || !total_len || !idx_mapping || !draft_tokens || !conf_probs) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    pld_suffix_override_kernel<<<num_reqs, kThreads, 0, stream>>>(
        static_cast<const int32_t*>(all_token_ids),
        all_tok_stride,
        static_cast<const int32_t*>(total_len),
        idx_mapping, idx_is_i64,
        static_cast<int64_t*>(draft_tokens),
        static_cast<float*>(conf_probs),
        static_cast<uint8_t*>(override_flags_u8_opt),
        max_scan_window,
        min_conf_for_4gram);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

}  // namespace hdlab_argmax_sm80

namespace hdlab::dsv41 {
namespace comp_detail {

// Use the same unsplit K reduction as Compressor::prepare, including when
// several short segments together cross the common decode dispatch threshold.
template <class T>
void project_batch(cudaStream_t st, const BFloat* w, const BFloat* x, int m, int n, int k, T* out) {
    int tiles = ((m + 63) / 64) * (n / 64);
    bf16_tc::detail::prefill<64, 64, 256, T, false><<<tiles, 256, 0, st>>>(w, nullptr, x, m, n, k, out);
}

template <int N>
__device__ BFloat normalize(float x, const BFloat* w) {
    __shared__ float sum[N];
    int d = threadIdx.x;
    sum[d] = x * x;
    for (int stride = N / 2; stride; stride /= 2) {
        __syncthreads();
        if (d < stride) sum[d] += sum[d + stride];
    }
    __syncthreads();
    return BFloat(x * rsqrtf(sum[0] / N + 1e-20f) * float(w[d]));
}

// Group outputs occupy the front of each segment so an existing at_row()
// view can commit any prefix. Zero the gaps for the single dense wk launch.
__global__ void pool_batch(CompressionScratch scratch, const BFloat* norm, int ratio,
                           const BatchCompSlot* slots, int count) {
    int row = blockIdx.x, d = threadIdx.x;
    const auto& s = owner(slots, count, row);
    int g = row - s.row_start;
    if (unsigned(g) >= unsigned(s.length)) {
        scratch.latent[int64_t(row) * 512 + d] = BFloat(0.f);
        return;
    }
    if (!d) {
        int visible = comp_detail::visible(s, ratio, g);
        scratch.visible[row] = visible;
        if (s.visible_out_ptr) s.visible_out_ptr[g] = visible;
        scratch.positions[row] = (s.pos_start / ratio + g) * ratio;
    }
    BFloat v = BFloat(0.f);
    if (g < groups(s, ratio)) {
        float x = pooled(s, ratio, g, d, scratch.kv, scratch.score);
        v = normalize<512>(float(BFloat(x)), norm);
    }
    scratch.latent[int64_t(row) * 512 + d] = v;
}

__device__ void pack_index(uint8_t* data, int size, int slot, float v) {
    int d = threadIdx.x;
    auto page = data + page_byte_offset(slot / size, size, 68);
    float peak = fabsf(v);
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    int e = int(ceilf(log2f(fmaxf(peak, 6 * 0x1p-126f) * (1.f / 6))));
    int code = kvd_f32_to_e2m1(ldexpf(v, -e));
    int other = __shfl_xor_sync(0xffffffff, code, 1);
    if (!(d & 1)) page[64LL * (slot % size) + d / 2] = code | (other << 4);
    if (!(d % 32)) page[64LL * size + 4LL * (slot % size) + d / 32] = 127 + e;
}

__global__ void insert_batch(CompressionScratch scratch, const BFloat* norm, const float* rope,
                             int ratio, const BatchCompSlot* slots, int count, bool fused) {
    int row = blockIdx.x, d = threadIdx.x;
    const auto& s = owner(slots, count, row);
    int g = row - s.row_start;
    if (unsigned(g) >= unsigned(s.length)) return;
    // The pool launch has retired all reads of the old carry, including
    // when the same segment consumes and replaces it in one step.
    if (!g && s.length > 0 && s.commit_or_preview_flag == CompAction::Commit)
        for (int i = d; i < 512; i += 128)
            update_carry(s, ratio, s.length, scratch.kv, scratch.score, i);
    if (g >= groups(s, ratio)) return;

    int group = s.pos_start / ratio + g;
    int pos = group * ratio;
    int slot = physical(s, group);
    auto key = scratch.key + int64_t(row) * 128;
    float v = float(normalize<128>(float(key[d]), norm));
    if (d >= 64) {
        float other = __shfl_xor_sync(0xffffffff, v, 1);
        const float* cs = rope + int64_t(pos) * 64 + (d - 64) / 2;
        float a = (d & 1) ? other : v, b = (d & 1) ? v : other;
        v = float(BFloat(rotate_key(a, b, cs[0], cs[32], d & 1, fused)));
    }
    key[d] = BFloat(v);
    if (!d) {
        scratch.slots[row] = slot;
        scratch.positions[row] = pos + ratio - 1;
    }
    if (slot < 0) return;
    pack_index(s.index_pages_ptr, s.page_size, slot, v);
    if (d < 32)
        insert_fp4_warp<false>(reinterpret_cast<const uint16_t*>(scratch.latent), row, d,
                               slot, pos + ratio - 1, rope, 64, s.key_pages_ptr,
                               384LL * s.page_size, s.page_size, ratio);
}

// Compact RoPE uses the completing row of each group. Keep the
// absolute-position kernel above unchanged for callers with full tables.
__global__ void insert_live_batch(CompressionScratch scratch, const BFloat* norm, const float* rope,
                             int ratio, const BatchCompSlot* slots, int count, bool fused) {
    int row = blockIdx.x, d = threadIdx.x;
    const auto& s = owner(slots, count, row);
    int g = row - s.row_start;
    if (unsigned(g) >= unsigned(s.length)) return;
    // The pool launch has retired all reads of the old carry, including
    // when the same segment consumes and replaces it in one step.
    if (!g && s.length > 0 && s.commit_or_preview_flag == CompAction::Commit)
        for (int i = d; i < 512; i += 128)
            update_carry(s, ratio, s.length, scratch.kv, scratch.score, i);
    if (g >= groups(s, ratio)) return;

    int group = s.pos_start / ratio + g;
    int pos = s.row_start + group_end_row(s.pos_start, g, ratio);
    int slot = physical(s, group);
    auto key = scratch.key + int64_t(row) * 128;
    float v = float(normalize<128>(float(key[d]), norm));
    if (d >= 64) {
        float other = __shfl_xor_sync(0xffffffff, v, 1);
        const float* cs = rope + int64_t(pos) * 64 + (d - 64) / 2;
        float a = (d & 1) ? other : v, b = (d & 1) ? v : other;
        v = float(BFloat(rotate_key(a, b, cs[0], cs[32], d & 1, fused)));
    }
    key[d] = BFloat(v);
    if (!d) {
        scratch.slots[row] = slot;
        scratch.positions[row] = pos + ratio - 1;
    }
    if (slot < 0) return;
    pack_index(s.index_pages_ptr, s.page_size, slot, v);
    if (d < 32)
        insert_fp4_warp<false>(reinterpret_cast<const uint16_t*>(scratch.latent), row, d,
                               slot, pos, rope, 64, s.key_pages_ptr,
                               384LL * s.page_size, s.page_size, 1);
}

__global__ void finish_batch(CompressionScratch scratch, const BatchCompSlot* slots, const int* accepted) {
    const auto& s = slots[blockIdx.x];
    if (s.length <= 0) return;
    if (s.commit_or_preview_flag != CompAction::Preview) return;
    int n = accepted[blockIdx.x];
    if (unsigned(n) <= unsigned(s.length))
        update_carry(s, 2, n, scratch.kv, scratch.score, threadIdx.x);
}
} // namespace comp_detail

int compress_batch(const BFloat* x, int rows, CompressionWeights w, CompressionScratch s,
                   const float* rope, int ratio, const BatchCompSlot* slots, int count, cudaStream_t st, bool compact) {
    if (!x || !slots || count <= 0 || rows <= 0 || rows > max_position || !rope ||
        (ratio != 1 && ratio != 2) || !w.kv || !w.norm || !w.wk || !w.k_norm ||
        !s.kv || !s.latent || !s.key || !s.visible || !s.positions || !s.slots ||
        (ratio == 2 && (!w.gate || !s.score))) return -1;
    if ((uintptr_t(x) & 15u) || (uintptr_t(w.kv) & 15u) || (uintptr_t(w.wk) & 15u) ||
        (uintptr_t(s.latent) & 15u) || (ratio == 2 && (uintptr_t(w.gate) & 15u)) ||
        (uintptr_t(rope) & 3u)) return -1;
    if (ratio == 2)
        bf16_tc::detail::prefill_pair<<<dim3(8 * ((rows+63)/64), 2),256,0,st>>>(
            w.kv, w.gate, x, rows, 512, 5120, s.kv, s.score);
    else comp_detail::project_batch(st, w.kv, x, rows, 512, 5120, s.kv);
    comp_detail::pool_batch<<<rows, 512, 0, st>>>(s, w.norm, ratio, slots, count);
    comp_detail::project_batch(st, w.wk, s.latent, rows, 128, 512, s.key);
    if (compact)
        comp_detail::insert_live_batch<<<rows, 128, 0, st>>>(s, w.k_norm, rope, ratio, slots, count,
                                                            fast_projection() && !(uintptr_t(s.key) & 3));
    else comp_detail::insert_batch<<<rows, 128, 0, st>>>(s, w.k_norm, rope, ratio, slots, count,
                                                   fast_projection() && !(uintptr_t(s.key) & 3));
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int finish_comp_batch(CompressionScratch scratch, int ratio, const BatchCompSlot* slots,
                      int count, const int* accepted, cudaStream_t st) {
    if (!slots || count <= 0 || !accepted || (ratio != 1 && ratio != 2)) return -1;
    if (ratio == 1) return 0;
    if (!scratch.kv || !scratch.score) return -1;
    comp_detail::finish_batch<<<count, 512, 0, st>>>(scratch, slots, accepted);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
} // namespace hdlab::dsv41

namespace hdlab::dsv41 {
// The input IDs include the SWA prefix. Preserve ordering, holes, repeated
// keys and the original FP4 decoder's BF16 rounding.
__global__ void gather_top_kernel(Pages pages, const int* top, int width, int win,
                                  BFloat* dense, int* remap) {
    int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    int id = top[i] - win;
    int page = unsigned(id) < unsigned(width) ? pages.table[id / pages.size] : -1;
    bool valid = unsigned(page) < unsigned(pages.count);
    if (!lane) remap[i] = valid ? win + i : -1;
    if (!valid) return;
    int row = id % pages.size;
    auto block = pages.data + size_t(page) * pages.size * 384;
    auto src = block + row * 352;
    auto dst = reinterpret_cast<uint32_t*>(dense + size_t(win + i) * 512 + lane * 16);
    if (lane < 28) {
        float hs = kvd_e4m3fn_pos_to_f32(block[352 * pages.size + row * 32 + lane]) * .5f;
        uint2 raw = reinterpret_cast<const uint2*>(src)[lane];
        uint32_t v[8];
        kvd_dequant_fp4_word(raw.x, hs, v);
        kvd_dequant_fp4_word(raw.y, hs, v + 4);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = v[j];
    } else {
        auto tail = reinterpret_cast<const uint4*>(src + 224 + (lane - 28) * 32);
        reinterpret_cast<uint4*>(dst)[0] = tail[0];
        reinterpret_cast<uint4*>(dst)[1] = tail[1];
    }
}
void gather_top_rows(Pages p, const int* top, int width, int win, int n, BFloat* dst, int* ids, cudaStream_t st) {
    gather_top_kernel<<<n * 64, 256, 0, st>>>(p, top, width, win, dst, ids);
}
} // namespace hdlab::dsv41
