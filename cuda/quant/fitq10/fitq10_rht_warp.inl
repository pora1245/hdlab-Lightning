// Included inside hdlab::fitq10::sm80 by fitq10_rht.cuh.
// Zero-SMEM warp-register Hadamard + INT8 quant helpers (100% bit-exact to rht_whole_row_i8).
__device__ __forceinline__ float4 rht_add4(float4 a, float4 b) {
    return {__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w)};
}
__device__ __forceinline__ float4 rht_sub4(float4 a, float4 b) {
    return {__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y), __fsub_rn(a.z, b.z), __fsub_rn(a.w, b.w)};
}
__device__ __forceinline__ float rht_amax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}
__device__ __forceinline__ float rht_warp_amax(float m) {
    // Absolute maxima have unsigned float-bit order. Ignore NaNs
    // like fmaxf, preserving NaN for an entirely NaN warp.
    const unsigned valid = __ballot_sync(0xffffffffu, !isnan(m));
    const unsigned peak = __reduce_max_sync(0xffffffffu, isnan(m) ? 0u : __float_as_uint(m));
    return valid ? __uint_as_float(peak) : m;
}
template<bool Bf16 = false>
__device__ __forceinline__ float4 rht_load_signed4(MatrixView x, const float4* src4, unsigned row,
                                                   unsigned q, const uint8_t* signs) {
    float4 v;
    if constexpr (Bf16) {
        const auto* src = static_cast<const uint8_t*>(x.data) + uint64_t(row)*x.stride_bytes;
        const uint2 bits = __ldcs(reinterpret_cast<const uint2*>(src) + q);
        v = {__uint_as_float(bits.x << 16),__uint_as_float(bits.x & 0xffff0000u),
             __uint_as_float(bits.y << 16),__uint_as_float(bits.y & 0xffff0000u)};
    } else if (src4) v = __ldcs(src4 + q);
    else {
        // Use scalar loads when only float alignment is guaranteed.
        const auto* src = reinterpret_cast<const float*>(
            static_cast<const uint8_t*>(x.data) + uint64_t(row)*x.stride_bytes) + 4*q;
        v = {src[0],src[1],src[2],src[3]};
    }
    if (signs) {
        const unsigned bits = (signs[q >> 1] >> ((q & 1u) << 2)) & 0xfu;
        v.x = __uint_as_float(__float_as_uint(v.x) ^ ((bits & 1u) << 31));
        v.y = __uint_as_float(__float_as_uint(v.y) ^ (((bits >> 1) & 1u) << 31));
        v.z = __uint_as_float(__float_as_uint(v.z) ^ (((bits >> 2) & 1u) << 31));
        v.w = __uint_as_float(__float_as_uint(v.w) ^ (((bits >> 3) & 1u) << 31));
    }
    return v;
}
__device__ __forceinline__ float4 rht_warp128(float4 a, unsigned lane, unsigned rot) {
    if (rot > 1u) {
        const float t0 = __fadd_rn(a.x, a.y), t1 = __fsub_rn(a.x, a.y);
        const float t2 = __fadd_rn(a.z, a.w), t3 = __fsub_rn(a.z, a.w);
        a = {t0, t1, t2, t3};
    }
    if (rot > 2u) {
        const float t0 = __fadd_rn(a.x, a.z), t2 = __fsub_rn(a.x, a.z);
        const float t1 = __fadd_rn(a.y, a.w), t3 = __fsub_rn(a.y, a.w);
        a = {t0, t1, t2, t3};
    }
    // Multiplication by +/-1 is exact, including signed zero. Share the
    // sign across the four butterflies and round only the addition.
    // Keep the five signs local to the epilogue, out of the codec loop.
    asm volatile("" : "+r"(lane));
    auto butterfly = [&](unsigned d) {
        const float sign = lane & d ? -1.f : 1.f;
        const float px = __shfl_xor_sync(0xffffffffu, a.x, d);
        const float py = __shfl_xor_sync(0xffffffffu, a.y, d);
        const float pz = __shfl_xor_sync(0xffffffffu, a.z, d);
        const float pw = __shfl_xor_sync(0xffffffffu, a.w, d);
        a.x = __fmaf_rn(sign, a.x, px);
        a.y = __fmaf_rn(sign, a.y, py);
        a.z = __fmaf_rn(sign, a.z, pz);
        a.w = __fmaf_rn(sign, a.w, pw);
    };
    if (rot == 128u) {
#pragma unroll
        for (unsigned d = 1u; d < 32u; d *= 2u) butterfly(d);
    } else {
        for (unsigned d = 1u; 4u*d < rot && d < 32u; d *= 2u) butterfly(d);
    }
    return a;
}
#if HDLAB_FAST_FMAD
// At full width every chunk has the same five shuffle stages. Keep the
// independent butterflies together without changing the order within a chunk.
template<unsigned N>
__device__ __forceinline__ void rht_interleaved(float4 (&v)[N],unsigned lane,unsigned rot) {
#pragma unroll
    for (unsigned c = 0; c < N; ++c)
        v[c] = rht_warp128(v[c],lane,rot == 128u ? 4u : rot);
    if (rot != 128u) return;
#pragma unroll
    for (unsigned d = 1; d < 32; d *= 2) {
        const float sign = lane & d ? -1.f : 1.f;
#pragma unroll
        for (unsigned c = 0; c < N; ++c) {
            auto& a = v[c];
            a.x = __fmaf_rn(sign,a.x,__shfl_xor_sync(0xffffffffu,a.x,d));
            a.y = __fmaf_rn(sign,a.y,__shfl_xor_sync(0xffffffffu,a.y,d));
            a.z = __fmaf_rn(sign,a.z,__shfl_xor_sync(0xffffffffu,a.z,d));
            a.w = __fmaf_rn(sign,a.w,__shfl_xor_sync(0xffffffffu,a.w,d));
        }
    }
}
#endif
template<bool Bf16>
__device__ __forceinline__ void rht_warp512(MatrixView x, const float4* src4, unsigned row,
                                            unsigned base4, unsigned lane, unsigned rot,
                                            const uint8_t* signs,
                                            float4& v0, float4& v1, float4& v2, float4& v3) {
    v0 = rht_load_signed4<Bf16>(x, src4, row, base4 + lane, signs);
    v1 = rht_load_signed4<Bf16>(x, src4, row, base4 + 32u + lane, signs);
    v2 = rht_load_signed4<Bf16>(x, src4, row, base4 + 64u + lane, signs);
    v3 = rht_load_signed4<Bf16>(x, src4, row, base4 + 96u + lane, signs);
    const unsigned r128 = rot >= 128u ? 128u : rot;
#if HDLAB_FAST_FMAD
    float4 v[] = {v0,v1,v2,v3};
    rht_interleaved(v,lane,r128);
    v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
#else
    v0 = rht_warp128(v0, lane, r128);
    v1 = rht_warp128(v1, lane, r128);
    v2 = rht_warp128(v2, lane, r128);
    v3 = rht_warp128(v3, lane, r128);
#endif
    if (rot > 128u) {
        const float4 t0 = rht_add4(v0, v1), t1 = rht_sub4(v0, v1);
        const float4 t2 = rht_add4(v2, v3), t3 = rht_sub4(v2, v3);
        v0 = t0; v1 = t1; v2 = t2; v3 = t3;
    }
    if (rot > 256u) {
        const float4 t0 = rht_add4(v0, v2), t2 = rht_sub4(v0, v2);
        const float4 t1 = rht_add4(v1, v3), t3 = rht_sub4(v1, v3);
        v0 = t0; v1 = t1; v2 = t2; v3 = t3;
    }
}
__device__ __forceinline__ uint32_t rht_pack4(float4 v, float m, int& sum) {
    const int q0 = quantize_rne(v.x, m), q1 = quantize_rne(v.y, m);
    const int q2 = quantize_rne(v.z, m), q3 = quantize_rne(v.w, m);
    sum += q0 + q1 + q2 + q3;
    return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
           (uint32_t(uint8_t(int8_t(q2))) << 16) | (uint32_t(uint8_t(int8_t(q3))) << 24);
}
