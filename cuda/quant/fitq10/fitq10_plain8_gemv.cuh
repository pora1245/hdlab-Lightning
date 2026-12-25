#pragma once

// Included inside hdlab::fitq10::sm80 after the split-counter helpers.
static_assert(M_CTA == 128 && tile_words(Code::plain8) == 64);

__device__ __forceinline__ float warp_hadamard(float a, unsigned rotation) {
    for (unsigned step = 1; step < min(rotation, 32u); step *= 2) {
        const float b = __shfl_xor_sync(0xffffffff, a, step);
        a = threadIdx.x & step ? __fsub_rn(b, a) : __fadd_rn(a, b);
    }
    return a;
}

__device__ __forceinline__ float4 apply_signs4(float4 v, const uint8_t* signs, unsigned q) {
    const uint32_t nib = (signs[q >> 1] >> ((q & 1) * 4)) & 0xfu;
    v.x = quant::as_float(quant::bits(v.x) ^ ((nib & 1u) << 31));
    v.y = quant::as_float(quant::bits(v.y) ^ (((nib >> 1) & 1u) << 31));
    v.z = quant::as_float(quant::bits(v.z) ^ (((nib >> 2) & 1u) << 31));
    v.w = quant::as_float(quant::bits(v.w) ^ (((nib >> 3) & 1u) << 31));
    return v;
}

// Bit-identical 128-element Walsh-Hadamard butterfly across one warp (32 lanes x float4).
// Steps 1,2 execute in registers; steps 4..64 execute via warp XOR shuffles (0 SMEM, 0 barriers).
__device__ __forceinline__ float4 warp_hadamard_128(float4 v, unsigned rotation) {
    if (rotation > 1) {
        const float x0 = __fadd_rn(v.x, v.y), x1 = __fsub_rn(v.x, v.y);
        const float x2 = __fadd_rn(v.z, v.w), x3 = __fsub_rn(v.z, v.w);
        v = {x0, x1, x2, x3};
    }
    if (rotation > 2) {
        const float x0 = __fadd_rn(v.x, v.z), x2 = __fsub_rn(v.x, v.z);
        const float x1 = __fadd_rn(v.y, v.w), x3 = __fsub_rn(v.y, v.w);
        v = {x0, x1, x2, x3};
    }
    const unsigned lane = threadIdx.x & 31u;
    for (unsigned d = 1; d * 4 < rotation && d < 32u; d *= 2) {
        const bool hi = (lane & d) != 0;
        const float bx = __shfl_xor_sync(0xffffffffu, v.x, d);
        const float by = __shfl_xor_sync(0xffffffffu, v.y, d);
        const float bz = __shfl_xor_sync(0xffffffffu, v.z, d);
        const float bw = __shfl_xor_sync(0xffffffffu, v.w, d);
        v.x = hi ? __fsub_rn(bx, v.x) : __fadd_rn(v.x, bx);
        v.y = hi ? __fsub_rn(by, v.y) : __fadd_rn(v.y, by);
        v.z = hi ? __fsub_rn(bz, v.z) : __fadd_rn(v.z, bz);
        v.w = hi ? __fsub_rn(bw, v.w) : __fadd_rn(v.w, bw);
    }
    return v;
}

__device__ __forceinline__ uint32_t pack_quant4(float4 v, float amax, int& sum) {
    const int q0 = quantize_rne(v.x, amax);
    const int q1 = quantize_rne(v.y, amax);
    const int q2 = quantize_rne(v.z, amax);
    const int q3 = quantize_rne(v.w, amax);
    sum += q0 + q1 + q2 + q3;
    return uint32_t(uint8_t(int8_t(q0))) |
           (uint32_t(uint8_t(int8_t(q1))) << 8) |
           (uint32_t(uint8_t(int8_t(q2))) << 16) |
           (uint32_t(uint8_t(int8_t(q3))) << 24);
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return {__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
            __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w)};
}

__device__ __forceinline__ float4 sub4(float4 a, float4 b) {
    return {__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y),
            __fsub_rn(a.z, b.z), __fsub_rn(a.w, b.w)};
}

__device__ __forceinline__ float amax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// Unrolled branch-free 128-element warp butterfly for rot_in >= 128 (steps 1..64).
__device__ __forceinline__ float4 warp_hadamard_128_full(float4 v) {
    {
        const float x0 = __fadd_rn(v.x, v.y), x1 = __fsub_rn(v.x, v.y);
        const float x2 = __fadd_rn(v.z, v.w), x3 = __fsub_rn(v.z, v.w);
        v = {x0, x1, x2, x3};
    }
    {
        const float x0 = __fadd_rn(v.x, v.z), x2 = __fsub_rn(v.x, v.z);
        const float x1 = __fadd_rn(v.y, v.w), x3 = __fsub_rn(v.y, v.w);
        v = {x0, x1, x2, x3};
    }
    const unsigned lane = threadIdx.x & 31u;
#pragma unroll
    for (unsigned d = 1u; d < 32u; d *= 2u) {
        const bool hi = (lane & d) != 0;
        const float bx = __shfl_xor_sync(0xffffffffu, v.x, d);
        const float by = __shfl_xor_sync(0xffffffffu, v.y, d);
        const float bz = __shfl_xor_sync(0xffffffffu, v.z, d);
        const float bw = __shfl_xor_sync(0xffffffffu, v.w, d);
        v.x = hi ? __fsub_rn(bx, v.x) : __fadd_rn(v.x, bx);
        v.y = hi ? __fsub_rn(by, v.y) : __fadd_rn(v.y, by);
        v.z = hi ? __fsub_rn(bz, v.z) : __fadd_rn(v.z, bz);
        v.w = hi ? __fsub_rn(bw, v.w) : __fadd_rn(v.w, bw);
    }
    return v;
}

__device__ __forceinline__ float4 load_input4(const MatrixView& input, const float4* src4,
                                              unsigned row, unsigned q, const uint8_t* signs) {
    float4 v;
    if (src4) {
        v = __ldg(src4 + q);
    } else {
        const unsigned i = q << 2;
        v = {quant::input_at(input, row, i), quant::input_at(input, row, i + 1u),
             quant::input_at(input, row, i + 2u), quant::input_at(input, row, i + 3u)};
    }
    return signs ? apply_signs4(v, signs, q) : v;
}

template<bool Full512>
__device__ __forceinline__ void rht_transform512(const Sm80Weight& w,
        float4& v0, float4& v1, float4& v2, float4& v3) {
    if constexpr (Full512) {
        v0 = warp_hadamard_128_full(v0);
        v1 = warp_hadamard_128_full(v1);
        v2 = warp_hadamard_128_full(v2);
        v3 = warp_hadamard_128_full(v3);
        const float4 t0 = add4(v0, v1), t1 = sub4(v0, v1);
        const float4 t2 = add4(v2, v3), t3 = sub4(v2, v3);
        v0 = add4(t0, t2); v2 = sub4(t0, t2);
        v1 = add4(t1, t3); v3 = sub4(t1, t3);
    } else {
        if (w.rot_in >= 128u) {
            v0 = warp_hadamard_128_full(v0);
            v1 = warp_hadamard_128_full(v1);
            v2 = warp_hadamard_128_full(v2);
            v3 = warp_hadamard_128_full(v3);
        } else {
            v0 = warp_hadamard_128(v0, w.rot_in);
            v1 = warp_hadamard_128(v1, w.rot_in);
            v2 = warp_hadamard_128(v2, w.rot_in);
            v3 = warp_hadamard_128(v3, w.rot_in);
        }
        if (w.rot_in > 128u) {
            const float4 t0 = add4(v0, v1), t1 = sub4(v0, v1);
            const float4 t2 = add4(v2, v3), t3 = sub4(v2, v3);
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        if (w.rot_in > 256u) {
            const float4 t0 = add4(v0, v2), t2 = sub4(v0, v2);
            const float4 t1 = add4(v1, v3), t3 = sub4(v1, v3);
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
    }
}

template<bool Full512, bool Stream = false>
__device__ __forceinline__ void rht_warp512_load(const MatrixView& input, const Sm80Weight& w,
                                                 unsigned row, unsigned base4, unsigned lane,
                                                 float4& v0, float4& v1, float4& v2, float4& v3) {
    const bool aligned_f32 = input.dtype == Dtype::F32 &&
                             !(uintptr_t(input.data) & 15u) && !(input.stride_bytes & 15u);
    const auto* src4 = aligned_f32
        ? reinterpret_cast<const float4*>(static_cast<const uint8_t*>(input.data) +
                                          size_t(row) * input.stride_bytes)
        : nullptr;
    const uint8_t* signs = (Full512 || w.rot_in > 1u) ? w.data + w.in_offset() : nullptr;
    if constexpr (Stream) {
        // Dispatch guarantees aligned FP32. Stream activations, retain the reused signs.
        const auto* data = reinterpret_cast<const float4*>(static_cast<const uint8_t*>(input.data) +
                                                           size_t(row) * input.stride_bytes);
        const unsigned q = base4 + lane;
        v0 = apply_signs4(__ldcs(data + q), signs, q);
        v1 = apply_signs4(__ldcs(data + q + 32), signs, q + 32);
        v2 = apply_signs4(__ldcs(data + q + 64), signs, q + 64);
        v3 = apply_signs4(__ldcs(data + q + 96), signs, q + 96);
    } else {
        v0 = load_input4(input, src4, row, base4 + lane, signs);
        v1 = load_input4(input, src4, row, base4 + 32u + lane, signs);
        v2 = load_input4(input, src4, row, base4 + 64u + lane, signs);
        v3 = load_input4(input, src4, row, base4 + 96u + lane, signs);
    }
    rht_transform512<Full512>(w, v0, v1, v2, v3);
}

// Two independently rounded BF16 projections. Keep division and multiplication
// in the same order as the standalone activation, then apply the down signs.
struct SwigluInput {
    const __nv_bfloat16* gate;
    const __nv_bfloat16* up;
    unsigned columns;
    float clamp_limit;
};

template<bool Full512>
__device__ __forceinline__ void rht_warp512_load(SwigluInput input, const Sm80Weight& w,
        unsigned row, unsigned base4, unsigned lane, float4& v0, float4& v1, float4& v2, float4& v3) {
    auto load = [&](unsigned q) {
        const size_t i = size_t(row) * (input.columns / 4) + q;
        const uint2 g = __ldg(reinterpret_cast<const uint2*>(input.gate) + i);
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(input.up) + i);
        const float4 y{rht_swiglu_value(g.x, u.x, input.clamp_limit), rht_swiglu_value(g.x >> 16, u.x >> 16, input.clamp_limit),
                       rht_swiglu_value(g.y, u.y, input.clamp_limit), rht_swiglu_value(g.y >> 16, u.y >> 16, input.clamp_limit)};
        return w.rot_in > 1 ? apply_signs4(y, w.data + w.in_offset(), q) : y;
    };
    v0 = load(base4 + lane);
    v1 = load(base4 + lane + 32);
    v2 = load(base4 + lane + 64);
    v3 = load(base4 + lane + 96);
    rht_transform512<Full512>(w, v0, v1, v2, v3);
}

__device__ __forceinline__ float rht_block_max(float m, unsigned warp, unsigned lane,
                                               unsigned nwarps, float* maxima) {
#pragma unroll
    for (unsigned d = 16u; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (nwarps > 1u) {
        if (!lane) maxima[warp] = m;
        __syncthreads();
        m = lane < nwarps ? maxima[lane] : 0.f;
#pragma unroll
        for (unsigned d = 16u; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    }
    return m;
}

__device__ __forceinline__ void rht_block_finish(int sum, float m, unsigned row, unsigned tid,
                                                 unsigned warp, unsigned lane, unsigned nwarps,
                                                 int* sums, RhtRows x) {
    sum = __reduce_add_sync(0xffffffffu, sum);
    if (nwarps > 1u) {
        if (!lane) sums[warp] = sum;
        __syncthreads();
        if (tid < 32u) {
            sum = __reduce_add_sync(0xffffffffu, lane < nwarps ? sums[lane] : 0);
            if (!tid) {
                x.xsum[row] = sum;
                x.xamax[row] = m;
            }
        }
    } else if (!tid) {
        x.xsum[row] = sum;
        x.xamax[row] = m;
    }
}

// Decode K=2560, rot_in=512. Ten warps share a single row scale and sum.
__global__ __launch_bounds__(320)
void rht_reg512_decode_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                              RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float4 exchange[320];
    __shared__ float maxima[10];
    __shared__ int sums[16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row = blockIdx.x;
    if (!row)
        for (uint64_t i = tid; i < count; i += 320u) counters[i] = 0;
    const auto* src = reinterpret_cast<const float4*>(static_cast<const uint8_t*>(input.data) +
                                                      size_t(row) * input.stride_bytes);
    const auto* signs = w.data + w.in_offset();
    const unsigned q = warp * 64u + lane;
    float4 lo = warp_hadamard_128_full(apply_signs4(__ldg(src + q), signs, q));
    float4 hi = warp_hadamard_128_full(apply_signs4(__ldg(src + q + 32), signs, q + 32));
    const float4 a = lo;
    lo = add4(a, hi);
    hi = sub4(a, hi);
    rht_exchange<1>(lo, hi, exchange);
    const float m = rht_decode_max(fmaxf(amax4(lo), amax4(hi)), maxima, 10);
    auto* dst = reinterpret_cast<uint32_t*>(x.xq + size_t(row) * x.stride);
    const unsigned base = (warp >> 1) * 128u + (tid & 63u);
    int sum = 0;
    dst[base] = pack_quant4(lo, m, sum);
    dst[base + 64] = pack_quant4(hi, m, sum);
    rht_block_finish(sum, m, row, tid, warp, lane, 10, sums, x);
}

#if HDLAB_FAST_FMAD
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
__device__ __forceinline__ float4 rht_warp128(float4 a, unsigned lane) {
    {
        const float t0 = __fadd_rn(a.x, a.y), t1 = __fsub_rn(a.x, a.y);
        const float t2 = __fadd_rn(a.z, a.w), t3 = __fsub_rn(a.z, a.w);
        a = {t0, t1, t2, t3};
    }
    {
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
#pragma unroll
    for (unsigned d = 1u; d < 32u; d *= 2u) butterfly(d);
    return a;
}
__device__ __forceinline__ uint32_t rht_pack4(float4 v, float m, int& sum) {
    const int q0 = quantize_rne(v.x, m), q1 = quantize_rne(v.y, m);
    const int q2 = quantize_rne(v.z, m), q3 = quantize_rne(v.w, m);
    sum += q0 + q1 + q2 + q3;
    return uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
           (uint32_t(uint8_t(int8_t(q2))) << 16) | (uint32_t(uint8_t(int8_t(q3))) << 24);
}


__device__ __forceinline__ float4 rht_signed4(float4 v,unsigned bits) {
    return {__uint_as_float(__float_as_uint(v.x) ^ (bits << 31)),
            __uint_as_float(__float_as_uint(v.y) ^ ((bits & 2u) << 30)),
            __uint_as_float(__float_as_uint(v.z) ^ ((bits & 4u) << 29)),
            __uint_as_float(__float_as_uint(v.w) ^ ((bits & 8u) << 28))};
}

// Five warps share a row. The sum barrier protects the maxima until all
// readers finish. The next maximum barrier likewise protects the sums.
struct RhtFive {
    float maxima[5];
    int sums[5];
    __device__ __forceinline__ float peak(float m) {
        m = rht_warp_amax(m);
        if (!(threadIdx.x%32)) maxima[threadIdx.x/32] = m;
        __syncthreads();
        return fmaxf(fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3])),maxima[4]);
    }
    __device__ __forceinline__ void finish(RhtRows out,unsigned row,float m,int sum) {
        const unsigned lane = threadIdx.x%32;
        sum = __reduce_add_sync(0xffffffffu,sum);
        if (!lane) sums[threadIdx.x/32] = sum;
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        // Fixed offsets avoid keeping a lane-indexed address live across both rows.
        if (!threadIdx.x) {
            out.xamax[row] = m;
            out.xsum[row] = sums[0] + sums[1] + sums[2] + sums[3] + sums[4];
        }
#else
        if (threadIdx.x < 32) {
            sum = __reduce_add_sync(0xffffffffu,lane < 5 ? sums[lane] : 0);
            if (!lane) {
                out.xamax[row] = m;
                out.xsum[row] = sum;
            }
        }
#endif
    }
};

// Aligned FP32, five 512-wide transforms. Consecutive lanes write
// consecutive packed INT8 words, with no inter-lane transpose.
__device__ __forceinline__ void rht_pair(MatrixView x,const uint8_t* signs,RhtRows out) {
    __shared__ RhtFive tile;
    const unsigned lane = threadIdx.x%32, q = threadIdx.x/32*128+lane;
    unsigned bits = 0;
#pragma unroll
    for (unsigned i=0; i<4; ++i)
        bits |= ((signs[q/2+16*i] >> (4*(lane%2))) & 15u) << (4*i);
#pragma unroll 1
    for (unsigned row=2*blockIdx.x; row<2*blockIdx.x+2 && row<x.rows; ++row) {
        const auto* src = reinterpret_cast<const float4*>(
            static_cast<const uint8_t*>(x.data)+uint64_t(row)*x.stride_bytes)+q;
        float4 v[4];
#pragma unroll
        for (unsigned i=0; i<4; ++i)
            v[i] = rht_warp128(rht_signed4(__ldcs(src+32*i),bits>>(4*i)),lane);
#pragma unroll
        for (unsigned i=0; i<4; i+=2) {
            const float4 a = v[i];
            v[i] = rht_add4(a,v[i+1]);
            v[i+1] = rht_sub4(a,v[i+1]);
        }
#pragma unroll
        for (unsigned i=0; i<2; ++i) {
            const float4 a = v[i];
            v[i] = rht_add4(a,v[i+2]);
            v[i+2] = rht_sub4(a,v[i+2]);
        }
        const float m = tile.peak(fmaxf(fmaxf(rht_amax4(v[0]),rht_amax4(v[1])),
                                         fmaxf(rht_amax4(v[2]),rht_amax4(v[3]))));
        auto* dst = reinterpret_cast<unsigned*>(out.xq+uint64_t(row)*2560)+q;
        int sum = 0;
#pragma unroll
        for (unsigned i=0; i<4; ++i) __stcs(dst+32*i,rht_pack4(v[i],m,sum));
        tile.finish(out,row,m,sum);
    }
}

__global__ __launch_bounds__(160, hdlab::sm90_relax_blocks(sm120_min_blocks(8)))
void rht_reg512_pair_kernel(MatrixView input,const uint8_t* signs,RhtRows x,
                            uint32_t* counters,uint64_t count,const uint32_t* skip) {
    if (skip && *skip) return;
    if (!blockIdx.x)
        for (uint64_t i=threadIdx.x; i<count; i+=160) counters[i] = 0;
    rht_pair(input,signs,x);
}
#endif

// Register-resident RHT + INT8 quant for K % 512 == 0, K <= 8192, rot_in <= 512 (all N).
// Each warp owns one 512-element block in 4 float4 registers (0 y4 SMEM, 2 barriers).
__global__ __launch_bounds__(512)
void rht_reg512_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                       RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float maxima[16];
    __shared__ int sums[16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row = blockIdx.x;
    const unsigned nwarps = blockDim.x >> 5;
    if (!row && count)
        for (uint64_t i = tid; i < count; i += blockDim.x) counters[i] = 0;
    const unsigned base4 = warp * 128u;
    float4 v0, v1, v2, v3;
    rht_warp512_load<false>(input, w, row, base4, lane, v0, v1, v2, v3);
    float m = fmaxf(fmaxf(amax4(v0), amax4(v1)), fmaxf(amax4(v2), amax4(v3)));
    m = rht_block_max(m, warp, lane, nwarps, maxima);
    int sum = 0;
    auto* dst4 = reinterpret_cast<uint32_t*>(x.xq + size_t(row) * x.stride);
    dst4[base4 + lane] = pack_quant4(v0, m, sum);
    dst4[base4 + 32u + lane] = pack_quant4(v1, m, sum);
    dst4[base4 + 64u + lane] = pack_quant4(v2, m, sum);
    dst4[base4 + 96u + lane] = pack_quant4(v3, m, sum);
    rht_block_finish(sum, m, row, tid, warp, lane, nwarps, sums, x);
}

// Register-resident RHT + INT8 quant for 8192 < K <= 24576, K % 512 == 0, rot_in <= 512 (all N).
// Wide decode distributes up to 48 blocks over 32 warps (at most two per warp).
template<unsigned Warps, class Input = MatrixView>
__global__ __launch_bounds__(Warps * 32, 1)
void rht_reg512_wide_kernel(Input input, const __grid_constant__ Sm80Weight w,
                            RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float maxima[Warps];
    __shared__ int sums[Warps];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row = blockIdx.x;
    if (!row && count)
        for (uint64_t i = tid; i < count; i += Warps * 32u) counters[i] = 0;
    const unsigned nblocks = input.columns >> 9;
    const unsigned base0 = warp * 128u;
    float4 v0, v1, v2, v3;
    rht_warp512_load<false>(input, w, row, base0, lane, v0, v1, v2, v3);
    float m = fmaxf(fmaxf(amax4(v0), amax4(v1)), fmaxf(amax4(v2), amax4(v3)));
    const bool has1 = (warp + Warps) < nblocks;
    float4 u0{}, u1{}, u2{}, u3{};
    const unsigned base1 = (warp + Warps) * 128u;
    if (has1) {
        rht_warp512_load<false>(input, w, row, base1, lane, u0, u1, u2, u3);
        m = fmaxf(m, fmaxf(fmaxf(amax4(u0), amax4(u1)), fmaxf(amax4(u2), amax4(u3))));
    }
    const bool has2 = Warps == 16u && (warp + 32u) < nblocks;
    float4 w0{}, w1{}, w2{}, w3{};
    const unsigned base2 = (warp + 32u) * 128u;
    if (has2) {
        rht_warp512_load<false>(input, w, row, base2, lane, w0, w1, w2, w3);
        m = fmaxf(m, fmaxf(fmaxf(amax4(w0), amax4(w1)), fmaxf(amax4(w2), amax4(w3))));
    }
    m = rht_block_max(m, warp, lane, Warps, maxima);
    int sum = 0;
    auto* dst4 = reinterpret_cast<uint32_t*>(x.xq + size_t(row) * x.stride);
    dst4[base0 + lane] = pack_quant4(v0, m, sum);
    dst4[base0 + 32u + lane] = pack_quant4(v1, m, sum);
    dst4[base0 + 64u + lane] = pack_quant4(v2, m, sum);
    dst4[base0 + 96u + lane] = pack_quant4(v3, m, sum);
    if (has1) {
        dst4[base1 + lane] = pack_quant4(u0, m, sum);
        dst4[base1 + 32u + lane] = pack_quant4(u1, m, sum);
        dst4[base1 + 64u + lane] = pack_quant4(u2, m, sum);
        dst4[base1 + 96u + lane] = pack_quant4(u3, m, sum);
    }
    if (has2) {
        dst4[base2 + lane] = pack_quant4(w0, m, sum);
        dst4[base2 + 32u + lane] = pack_quant4(w1, m, sum);
        dst4[base2 + 64u + lane] = pack_quant4(w2, m, sum);
        dst4[base2 + 96u + lane] = pack_quant4(w3, m, sum);
    }
    rht_block_finish(sum, m, row, tid, warp, lane, Warps, sums, x);
}

// Register-resident RHT + INT8 quant for K == 4096, rot_in == 4096 (all N, any rows).
// 8 warps (256 threads): steps 1..256 in registers, steps 512..2048 via 3 compact SMEM exchanges.
__global__ __launch_bounds__(256, 2)
void rht_reg4096_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                        RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float4 ex[2][8][128];
    __shared__ float maxima[16];
    __shared__ int sums[16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row = blockIdx.x;
    if (!row && count)
        for (uint64_t i = tid; i < count; i += 256u) counters[i] = 0;

    float4 v[4];
    rht_warp512_load<true>(input, w, row, warp * 128u, lane, v[0], v[1], v[2], v[3]);

    auto f4_add = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    auto f4_sub = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };

    // 3 butterfly stages across 8 warps: stride d = 1 (512), 2 (1024), 4 (2048)
    #pragma unroll
    for (unsigned sidx = 0; sidx < 3u; ++sidx) {
        const unsigned d = 1u << sidx;
        const bool upper = (warp & d) != 0u;
        const unsigned buf = sidx & 1u;
        #pragma unroll
        for (unsigned c = 0; c < 4u; ++c)
            ex[buf][warp][c * 32u + lane] = v[c];
        __syncthreads();
        const unsigned peer = warp ^ d;
        #pragma unroll
        for (unsigned c = 0; c < 4u; ++c) {
            const float4 pv = ex[buf][peer][c * 32u + lane];
            v[c] = upper ? f4_sub(pv, v[c]) : f4_add(v[c], pv);
        }
        __syncthreads();
    }

    const float peak = fmaxf(fmaxf(amax4(v[0]), amax4(v[1])), fmaxf(amax4(v[2]), amax4(v[3])));
    const float m = rht_block_max(peak, warp, lane, 8u, maxima);
    int sum = 0;
    auto* dst4 = reinterpret_cast<uint32_t*>(x.xq + size_t(row) * x.stride) + warp * 128u;
    #pragma unroll
    for (unsigned c = 0; c < 4u; ++c)
        dst4[c * 32u + lane] = pack_quant4(v[c], m, sum);
    rht_block_finish(sum, m, row, tid, warp, lane, 8u, sums, x);
}

// Register-resident RHT + INT8 quant for K % 1024 == 0, K <= 8192, rot_in == 1024.
// Steps 1..256 execute in registers; step 512 exchanges only half the vector through SMEM.
__global__ __launch_bounds__(512)
void rht_reg1024_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                        RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float4 ex[8][2][64];
    __shared__ float maxima[16];
    __shared__ int sums[16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row = blockIdx.x;
    const unsigned nwarps = blockDim.x >> 5;
    if (!row && count)
        for (uint64_t i = tid; i < count; i += blockDim.x) counters[i] = 0;
    float4 v0, v1, v2, v3;
    rht_warp512_load<true>(input, w, row, warp * 128u, lane, v0, v1, v2, v3);
    const unsigned pair = warp >> 1, side = warp & 1u;
    if (!side) {
        ex[pair][0][lane] = v2;
        ex[pair][0][32u + lane] = v3;
    } else {
        ex[pair][1][lane] = v0;
        ex[pair][1][32u + lane] = v1;
    }
    __syncthreads();
    float4 r0, r1, r2, r3;
    if (!side) {
        const float4 b0 = ex[pair][1][lane];
        const float4 b1 = ex[pair][1][32u + lane];
        r0 = add4(v0, b0); r2 = sub4(v0, b0);
        r1 = add4(v1, b1); r3 = sub4(v1, b1);
    } else {
        const float4 a2 = ex[pair][0][lane];
        const float4 a3 = ex[pair][0][32u + lane];
        r0 = add4(a2, v2); r2 = sub4(a2, v2);
        r1 = add4(a3, v3); r3 = sub4(a3, v3);
    }
    float m = fmaxf(fmaxf(amax4(r0), amax4(r1)), fmaxf(amax4(r2), amax4(r3)));
    m = rht_block_max(m, warp, lane, nwarps, maxima);
    int sum = 0;
    auto* dst4 = reinterpret_cast<uint32_t*>(x.xq + size_t(row) * x.stride);
    const unsigned dst_base = pair * 256u + side * 64u + lane;
    dst4[dst_base] = pack_quant4(r0, m, sum);
    dst4[dst_base + 32u] = pack_quant4(r1, m, sum);
    dst4[dst_base + 128u] = pack_quant4(r2, m, sum);
    dst4[dst_base + 160u] = pack_quant4(r3, m, sum);
    rht_block_finish(sum, m, row, tid, warp, lane, nwarps, sums, x);
}

// Register-resident RHT + INT8 quant for rot_in == 2048 (K % 2048 == 0, K <= 6144)
// and rot_in == 4096 (K == 4096). Single 4-warp transpose replaces 13 SMEM passes & 7 barriers.
template<bool Rot4096, bool Stream = false>
__global__ __launch_bounds__(Rot4096 ? 256 : 384)
void rht_reg2048_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                        RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float4 tr[3][4][4][32];
    __shared__ float maxima[16];
    __shared__ int sums[16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, row = blockIdx.x;
    const unsigned nwarps = blockDim.x >> 5;
    if (!row && count)
        for (uint64_t i = tid; i < count; i += blockDim.x) counters[i] = 0;
    float4 v0, v1, v2, v3;
    rht_warp512_load<true, Stream>(input, w, row, warp * 128u, lane, v0, v1, v2, v3);
    const unsigned grp = warp >> 2, sub = warp & 3u;
    tr[grp][sub][0][lane] = v0;
    tr[grp][sub][1][lane] = v1;
    tr[grp][sub][2][lane] = v2;
    tr[grp][sub][3][lane] = v3;
    __syncthreads();
    float4 a0 = tr[grp][0][sub][lane];
    float4 a1 = tr[grp][1][sub][lane];
    float4 a2 = tr[grp][2][sub][lane];
    float4 a3 = tr[grp][3][sub][lane];
    {
        const float4 t0 = add4(a0, a1), t1 = sub4(a0, a1);
        const float4 t2 = add4(a2, a3), t3 = sub4(a2, a3);
        a0 = add4(t0, t2); a2 = sub4(t0, t2);
        a1 = add4(t1, t3); a3 = sub4(t1, t3);
    }
    if constexpr (Rot4096) {
        // K == 4096 uses grp in {0, 1}; tr[2] is untouched so no extra pre-write sync is needed.
        if (!grp) {
            tr[2][0][sub][lane] = a2;
            tr[2][1][sub][lane] = a3;
        } else {
            tr[2][2][sub][lane] = a0;
            tr[2][3][sub][lane] = a1;
        }
        __syncthreads();
        float4 r0, r1, r2, r3;
        if (!grp) {
            const float4 b0 = tr[2][2][sub][lane];
            const float4 b1 = tr[2][3][sub][lane];
            r0 = add4(a0, b0); r2 = sub4(a0, b0);
            r1 = add4(a1, b1); r3 = sub4(a1, b1);
        } else {
            const float4 p2 = tr[2][0][sub][lane];
            const float4 p3 = tr[2][1][sub][lane];
            r0 = add4(p2, a2); r2 = sub4(p2, a2);
            r1 = add4(p3, a3); r3 = sub4(p3, a3);
        }
        float m = fmaxf(fmaxf(amax4(r0), amax4(r1)), fmaxf(amax4(r2), amax4(r3)));
        m = rht_block_max(m, warp, lane, nwarps, maxima);
        int sum = 0;
        auto* dst4 = reinterpret_cast<uint32_t*>(x.xq + size_t(row) * x.stride);
        const unsigned dst_base = grp * 256u + sub * 32u + lane;
        dst4[dst_base] = pack_quant4(r0, m, sum);
        dst4[dst_base + 128u] = pack_quant4(r1, m, sum);
        dst4[dst_base + 512u] = pack_quant4(r2, m, sum);
        dst4[dst_base + 640u] = pack_quant4(r3, m, sum);
        rht_block_finish(sum, m, row, tid, warp, lane, nwarps, sums, x);
    } else {
        float m = fmaxf(fmaxf(amax4(a0), amax4(a1)), fmaxf(amax4(a2), amax4(a3)));
        if constexpr (Stream) {
            // Absolute maxima have nonnegative FP32 encodings. Two warp REDUX
            // operations replace the shuffle trees without changing the scale.
            const unsigned peak = __reduce_max_sync(0xffffffffu, isnan(m) ? 0u : __float_as_uint(m));
            if (!lane) maxima[warp] = __uint_as_float(peak);
            __syncthreads();
            const unsigned bits = lane < nwarps ? __float_as_uint(maxima[lane]) : 0u;
            m = __uint_as_float(__reduce_max_sync(0xffffffffu, bits));
        } else {
            m = rht_block_max(m, warp, lane, nwarps, maxima);
        }
        int sum = 0;
        auto* dst4 = reinterpret_cast<uint32_t*>(x.xq + size_t(row) * x.stride);
        const unsigned dst_base = grp * 512u + sub * 32u + lane;
        auto store = [&](unsigned offset, float4 v) {
            if constexpr (Stream) {
                int unused = 0;
                const uint32_t packed = pack_quant4(v, m, unused);
                __stcs(dst4 + dst_base + offset, packed);
                sum = __dp4a(int(packed), 0x01010101, sum);
            } else {
                dst4[dst_base + offset] = pack_quant4(v, m, sum);
            }
        };
        store(0, a0);
        store(128, a1);
        store(256, a2);
        store(384, a3);
        rht_block_finish(sum, m, row, tid, warp, lane, nwarps, sums, x);
    }
}

// One block owns the entire row. Vectorized float4 + warp-128 register butterfly
// eliminates SMEM steps <= 64 and packs 4 int8s per store.
__global__ __launch_bounds__(512)
void rht_small_n_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                        RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float4 y4[1536];
    __shared__ float maxima[16];
    __shared__ int sums[16];
    const unsigned tid = threadIdx.x, lane = tid & 31u, row = blockIdx.x;
    if (!row && count)
        for (uint64_t i = tid; i < count; i += 512) counters[i] = 0;
    const unsigned cols = input.columns;
    const unsigned cols4 = cols >> 2, stride4 = x.stride >> 2;
    const bool fast_vec = !(cols & 3u) && !(x.stride & 3u) &&
                          (w.rot_in <= 128u || !(cols & 127u));
    if (fast_vec) {
        const bool aligned_f32 = input.dtype == Dtype::F32 &&
                                 !(uintptr_t(input.data) & 15u) && !(input.stride_bytes & 15u);
        const auto* src4 = aligned_f32
            ? reinterpret_cast<const float4*>(static_cast<const uint8_t*>(input.data) +
                                              size_t(row) * input.stride_bytes)
            : nullptr;
        const uint8_t* signs = w.rot_in > 1 ? w.data + w.in_offset() : nullptr;
        float m = 0.f;
        const unsigned lim4 = (w.rot_in > 128u) ? cols4 : stride4;
        // Loop in full 512-thread iterations so warp_hadamard_128 always has full active warps.
        const unsigned trips = ceil_div(lim4, 512u);
        for (unsigned it = 0; it < trips; ++it) {
            const unsigned q = it * 512u + tid;
            float4 v{0.f, 0.f, 0.f, 0.f};
            if (q < cols4) {
                if (src4) v = __ldg(src4 + q);
                else {
                    const unsigned i = q << 2;
                    v = {quant::input_at(input, row, i), quant::input_at(input, row, i + 1),
                         quant::input_at(input, row, i + 2), quant::input_at(input, row, i + 3)};
                }
                if (signs) v = apply_signs4(v, signs, q);
            }
            v = warp_hadamard_128(v, w.rot_in);
            if (q < lim4) {
                y4[q] = v;
                if (w.rot_in <= 128u && q < cols4) {
                    m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            }
        }
        if (w.rot_in > 128u) {
            __syncthreads();
            for (unsigned step4 = 32u; step4 < (w.rot_in >> 2); step4 *= 2u) {
                for (unsigned j = tid; j < cols4 / 2u; j += 512u) {
                    const unsigned i = 2u * j - (j & (step4 - 1u));
                    const float4 a = y4[i], b = y4[i + step4];
                    y4[i] = {__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                             __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w)};
                    y4[i + step4] = {__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y),
                                     __fsub_rn(a.z, b.z), __fsub_rn(a.w, b.w)};
                }
                __syncthreads();
            }
            for (unsigned q = tid; q < cols4; q += 512u) {
                const float4 v = y4[q];
                m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        for (unsigned d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        if (!lane) maxima[tid >> 5] = m;
        __syncthreads();
        m = maxima[lane & 15u];
        for (unsigned d = 8; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        int sum = 0;
        auto* dst4 = reinterpret_cast<uint32_t*>(x.xq + size_t(row) * x.stride);
        for (unsigned q = tid; q < stride4; q += 512u) {
            dst4[q] = q < cols4 ? pack_quant4(y4[q], m, sum) : 0u;
        }
        sum = __reduce_add_sync(0xffffffffu, sum);
        if (!lane) sums[tid >> 5] = sum;
        __syncthreads();
        if (tid < 32) {
            sum = __reduce_add_sync(0xffffffffu, lane < 16 ? sums[lane] : 0);
            if (!tid) {
                x.xsum[row] = sum;
                x.xamax[row] = m;
            }
        }
        return;
    }
    float* y = reinterpret_cast<float*>(y4);
    for (unsigned i = tid; i < x.stride; i += 512) {
        float a = 0;
        if (i < cols) {
            a = quant::input_at(input, row, i);
            if (w.rot_in > 1) a = fneg_if(a, w.data + w.in_offset(), i);
        }
        y[i] = warp_hadamard(a, w.rot_in);
    }
    __syncthreads();
    for (unsigned step = 32; step < w.rot_in; step *= 2) {
        for (unsigned j = tid; j < cols / 2; j += 512) {
            const unsigned i = 2 * j - (j & (step - 1));
            const float a = y[i], b = y[i + step];
            y[i] = __fadd_rn(a, b);
            y[i + step] = __fsub_rn(a, b);
        }
        __syncthreads();
    }
    float m = 0;
    for (unsigned i = tid; i < cols; i += 512) m = fmaxf(m, fabsf(y[i]));
    for (unsigned d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    if (!lane) maxima[tid / 32] = m;
    __syncthreads();
    m = maxima[lane % 16];
    for (unsigned d = 8; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    int sum = 0;
    for (unsigned i = tid; i < x.stride; i += 512) {
        const int v = i < cols ? quantize_rne(y[i], m) : 0;
        x.xq[size_t(row) * x.stride + i] = int8_t(v);
        sum += v;
    }
    sum = __reduce_add_sync(0xffffffff, sum);
    if (!lane) sums[tid / 32] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = __reduce_add_sync(0xffffffff, lane < 16 ? sums[lane] : 0);
        if (!tid) {
            x.xsum[row] = sum;
            x.xamax[row] = m;
        }
    }
}

__device__ __forceinline__ int plain8_dot(uint4 a, uint4 b, int d) {
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(d) : "r"(a.x), "r"(b.x));
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(d) : "r"(a.y), "r"(b.y));
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(d) : "r"(a.z), "r"(b.z));
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(d) : "r"(a.w), "r"(b.w));
    return d;
}

// Reduce four K lanes while scattering four packet sums to their owners.
__device__ __forceinline__ int plain8_reduce(int a, int b, int c, int d) {
    const bool odd = threadIdx.x & 1;
    const int lo = (odd ? b : a) + __shfl_xor_sync(0xffffffff, odd ? a : b, 1);
    const int hi = (odd ? d : c) + __shfl_xor_sync(0xffffffff, odd ? c : d, 1);
    const bool upper = threadIdx.x & 2;
    return (upper ? hi : lo) + __shfl_xor_sync(0xffffffff, upper ? lo : hi, 2);
}

// Spread the eight 16-row groups over distinct banks on the warp store.
// Contiguous epilogue reads still visit each bank exactly once.
__device__ __forceinline__ unsigned dot_index(unsigned r) {
    return r ^ ((r / 32) * 4);
}

template<unsigned N>
__device__ __forceinline__ void plain8_accumulate(const Sm80Weight& w, unsigned block,
        RhtRows x, unsigned begin, unsigned end, int (&dots)[N][128]) {
    const unsigned tid = threadIdx.x, lane = tid % 32, packet = tid / 32 * 4;
    // [128-row block][K/64][16 packets][8 row groups][4 K lanes].
    const auto* p = reinterpret_cast<const uint4*>(w.data) +
        uint64_t(block) * x.stride * 8 + packet * 32 + lane;
    // At eight tokens process two packets at a time to cap the live
    // accumulators at sixteen. Each weight vector is still read once.
    constexpr unsigned packets = N == 8 ? 2 : 4;
#pragma unroll 1
    for (unsigned first = 0; first < 4; first += packets) {
        int acc[N][packets]{};
#pragma unroll (N == 1 ? 2 : 1)
        for (unsigned k = begin; k < end; ++k) {
            uint4 a[packets];
#pragma unroll
            for (unsigned j = 0; j < packets; ++j) a[j] = __ldcs(p + k * 512 + (first + j) * 32);
#pragma unroll
            for (unsigned t = 0; t < N; ++t) {
                // Reuse row zero for inactive tokens so every load is in bounds.
                const unsigned off = (t < x.rows ? t : 0) * x.stride + k * 64 + lane % 4 * 16;
                const auto b = __ldg(reinterpret_cast<const uint4*>(x.xq + off));
#pragma unroll
                for (unsigned j = 0; j < packets; ++j) acc[t][j] = plain8_dot(a[j], b, acc[t][j]);
            }
        }
        const unsigned r = lane / 4 * 16 + packet + first + lane % 4;
#pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            if constexpr (packets == 4) {
                dots[t][dot_index(r)] = plain8_reduce(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
            } else {
                const int a = acc[t][0], b = acc[t][1];
                const int pair = (lane & 1 ? b : a) + __shfl_xor_sync(0xffffffff, lane & 1 ? a : b, 1);
                const int sum = pair + __shfl_xor_sync(0xffffffff, pair, 2);
                if (!(lane & 2)) dots[t][dot_index(r)] = sum;
            }
        }
    }
    __syncthreads();
}

// A plain8 packet plane interleaves eight 16-row groups. Each warp streams
// two rows in each group, with four lanes cooperating on each K64 slice.
// Keep the full 128-row rotation in one CTA, including for rot_out > 16.
__global__ __launch_bounds__(256, 4)
void plain8_wide_gemv(const __grid_constant__ SegTab table, RhtRows x, const uint32_t* skip) {
    if (skip && *skip) return;
    const auto& seg = table.segments[0];
    const auto& w = seg.weight;
    const unsigned tid = threadIdx.x, lane = tid % 32, packet = 2 * (tid / 32);
    const auto* p = reinterpret_cast<const uint4*>(w.data) +
                    uint64_t(blockIdx.x) * x.stride * 8 + packet * 32 + lane;
    const auto* b = reinterpret_cast<const uint4*>(x.xq) + lane % 4;
    int a0 = 0, a1 = 0;
#pragma unroll 4
    for (unsigned k = 0; k < x.stride / 64; ++k) {
        const uint4 w0 = __ldcs(p + k * 512), w1 = __ldcs(p + k * 512 + 32);
        const uint4 v = __ldg(b + k * 4);
        a0 = plain8_dot(w0, v, a0);
        a1 = plain8_dot(w1, v, a1);
    }
    const int pair = (lane & 1 ? a1 : a0) + __shfl_xor_sync(0xffffffff, lane & 1 ? a0 : a1, 1);
    const int sum = pair + __shfl_xor_sync(0xffffffff, pair, 2);
    __shared__ int dots[128];
    __shared__ float exchange[128];
    if (!(lane & 2)) dots[dot_index(lane / 4 * 16 + packet + lane % 2)] = sum;
    __syncthreads();
    const unsigned r = blockIdx.x * 128 + tid;
    float y = 0.f;
    if (tid < 128)
        y = warp_hadamard(epi_fitq_rne(dots[dot_index(tid)], x.xsum[0], x.xamax[0], w, r), w.rot_out);
    for (unsigned step = 32; step < w.rot_out; step *= 2) {
        if (tid < 128) exchange[tid] = y;
        __syncthreads();
        if (tid < 128) {
            const float peer = exchange[tid ^ step];
            y = tid & step ? __fsub_rn(peer, y) : __fadd_rn(y, peer);
        }
        __syncthreads();
    }
    if (tid < 128) {
        if (w.rot_out > 1) y = fneg_if(y, w.data + w.out_offset(), r);
        quant::write_output(seg.output, 0, r, y);
    }
}

template<unsigned N>
__global__ __launch_bounds__(128, hdlab::sm90_relax_blocks(8, 2))
void plain8_gemv_kernel(const __grid_constant__ SegTab table, RhtRows x, SplitK split,
                        const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ int dots[N][128];
    __shared__ float gate[N][128], exchange[128];
    __shared__ uint32_t last;
    unsigned chunk = blockIdx.x, index = 0;
    while (chunk >= ceil_div(table.segments[index].output.columns, M_CTA)) {
        const auto& prior = table.segments[index++];
        chunk -= ceil_div(prior.output.columns, M_CTA);
        if (split.splits > 1)
            split.ws += uint64_t(prior.weight.layout.rows) * x.rows * split.splits;
    }
    const auto& seg = table.segments[index];
    const auto& w = seg.weight;
    const unsigned tid = threadIdx.x, count = passes(seg, chunk);
    const unsigned begin = (x.stride / 64) * blockIdx.z / split.splits;
    const unsigned end = (x.stride / 64) * (blockIdx.z + 1) / split.splits;
    if (split.splits > 1) {
        for (unsigned pass = 0; pass < count; ++pass) {
            const auto part = slice(seg, chunk, pass);
            plain8_accumulate(w, part.base / 128, x, begin, end, dots);
            const unsigned r = part.base + tid;
            if (part.contains(r))
                for (unsigned t = 0; t < x.rows; ++t)
                    split.ws[(uint64_t(blockIdx.z) * x.rows + t) * w.layout.rows + r] = dots[t][dot_index(tid)];
            __syncthreads();
        }
        if (!arrive(split.cnt + blockIdx.x, split.splits, last)) return;
        reset_counter(split.cnt + blockIdx.x);
    }
    for (unsigned pass = 0; pass < count; ++pass) {
        const auto part = slice(seg, chunk, pass);
        const unsigned r = part.base + tid;
        if (split.splits == 1) plain8_accumulate(w, part.base / 128, x, begin, end, dots);
        for (unsigned t = 0; t < x.rows; ++t) {
            float y = 0;
            if (part.contains(r)) {
                int acc = 0;
                if (split.splits == 1) acc = dots[t][dot_index(tid)];
                else {
#pragma unroll 4
                    for (unsigned k = 0; k < split.splits; ++k)
                        acc += split.ws[(uint64_t(k) * x.rows + t) * w.layout.rows + r];
                }
                y = epi_fitq_rne(acc, x.xsum[t], x.xamax[t], w, r);
            }
            y = warp_hadamard(y, w.rot_out);
            for (unsigned step = 32; step < w.rot_out; step *= 2) {
                exchange[tid] = y;
                __syncthreads();
                const float b = exchange[tid ^ step];
                y = tid & step ? __fsub_rn(b, y) : __fadd_rn(y, b);
                __syncthreads();
            }
            if (part.contains(r)) {
                if (w.rot_out > 1) y = fneg_if(y, w.data + w.out_offset(), r);
                if (seg.swiglu) {
                    if (!pass) { gate[t][r - part.first] = y; continue; }
                    y = OptionalSwiGLU{seg.weight.clamp_limit}.combine(gate[t][r - part.first], y);
                }
                quant::write_output(seg.output, t, r - (pass ? seg.output.columns : 0), y);
            }
        }
        __syncthreads();
    }
}

// 4-way in-CTA K-split accumulation into static SMEM dots[4][N][128].
template<unsigned N>
__device__ __forceinline__ void plain8_accumulate_k4(const Sm80Weight& w, unsigned block,
        RhtRows x, unsigned begin, unsigned end, int (&dots)[4][N][128]) {
    const unsigned ltid = threadIdx.x & 127u;
    const unsigned lane = ltid % 32, packet = ltid / 32 * 4;
    const auto* p = reinterpret_cast<const uint4*>(w.data) +
        uint64_t(block) * x.stride * 8 + packet * 32 + lane;
    constexpr unsigned packets = N == 8 ? 2 : 4;
#pragma unroll 1
    for (unsigned first = 0; first < 4; first += packets) {
        int acc[N][packets]{};
#pragma unroll (N == 1 ? 2 : 1)
        for (unsigned k = begin + (threadIdx.x >> 7); k < end; k += 4) {
            uint4 a[packets];
#pragma unroll
            for (unsigned j = 0; j < packets; ++j) a[j] = __ldcs(p + k * 512 + (first + j) * 32);
#pragma unroll
            for (unsigned t = 0; t < N; ++t) {
                const unsigned off = (t < x.rows ? t : 0) * x.stride + k * 64 + lane % 4 * 16;
                const auto b = __ldg(reinterpret_cast<const uint4*>(x.xq + off));
#pragma unroll
                for (unsigned j = 0; j < packets; ++j) acc[t][j] = plain8_dot(a[j], b, acc[t][j]);
            }
        }
        const unsigned r = lane / 4 * 16 + packet + first + lane % 4;
        const unsigned g = threadIdx.x >> 7;
#pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            if constexpr (packets == 4) {
                dots[g][t][dot_index(r)] = plain8_reduce(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
            } else {
                const int a = acc[t][0], b = acc[t][1];
                const int pair = (lane & 1 ? b : a) + __shfl_xor_sync(0xffffffff, lane & 1 ? a : b, 1);
                const int sum = pair + __shfl_xor_sync(0xffffffff, pair, 2);
                if (!(lane & 2)) dots[g][t][dot_index(r)] = sum;
            }
        }
    }
    __syncthreads();
}

// 4-way in-CTA K-split plain8 GEMV for non-SwiGLU projections (512 threads = 4 K-groups).
// Eliminates global Split-K on gdn_f and cuts splits 4x on gdn_no/qsa_f/qsa_o/MLA/TP shards.
// At N >= 4 all four 128-thread groups run Split-K stores, combines, and rot_out Hadamards
// for 4 tokens in parallel, cutting 512t epilogue barriers 3.5x at n=7 (28 -> 8).
template<unsigned N, bool Split>
__global__ __launch_bounds__(512, 2)
void plain8_gemv_k4_kernel(const __grid_constant__ SegTab table, RhtRows x, SplitK split,
                           const uint32_t* skip) {
    if (skip && *skip) return;
    constexpr unsigned ep_groups = N == 1 ? 1u : 4u;
    __shared__ int dots[4][N][128];
    __shared__ float exchange[ep_groups][128];
    __shared__ uint32_t last;
    unsigned chunk = blockIdx.x, index = 0;
    while (chunk >= ceil_div(table.segments[index].output.columns, M_CTA)) {
        const auto& prior = table.segments[index++];
        chunk -= ceil_div(prior.output.columns, M_CTA);
        if constexpr (Split)
            split.ws += uint64_t(prior.weight.layout.rows) * x.rows * split.splits;
    }
    const auto& seg = table.segments[index];
    const auto& w = seg.weight;
    const unsigned begin = Split ? (x.stride / 64) * blockIdx.z / split.splits : 0u;
    const unsigned end = Split ? (x.stride / 64) * (blockIdx.z + 1) / split.splits : (x.stride / 64);
    plain8_accumulate_k4<N>(w, chunk, x, begin, end, dots);
    const unsigned grp = N == 1 ? 0u : (threadIdx.x >> 7);
    const unsigned ltid = N == 1 ? threadIdx.x : (threadIdx.x & 127u);
    const unsigned r = chunk * M_CTA + ltid;
    const bool lane_ok = (N == 1 ? (threadIdx.x < 128u) : true) && r < seg.output.columns;
    constexpr unsigned passes = (N + ep_groups - 1u) / ep_groups;
    if constexpr (Split) {
#pragma unroll 1
        for (unsigned p_it = 0; p_it < passes; ++p_it) {
            const unsigned t = p_it * ep_groups + grp;
            if (lane_ok && t < x.rows) {
                const unsigned di = dot_index(ltid & 127u);
                const int sum = dots[0][t][di] + dots[1][t][di] +
                                dots[2][t][di] + dots[3][t][di];
                split.ws[(uint64_t(blockIdx.z) * x.rows + t) * w.layout.rows + r] = sum;
            }
        }
        if (!arrive(split.cnt + blockIdx.x, split.splits, last)) return;
        reset_counter(split.cnt + blockIdx.x);
    }
    auto emit_token = [&](unsigned t) {
        const bool active = (N == 1 ? (threadIdx.x < 128u) : true) && t < x.rows;
        float y = 0.f;
        if (active && lane_ok) {
            int acc = 0;
            if constexpr (!Split) {
                const unsigned di = dot_index(ltid & 127u);
                acc = dots[0][t][di] + dots[1][t][di] +
                      dots[2][t][di] + dots[3][t][di];
            } else {
#pragma unroll 4
                for (unsigned k = 0; k < split.splits; ++k)
                    acc += split.ws[(uint64_t(k) * x.rows + t) * w.layout.rows + r];
            }
            y = epi_fitq_rne(acc, x.xsum[t], x.xamax[t], w, r);
        }
        if (active) y = warp_hadamard(y, w.rot_out);
        for (unsigned step = 32; step < w.rot_out; step *= 2) {
            if (active) exchange[grp][ltid] = y;
            __syncthreads();
            if (active) {
                const float b = exchange[grp][ltid ^ step];
                y = (ltid & step) ? __fsub_rn(b, y) : __fadd_rn(y, b);
            }
            __syncthreads();
        }
        if (active && lane_ok) {
            if (w.rot_out > 1) y = fneg_if(y, w.data + w.out_offset(), r);
            quant::write_output(seg.output, t, r, y);
        }
    };
    if constexpr (passes == 1u) {
        emit_token(grp);
    } else {
#pragma unroll 1
        for (unsigned p_it = 0; p_it < passes; ++p_it) {
            if (p_it * ep_groups >= x.rows) break;
            emit_token(p_it * ep_groups + grp);
        }
    }
}

#if HDLAB_FAST_FMAD
// Each 256-thread group covers all 128 rows and a disjoint range of K64 tiles.
// One group per CTA joins across grid Y. Two groups join locally.
__device__ __forceinline__ uint64_t plain8_evict_first() {
    uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
template<bool Evict>
__device__ __forceinline__ uint4 plain8_load(const uint4* p) {
    if constexpr (Evict) {
        uint4 v;
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(plain8_evict_first()));
        return v;
    } else {
        return __ldcs(p);
    }
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
template<unsigned Groups, bool Atomic = false, bool Wide = false>
#else
template<unsigned Groups, bool Atomic = false>
#endif
__device__ __forceinline__ void plain8_n1_pipeline(const SegTab& table,RhtRows x, int* partials = nullptr,
                                                   uint32_t* counters = nullptr) {
    unsigned chunk = blockIdx.x, index = 0;
    while (chunk >= table.segments[index].output.columns/M_CTA)
        chunk -= table.segments[index++].output.columns/M_CTA;
    const auto& seg = table.segments[index];
    const auto& w = seg.weight;
    const unsigned tid = threadIdx.x, lane = tid%32, packet = 2*(tid/32%8), group = tid/256;
    const unsigned tiles = x.stride/64;
    const unsigned part = Groups == 1 ? blockIdx.y : group;
    const unsigned parts = Groups == 1 ? gridDim.y : Groups;
    const unsigned first = tiles*part/parts, end = tiles*(part+1)/parts;
    const auto* p = reinterpret_cast<const uint4*>(w.data) +
                    uint64_t(chunk)*x.stride*8 + packet*32 + lane;
    const auto* b = reinterpret_cast<const uint4*>(x.xq)+lane%4;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    __shared__ int dots[Groups][128];
    __shared__ float exchange[128];
    if constexpr (Wide) {
        static_assert(Groups == 1);
        // Warp w owns packets 4w..4w+3. Each quad sums four K16 slices.
        const auto* base = p + packet*32;
        int acc[4] = {};
#pragma unroll 1
        for (unsigned k = first; k < end; ++k) {
            const uint4 v = __ldg(b+k*4);
            uint4 weights[4];
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                weights[j] = plain8_load<true>(base+k*512+j*32);
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                acc[j] = plain8_dot(weights[j],v,acc[j]);
        }
#pragma unroll
        for (unsigned j = 0; j < 4; j += 2) {
            const int pair = (lane&1 ? acc[j+1] : acc[j]) +
                __shfl_xor_sync(0xffffffffu,lane&1 ? acc[j] : acc[j+1],1);
            const int sum = pair + __shfl_xor_sync(0xffffffffu,pair,2);
            if (!(lane&2)) dots[0][dot_index(lane/4*16+2*packet+j+lane%2)] = sum;
        }
    } else
    {
        int a0 = 0, a1 = 0;
        uint4 next0 = plain8_load<Atomic>(p+first*512), next1 = plain8_load<Atomic>(p+first*512+32);
#pragma unroll 2
        for (unsigned k = first; k < end; ++k) {
            const uint4 w0 = next0, w1 = next1;
            if (k+1 < end) {
                next0 = plain8_load<Atomic>(p+(k+1)*512);
                next1 = plain8_load<Atomic>(p+(k+1)*512+32);
            }
            const uint4 v = __ldg(b+k*4);
            a0 = plain8_dot(w0,v,a0);
            a1 = plain8_dot(w1,v,a1);
        }
        const int pair = (lane&1 ? a1 : a0) + __shfl_xor_sync(0xffffffffu,lane&1 ? a0 : a1,1);
        const int sum = pair + __shfl_xor_sync(0xffffffffu,pair,2);
        if (!(lane&2)) dots[group][dot_index(lane/4*16+packet+lane%2)] = sum;
    }
#else
    int a0 = 0, a1 = 0;
    uint4 next0 = plain8_load<Atomic>(p+first*512), next1 = plain8_load<Atomic>(p+first*512+32);
#pragma unroll 2
    for (unsigned k = first; k < end; ++k) {
        const uint4 w0 = next0, w1 = next1;
        if (k+1 < end) {
            next0 = plain8_load<Atomic>(p+(k+1)*512);
            next1 = plain8_load<Atomic>(p+(k+1)*512+32);
        }
        const uint4 v = __ldg(b+k*4);
        a0 = plain8_dot(w0,v,a0);
        a1 = plain8_dot(w1,v,a1);
    }
    const int pair = (lane&1 ? a1 : a0) + __shfl_xor_sync(0xffffffffu,lane&1 ? a0 : a1,1);
    const int sum = pair + __shfl_xor_sync(0xffffffffu,pair,2);
    __shared__ int dots[Groups][128];
    __shared__ float exchange[128];
    if (!(lane&2)) dots[group][dot_index(lane/4*16+packet+lane%2)] = sum;
#endif
    __syncthreads();
    if constexpr (Groups == 1) {
        if constexpr (Atomic) {
            if (tid < M_CTA) atomicAdd(partials + blockIdx.x*M_CTA + tid, dots[0][dot_index(tid)]);
        } else if (tid < M_CTA)
            partials[(blockIdx.y * gridDim.x + blockIdx.x) * M_CTA + tid] = dots[0][dot_index(tid)];
        __threadfence();
        __syncthreads();
        __shared__ uint32_t is_last;
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&counters[blockIdx.x], 1u);
            is_last = (prev + 1u == gridDim.y);
            if (is_last) counters[blockIdx.x] = 0u;
        }
        __syncthreads();
        if (!is_last) return;
    }
    const unsigned r = chunk*M_CTA+tid;
    float y = 0.f;
    if (tid < M_CTA) {
        int dot = 0;
        if constexpr (Atomic) {
            int& sum_slot = partials[blockIdx.x*M_CTA + tid];
            dot = sum_slot;
            sum_slot = 0;
        } else if constexpr (Groups == 1) {
            for (unsigned sp = 0; sp < gridDim.y; ++sp)
                dot += partials[(sp * gridDim.x + blockIdx.x) * M_CTA + tid];
        } else {
            dot = dots[0][dot_index(tid)] + dots[1][dot_index(tid)];
        }
        y = warp_hadamard(epi_fitq_rne(dot,x.xsum[0],x.xamax[0],w,r),w.rot_out);
    }
    for (unsigned step = 32; step < w.rot_out; step *= 2) {
        if (tid < M_CTA) exchange[tid] = y;
        __syncthreads();
        if (tid < M_CTA) {
            const float peer = exchange[tid^step];
            y = tid&step ? __fsub_rn(peer,y) : __fadd_rn(y,peer);
        }
        __syncthreads();
    }
    if (tid < M_CTA) {
        if (w.rot_out > 1) y = fneg_if(y,w.data+w.out_offset(),r);
        quant::write_output(seg.output,0,r,y);
    }
}

__global__ __launch_bounds__(512,2)
void plain8_gemv_n1_wk2(const __grid_constant__ SegTab table,RhtRows x,const uint32_t* skip) {
    if (skip && *skip) return;
    plain8_n1_pipeline<2>(table,x);
}

template<bool Atomic>
__global__ __launch_bounds__(256, 5)
void plain8_gemv_n1_sk_atomic(const __grid_constant__ SegTab table, RhtRows x,
                              int* partials, uint32_t* counters, const uint32_t* skip) {
    if (skip && *skip) return;
    plain8_n1_pipeline<1, Atomic>(table, x, partials, counters);
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
template<bool Atomic>
__global__ __launch_bounds__(128, 8)
void plain8_gemv_n1_128t_sk_atomic(const __grid_constant__ SegTab table, RhtRows x,
                                   int* partials, uint32_t* counters, const uint32_t* skip) {
    if (skip && *skip) return;
    plain8_n1_pipeline<1, Atomic, true>(table, x, partials, counters);
}
#endif
#endif
