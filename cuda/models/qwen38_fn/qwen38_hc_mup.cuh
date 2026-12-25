#pragma once

// Included inside the production forward implementation for fast SM80 only.
namespace mup {
constexpr unsigned smem = 49152;
static constexpr unsigned C = 2560;
static constexpr unsigned K = 320;
static_assert(C == hidden && K == hc_rank && H4 == 4 * C);

__device__ __forceinline__ unsigned smem_u32(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16_ca(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ uint4 ldmat_x4(const void* p) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_u32(p)) : "memory");
    return v;
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], uint4 a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float fast_sig_approx(float x) {
    float e, y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(1.0f + e));
    return y;
}
__device__ __forceinline__ unsigned swz64(unsigned r, unsigned c8) { return (c8 ^ (r & 7u)) * 8u; }
__device__ __forceinline__ unsigned swz32(unsigned r, unsigned c4) { return (c4 ^ ((r >> 1) & 3u)) * 8u; }
__device__ __forceinline__ unsigned swz32_f4(unsigned loc, unsigned c) { return c ^ ((loc & 7u) << 2); }

template<bool WriteX, bool WritePack, bool DoRouter>
__global__ __launch_bounds__(256, hdlab::sm90_relax_blocks(3))
void hc_mup_mix_h4_kernel(const __nv_bfloat16* __restrict__ up,
                          const __nv_bfloat16* __restrict__ low,
                          const __nv_bfloat16* __restrict__ norm,
                          const __nv_bfloat16* __restrict__ router,
                          float* __restrict__ x_out, uint4* __restrict__ packed_out,
                          float* __restrict__ router_scale, unsigned N) {
    struct alignas(16) Stage {
        __nv_bfloat16 a[128][64];
        __nv_bfloat16 b[64][64];
    };
    static_assert(2 * sizeof(Stage) == smem);
    extern __shared__ __align__(16) unsigned char sm_raw[];
    Stage* stages = reinterpret_cast<Stage*>(sm_raw);

    const unsigned band = blockIdx.y & ~7u;
    const unsigned bidx = (blockIdx.y - band) * gridDim.x + blockIdx.x;
    const unsigned bx = (band + 8u <= gridDim.y) ? (bidx / 8u) : blockIdx.x;
    const unsigned by = (band + 8u <= gridDim.y) ? (band + (bidx & 7u)) : blockIdx.y;

    const unsigned c0 = bx * 32u, t0 = by * 64u;
    const unsigned rows = (t0 + 64u <= N) ? 64u : (N - t0);
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned wm = warp & 3u, wn = warp >> 2;
    const unsigned m_lane = lane >> 2, t4 = lane & 3u;
    const unsigned a_r0 = wm * 32u + (lane & 15u);
    const unsigned b_r0 = wn * 32u + (lane & 7u) + ((lane >> 4) * 8u);
    const unsigned l_r = tid >> 3, l_c8 = tid & 7u;
    const unsigned ln4 = tid & 3u, r0 = tid >> 2;

    auto issue = [&](unsigned k5, unsigned st) {
        const unsigned k0 = k5 * 64u + l_c8 * 8u;
#pragma unroll
        for (unsigned h = 0; h < 4u; ++h) {
            const unsigned r = h * 32u + l_r;
            // The fixed four-head matrix fits a 32-bit element offset.
            static_assert(size_t(4) * C * K <= UINT32_MAX);
            const size_t offset = (size_t(h) * C + c0 + l_r) * K + k0;
            cp16_cg(&stages[st].a[r][swz64(r, l_c8)], up + static_cast<unsigned>(offset));
        }
#pragma unroll
        for (unsigned s = 0; s < 2u; ++s) {
            const unsigned r = s * 32u + l_r;
            const unsigned rc = (r < rows) ? r : (rows - 1u);
            cp16_ca(&stages[st].b[r][swz64(r, l_c8)], low + size_t(t0 + rc) * K + k0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    issue(0, 0);
    float d[2][4][4]{};
    uint4 af[2][2], bf[2][2];
    constexpr unsigned K5 = K / 64u;

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (unsigned mi = 0; mi < 2u; ++mi) { const unsigned r = a_r0 + mi * 16u; af[0][mi] = ldmat_x4(&stages[0].a[r][swz64(r, lane >> 4)]); }
#pragma unroll
    for (unsigned ni = 0; ni < 2u; ++ni) { const unsigned r = b_r0 + ni * 16u; bf[0][ni] = ldmat_x4(&stages[0].b[r][swz64(r, (lane >> 3) & 1u)]); }

    // The last K tile uses stage zero. Reuse the final 16 KiB of stage
    // one for norm, leaving the first 32 KiB for four mixed head planes.
    auto* sm_nm = reinterpret_cast<__nv_bfloat16 (*)[4][32]>(sm_raw + 32768);

#pragma unroll
    for (unsigned k5 = 0; k5 < K5; ++k5) {
        const unsigned st = k5 & 1u, nst = st ^ 1u;
        if (k5 == 4u) {
            const unsigned rc = (r0 < rows) ? r0 : (rows - 1u);
#pragma unroll
            for (unsigned h = 0; h < 4u; ++h)
                cp16_cg(&sm_nm[r0][h][swz32(r0, ln4)], norm + (size_t(t0 + rc) * 4u + h) * C + c0 + ln4 * 8u);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
#pragma unroll
        for (unsigned kk = 0; kk < 4u; ++kk) {
            const unsigned cur = kk & 1u, nxt = cur ^ 1u;
            if (kk == 0u && k5 + 1 < K5) issue(k5 + 1u, nst);
            if (kk == 3u && k5 + 1 < K5) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
            }
            if (kk < 3u) {
                const unsigned k_off = (kk + 1u) * 2u;
#pragma unroll
                for (unsigned mi = 0; mi < 2u; ++mi) { const unsigned r = a_r0 + mi * 16u; af[nxt][mi] = ldmat_x4(&stages[st].a[r][swz64(r, k_off + (lane >> 4))]); }
#pragma unroll
                for (unsigned ni = 0; ni < 2u; ++ni) { const unsigned r = b_r0 + ni * 16u; bf[nxt][ni] = ldmat_x4(&stages[st].b[r][swz64(r, k_off + ((lane >> 3) & 1u))]); }
            } else if (k5 + 1 < K5) {
#pragma unroll
                for (unsigned mi = 0; mi < 2u; ++mi) { const unsigned r = a_r0 + mi * 16u; af[nxt][mi] = ldmat_x4(&stages[nst].a[r][swz64(r, lane >> 4)]); }
#pragma unroll
                for (unsigned ni = 0; ni < 2u; ++ni) { const unsigned r = b_r0 + ni * 16u; bf[nxt][ni] = ldmat_x4(&stages[nst].b[r][swz64(r, (lane >> 3) & 1u)]); }
            }
#pragma unroll
            for (unsigned mi = 0; mi < 2u; ++mi)
#pragma unroll
                for (unsigned ni = 0; ni < 2u; ++ni) {
                    mma_bf16(d[mi][2*ni],     af[cur][mi], bf[cur][ni].x, bf[cur][ni].y);
                    mma_bf16(d[mi][2*ni + 1], af[cur][mi], bf[cur][ni].z, bf[cur][ni].w);
                }
        }
    }

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto* sm_h = reinterpret_cast<float (*)[64][32]>(sm_raw);
#pragma unroll
    for (unsigned mi = 0; mi < 2u; ++mi) {
        const unsigned mc0 = mi * 16u + m_lane, mc1 = mc0 + 8u;
#pragma unroll
        for (unsigned ni = 0; ni < 4u; ++ni) {
            const unsigned tr0 = wn * 32u + ni * 8u + 2u * t4, tr1 = tr0 + 1u;
            const unsigned s0 = ((tr0 >> 1) & 3u) * 8u, s1 = ((tr1 >> 1) & 3u) * 8u;
            const float n00 = __bfloat162float(sm_nm[tr0][wm][mc0 ^ s0]);
            const float n01 = __bfloat162float(sm_nm[tr1][wm][mc0 ^ s1]);
            const float n10 = __bfloat162float(sm_nm[tr0][wm][mc1 ^ s0]);
            const float n11 = __bfloat162float(sm_nm[tr1][wm][mc1 ^ s1]);
            sm_h[wm][tr0][swz32_f4(tr0, mc0)] = fast_sig_approx(d[mi][ni][0]) * n00;
            sm_h[wm][tr1][swz32_f4(tr1, mc0)] = fast_sig_approx(d[mi][ni][1]) * n01;
            sm_h[wm][tr0][swz32_f4(tr0, mc1)] = fast_sig_approx(d[mi][ni][2]) * n10;
            sm_h[wm][tr1][swz32_f4(tr1, mc1)] = fast_sig_approx(d[mi][ni][3]) * n11;
        }
    }
    __syncthreads();

    const unsigned tr = r0;
    if (tr < rows) {
        const unsigned c_lo = swz32_f4(tr, ln4 * 8u);
        const unsigned c_hi = swz32_f4(tr, ln4 * 8u + 4u);
        float4 a0 = *reinterpret_cast<const float4*>(&sm_h[0][tr][c_lo]);
        float4 b0 = *reinterpret_cast<const float4*>(&sm_h[1][tr][c_lo]);
        float4 c_0= *reinterpret_cast<const float4*>(&sm_h[2][tr][c_lo]);
        float4 d0 = *reinterpret_cast<const float4*>(&sm_h[3][tr][c_lo]);
        float4 v0 = {0.25f*(a0.x+b0.x+c_0.x+d0.x), 0.25f*(a0.y+b0.y+c_0.y+d0.y),
                     0.25f*(a0.z+b0.z+c_0.z+d0.z), 0.25f*(a0.w+b0.w+c_0.w+d0.w)};
        float4 a1 = *reinterpret_cast<const float4*>(&sm_h[0][tr][c_hi]);
        float4 b1 = *reinterpret_cast<const float4*>(&sm_h[1][tr][c_hi]);
        float4 c_1= *reinterpret_cast<const float4*>(&sm_h[2][tr][c_hi]);
        float4 d1 = *reinterpret_cast<const float4*>(&sm_h[3][tr][c_hi]);
        float4 v1 = {0.25f*(a1.x+b1.x+c_1.x+d1.x), 0.25f*(a1.y+b1.y+c_1.y+d1.y),
                     0.25f*(a1.z+b1.z+c_1.z+d1.z), 0.25f*(a1.w+b1.w+c_1.w+d1.w)};
        if constexpr (WriteX) {
            __stcs(reinterpret_cast<float4*>(x_out + size_t(t0 + tr) * C + c0) + ln4 * 2u,      v0);
            __stcs(reinterpret_cast<float4*>(x_out + size_t(t0 + tr) * C + c0) + ln4 * 2u + 1u, v1);
        }
        if constexpr (WritePack) {
            __nv_bfloat162 p0 = __floats2bfloat162_rn(v0.x, v0.y), p1 = __floats2bfloat162_rn(v0.z, v0.w);
            __nv_bfloat162 p2 = __floats2bfloat162_rn(v1.x, v1.y), p3 = __floats2bfloat162_rn(v1.z, v1.w);
            __stcs(packed_out + size_t(t0 + tr) * (C / 8u) + (c0 / 8u) + ln4,
                   make_uint4(*reinterpret_cast<unsigned*>(&p0), *reinterpret_cast<unsigned*>(&p1),
                              *reinterpret_cast<unsigned*>(&p2), *reinterpret_cast<unsigned*>(&p3)));
        }
        if constexpr (DoRouter) {
            const uint4 rw_raw = __ldg(reinterpret_cast<const uint4*>(router + c0) + ln4);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rw_raw);
            float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
            float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
            float dot = fmaf(v0.x, f0.x, fmaf(v0.y, f0.y, fmaf(v0.z, f1.x, fmaf(v0.w, f1.y,
                        fmaf(v1.x, f2.x, fmaf(v1.y, f2.y, fmaf(v1.z, f3.x, v1.w * f3.y)))))));
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            if (ln4 == 0u) atomicAdd(router_scale + (t0 + tr), dot);
        }
    }
}

constexpr unsigned smem_n128 = 65536;

inline bool mup_n128_fast() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_MUP_N128");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

__device__ __forceinline__ float fast_sig_tanh(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

template<bool WriteX, bool WritePack, bool DoRouter>
__device__ __forceinline__ void store_n128(float (*sm_out)[32], unsigned c0, unsigned t0,
        unsigned rows, const __nv_bfloat16* router, float* x_out, uint4* packed_out, float* router_scale) {
    const unsigned lane = threadIdx.x & 31u, ln4 = lane & 3u, r0 = threadIdx.x >> 2;
    uint4 rw_raw{};
    if constexpr (DoRouter) rw_raw = __ldg(reinterpret_cast<const uint4*>(router + c0) + ln4);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rw_raw);
    float2 f0{}, f1{}, f2{}, f3{};
    if constexpr (DoRouter) { f0 = __bfloat1622float2(b2[0]); f1 = __bfloat1622float2(b2[1]); f2 = __bfloat1622float2(b2[2]); f3 = __bfloat1622float2(b2[3]); }

#pragma unroll
    for (unsigned half = 0; half < 2u; ++half) {
        const unsigned tr = half * 64u + r0;
        if (tr < rows) {
            const unsigned c_lo = swz32_f4(tr, ln4 * 8u);
            const unsigned c_hi = swz32_f4(tr, ln4 * 8u + 4u);
            float4 v0 = *reinterpret_cast<const float4*>(&sm_out[tr][c_lo]);
            float4 v1 = *reinterpret_cast<const float4*>(&sm_out[tr][c_hi]);
            if constexpr (WriteX) {
                __stcs(reinterpret_cast<float4*>(x_out + size_t(t0 + tr) * C + c0) + ln4 * 2u,      v0);
                __stcs(reinterpret_cast<float4*>(x_out + size_t(t0 + tr) * C + c0) + ln4 * 2u + 1u, v1);
            }
            if constexpr (WritePack) {
                __nv_bfloat162 p0 = __floats2bfloat162_rn(v0.x, v0.y), p1 = __floats2bfloat162_rn(v0.z, v0.w);
                __nv_bfloat162 p2 = __floats2bfloat162_rn(v1.x, v1.y), p3 = __floats2bfloat162_rn(v1.z, v1.w);
                __stcs(packed_out + size_t(t0 + tr) * (C / 8u) + (c0 / 8u) + ln4,
                       make_uint4(*reinterpret_cast<unsigned*>(&p0), *reinterpret_cast<unsigned*>(&p1),
                                  *reinterpret_cast<unsigned*>(&p2), *reinterpret_cast<unsigned*>(&p3)));
            }
            if constexpr (DoRouter) {
                float dot = fmaf(v0.x, f0.x, fmaf(v0.y, f0.y, fmaf(v0.z, f1.x, fmaf(v0.w, f1.y,
                            fmaf(v1.x, f2.x, fmaf(v1.y, f2.y, fmaf(v1.z, f3.x, v1.w * f3.y)))))));
                dot += __shfl_xor_sync(0xfu << (lane & ~3u), dot, 1);
                dot += __shfl_xor_sync(0xfu << (lane & ~3u), dot, 2);
                if (ln4 == 0u) atomicAdd(router_scale + (t0 + tr), dot);
            }
        }
    }
}

template<bool WriteX, bool WritePack, bool DoRouter>
__global__ __launch_bounds__(256, 2)
void hc_mup_mix_h4_n128_kernel(const __nv_bfloat16* __restrict__ up,
                const __nv_bfloat16* __restrict__ low,
                const __nv_bfloat16* __restrict__ norm,
                const __nv_bfloat16* __restrict__ router,
                float* __restrict__ x_out, uint4* __restrict__ packed_out,
                float* __restrict__ router_scale, unsigned N) {
    struct alignas(16) Stage { __nv_bfloat16 a[128][64]; __nv_bfloat16 b[128][64]; };
    static_assert(2 * sizeof(Stage) == smem_n128);
    extern __shared__ __align__(16) unsigned char sm_raw[];
    Stage* stages = reinterpret_cast<Stage*>(sm_raw);

    const unsigned band = blockIdx.y & ~1u;
    const unsigned bidx = (blockIdx.y - band) * gridDim.x + blockIdx.x;
    const unsigned bx = (band + 2u <= gridDim.y) ? (bidx >> 1) : blockIdx.x;
    const unsigned by = (band + 2u <= gridDim.y) ? (band + (bidx & 1u)) : blockIdx.y;

    const unsigned c0 = bx * 32u, t0 = by * 128u;
    const unsigned rows = (t0 + 128u <= N) ? 128u : (N - t0);
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned wm = warp & 3u, wn = warp >> 2;
    const unsigned m_lane = lane >> 2, t4 = lane & 3u;
    const unsigned a_r0 = wm * 32u + (lane & 15u);
    const unsigned b_r0 = wn * 64u + (lane & 7u) + ((lane >> 4) * 8u);
    const unsigned l_r = tid >> 3, l_c8 = tid & 7u;
    const unsigned ln4 = tid & 3u, r0 = tid >> 2;
    // Interleave four heads per eight channels so each lane reduces its own heads.
    const unsigned c_grp = l_r >> 3, c_in = l_r & 7u;

    auto issue = [&](unsigned k5, unsigned st) {
        const unsigned k0 = k5 * 64u + l_c8 * 8u;
#pragma unroll
        for (unsigned h = 0; h < 4u; ++h) {
            const unsigned r = c_grp * 32u + h * 8u + c_in;
            cp16_cg(&stages[st].a[r][swz64(r, l_c8)], up + (size_t(h) * C + c0 + l_r) * K + k0);
        }
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            const unsigned r = s * 32u + l_r;
            const unsigned rc = (r < rows) ? r : (rows - 1u);
            cp16_ca(&stages[st].b[r][swz64(r, l_c8)], low + size_t(t0 + rc) * K + k0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Stage one is free during the last K tile. Both halves of norm fit there.
    auto* sm_nm = reinterpret_cast<__nv_bfloat16 (*)[4][32]>(sm_raw + 32768);
    issue(0, 0);
    float d[2][8][4]{};
    uint4 af[2][2], bf[2][4];
    constexpr unsigned K5 = K / 64u;

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (unsigned mi = 0; mi < 2u; ++mi) { const unsigned r = a_r0 + mi * 16u; af[0][mi] = ldmat_x4(&stages[0].a[r][swz64(r, lane >> 4)]); }
#pragma unroll
    for (unsigned ni = 0; ni < 4u; ++ni) { const unsigned r = b_r0 + ni * 16u; bf[0][ni] = ldmat_x4(&stages[0].b[r][swz64(r, (lane >> 3) & 1u)]); }

#pragma unroll
    for (unsigned k5 = 0; k5 < K5; ++k5) {
        const unsigned st = k5 & 1u, nst = st ^ 1u;
        if (k5 == 4u) {
#pragma unroll
            for (unsigned half = 0; half < 2u; ++half) {
                const unsigned rr = half * 64u + r0;
                const unsigned rc = (rr < rows) ? rr : (rows - 1u);
#pragma unroll
                for (unsigned h = 0; h < 4u; ++h)
                    cp16_cg(&sm_nm[rr][h][swz32(rr, ln4)], norm + (size_t(t0 + rc) * 4u + h) * C + c0 + ln4 * 8u);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
#pragma unroll
        for (unsigned kk = 0; kk < 4u; ++kk) {
            const unsigned cur = kk & 1u, nxt = cur ^ 1u;
            if (kk == 0u && k5 + 1 < K5) issue(k5 + 1u, nst);
            if (kk == 3u && k5 + 1 < K5) { asm volatile("cp.async.wait_group 0;" ::: "memory"); __syncthreads(); }
            if (kk < 3u) {
                const unsigned k_off = (kk + 1u) * 2u;
#pragma unroll
                for (unsigned mi = 0; mi < 2u; ++mi) { const unsigned r = a_r0 + mi * 16u; af[nxt][mi] = ldmat_x4(&stages[st].a[r][swz64(r, k_off + (lane >> 4))]); }
#pragma unroll
                for (unsigned ni = 0; ni < 4u; ++ni) { const unsigned r = b_r0 + ni * 16u; bf[nxt][ni] = ldmat_x4(&stages[st].b[r][swz64(r, k_off + ((lane >> 3) & 1u))]); }
            } else if (k5 + 1 < K5) {
#pragma unroll
                for (unsigned mi = 0; mi < 2u; ++mi) { const unsigned r = a_r0 + mi * 16u; af[nxt][mi] = ldmat_x4(&stages[nst].a[r][swz64(r, lane >> 4)]); }
#pragma unroll
                for (unsigned ni = 0; ni < 4u; ++ni) { const unsigned r = b_r0 + ni * 16u; bf[nxt][ni] = ldmat_x4(&stages[nst].b[r][swz64(r, (lane >> 3) & 1u)]); }
            }
#pragma unroll
            for (unsigned mi = 0; mi < 2u; ++mi)
#pragma unroll
                for (unsigned ni = 0; ni < 4u; ++ni) {
                    mma_bf16(d[mi][2*ni],     af[cur][mi], bf[cur][ni].x, bf[cur][ni].y);
                    mma_bf16(d[mi][2*ni + 1], af[cur][mi], bf[cur][ni].z, bf[cur][ni].w);
                }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    auto* sm_out = reinterpret_cast<float (*)[32]>(sm_raw);
    const unsigned mc = wm * 8u + m_lane;
#pragma unroll
    for (unsigned ni = 0; ni < 8u; ++ni) {
        const unsigned lr0 = ni * 8u + 2u * t4, lr1 = lr0 + 1u;
        const unsigned tr0 = wn * 64u + lr0, tr1 = tr0 + 1u;
        const unsigned s0 = ((lr0 >> 1) & 3u) * 8u, s1 = ((lr1 >> 1) & 3u) * 8u;
        const unsigned c_s0 = mc ^ s0, c_s1 = mc ^ s1;
        float v0 = fast_sig_tanh(d[0][ni][0]) * __bfloat162float(sm_nm[tr0][0][c_s0])
                 + fast_sig_tanh(d[0][ni][2]) * __bfloat162float(sm_nm[tr0][1][c_s0])
                 + fast_sig_tanh(d[1][ni][0]) * __bfloat162float(sm_nm[tr0][2][c_s0])
                 + fast_sig_tanh(d[1][ni][2]) * __bfloat162float(sm_nm[tr0][3][c_s0]);
        float v1 = fast_sig_tanh(d[0][ni][1]) * __bfloat162float(sm_nm[tr1][0][c_s1])
                 + fast_sig_tanh(d[0][ni][3]) * __bfloat162float(sm_nm[tr1][1][c_s1])
                 + fast_sig_tanh(d[1][ni][1]) * __bfloat162float(sm_nm[tr1][2][c_s1])
                 + fast_sig_tanh(d[1][ni][3]) * __bfloat162float(sm_nm[tr1][3][c_s1]);
        sm_out[tr0][swz32_f4(tr0, mc)] = 0.25f * v0;
        sm_out[tr1][swz32_f4(tr1, mc)] = 0.25f * v1;
    }
    __syncthreads();

    store_n128<WriteX,WritePack,DoRouter>(sm_out,c0,t0,rows,router,x_out,packed_out,router_scale);
}

template<bool WriteX, bool WritePack, bool DoRouter>
__global__ __launch_bounds__(256, 2)
void hc_mup_mix_h4_n128_i8_kernel(const uint8_t* __restrict__ up,
                const uint8_t* __restrict__ low,
                const __nv_bfloat16* __restrict__ norm,
                const __nv_bfloat16* __restrict__ router,
                float* __restrict__ x_out, uint4* __restrict__ packed_out,
                float* __restrict__ router_scale, unsigned N) {
    struct alignas(16) Stage { uint8_t a[128][64], b[128][64]; };
    // Retire all three stages before reusing the first for output and
    // the remaining two for the four normalized BF16 streams.
    __shared__ __align__(16) unsigned char storage[3*sizeof(Stage)];
    auto* stages = reinterpret_cast<Stage*>(storage);
    const unsigned band = blockIdx.y & ~7u;
    const unsigned index = (blockIdx.y - band) * gridDim.x + blockIdx.x;
    const unsigned bx = band + 8 <= gridDim.y ? index / 8 : blockIdx.x;
    const unsigned by = band + 8 <= gridDim.y ? band + index % 8 : blockIdx.y;
    const unsigned c0 = bx*32, t0 = by*128, rows = min(128u,N-t0);
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const unsigned wm = warp%4, wn = warp/4;
    auto swz = [](unsigned r,unsigned c) { return 16*(c ^ ((r/2)%4)); };
    auto issue = [&](unsigned k) {
        Stage& stage = stages[k%3];
        const unsigned col = tid%4, offset = k*64 + col*16;
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned r = i*64 + tid/4;
            // Each consecutive group of eight rows holds one stream.
            const unsigned row = (r/8%4)*C + c0 + (r/32)*8 + r%8;
            cp16_cg(&stage.a[r][swz(r,col)],up + row*K + offset);
            cp16_ca(&stage.b[r][swz(r,col)],low + min(t0+r,N-1)*K + offset);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int d[2][8][4]{};
    issue(0);
    issue(1);
    // Unrolling all five tiles spills the 64 live accumulators.
#pragma unroll 1
    for (unsigned k = 0; k < K/64; ++k) {
        if (k+1 < K/64) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k+2 < K/64) issue(k+2);
        Stage& stage = stages[k%3];
#pragma unroll
        for (unsigned part = 0; part < 2; ++part) {
            uint4 a[2];
#pragma unroll
            for (unsigned m = 0; m < 2; ++m) {
                const unsigned r = wm*32 + m*16 + lane%16;
                a[m] = ldmat_x4(&stage.a[r][swz(r,part*2+lane/16)]);
            }
#pragma unroll
            for (unsigned n = 0; n < 4; ++n) {
                const unsigned r = wn*64 + n*16 + lane%8 + lane/16*8;
                const uint4 b = ldmat_x4(&stage.b[r][swz(r,part*2+lane/8%2)]);
#pragma unroll
                for (unsigned m = 0; m < 2; ++m) {
                    const uint4 v = a[m];
                    row8::mma_m16n8k32_s8(d[m][2*n],v.x,v.y,v.z,v.w,b.x,b.y);
                    row8::mma_m16n8k32_s8(d[m][2*n+1],v.x,v.y,v.z,v.w,b.z,b.w);
                }
            }
        }
    }
    __syncthreads();
    auto* sm_nm = reinterpret_cast<__nv_bfloat16 (*)[4][32]>(storage+sizeof(Stage));
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned r = i*64 + tid/4;
#pragma unroll
        for (unsigned h = 0; h < 4; ++h)
            cp16_cg(&sm_nm[r][h][swz32(r,tid%4)],
                    norm + (min(t0+r,N-1)*4+h)*C + c0 + tid%4*8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const auto* ws = reinterpret_cast<const float*>(up+H4*K);
    const auto* xs = reinterpret_cast<const float*>(low+N*K);
    const unsigned mc = wm*8 + lane/4;
    auto* sm_out = reinterpret_cast<float (*)[32]>(storage);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (unsigned n = 0; n < 8; ++n) {
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned t = wn*64 + n*8 + 2*(lane%4) + i;
            const float sx = xs[min(t0+t,N-1)];
            float sum = 0.f;
#pragma unroll
            for (unsigned h = 0; h < 4; ++h) {
                float z = float(d[h/2][n][2*(h%2)+i])*ws[h*C+c0+mc]*sx;
                sum += fast_sig_approx(z)*__bfloat162float(sm_nm[t][h][mc ^ ((lane%4)*8)]);
            }
            sm_out[t][swz32_f4(t,mc)] = .25f*sum;
        }
    }
    __syncthreads();
    store_n128<WriteX,WritePack,DoRouter>(sm_out,c0,t0,rows,router,x_out,packed_out,router_scale);
}

template<bool WriteX, bool WritePack, bool DoRouter>
bool launch(cudaStream_t st,unsigned n,const Tensor& up,const uint2* low,const float* norm,
            float* x,uint4* dst,const void* router = nullptr,float* scale = nullptr,
            bool use_n128 = mup_n128_fast()
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
            ,bool scale_zeroed = false
#endif
            ) {
    if constexpr (DoRouter) {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        if (!scale_zeroed)
#endif
            if (cudaMemsetAsync(scale,0,uint64_t(n)*sizeof(float),st) != cudaSuccess) return false;
    }
    if (use_n128 && n >= 128u) {
        hc_mup_mix_h4_n128_kernel<WriteX,WritePack,DoRouter>
            <<<dim3(C/32,ceil_div(n,128u)),256,smem_n128,st>>>(
                reinterpret_cast<const __nv_bfloat16*>(up.raw),
                reinterpret_cast<const __nv_bfloat16*>(low),
                reinterpret_cast<const __nv_bfloat16*>(norm),
                reinterpret_cast<const __nv_bfloat16*>(router),x,dst,scale,n);
    } else {
        hc_mup_mix_h4_kernel<WriteX,WritePack,DoRouter>
            <<<dim3(C/32,ceil_div(n,64u)),256,smem,st>>>(
                reinterpret_cast<const __nv_bfloat16*>(up.raw),
                reinterpret_cast<const __nv_bfloat16*>(low),
                reinterpret_cast<const __nv_bfloat16*>(norm),
                reinterpret_cast<const __nv_bfloat16*>(router),x,dst,scale,n);
    }
    return cudaGetLastError() == cudaSuccess;
}

uint4* mlp_dst(uint2* packed,unsigned n) {
    // The upper half holds capacity*H4 BF16 values. Even at capacity == n
    // the maximum alignment padding fits, and low stays live throughout.
    static_assert(2ull*(hc_rank+hidden)+255 <= 2ull*H4);
    const auto offset = (uint64_t(n)*hc_rank*2+255)&~uint64_t(255);
    return reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(packed)+offset);
}
} // namespace mup
