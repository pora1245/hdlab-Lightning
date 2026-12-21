#pragma once

// Included inside the forward implementation after the exact TC primitives.
// One warp per 16 weight rows, sharing a token tile. Keep W as MMA operand
// A, even for down, so the operand order and both K16 steps match exact TC.
// 48 tokens keep 24 accumulators per lane, allowing three resident down
// CTAs on SM80. The two column tiles and the K split policy stay fixed
// so the partial sums and activation have the same rounding boundaries.

template<unsigned Width, unsigned Tokens = 64>
struct alignas(16) HcStage {
    uint32_t w[Width][16], x[Tokens][16];
};

template<bool Up, unsigned Width, unsigned Tokens>
__device__ __forceinline__ void hc_prefill_tiles(
        HcStage<Width,Tokens> (&sm)[Up ? 2 : 3], float (&d)[Tokens/8][4], const uint8_t* w, const float* x,
        unsigned n, unsigned c0, unsigned t0, unsigned rank = hc_rank) {
    const unsigned K = Up ? rank : H4;
    static_assert(H4 % 32 == 0 && (Up ? Width == 256 : Width == 160));
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const unsigned chunk = tid % 4;
    if constexpr (!Up && Tokens != 64) {
        // The two down tiles partition hc_rank into Width rows each.
        const unsigned row = c0 + tid/4;
        __builtin_assume(row < hc_rank);
        w += 2ULL*(row*K + 8*chunk);
    }
    auto stage_w = [&](unsigned buf, unsigned k) {
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned wr = tid/4+i*(Width/2);
            auto* dst = &sm[buf].w[wr][4*exact_chunk_swz(wr,chunk)];
            if constexpr (Up || Tokens == 64) {
                const unsigned col = c0 + (Up ? wr/64*hidden + wr%64 : wr);
                exact_copy16(dst,w + 2ULL*(col*K+k+8*chunk));
            } else {
                exact_copy16(dst,w + 2*(i*(Width/2)*K+k));
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // One contiguous 128-byte row per eight lanes. Hold next X in registers
    // while issuing the current MMA instructions.
    constexpr unsigned loads = Up ? 1 : 2;
    const unsigned j = tid%8;
    float4 next_x[loads]{};
    auto load_x = [&](unsigned k) {
        #pragma unroll
        for (unsigned i = 0; i < loads; ++i) {
            const unsigned r = tid/8+(Tokens/2)*i, tok = t0+r;
            if ((Up || tid < 4*Tokens) && tok < n) {
                const auto* ptr = reinterpret_cast<const float4*>(x+uint64_t(tok)*K+k+4*j);
                if constexpr (Up) next_x[i] = *ptr;
                else next_x[i] = __ldcs(ptr);
            }
        }
    };
    auto store_x = [&](unsigned buf) {
        #pragma unroll
        for (unsigned i = 0; i < loads; ++i) {
            const unsigned r = tid/8+(Tokens/2)*i;
            const unsigned off = 4*exact_chunk_swz(r,j/2)+2*(j%2);
            if (Up || tid < 4*Tokens)
                *reinterpret_cast<uint2*>(&sm[buf].x[r][off]) =
                    make_uint2(exact_pair({next_x[i].x,next_x[i].y}),exact_pair({next_x[i].z,next_x[i].w}));
        }
    };
    // Each power-of-two split covers an even number of K32 tiles.
    const unsigned span = Up ? K : K/gridDim.z;
    const unsigned first = Up ? 0 : blockIdx.z*span, end = first+span;
    stage_w(0,first);
    load_x(first);
    store_x(0);
    // Down has room for a third stage. Keep two weight groups in
    // flight, committing an empty group at the tail for wait_group 1.
    if constexpr (!Up) stage_w(1,first+32);
    unsigned cur = 0;
    #pragma unroll 1
    for (unsigned k = first; k < end; k += 32) {
        // Keep the original 64-token down schedule: issue the next
        // weight group before the FP32 read on the two-CTA path.
        if constexpr (Up || Tokens == 48) { if (k+32 < end) load_x(k+32); }
        if constexpr (Up) asm volatile("cp.async.wait_group 0;" ::: "memory");
        else asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        const unsigned next = Up ? cur^1 : (cur == 2 ? 0 : cur+1);
        if constexpr (Up) {
            if (k+32 < end) stage_w(next,k+32);
        } else {
            if (k+64 < end) stage_w(cur ? cur-1 : 2,k+64);
            // Empty groups drain the last two stages with the same wait depth.
        else asm volatile("cp.async.commit_group;" ::: "memory");
            if constexpr (Tokens != 48) { if (k+32 < end) load_x(k+32); }
        }
        #pragma unroll
        for (unsigned s = 0; s < 2; ++s) {
            const unsigned row = lane%16, off = 4*exact_chunk_swz(row,2*s+lane/16);
            // Supply X in (token group, K half) order so both MMA
            // register pairs are adjacent in the ldmatrix.x4 result.
            const unsigned xr = lane%8+8*(lane/16);
            const unsigned xo = 4*exact_chunk_swz(xr,2*s+(lane/8)%2);
            uint32_t a,b,c,e;
            exact_ldmatrix_x4(a,b,c,e,&sm[cur].w[16*warp+row][off]);
            #pragma unroll
            for (unsigned p = 0; p+1 < Tokens/8; p += 2) {
                uint32_t b0,b1,b2,b3;
                exact_ldmatrix_x4(b0,b1,b2,b3,&sm[cur].x[8*p+xr][xo]);
                auto& v = d[p];
                auto& u = d[p+1];
                mma_m16n8k16_f32_bf16(v[0],v[1],v[2],v[3],a,b,c,e,b0,b1);
                mma_m16n8k16_f32_bf16(u[0],u[1],u[2],u[3],a,b,c,e,b2,b3);
            }
            if constexpr (Tokens == 72) {
                // Only eight rows remain. Both halves of the warp supply
                // valid addresses for the same two K8 matrices.
                uint32_t b0,b1;
                exact_ldmatrix_x2(b0,b1,&sm[cur].x[64+lane%8][xo]);
                auto& v = d[8];
                mma_m16n8k16_f32_bf16(v[0],v[1],v[2],v[3],a,b,c,e,b0,b1);
            }
        }
        if (k+32 < end) store_x(next);
        cur = next;
    }
    __syncthreads();
}

// Match Activate with scale .25 and no up projection. Scale before sigmoid.
__device__ __forceinline__ float hc_activate(float v) {
    const float a = .25f*v;
    return a*sigmoid(a);
}

template<unsigned Tokens>
union HcDownSmem {
    HcStage<160,Tokens> in[3];
    float out[Tokens][164];
};

template<bool ActivateLow, unsigned Tokens>
__global__ __launch_bounds__(320, Tokens == 48 ? 3 : 2) void hc_down_prefill_kernel(
        const uint8_t* w, const float* x, float* low, unsigned n, bool group_weights) {
    static_assert(hc_rank == 320 && H4 == 10240 && (Tokens == 48 || Tokens == 64 || Tokens == 72));
    static_assert(sizeof(HcDownSmem<Tokens>) <= 48*1024);
    __shared__ HcDownSmem<Tokens> sm;
    float d[Tokens/8][4]{};
    const auto tile = group_weights
        ? prefill_layout::grouped_tile(blockIdx.x,blockIdx.y,gridDim.x,gridDim.y)
        : prefill_layout::Tile{blockIdx.x,blockIdx.y};
    const unsigned tid = threadIdx.x, c0 = tile.col*160, t0 = tile.row*Tokens;
    low += uint64_t(blockIdx.z)*n*hc_rank;
    hc_prefill_tiles<false>(sm.in,d,w,x,n,c0,t0);
    #pragma unroll
    for (unsigned p = 0; p < Tokens/8; ++p) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            sm.out[prefill_layout::token(tid,p,i)][prefill_layout::column(tid,i)] = d[p][i];
    }
    __syncthreads();
    #pragma unroll
    for (unsigned r = tid/40; r < Tokens; r += 8) {
        const unsigned tok = t0+r, c = 4*(tid%40);
        if (tok < n) {
            auto v = *reinterpret_cast<float4*>(&sm.out[r][c]);
            if constexpr (ActivateLow)
                v = {hc_activate(v.x),hc_activate(v.y),hc_activate(v.z),hc_activate(v.w)};
            __stcs(reinterpret_cast<float4*>(low+uint64_t(tok)*hc_rank+c0+c),v);
        }
    }
}

// One writer per vector. Stream ordering makes all planes visible before
// this launch, including the final, partially populated token tile.
template<bool ActivateLow = false>
__global__ void hc_down_reduce_kernel(const float4* partials,float4* low,unsigned splits) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned stride = gridDim.x*blockDim.x;
    float4 sum = partials[i];
    for (unsigned sp = 1; sp < splits; ++sp) {
        const float4 v = partials[sp*stride+i];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    if constexpr (ActivateLow)
        sum = {hc_activate(sum.x),hc_activate(sum.y),hc_activate(sum.z),hc_activate(sum.w)};
    __stcs(low+i,sum);
}

template<bool ActivateLow>
bool run_hc_down(cudaStream_t st,unsigned count,const Exact& op,Workspace work,unsigned sms) {
    auto* partials = static_cast<float*>(work.data);
    const unsigned planes = partials && !(uintptr_t(partials)&15)
        ? prefill_layout::down_splits(count,sms,work.bytes) : 1;
    // When the 6.25 MiB weight matrix exceeds L2, schedule both
    // consumers of a streaming X tile next to each other instead.
    static thread_local int cached_device = -1, l2_bytes = 0, smem_per_sm = 0;
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    if (device != cached_device) {
        cached_device = -1;
        if (cudaDeviceGetAttribute(&l2_bytes,cudaDevAttrL2CacheSize,device) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem_per_sm,cudaDevAttrMaxSharedMemoryPerMultiprocessor,device) != cudaSuccess)
            return false;
        cached_device = device;
    }
    const bool group_weights = l2_bytes >= int(2*hc_rank*H4);
    // Prefer 64 when it already fits. Widen only to eliminate a wave,
    // keeping the same split boundaries and partial reduction order.
    const unsigned cap64 = 2u*sms;
    const unsigned cap48 = smem_per_sm >= int(3*sizeof(HcDownSmem<48>)) ? 3u*sms : cap64;
    const unsigned ctas64 = 2u*ceil_div(count,64u)*planes;
    const unsigned ctas72 = 2u*ceil_div(count,72u)*planes;
    const unsigned ctas48 = 2u*ceil_div(count,48u)*planes;
    auto launch = [&]<unsigned Tokens>() {
        const dim3 grid(2,ceil_div(count,Tokens),planes);
        if (planes == 1)
            hc_down_prefill_kernel<ActivateLow,Tokens><<<grid,320,0,st>>>(op.w.raw,op.x,op.y,count,group_weights);
        else
            hc_down_prefill_kernel<false,Tokens><<<grid,320,0,st>>>(op.w.raw,op.x,partials,count,group_weights);
    };
    if (cap64) {
        const unsigned waves64 = ceil_div(ctas64,cap64);
        const unsigned waves72 = ceil_div(ctas72,cap64);
        const unsigned waves48 = ceil_div(ctas48,cap48);
        if (waves72 < waves64 && waves72 <= waves48)
            launch.template operator()<72u>();
        else if (waves48 < waves64)
            launch.template operator()<48u>();
        else
            launch.template operator()<64u>();
    } else {
        launch.template operator()<64u>();
    }
    if (planes > 1) {
        // Keep every partial linear until all K planes have been summed.
        if (cudaGetLastError() != cudaSuccess) return false;
        hc_down_reduce_kernel<ActivateLow><<<count,hc_rank/4,0,st>>>(
            reinterpret_cast<const float4*>(partials),reinterpret_cast<float4*>(op.y),planes);
    }
    return cudaGetLastError() == cudaSuccess;
}

// Group four independent reciprocal checks so the normal path can
// overlap the exponentials. Match sm_80 div.rn's MUFU.RCP and two FFMA
// instructions for normal denominators in [1, 2^125). Here a nonzero
// residual is normal. Keep full division for large values and NaNs.
__device__ __forceinline__ void hc_prefill_sigmoid4(float (&v)[4]) {
    unsigned largest = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        v[i] = 1.f + ::expf(-v[i]);
        largest = max(largest, __float_as_uint(v[i]));
    }
    if (largest < __float_as_uint(0x1p125f)) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            float r;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v[i]));
            const float error = __fmaf_rn(v[i], r, -1.f);
            v[i] = __fmaf_rn(r, -error, r);
        }
    } else {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) v[i] = 1.f / v[i];
    }
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
template<bool PackLow,bool ZeroScale = false>
__global__ void hc_activate_fast_kernel(float4* low,uint2* packed,uint64_t vectors,unsigned scales = 0) {
#else
template<bool PackLow>
__global__ void hc_activate_fast_kernel(float4* low,uint2* packed,uint64_t vectors) {
#endif
    const uint64_t i = uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= vectors) return;
    const float4 v = low[i];
    const float4 a{hc_activate(v.x),hc_activate(v.y),hc_activate(v.z),hc_activate(v.w)};
    if constexpr (PackLow) packed[i] = bf16_pack4(a);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    // Only thread i reads low[i]. MUP consumes packed from a separate
    // allocation, then atomically accumulates into low on this same stream.
    if constexpr (ZeroScale) {
        static_assert(PackLow);
        if (i < scales/4) low[i] = float4{};
        else if (i == scales/4) {
            auto* tail = reinterpret_cast<float*>(low+i);
            for (unsigned j = 0; j < scales%4; ++j) tail[j] = 0.f;
        }
        return;
    }
#endif
    low[i] = a;
}

__device__ __forceinline__ float4 hc_load_bf16(const uint2* src) {
    const uint2 v = __ldcs(src);
    return exact_unpack(v.x,v.y);
}

__global__ void hc_sigmoid_mix_bf16_kernel(const uint2* up,const uint2* normalized,
                                           float4* x,unsigned width,unsigned n) {
    const unsigned r = blockIdx.y, c = blockIdx.x*blockDim.x+threadIdx.x;
    if (r >= n || c >= width/4) return;
    float4 sum{};
    #pragma unroll
    for (unsigned h = 0; h < 4; ++h) {
        const uint64_t i = (uint64_t(r)*4+h)*(width/4)+c;
        const auto v = hc_load_bf16(normalized+i);
        const auto g = hc_load_bf16(up+i);
        float gates[4]{g.x,g.y,g.z,g.w};
        hc_prefill_sigmoid4(gates);
        sum.x += v.x*gates[0];
        sum.y += v.y*gates[1];
        sum.z += v.z*gates[2];
        sum.w += v.w*gates[3];
    }
    __stcs(x+uint64_t(r)*(width/4)+c,make_float4(.25f*sum.x,.25f*sum.y,.25f*sum.z,.25f*sum.w));
}

#if HDLAB_FAST_FMAD
__device__ __forceinline__ void hc_mix8(const uint4* up,const uint4* normalized,
                                        unsigned r,unsigned c,unsigned width,float4 (&sum)[2]) {
    auto accumulate = [](float s,float v,float g) {
        float e;
        asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-1.44269504089f*g));
        float gate;
        asm("rcp.approx.f32 %0, %1;" : "=f"(gate) : "f"(1.f+e));
        return s + v*gate;
    };
    #pragma unroll
    for (unsigned h = 0; h < 4; ++h) {
        const uint64_t i = (uint64_t(r)*4+h)*(width/8)+c;
        const uint4 v = __ldcs(normalized+i), g = __ldcs(up+i);
        const float4 a[2]{exact_unpack(v.x,v.y),exact_unpack(v.z,v.w)};
        const float4 b[2]{exact_unpack(g.x,g.y),exact_unpack(g.z,g.w)};
        #pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            sum[j].x = accumulate(sum[j].x,a[j].x,b[j].x);
            sum[j].y = accumulate(sum[j].y,a[j].y,b[j].y);
            sum[j].z = accumulate(sum[j].z,a[j].z,b[j].z);
            sum[j].w = accumulate(sum[j].w,a[j].w,b[j].w);
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const auto s = sum[j];
        sum[j] = make_float4(.25f*s.x,.25f*s.y,.25f*s.z,.25f*s.w);
    }
}

template<bool WriteBf16>
__global__ void hc_sigmoid_mix_bf16_vec_kernel(const uint4* up,const uint4* normalized,
                                              float4* x,unsigned width,uint4* packed) {
    const unsigned r = blockIdx.y, c = blockIdx.x*blockDim.x+threadIdx.x;
    if (c >= width/8) return;
    float4 sum[2]{};
    hc_mix8(up,normalized,r,c,width,sum);
    #pragma unroll
    for (unsigned j = 0; j < 2; ++j)
        __stcs(x+uint64_t(r)*(width/4)+2*c+j,sum[j]);
    if constexpr (WriteBf16) {
        const uint2 a = bf16_pack4(sum[0]), b = bf16_pack4(sum[1]);
        __stcs(packed+uint64_t(r)*(width/8)+c,make_uint4(a.x,a.y,b.x,b.y));
    }
}

template<bool WriteF32>
__global__ void hc_sigmoid_mix_pack_mlp_kernel(const uint4* up,const uint4* normalized,
        const uint4* router,uint4* packed,float4* x,float* scale) {
    static_assert(hidden == 2560);
    constexpr unsigned threads = hidden/8, warps = threads/32;
    __shared__ float part[warps];
    const unsigned r = blockIdx.x, c = threadIdx.x, lane = c%32;
    const uint64_t i = uint64_t(r)*threads+c;
    float4 v[2]{};
    hc_mix8(up,normalized,r,c,hidden,v);
    const uint2 lo = bf16_pack4(v[0]), hi = bf16_pack4(v[1]);
    __stcs(packed+i,make_uint4(lo.x,lo.y,hi.x,hi.y));
    if constexpr (WriteF32) {
        __stcs(x+2*i,v[0]);
        __stcs(x+2*i+1,v[1]);
    }
    const uint4 w = __ldg(router+c);
    float dot = exact_fma4(0.f,exact_unpack(w.x,w.y),v[0]) +
                exact_fma4(0.f,exact_unpack(w.z,w.w),v[1]);
    #pragma unroll
    for (int off = 16; off; off >>= 1) dot += __shfl_down_sync(0xffffffffu,dot,off);
    if (!lane) part[c/32] = dot;
    __syncthreads();
    if (c < 32) {
        dot = lane < warps ? part[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off; off >>= 1) dot += __shfl_down_sync(0xffffffffu,dot,off);
        if (!lane) scale[r] = dot;
    }
}
#endif

template<bool NormBf16>
__global__ __launch_bounds__(512,2) void hc_up_mix_prefill_kernel(
        const uint8_t* up, const float* low, const float* normalized, float* x, unsigned n, unsigned rank = hc_rank) {
    __shared__ union {
        HcStage<256> in[2];
        float gates[4][32][68];
    } sm;
    float d[8][4]{};
    // Column CTAs reuse the same 64-token low tile.
    const unsigned tid = threadIdx.x, c0 = blockIdx.x*64, t0 = blockIdx.y*64;
    hc_prefill_tiles<true>(sm.in,d,up,low,n,c0,t0,NormBf16 ? rank : hc_rank);
    // Transpose half the rows at a time to stay within static shared memory.
    #pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned r = tid/16, tok = t0+32*half+r, c = 4*(tid%16);
        // Issue all four reads before the sigmoid and transpose barrier.
        float4 values[4];
        if (tok < n) {
            #pragma unroll
            for (unsigned h = 0; h < 4; ++h) {
                const uint64_t i = uint64_t(tok)*H4+h*hidden+c0+c;
                if constexpr (NormBf16)
                    values[h] = hc_load_bf16(reinterpret_cast<const uint2*>(normalized)+i/4);
                else values[h] = __ldcs(reinterpret_cast<const float4*>(normalized+i));
            }
        }
        if (half) __syncthreads();
        #pragma unroll
        for (unsigned p = 0; p < 4; ++p) {
            hc_prefill_sigmoid4(d[4*half+p]);
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                sm.gates[tid/128][prefill_layout::token(tid,p,i)][prefill_layout::column(tid%128,i)] =
                    d[4*half+p][i];
        }
        __syncthreads();
        if (tok < n) {
            float4 sum{};
            #pragma unroll
            for (unsigned h = 0; h < 4; ++h) {
                const auto v = values[h];
                const auto g = *reinterpret_cast<float4*>(&sm.gates[h][r][c]);
                sum.x += v.x*g.x;
                sum.y += v.y*g.y;
                sum.z += v.z*g.z;
                sum.w += v.w*g.w;
            }
            __stcs(reinterpret_cast<float4*>(x+uint64_t(tok)*hidden+c0+c),
                   make_float4(.25f*sum.x,.25f*sum.y,.25f*sum.z,.25f*sum.w));
        }
    }
}

#if HDLAB_FAST_FMAD || defined(HDLAB_QWEN38_PROD_PARITY)
// Each warp owns BM/4 rows by 32 columns. The XOR maps the eight
// 16-byte vectors of each ldmatrix matrix to distinct bank groups.
template<unsigned BM>
__global__ __launch_bounds__(256, BM == 128 ? 3 : 4)
void hc_down_i8_tc_kernel(const int8_t* w,const int8_t* x,int* out,unsigned n) {
    constexpr unsigned K = H4, N = hc_rank, F = BM/64;
    static_assert(K == 10240 && N == 320);
    static_assert(BM == 64 || BM == 128);
    struct Tile { uint4 a[BM][4], b[64][4]; };
    __shared__ Tile pipe[3];
    const unsigned tid = threadIdx.x, lane = tid%32, warp = tid/32;
    const unsigned m0 = blockIdx.y*BM, n0 = blockIdx.x*64;
    const unsigned r = tid/4, c = tid%4, sw = c^((r/2)%4);
    const auto* wp = w+(n0+r)*K+16*c;
    const auto* xp = x+min(m0+r,n-1)*K+16*c;
    const auto* xp1 = x+min(m0+r+64,n-1)*K+16*c;
    auto stage = [&](unsigned slot,unsigned k) {
        exact_copy16(&pipe[slot].a[r][sw],xp+k);
        if constexpr (BM == 128) exact_copy16(&pipe[slot].a[r+64][sw],xp1+k);
        exact_copy16(&pipe[slot].b[r][sw],wp+k);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const unsigned mr = (warp/2)*(BM/4), nr = (warp%2)*32;
    int acc[F][4][4]{};
    auto step = [&](unsigned slot,unsigned k) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (k+128 < K) stage((slot+2)%3,k+128);
        // Empty groups drain the last two stages with the same wait depth.
        else asm volatile("cp.async.commit_group;" ::: "memory");
        unsigned a[2][F][4], b[2][2][4];
        #pragma unroll
        for (unsigned p=0;p<2;++p) {
            const unsigned col = (2*p+lane/16)^((lane/2)%4);
            #pragma unroll
            for (unsigned i=0;i<F;++i) {
                auto& v = a[p][i];
                exact_ldmatrix_x4(v[0],v[1],v[2],v[3],&pipe[slot].a[mr+16*i+lane%16][col]);
            }
            #pragma unroll
            for (unsigned j=0;j<2;++j) {
                auto& v = b[p][j];
                exact_ldmatrix_x4(v[0],v[1],v[2],v[3],&pipe[slot].b[nr+16*j+lane%16][col]);
            }
        }
        #pragma unroll
        for (unsigned p=0;p<2;++p)
            #pragma unroll
            for (unsigned i=0;i<F;++i)
                #pragma unroll
                for (unsigned j=0;j<4;++j) {
                    auto& u = a[p][i];
                    auto& v = b[p][j/2];
                    row8::mma_m16n8k32_s8(acc[i][j],u[0],u[1],u[2],u[3],v[j%2],v[j%2+2]);
                }
    };
    stage(0,0);
    stage(1,64);
    #pragma unroll 1
    for (unsigned k=0;k<K-64;k+=192) {
        step(0,k);
        step(1,k+64);
        step(2,k+128);
    }
    step(0,K-64);
    #pragma unroll
    for (unsigned i=0;i<F;++i)
        #pragma unroll
        for (unsigned h=0;h<2;++h) {
            const unsigned row = m0+mr+16*i+8*h+lane/4;
            if (row >= n) continue;
            #pragma unroll
            for (unsigned j=0;j<4;++j) {
                int* dst = out+row*N+n0+nr+8*j+2*(lane%4);
                const int2 v = {acc[i][j][2*h],acc[i][j][2*h+1]};
                if (!(uintptr_t(out)&7)) *reinterpret_cast<int2*>(dst) = v;
                else { dst[0] = v.x; dst[1] = v.y; }
            }
        }
}

bool launch_hc_down_i8(cudaStream_t st,unsigned n,const void* w,const void* x,int* out) {
    auto launch = [&]<unsigned BM>() {
        hc_down_i8_tc_kernel<BM><<<dim3(hc_rank/64,ceil_div(n,BM)),256,0,st>>>(
            static_cast<const int8_t*>(w),static_cast<const int8_t*>(x),out,n);
    };
    if (n >= 256) launch.template operator()<128>();
    else launch.template operator()<64>();
    return cudaGetLastError() == cudaSuccess;
}

#endif

#if HDLAB_FAST_FMAD
static bool hc_i8tc() {
    static const bool enabled=[] {
        const char* v=std::getenv("HDLAB_HC_PREFILL_I8TC");
        return !v || std::strcmp(v,"0")!=0;
    }();
    return enabled;
}

// One warp per token. Each lane owns two or three contiguous rank quads.
__global__ void hc_activate_fast_i8_kernel(const int* raw,const float* ws,const float* xs,
                                           char4* mid,float* router_scale,unsigned n) {
    const unsigned t=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if (t>=n) return;
    float4 v[3]{};
    float peak=0.f;
    #pragma unroll
    for (unsigned j=0; j<3; ++j) {
        const unsigned c=j*32+lane;
        if (c>=hc_rank/4) continue;
        const int* src = raw+t*hc_rank+4*c;
        const int4 a = !(uintptr_t(raw)&15) ? *reinterpret_cast<const int4*>(src)
                                            : make_int4(src[0],src[1],src[2],src[3]);
        const float4 w=reinterpret_cast<const float4*>(ws)[c];
        const float x=xs[t];
        v[j]={hc_activate(float(a.x)*w.x*x),hc_activate(float(a.y)*w.y*x),
              hc_activate(float(a.z)*w.z*x),hc_activate(float(a.w)*w.w*x)};
        peak=fmaxf(peak,fmaxf(fmaxf(fabsf(v[j].x),fabsf(v[j].y)),fmaxf(fabsf(v[j].z),fabsf(v[j].w))));
    }
    peak=row8::warp_peak(peak);
    const float scale=peak ? peak/127.f : 1.f;
    if (!lane) {
        reinterpret_cast<float*>(mid+n*(hc_rank/4))[t]=scale;
        router_scale[t]=0.f;
    }
    #pragma unroll
    for (unsigned j=0; j<3; ++j) {
        const unsigned c=j*32+lane;
        if (c<hc_rank/4) mid[t*(hc_rank/4)+c]=hc_quant4(v[j],1.f/scale);
    }
}

// INT8 Down owns 32 tokens x 320 ranks. Up owns 64 tokens x 256 rows.
// Each warp handles all token fragments for its 32 rows. On up it owns
// the same eight channels in all four streams before the shared transpose.
template<bool Up,bool I8,bool W8=true>
__global__ __launch_bounds__(Up ? (I8 ? 256 : 128) : 320, 2) void hc_prefill_tiles_i8(const uint8_t* w,const void* input,const float* norm,
        void* mid,float* x,unsigned n,uint16_t* pack,const uint16_t* router,float* scale) {
    constexpr unsigned K=Up ? hc_rank : H4, Width=Up ? (I8 ? 256 : 128) : hc_rank;
    constexpr unsigned Tokens=I8 ? (Up ? 64 : 32) : 16, Channels=Width/4;
    constexpr unsigned Step=I8 ? 64 : 32, XB=I8 ? 1 : 2, WB=W8 ? 1 : 2;
    constexpr unsigned WC=Step*WB/16;
    static_assert(!I8 || W8);
    struct alignas(16) Stage {
        unsigned w[Width][WC*4], a[Tokens][16];
    };
    __shared__ Stage sm[2];
    const unsigned tid=threadIdx.x, warp=tid/32, lane=tid%32, g=lane/4, l=lane%4;
    const unsigned t0=blockIdx.y*Tokens, c0=blockIdx.x*Channels;
    auto row=[&](unsigned j){ return Up ? (j/Channels)*hidden+c0+j%Channels : j; };
    auto stage=[&](unsigned b,unsigned k) {
        #pragma unroll
        for(unsigned i=0;i<WC;++i) {
            unsigned j=i*Width+tid, r=j/WC, c=j%WC;
            exact_copy16(&sm[b].w[r][4*(c^((r/(8/WC))%WC))],w+WB*(row(r)*K+k)+16*c);
        }
        if (tid<Tokens*4) {
            unsigned r=tid/4,c=tid%4;
            exact_copy16(&sm[b].a[r][4*(c^((r/2)%4))],
                static_cast<const uint8_t*>(input)+XB*(min(t0+r,n-1)*K+k)+16*c);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    using Acc=std::conditional_t<I8,int,float>;
    Acc d[Tokens/16][4][4]{};
    stage(0,0);
    #pragma unroll 1
    for(unsigned k=0;k<K;k+=Step) {
        unsigned b=(k/Step)%2;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if(k+Step<K) stage(b^1,k+Step);
        #pragma unroll
        for(unsigned p=0;p<2;++p) {
            unsigned a[Tokens/16][4];
            #pragma unroll
            for(unsigned f=0;f<Tokens/16;++f)
                exact_ldmatrix_x4(a[f][0],a[f][1],a[f][2],a[f][3],
                    &sm[b].a[16*f+lane%16][4*((2*p+lane/16)^((lane/2)%4))]);
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                unsigned r=Up ? Channels*j+8*warp : 32*warp+8*j;
                unsigned b0,b1;
                if constexpr (I8 || !W8)
                    exact_ldmatrix_x2(b0,b1,&sm[b].w[r+lane%8][4*((2*p+(lane/8)%2)^((lane/2)%4))]);
                else row8::pairs(sm[b].w[r+g][4*(p^(g/4))+l],b0,b1);
                #pragma unroll
                for(unsigned f=0;f<Tokens/16;++f) {
                    auto& v=d[f][j];
                    auto& u=a[f];
                    if constexpr (I8) row8::mma_m16n8k32_s8(v,u[0],u[1],u[2],u[3],b0,b1);
                    else mma_m16n8k16_f32_bf16(v[0],v[1],v[2],v[3],u[0],u[1],u[2],u[3],b0,b1);
                }
            }
        }
    }
    const auto* ws=reinterpret_cast<const float*>(w+H4*hc_rank);
    const auto* xs=reinterpret_cast<const float*>(static_cast<const uint8_t*>(input)+n*K);
    // Reuse retired stage storage for the ten warp maxima per token.
    __syncthreads();
    if constexpr (Up && I8) {
        // Pad by four pairs to spread the eight MMA token groups across banks.
        constexpr unsigned Pitch=Width/2+4;
        static_assert(32*Pitch*sizeof(float2)<=sizeof(sm));
        auto* logits=reinterpret_cast<float2*>(sm);
        const auto* a=reinterpret_cast<const __nv_bfloat162*>(norm);
        #pragma unroll
        for(unsigned base=0;base<Tokens;base+=32) {
            if(base) __syncthreads();
            #pragma unroll
            for(unsigned h=0;h<4;++h) {
                unsigned r=8*h+g, t=t0+base+r;
                float sx=t<n ? xs[t] : 1.f;
                #pragma unroll
                for(unsigned j=0;j<4;++j) {
                    unsigned c=j*hidden+c0+8*warp+2*l;
                    auto& v=d[base/16+h/2][j];
                    logits[r*Pitch+j*32+4*warp+l]={
                        float(v[2*(h%2)])*ws[c]*sx,float(v[2*(h%2)+1])*ws[c+1]*sx};
                }
            }
            __syncthreads();
            #pragma unroll
            for(unsigned r=warp;r<32;r+=8) {
                unsigned t=t0+base+r, c=c0+2*lane;
                if(t>=n) continue;
                float2 y{};
                #pragma unroll
                for(unsigned j=0;j<4;++j) {
                    float2 z=logits[r*Pitch+j*32+lane];
                    float2 v=__bfloat1622float2(a[(t*H4+j*hidden+c)/2]);
                    y.x+=sigmoid(z.x)*v.x;
                    y.y+=sigmoid(z.y)*v.y;
                }
                y.x*=.25f; y.y*=.25f;
                unsigned dst=(t*hidden+c)/2;
                reinterpret_cast<float2*>(x)[dst]=y;
                if(pack) reinterpret_cast<unsigned*>(pack)[dst]=exact_pair(y);
                if(router) {
                    float dot=y.x*quant::from_bf16(router[c])+y.y*quant::from_bf16(router[c+1]);
                    dot=warp_reduce(dot);
                    if(!lane) atomicAdd(scale+t,dot);
                }
            }
        }
        return;
    }
    auto* peaks=reinterpret_cast<float*>(sm);
    if constexpr (!Up && I8) {
        float values[4][4][2];
        #pragma unroll
        for(unsigned h=0;h<4;++h) {
            unsigned r=8*h+g, t=t0+r;
            float sx=t<n ? xs[t] : 1.f, peak=0;
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                #pragma unroll
                for(unsigned i=0;i<2;++i) {
                    unsigned c=32*warp+8*j+2*l+i;
                    float z=float(d[h/2][j][2*(h%2)+i])*ws[c]*sx;
                    values[h][j][i]=hc_activate(z);
                    peak=fmaxf(peak,fabsf(values[h][j][i]));
                }
            }
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2));
            if(!l) peaks[r*10+warp]=peak;
        }
        __syncthreads();
        #pragma unroll
        for(unsigned h=0;h<4;++h) {
            unsigned r=8*h+g, t=t0+r;
            float peak=0;
            #pragma unroll
            for(unsigned j=0;j<10;++j) peak=fmaxf(peak,peaks[r*10+j]);
            float s=peak ? peak/127.f : 1.f;
            if(!warp && !l && t<n) {
                reinterpret_cast<float*>(static_cast<int8_t*>(mid)+n*hc_rank)[t]=s;
                scale[t]=0;
            }
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                float a=values[h][j][0], b=values[h][j][1];
                float c=__shfl_xor_sync(0xffffffff,a,1), e=__shfl_xor_sync(0xffffffff,b,1);
                if(!(l&1) && t<n)
                    static_cast<char4*>(mid)[t*(hc_rank/4)+8*warp+2*j+l/2]=hc_quant4({a,b,c,e},1.f/s);
            }
        }
    } else if constexpr (!I8) {
        #pragma unroll
        for(unsigned h=0;h<Tokens/8;++h) {
            unsigned t=t0+g+8*h;
            float v[4][2];
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                #pragma unroll
                for(unsigned i=0;i<2;++i) {
                    unsigned c=Up ? j*hidden+c0+8*warp+2*l+i : 32*warp+8*j+2*l+i;
                    float z=float(d[h/2][j][2*(h%2)+i])*(W8 ? ws[c] : 1.f);
                    if constexpr (Up) {
                        const auto* a=reinterpret_cast<const __nv_bfloat16*>(norm);
                        v[j][i]=t<n ? sigmoid(z)*__bfloat162float(a[t*H4+c]) : 0.f;
                    } else {
                        v[j][i]=hc_activate(z);
                    }
                }
            }
            if constexpr (Up) {
                float dot=0;
                #pragma unroll
                for(unsigned i=0;i<2;++i) {
                    unsigned c=c0+8*warp+2*l+i;
                    float y=.25f*(v[0][i]+v[1][i]+v[2][i]+v[3][i]);
                    if(t<n) {
                        x[t*hidden+c]=y;
                        if(pack) pack[t*hidden+c]=__bfloat16_as_ushort(__float2bfloat16_rn(y));
                        if(router) dot+=y*quant::from_bf16(router[c]);
                    }
                }
                if(router) {
                    dot+=__shfl_xor_sync(0xffffffff,dot,1);
                    dot+=__shfl_xor_sync(0xffffffff,dot,2);
                    if(!l && t<n) atomicAdd(scale+t,dot);
                }
            } else {
                if(t<n) {
                    if(!warp && !l) scale[t]=0;
                    #pragma unroll
                    for(unsigned j=0;j<4;++j) {
                        #pragma unroll
                        for(unsigned i=0;i<2;++i) {
                            unsigned z=t*hc_rank+32*warp+8*j+2*l+i;
                            static_cast<__nv_bfloat16*>(mid)[z]=__float2bfloat16_rn(v[j][i]);
                        }
                    }
                }
            }
        }
    }
}
#endif
