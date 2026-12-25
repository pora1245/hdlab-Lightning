#pragma once
#if HDLAB_FAST_FMAD
__device__ __forceinline__ float hc_peak4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
}
#endif
// SM80 Hyper-Connection (HC) optimized kernels for Qwen3.8.
// Included inside anonymous namespace in qwen38_forward.cu (#ifdef __CUDACC__).

__device__ __forceinline__ float4 hc_gain4(const Tensor& w, unsigned wi) {
    if (!w.raw) return make_float4(1.f, 1.f, 1.f, 1.f);
    if (w.type == Dtype::F32 && !(uintptr_t(w.raw) & 15u)) {
        const float4 v = *reinterpret_cast<const float4*>(w.raw + uint64_t(wi) * 4u);
        return make_float4(1.f + v.x, 1.f + v.y, 1.f + v.z, 1.f + v.w);
    }
    if (w.type == Dtype::Bf16 && !(uintptr_t(w.raw) & 7u)) {
        const uint2 v = *reinterpret_cast<const uint2*>(w.raw + uint64_t(wi) * 2u);
        return make_float4(1.f + quant::from_bf16(uint16_t(v.x)),
                           1.f + quant::from_bf16(uint16_t(v.x >> 16)),
                           1.f + quant::from_bf16(uint16_t(v.y)),
                           1.f + quant::from_bf16(uint16_t(v.y >> 16)));
    }
    return make_float4(w.gain(wi), w.gain(wi + 1u), w.gain(wi + 2u), w.gain(wi + 3u));
}

struct MoeInject : Inject {
    const uint2* dbuf;
    const Route* routes;
};

template<bool FuseMoeCombine>
using InjectInput = std::conditional_t<FuseMoeCombine,MoeInject,Inject>;

__device__ __forceinline__ float4 hc_load4(HcStorage x,unsigned i) {
    if (!x.bf16) return __ldcs(reinterpret_cast<const float4*>(x.data)+i);
    const uint2 v = __ldcs(reinterpret_cast<const uint2*>(x.data)+i);
    return exact_unpack(v.x,v.y);
}

__device__ __forceinline__ void hc_store4(HcStorage x,unsigned i,float4 v) {
    if (x.bf16)
        __stcs(reinterpret_cast<uint2*>(x.data)+i,
               make_uint2(exact_pair({v.x,v.y}),exact_pair({v.z,v.w})));
    else __stcs(reinterpret_cast<float4*>(x.data)+i,v);
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
static bool hc_plugin_v1() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_HC_PLUGIN_V1");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

static bool hc_warpnorm_batch() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_HC_WARPNORM_BATCH");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

// One CTA owns a complete stream. Keep the injected FP32 vector live through
// normalization, independent of the precision used to persist the residual.
struct HcNormInject {
    __device__ static __forceinline__ void normalize(float4 x,float4 g,uint2* dst) {
        __shared__ float sums[20];
        const unsigned lane = threadIdx.x % 32;
        const float local = (x.x*x.x + x.y*x.y) + (x.z*x.z + x.w*x.w);
        const float sum = warp_reduce(local);
        if (!lane) sums[threadIdx.x / 32] = sum;
        __syncthreads();
        const float total = warp_reduce(lane < 20 ? sums[lane] : 0.f);
        const float inv = rsqrtf(total / float(hidden) + 1.e-6f);
        *dst = hc_pack4({x.x*inv*g.x,x.y*inv*g.y,x.z*inv*g.z,x.w*inv*g.w});
    }
};
#endif

// Decode (n <= 32) vectorized fused Inject + RMSNorm.
// 640 threads/CTA, one float4 per thread. Issue independent reads before the reduction.
// Hoists scalar sigmoid (1 EX2 vs 5120), uses LDG.128/STG.128 and STS.128, keeps float4 x
// in registers for the output store, and preserves exact 128-lane FMA + XOR reduction order
// in the FP32 reference path. Packed stores occur after FP32 arithmetic.
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
// Decode layout is BF16, then INT8, then four scales per token.
// Each 640-thread CTA owns exactly one hidden-wide stream.
__device__ __forceinline__ void hc_decode_quant(float* out,uint2 bits) {
    __shared__ float peaks[20];
    const unsigned tid=threadIdx.x, lane=tid%32, stream=4*blockIdx.y+blockIdx.x;
    const float4 v=exact_unpack(bits.x,bits.y);
    float peak=row8::warp_peak(hc_peak4(v));
    if(!lane) peaks[tid/32]=peak;
    __syncthreads();
    peak=row8::warp_peak(lane<20 ? peaks[lane] : 0.f);
    const float scale=peak ? peak/127.f : 1.f;
    if(!tid) out[gridDim.y*(3*H4/4)+stream]=scale;
    reinterpret_cast<char4*>(out+gridDim.y*(H4/2))[stream*(hidden/4)+tid]=hc_quant4(v,1.f/scale);
}

template<bool FuseMoeCombine = false,bool Bf16Out = false,bool WarpNorm = false,bool Quantize = false>
#elif HDLAB_FAST_FMAD
template<bool FuseMoeCombine = false,bool Bf16Out = false>
#else
template<bool FuseMoeCombine = false>
#endif
__global__ __launch_bounds__(640, 2) void hc_norm_inject_decode_kernel(
        const __grid_constant__ InjectInput<FuseMoeCombine> op, float* out, const __grid_constant__ Tensor w) {
    static_assert(hidden == 2560u);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    __shared__ __align__(16) float values[WarpNorm ? 1 : hidden];
    __shared__ float partial[WarpNorm ? 1 : 4];
#else
    __shared__ __align__(16) float values[hidden];
    __shared__ float partial[4];
#endif
    const unsigned h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const unsigned j = tid * 4u;
#if HDLAB_FAST_FMAD
    const unsigned idx = (r*4+h)*(hidden/4)+tid;
    auto* hp = reinterpret_cast<float4*>(op.hyper.data)+idx;
    float4 x = op.hyper.bf16 ? hc_load4(op.hyper,idx) : *hp;
#else
    auto* hp = reinterpret_cast<float4*>(op.hyper.data + uint64_t(r) * H4 + h * hidden) + tid;
    float4 x = *hp;
#endif
    float4 blk;
    if constexpr (FuseMoeCombine)
        blk = routed::combine4<false,true>(reinterpret_cast<const float*>(op.dbuf),op.routes,r,tid);
    else blk = reinterpret_cast<const float4*>(op.block + uint64_t(r) * hidden)[tid];
    const float4 sh = op.shared
        ? reinterpret_cast<const float4*>(op.shared + uint64_t(r) * hidden)[tid] : float4{};
    const float gate = op.inject[r * 4u + h];
    // Evaluate both warp-uniform sigmoids in one pass.
    const float scale = op.shared ? op.scale[r] : 0.f;
    const float sig = sigmoid((tid & 1u) ? scale : .25f * gate);
    const float scale_s = __shfl_sync(0xffffffffu, sig, 1);
    const float inj_s = 2.f * __shfl_sync(0xffffffffu, sig, 0);
    float4 y;
    if (op.shared) {
        y = make_float4(blk.x + scale_s * sh.x, blk.y + scale_s * sh.y,
                        blk.z + scale_s * sh.z, blk.w + scale_s * sh.w);
    } else {
        y = make_float4(blk.x + 0.f, blk.y + 0.f, blk.z + 0.f, blk.w + 0.f);
    }

    const unsigned wi = (w.cols == hidden) ? j : (h * hidden + j);
    const float4 g = hc_gain4(w, wi);
    x.x += inj_s * y.x;
    x.y += inj_s * y.y;
    x.z += inj_s * y.z;
    x.w += inj_s * y.w;
#if HDLAB_FAST_FMAD
    if (op.hyper.bf16) hc_store4(op.hyper,idx,x);
    else
#endif
        *hp = x;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if constexpr (WarpNorm) {
        static_assert(hidden == 640u * 4u);
        static_assert(Bf16Out);
        HcNormInject::normalize(x,g,reinterpret_cast<uint2*>(out)+idx);
        return;
    }
#endif
    reinterpret_cast<float4*>(values)[tid] = x;
    __syncthreads();

    if (tid < 128u) {
        float sum = 0.f;
        #pragma unroll
        for (unsigned stripe = 0; stripe < hidden/128; ++stripe) {
            // Fixed trip count lets ptxas issue multiple LDS ahead of FFMA.
            const float v = values[128*stripe+tid];
            sum = ::fmaf(v,v,sum);
        }
        sum = warp_reduce(sum);
        if (!(tid & 31u)) partial[tid >> 5] = sum;
    }
    __syncthreads();

    const float inv = 1.f / ::sqrtf(warp_reduce<false, 4>(partial[tid & 3u]) / float(hidden) + 1.e-6f);
#if HDLAB_FAST_FMAD
    if constexpr (Bf16Out) {
        const uint2 bits=hc_pack4({x.x*inv*g.x,x.y*inv*g.y,x.z*inv*g.z,x.w*inv*g.w});
        reinterpret_cast<uint2*>(out)[idx] = bits;
#ifndef HDLAB_QWEN38_SCALED_TEST
        if constexpr (Quantize) hc_decode_quant(out,bits);
#endif
        return;
    }
#endif
    reinterpret_cast<float4*>(out + (uint64_t(r) * 4u + h) * hidden)[tid] =
        make_float4(x.x * inv * g.x, x.y * inv * g.y, x.z * inv * g.z, x.w * inv * g.w);
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
// Coalesced output layout: part[split][tok][out_c] -> finish reads float4 coalesced AND writes float4 coalesced!
template<int SPLITS, int STAGES = 4, bool W8 = false>
__global__ __launch_bounds__(128, 3)
void hc_down_64x32_bf16_kernel(const __nv_bfloat16* __restrict__ W,
                     const __nv_bfloat16* __restrict__ W_inj,
                     const void* __restrict__ X,
                     float* __restrict__ part,unsigned n) {
    static_assert(H4 == 10240 && hc_rank == 320 && H4 % (64*SPLITS) == 0);
    const auto policy = hc_l2_evict_first();
    constexpr unsigned SPAN = H4 / SPLITS;
    constexpr unsigned KSTEPS = SPAN / 64;
    __shared__ __align__(16) uint32_t sm_w[STAGES][64][32];
    __shared__ __align__(16) uint32_t sm_x[STAGES][32][32];
    const unsigned tile = blockIdx.x, split = blockIdx.y;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned base_k = split * SPAN;
    const bool is_inj = (tile == 5);

    // K128 INT8 stages occupy the same space as K64 BF16 injection stages.
    // Each partial fits exactly in float (at most 640 * 128^2).
    float d[4][4]{};
    if (W8 && !is_inj) {
        constexpr unsigned Steps=SPAN/128;
        static_assert(!W8 || (SPAN%128==0 && STAGES==4));
        const auto* q=static_cast<const uint8_t*>(X)+2*n*H4;
        auto load=[&](unsigned k) {
            const unsigned st=k%STAGES, off=base_k+k*128;
            #pragma unroll
            for(unsigned i=0;i<4;++i) {
                unsigned r=i*16+tid/8, c=tid%8, j=4*(c^(r%8));
                hc_copy16_evict(&sm_w[st][r][j],reinterpret_cast<const uint8_t*>(W)+
                                (tile*64+r)*H4+off+16*c,policy);
                if(i<2) exact_copy16(&sm_x[st][r][j],q+min(r,n-1)*H4+off+16*c);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        int acc[4][4]{};
        #pragma unroll
        for(unsigned k=0;k<3;++k) load(k);
        #pragma unroll
        for(unsigned k=0;k<Steps;++k) {
            if(k+3<Steps) load(k+3);
            else asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 3;" ::: "memory");
            __syncthreads();
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                unsigned a,b,c,e;
                const unsigned col=4*((2*j+lane/16)^(lane%8));
                exact_ldmatrix_x4(a,b,c,e,&sm_w[k%4][warp*16+lane%16][col]);
                #pragma unroll
                for(unsigned h=0;h<2;++h) {
                    unsigned u,v,y,z;
                    exact_ldmatrix_x4(u,v,y,z,&sm_x[k%4][16*h+lane%8+8*(lane/16)]
                                      [4*((2*j+(lane/8)%2)^(lane%8))]);
                    row8::mma_m16n8k32_s8(acc[2*h],a,b,c,e,u,v);
                    row8::mma_m16n8k32_s8(acc[2*h+1],a,b,c,e,y,z);
                }
            }
            if(k+4<Steps) __syncthreads();
        }
        #pragma unroll
        for(unsigned i=0;i<16;++i) d[i/4][i%4]=float(acc[i/4][i%4]);
    } else {
        auto load_stage = [&](unsigned st, unsigned ks) {
            if (!is_inj) {
                #pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    unsigned idx = i * 128 + tid;
                    unsigned r = idx >> 3, c = idx & 7;
                    unsigned sc = c ^ (r & 7);
                    hc_copy16_evict(&sm_w[st][r][sc * 4], W + uint64_t(tile * 64 + r) * H4 + base_k + ks * 64 + c * 8, policy);
                }
            } else {
                // Only 4 rows of inject (4*8 = 32 uint4s)!
                if (tid < 32) {
                    unsigned r = tid >> 3, c = tid & 7;
                    unsigned sc = c ^ (r & 7);
                    hc_copy16_evict(&sm_w[st][r][sc * 4], W_inj + uint64_t(r) * H4 + base_k + ks * 64 + c * 8, policy);
                }
            }
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const unsigned r = i*16 + tid/8, c = tid%8;
                const unsigned src_r = min(r,n-1u);
                exact_copy16(&sm_x[st][r][(c^(r&7))*4],
                             static_cast<const __nv_bfloat16*>(X)+src_r*H4+base_k+ks*64+c*8);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        #pragma unroll
        for (unsigned s = 0; s < STAGES-1; ++s) load_stage(s,s);


        #pragma unroll 1
        for (unsigned ks = 0; ks < KSTEPS; ++ks) {
            const unsigned st = ks % STAGES;
            if constexpr (STAGES == 4) asm volatile("cp.async.wait_group 2;" ::: "memory");
            else asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            if (!is_inj || warp == 0) {
                #pragma unroll
                for (unsigned k16 = 0; k16 < 4; ++k16) {
                    // A tiles vary row half first. B tiles vary K half first
                    // because X[token][k] represents a column-major MMA operand.
                    // Duplicate the four valid inject rows for discarded lanes.
                    const unsigned arow = is_inj ? lane%4 : warp*16 + (lane&15);
                    const unsigned acol4 = (k16 * 2 + ((lane >> 4) & 1)) ^ (arow & 7);
                    uint32_t a0, a1, a2, a3;
                    exact_ldmatrix_x4(a0, a1, a2, a3, &sm_w[st][arow][acol4 * 4]);
                    #pragma unroll
                    for (unsigned bh = 0; bh < 2; ++bh) {
                        const unsigned brow = bh * 16 + (lane & 7) + (((lane >> 4) & 1) << 3);
                        const unsigned bcol4 = (k16 * 2 + ((lane >> 3) & 1)) ^ (brow & 7);
                        uint32_t b0, b1, b2, b3;
                        exact_ldmatrix_x4(b0, b1, b2, b3, &sm_x[st][brow][bcol4 * 4]);
                        mma_m16n8k16_f32_bf16(d[bh*2+0][0], d[bh*2+0][1], d[bh*2+0][2], d[bh*2+0][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_bf16(d[bh*2+1][0], d[bh*2+1][1], d[bh*2+1][2], d[bh*2+1][3], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
            if (ks + STAGES - 1 < KSTEPS) load_stage((ks + STAGES - 1) % STAGES, ks + STAGES - 1);
            else asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }
    // Transpose [64, 32] -> [32, 64] in SMEM so global write is coalesced [split][tok][out_c]!
    __syncthreads();
    float* sm_t = reinterpret_cast<float*>(sm_w);
    const unsigned g = lane >> 2, t = lane & 3;
    if (!is_inj || warp == 0) {
        #pragma unroll
        for (unsigned nt = 0; nt < 4; ++nt) {
            unsigned oc0 = warp * 16 + g, oc1 = oc0 + 8;
            unsigned t0 = nt * 8 + 2 * t;
            sm_t[(t0 + 0) * 64 + oc0] = d[nt][0];
            sm_t[(t0 + 1) * 64 + oc0] = d[nt][1];
            sm_t[(t0 + 0) * 64 + oc1] = d[nt][2];
            sm_t[(t0 + 1) * 64 + oc1] = d[nt][3];
        }
    }
    __syncthreads();
    const unsigned stride = W_inj ? hc_rank+4 : hc_rank;
    float* pbase = part + uint64_t(split) * n * stride;
    if (!is_inj) {
        // 32 rows x 16 float4s = 512 float4s / 128 threads = 4 float4s/thread!
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned idx = i * 128 + tid;
            unsigned tok = idx >> 4, c4 = idx & 15;
            if (tok < n) *reinterpret_cast<float4*>(pbase + tok * stride + tile * 64 + c4 * 4) =
                reinterpret_cast<const float4*>(sm_t + tok * 64)[c4];
        }
    } else if (tid < n) {
        *reinterpret_cast<float4*>(pbase + tid * stride + hc_rank) =
            *reinterpret_cast<const float4*>(sm_t + tid * 64);
    }
}

// A token fits in 80 float4 lanes plus one optional injection lane.
template<unsigned Splits>
__global__ void hc_down_finish_vec_i8_kernel(const float* part,float* low,float* inj,
        unsigned n,const float* ws,const float* xs,bool pack) {
    static_assert(Splits%4==0);
    __shared__ float4 sums[4][81];
    __shared__ float peaks[3];
    const unsigned t=blockIdx.x, stream=threadIdx.x/96, i=threadIdx.x%96;
    const unsigned stride=hc_rank/4+unsigned(inj!=nullptr);
    float4 v{};
    if(i<stride) {
        #pragma unroll
        for(unsigned k=0;k<Splits/4;++k) {
            const unsigned split=stream*(Splits/4)+k;
            const float4 a=reinterpret_cast<const float4*>(part)[(split*n+t)*stride+i];
            v.x+=a.x; v.y+=a.y; v.z+=a.z; v.w+=a.w;
        }
        sums[stream][i]=v;
    }
    __syncthreads();
    if(stream) return;
    if(i<stride) {
        v={};
        #pragma unroll
        for(unsigned h=0;h<4;++h) {
            const float4 a=sums[h][i];
            const float s=ws && i<hc_rank/4 ? xs[4*t+h] : 1.f;
            v.x+=a.x*s; v.y+=a.y*s; v.z+=a.z*s; v.w+=a.w*s;
        }
        if(i==hc_rank/4) {
            reinterpret_cast<float4*>(inj)[t]=v;
            v={};
        } else {
            if(ws) {
                const float4 w=reinterpret_cast<const float4*>(ws)[i];
                v={v.x*w.x,v.y*w.y,v.z*w.z,v.w*w.w};
            }
            v={hc_activate(v.x),hc_activate(v.y),hc_activate(v.z),hc_activate(v.w)};
            if(!pack) reinterpret_cast<float4*>(low)[t*(hc_rank/4)+i]=v;
        }
    }
    if(!pack) return;
    float peak=row8::warp_peak(hc_peak4(v));
    if(!(i%32)) peaks[i/32]=peak;
    // Only the three warps of stream zero participate in packing.
    asm volatile("bar.sync 1, 96;" ::: "memory");
    peak=fmaxf(peaks[0],fmaxf(peaks[1],peaks[2]));
    const float scale=peak ? peak/127.f : 1.f;
    if(!i) low[n*(hc_rank/4)+t]=scale;
    if(i<hc_rank/4) reinterpret_cast<char4*>(low)[t*(hc_rank/4)+i]=hc_quant4(v,1.f/scale);
}

template<int SPLITS>
__global__ __launch_bounds__(32, 8) void hc_down_finish_vec_kernel(const float* __restrict__ part, float* __restrict__ low, float* __restrict__ inj,unsigned n) {
    const unsigned stride = inj ? hc_rank+4 : hc_rank;
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * (stride / 4)) return;
    float4 s{};
    const float4* p4 = reinterpret_cast<const float4*>(part) + idx;
    const unsigned S4 = n * (stride / 4);
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        float4 v = __ldg(p4 + sp * S4);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    unsigned tok = inj ? idx/81 : idx/80, c4 = idx - tok*(stride/4);
    if (c4 == hc_rank / 4) {
        reinterpret_cast<float4*>(inj)[tok] = s;
    } else {
        auto silu = [](float x) { float a = 0.25f * x; return a*sigmoid(a); };
        reinterpret_cast<float4*>(low)[tok * (hc_rank / 4) + c4] = {silu(s.x), silu(s.y), silu(s.z), silu(s.w)};
    }
}


template<int Splits>
static bool launch_hc_down_n32(cudaStream_t st,unsigned n,const uint8_t* down,const uint8_t* inject,
                               const float* normalized,float* part,float* low,float* gates) {
    const unsigned stride = inject ? hc_rank+4 : hc_rank;
    hc_down_64x32_bf16_kernel<Splits><<<dim3(inject ? 6 : 5,Splits),128,0,st>>>(
        reinterpret_cast<const __nv_bfloat16*>(down),reinterpret_cast<const __nv_bfloat16*>(inject),
        normalized,part,n);
    if (cudaGetLastError() != cudaSuccess) return false;
    hc_down_finish_vec_kernel<Splits><<<ceil_div(n * (stride / 4u), 32u), 32, 0, st>>>(
        part,low,inject ? gates : nullptr,n);
    return cudaGetLastError() == cudaSuccess;
}

__device__ __forceinline__ uint4 hc_pack8(float4 lo,float4 hi) {
    auto pair = [](float a,float b) {
        unsigned bits;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(b),"f"(a));
        return bits;
    };
    return {pair(lo.x,lo.y),pair(lo.z,lo.w),pair(hi.x,hi.y),pair(hi.z,hi.w)};
}

__device__ __forceinline__ float4 hc_accumulate(float4 sum,float weight,float4 v) {
    return {__fmaf_rn(weight,v.x,sum.x),__fmaf_rn(weight,v.y,sum.y),
            __fmaf_rn(weight,v.z,sum.z),__fmaf_rn(weight,v.w,sum.w)};
}

__device__ __forceinline__ float4 hc_unpack4(unsigned lo,unsigned hi) {
    const float2 a = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(lo),uint16_t(lo>>16)});
    const float2 b = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(hi),uint16_t(hi>>16)});
    return {a.x,a.y,b.x,b.y};
}

__device__ __forceinline__ float hc_dot4(float acc,float4 x,float4 y) {
    acc = __fmaf_rn(x.x,y.x,acc);
    acc = __fmaf_rn(x.y,y.y,acc);
    acc = __fmaf_rn(x.z,y.z,acc);
    return __fmaf_rn(x.w,y.w,acc);
}

// Each thread owns eight columns across all four streams.
template<bool FuseNextInject,bool ApplyInject,bool FuseMoeCombine,bool Quantize = false>
__global__ __launch_bounds__(320, hdlab::sm90_relax_blocks(3)) void hc_norm_inject_prefill_320_kernel(
        const __grid_constant__ InjectInput<FuseMoeCombine> op,float* out,
        const __grid_constant__ Tensor w,const uint8_t* next_inject,float* inject_out) {
    static_assert(hidden == 2560u && H4 == 10240u && top_k == 10u);
    static_assert(ApplyInject == FuseMoeCombine && (!ApplyInject || FuseNextInject));
    __shared__ float partial[4][10], inj_partial[4][10];
    __shared__ uint4 cached[Quantize ? H4/8 : 1];
    float peak=0.f;
    const unsigned r = blockIdx.x, tid = threadIdx.x, lane = tid%32, warp = tid/32;
    float4 ylo{}, yhi{};
    float sig{};
    if constexpr (ApplyInject) {
        const unsigned col = r*320+tid;
        const float weight = lane < top_k ? op.routes[r*top_k+lane].weight : 0.f;
        const auto* row = reinterpret_cast<const uint4*>(op.dbuf)+uint64_t(r)*top_k*320+tid;
        uint4 slot[4];
        #pragma unroll
        for (unsigned k = 0; k < 4; ++k) slot[k] = __ldcs(row+k*320);
        #pragma unroll
        for (unsigned k = 0; k < top_k; ++k) {
            const uint4 v = slot[k%4];
            if (k+4 < top_k) slot[k%4] = __ldcs(row+(k+4)*320);
            const float a = __shfl_sync(0xffffffffu,weight,k);
            ylo = hc_accumulate(ylo,a,hc_unpack4(v.x,v.y));
            yhi = hc_accumulate(yhi,a,hc_unpack4(v.z,v.w));
        }
        // Read the old gates before the RMS barrier (inject_out may alias).
        const float gate = op.inject[r*4+lane%4];
        sig = sigmoid(lane == 4 && op.shared ? op.scale[r] : .25f*gate);
        if (op.shared) {
            const auto* s = reinterpret_cast<const float4*>(op.shared)+2*col;
            const float a = __shfl_sync(0xffffffffu,sig,4);
            ylo = hc_accumulate(ylo,a,__ldcs(s));
            yhi = hc_accumulate(yhi,a,__ldcs(s+1));
        }
    }

    auto* hbase = reinterpret_cast<uint4*>(op.hyper.data)+uint64_t(r)*4u*320u+tid;
    auto load_gain = [&](unsigned wi,float4& lo,float4& hi) {
        if (w.type == Dtype::F32) {
            const auto* g = reinterpret_cast<const float4*>(w.raw)+2*wi;
            lo = __ldg(g);
            hi = __ldg(g+1);
        } else {
            const uint4 g = __ldg(reinterpret_cast<const uint4*>(w.raw)+wi);
            lo = hc_unpack4(g.x,g.y);
            hi = hc_unpack4(g.z,g.w);
        }
    };
    auto* obase = reinterpret_cast<uint4*>(out)+uint64_t(r)*4u*320u+tid;
    float inj[4]{};
    auto normalize = [&](unsigned h,float4 lo,float4 hi,float4 gl,float4 gh) {
        const unsigned c = h*320u+tid;
        const float sum = warp_reduce(lane < 10 ? partial[h][lane] : 0.f);
        const float inv = rsqrtf(sum/float(hidden)+1.e-6f);
        auto norm = [inv](float4 x,float4 g) -> float4 {
            return {x.x*inv*(1.f+g.x),x.y*inv*(1.f+g.y),
                    x.z*inv*(1.f+g.z),x.w*inv*(1.f+g.w)};
        };
        const float4 nlo = norm(lo,gl);
        const float4 nhi = norm(hi,gh);
        const uint4 bits=hc_pack8(nlo,nhi);
        __stcs(obase+h*320u,bits);
        if constexpr (Quantize) {
            cached[c]=bits;
            peak=fmaxf(peak,hc_peak4(hc_unpack4(bits.x,bits.y)));
            peak=fmaxf(peak,hc_peak4(hc_unpack4(bits.z,bits.w)));
        }
        if constexpr (FuseNextInject) {
            const auto* weights = reinterpret_cast<const uint4*>(next_inject)+c;
            const uint4 w0 = __ldg(weights);
            const uint4 w1 = __ldg(weights+H4/8);
            const uint4 w2 = __ldg(weights+2*(H4/8));
            const uint4 w3 = __ldg(weights+3*(H4/8));
            auto dot = [&](float acc,uint4 wt) {
                acc = hc_dot4(acc,nlo,hc_unpack4(wt.x,wt.y));
                return hc_dot4(acc,nhi,hc_unpack4(wt.z,wt.w));
            };
            inj[0] = dot(inj[0],w0);
            inj[1] = dot(inj[1],w1);
            inj[2] = dot(inj[2],w2);
            inj[3] = dot(inj[3],w3);
        }
    };
    if constexpr (ApplyInject) {
        // Keep both FP32 residuals live across RMS. Distinct partial rows
        // let the next pair start while other warps finish the first.
        #pragma unroll 1
        for (unsigned base = 0; base < 4; base += 2) {
            const uint4 v0 = __ldcs(hbase+base*320u);
            const uint4 v1 = __ldcs(hbase+(base+1)*320u);
            asm volatile("" ::: "memory");
            float4 lo[2], hi[2];
            #pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const uint4 v = h ? v1 : v0;
                const float a = 2.f*__shfl_sync(0xffffffffu,sig,base+h);
                lo[h] = hc_accumulate(hc_unpack4(v.x,v.y),a,ylo);
                hi[h] = hc_accumulate(hc_unpack4(v.z,v.w),a,yhi);
                __stcs(hbase+(base+h)*320u,hc_pack8(lo[h],hi[h]));
                const float sum = warp_reduce(hc_dot4(hc_dot4(0.f,lo[h],lo[h]),hi[h],hi[h]));
                if (!lane) partial[base+h][warp] = sum;
            }
            __syncthreads();
            #pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                float4 gl, gh;
                load_gain(w.cols == hidden ? tid : (base+h)*320u+tid,gl,gh);
                normalize(base+h,lo[h],hi[h],gl,gh);
            }
        }
    } else {
        const uint4 v0 = __ldcs(hbase);
        const uint4 v1 = __ldcs(hbase+320u);
        const uint4 v2 = __ldcs(hbase+640u);
        const uint4 v3 = __ldcs(hbase+960u);
        asm volatile("" ::: "memory");

        auto update = [&](unsigned h,const uint4 v) {
            float4 lo = hc_unpack4(v.x,v.y), hi = hc_unpack4(v.z,v.w);
            const float sum = warp_reduce(hc_dot4(hc_dot4(0.f,lo,lo),hi,hi));
            if (!lane) partial[h][warp] = sum;
        };
        update(0,v0);
        update(1,v1);
        update(2,v2);
        update(3,v3);
        __syncthreads();

        float4 gl{}, gh{};
        const bool common = w.cols == hidden;
        if (common) load_gain(tid,gl,gh);
        #pragma unroll
        for (unsigned h = 0; h < 4; ++h) {
            if (!common) load_gain(h*320u+tid,gl,gh);
            const uint4 v = h == 0 ? v0 : h == 1 ? v1 : h == 2 ? v2 : v3;
            normalize(h,hc_unpack4(v.x,v.y),hc_unpack4(v.z,v.w),gl,gh);
        }
    }
    if constexpr (FuseNextInject) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const float v = warp_reduce(inj[j]);
            if (!lane) inj_partial[j][warp] = v;
        }
        __syncthreads();
        if (warp < 4) {
            const float v = warp_reduce(lane < 10 ? inj_partial[warp][lane] : 0.f);
            if (!lane) inject_out[r*4+warp] = v;
        }
    }
    if constexpr (Quantize) {
        __syncthreads();
        peak=row8::warp_peak(peak);
        if (!lane) partial[0][warp]=peak;
        __syncthreads();
        peak=row8::warp_peak(lane<10 ? partial[0][lane] : 0.f);
        const float scale=peak ? peak/127.f : 1.f;
        auto* q=reinterpret_cast<int8_t*>(out)+2ull*gridDim.x*H4;
        if (!tid) reinterpret_cast<float*>(q+gridDim.x*H4)[r]=scale;
        struct alignas(8) Pair { char4 lo,hi; };
        #pragma unroll
        for (unsigned h=0; h<4; ++h) {
            const unsigned c=h*320+tid;
            const uint4 v=cached[c];
            reinterpret_cast<Pair*>(q)[r*(H4/8)+c]={hc_quant4(hc_unpack4(v.x,v.y),1.f/scale),
                                                    hc_quant4(hc_unpack4(v.z,v.w),1.f/scale)};
        }
    }
}
#endif

// Prefill (n > 32) 4-stream fused Inject + RMSNorm (+ optional bit-exact fused inject4_kernel).
// 1 CTA per token, 256 threads (8 warps in GPU 1 256-512t SOL sweet spot, __ldcs streaming loads
// on block/shared/hyper to keep next_inject & gain weights L2-hot).
// - RegisterRms changes only the RMS reduction order. Keep the dot inputs in FP32.
// - FuseNextInject uses the same packed BF16 weights and FP32 inputs as inject4_kernel.
//   Every thread tid in [0,255] processes the exact 5 iterations c = it*2048 + tid*8 (it = 0..4) in
//   strictly increasing order with identical uint4 weight loads, dot4 FMA order, and 8-warp reduction,
//   reading normalized straight from SMEM values[5120] with zero HBM re-read!
// Without a preceding residual (embedding or PLE), only normalize and
// compute the next inject. Keep its FP32 inputs until the dot is complete.
#if HDLAB_FAST_FMAD
// Leave room for three independent top-k sums without spilling the RMS state.
template<bool FuseNextInject, bool AlignedGain = false, bool FastNormBf16 = false,
         bool ApplyInject = true, bool RegisterRms = false, bool FuseMoeCombine = false, bool BlockBf16 = false, bool Quantize = false>
__global__ __launch_bounds__(256, FuseMoeCombine ? 3 : 4) void hc_norm_inject_prefill_kernel(
        const __grid_constant__ InjectInput<FuseMoeCombine> op, float* out, const __grid_constant__ Tensor w,
#else
// Keep the certified non-contracting signature and direct loads intact.
template<bool FuseNextInject, bool AlignedGain = false, bool FastNormBf16 = false,
         bool ApplyInject = true, bool RegisterRms = false>
__global__ __launch_bounds__(256, 4) void hc_norm_inject_prefill_kernel(
        const __grid_constant__ Inject op, float* out, const __grid_constant__ Tensor w,
#endif
        const uint8_t* next_inject, float* inject_out) {
    static_assert(hidden == 2560u && H4 == 10240u);
    // With register RMS and no injection dot, only warp maxima need storage.
    __shared__ __align__(16) float values[RegisterRms && !FuseNextInject ? 8 : 2*hidden];
    static_assert(!RegisterRms || FastNormBf16);
    constexpr unsigned rms_warps = RegisterRms ? 8 : 4;
    // Without the dot barriers a later pair must not overwrite live partials.
    __shared__ float partial[RegisterRms && !FuseNextInject ? 4 : 2][rms_warps];
    __shared__ float inj_partial[4][8];
    const unsigned r = blockIdx.x, tid = threadIdx.x;
    const unsigned warp = tid >> 5, lane = tid & 31u;

#if HDLAB_FAST_FMAD
    // Keep one 256-vector stripe in registers so the injection scratch
    // and BF16 cache together stay below 40 KiB per block.
    constexpr unsigned reg_base=2*(hidden/4);
    // The BF16 block input needs both registers to avoid spilling.
    constexpr bool stripe=Quantize && FuseNextInject && !BlockBf16;
    __shared__ uint2 cached[Quantize ? H4/4-(stripe ? 256 : 0) : 1];
    uint2 reg_bits{};
    float peak=0;
#endif
    float4 y0{}, y1{}, y2{};
    float ig0{}, ig1{}, ig2{}, ig3{};
    if constexpr (ApplyInject) {
        // Distribute the four gates across each warp. Capture all old gates
        // before inject_out can alias them. No vector alignment is required.
        const float gate = op.inject[uint64_t(r)*4 + (lane & 3u)];
        const float scale = op.shared ? op.scale[r] : 0.f;

        // Load block (+ scale*shared) ONCE across all 4 streams (640 float4 = 256 + 256 + 128).
        const auto* blk4 = reinterpret_cast<const float4*>(op.block + uint64_t(r) * hidden);
        const auto* sh4 = op.shared ? reinterpret_cast<const float4*>(op.shared + uint64_t(r) * hidden) : nullptr;
#if HDLAB_FAST_FMAD
        auto load_block = [&](unsigned j) {
            if constexpr (FuseMoeCombine)
                return routed::combine4<true,true>(reinterpret_cast<const float*>(op.dbuf),op.routes,r,j);
            else if constexpr (BlockBf16) return dense_bf16_load(op.block,uint64_t(r)*hidden/4+j);
            else return __ldcs(blk4+j);
        };
        const float4 b0 = load_block(tid), b1 = load_block(256+tid);
        const float4 b2 = tid < 128 ? load_block(512+tid) : float4{};
#else
        const float4 b0 = __ldcs(blk4 + tid), b1 = __ldcs(blk4 + 256 + tid);
        const float4 b2 = tid < 128 ? __ldcs(blk4 + 512 + tid) : float4{};
#endif
        const float4 s0 = sh4 ? __ldcs(sh4 + tid) : float4{};
        const float4 s1 = sh4 ? __ldcs(sh4 + 256 + tid) : float4{};
        const float4 s2 = sh4 && tid < 128 ? __ldcs(sh4 + 512 + tid) : float4{};
        const float sig = sigmoid(lane == 4 ? scale : .25f * gate);
        const float scale_s = __shfl_sync(0xffffffffu, sig, 4);
        ig0 = 2.f * __shfl_sync(0xffffffffu, sig, 0);
        ig1 = 2.f * __shfl_sync(0xffffffffu, sig, 1);
        ig2 = 2.f * __shfl_sync(0xffffffffu, sig, 2);
        ig3 = 2.f * __shfl_sync(0xffffffffu, sig, 3);
        auto load_y = [&](float4 b, float4 s) -> float4 {
            if (sh4) {
                return make_float4(b.x + scale_s * s.x, b.y + scale_s * s.y,
                                   b.z + scale_s * s.z, b.w + scale_s * s.w);
            }
            return make_float4(b.x + 0.f, b.y + 0.f, b.z + 0.f, b.w + 0.f);
        };
        y0 = load_y(b0,s0);
        y1 = load_y(b1,s1);
        if (tid < 128u) y2 = load_y(b2,s2);
    }

    float inj_acc[4]{};
    auto* val4 = reinterpret_cast<float4*>(values);
    // Only the normalized staging uses this permutation. Eight adjacent
    // float4 stores still span 32 banks, and each half of eight stride-two
    // dot loads now spans 32 banks too (swap the pairs in odd octets).
    auto dot_slot = [](unsigned i) { return i ^ ((i >> 3) & 1u); };

    // Pair streams so every warp participates in the RMS reduction.
    // A thread keeps the same three block vectors for both streams.
    #pragma unroll 1
    for (unsigned base = 0; base < 4; base += 2) {
        float4 x[2][3];
#if HDLAB_FAST_FMAD
        auto hyper = [&](unsigned h) {
            return (r*4+base+h)*(hidden/4);
        };
#else
        auto hyper = [&](unsigned h) {
            return reinterpret_cast<float4*>(op.hyper.data + uint64_t(r)*H4 + (base+h)*hidden);
        };
#endif
        if constexpr (AlignedGain) {
            // Issue the entire pair before any in-place store. Interleaving
            // loads and stores serializes the six independent memory requests.
#if HDLAB_FAST_FMAD
            #pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                x[h][0] = hc_load4(op.hyper,hyper(h)+tid);
                x[h][1] = hc_load4(op.hyper,hyper(h)+256+tid);
                if (tid < 128) x[h][2] = hc_load4(op.hyper,hyper(h)+512+tid);
            }
#else
            #pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                x[h][0] = __ldcs(hyper(h)+tid);
                x[h][1] = __ldcs(hyper(h)+256+tid);
                if (tid < 128) x[h][2] = __ldcs(hyper(h)+512+tid);
            }
#endif
            asm volatile("" ::: "memory");
        }
        #pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            const float ig = base ? (h ? ig3 : ig2) : (h ? ig1 : ig0);
            auto hp = hyper(h);
            auto step = [&](unsigned i, float4 y) {
                const unsigned idx = tid+256*i;
#if HDLAB_FAST_FMAD
                float4 v = AlignedGain ? x[h][i] : hc_load4(op.hyper,hp+idx);
#else
                float4 v = AlignedGain ? x[h][i] : __ldcs(hp+idx);
#endif
                if constexpr (ApplyInject) {
                    v.x += ig*y.x;
                    v.y += ig*y.y;
                    v.z += ig*y.z;
                    v.w += ig*y.w;
#if HDLAB_FAST_FMAD
                    if (FuseNextInject || op.hyper.bf16) hc_store4(op.hyper,hp+idx,v);
                    else reinterpret_cast<float4*>(op.hyper.data)[hp+idx] = v;
#else
                    if constexpr (FuseNextInject) __stcs(hp+idx,v);
                    else hp[idx] = v;
#endif
                }
                if constexpr (!RegisterRms) val4[h*640+idx] = v;
                return v;
            };
            x[h][0] = step(0,y0);
            x[h][1] = step(1,y1);
            if (tid < 128) x[h][2] = step(2,y2);
        }
        const unsigned row = RegisterRms && !FuseNextInject ? base : 0;
        if constexpr (RegisterRms) {
            #pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                float sum = exact_fma4(0.f,x[h][0],x[h][0]);
                sum = exact_fma4(sum,x[h][1],x[h][1]);
                if (tid < 128) sum = exact_fma4(sum,x[h][2],x[h][2]);
                sum = warp_reduce(sum);
                if (!lane) partial[row+h][warp] = sum;
            }
        } else {
            __syncthreads();
            const unsigned group = tid/128;
            float sum = 0.f;
            #pragma unroll
            for (unsigned k = 0; k < hidden; k += 128) {
                const float v = values[group*hidden+k+tid%128];
                sum = ::fmaf(v,v,sum);
            }
            sum = warp_reduce(sum);
            if (!lane) partial[group][warp%4] = sum;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            const float total = warp_reduce<false,rms_warps>(partial[row+h][lane&(rms_warps-1)]);
            const float inv = 1.f / ::sqrtf(total / float(hidden) + 1.e-6f);
            auto* dst = reinterpret_cast<float4*>(out + uint64_t(r)*H4 + (base+h)*hidden);
            #pragma unroll
            for (unsigned i = 0; i < 3; ++i) {
                const unsigned idx = 256*i+tid;
                if (idx < 640) {
                    const unsigned wi = (w.cols == hidden ? 0 : (base+h)*hidden)+4*idx;
                    float4 g;
                    if constexpr (AlignedGain) {
                        // Dispatch guarantees aligned F32 or BF16. Avoid
                        // replicating the general dtype decoder six times.
                        const auto a = w.type == Dtype::F32
                            ? __ldg(reinterpret_cast<const float4*>(w.raw)+wi/4)
                            : [&] {
                                const auto t = __ldg(reinterpret_cast<const uint2*>(w.raw)+wi/4);
                                return exact_unpack(t.x,t.y);
                            }();
                        g = {1.f+a.x,1.f+a.y,1.f+a.z,1.f+a.w};
                    } else g = hc_gain4(w,wi);
                    const float4 v = x[h][i];
                    const float4 nv = make_float4(v.x*inv*g.x,v.y*inv*g.y,
                                                  v.z*inv*g.z,v.w*inv*g.w);
                    if constexpr (FastNormBf16) {
                        const uint64_t offset = uint64_t(r)*(H4/4)+(base+h)*(hidden/4)+idx;
                        auto* packed = reinterpret_cast<uint2*>(out)+offset;
                        if constexpr (RegisterRms) {
                            auto pair = [](float lo,float hi) {
                                unsigned bits;
                                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(hi),"f"(lo));
                                return bits;
                            };
                            const uint2 bits=make_uint2(pair(nv.x,nv.y),pair(nv.z,nv.w));
                            __stcs(packed,bits);
#if HDLAB_FAST_FMAD
                            if constexpr (Quantize) {
                                const unsigned j=(base+h)*(hidden/4)+idx;
                                if(stripe && base==2 && h==0 && i==0) reg_bits=bits;
                                else cached[!stripe || j<reg_base ? j : j-256]=bits;
                                const float4 z=exact_unpack(bits.x,bits.y);
                                peak=fmaxf(peak,hc_peak4(z));
                            }
#endif
                        } else {
                            *packed = make_uint2(exact_pair({nv.x,nv.y}),exact_pair({nv.z,nv.w}));
                        }
                    } else if constexpr (FuseNextInject) __stcs(dst+idx,nv);
                    else dst[idx] = nv;
                    if constexpr (FuseNextInject) val4[dot_slot(h*640+idx)] = nv;
                }
            }
        }
        if constexpr (FuseNextInject) {
            __syncthreads();
            // Iteration 2 straddles the pair boundary at thread 128.
            // Iterate in original dot order, with warp-uniform tail masks.
            #pragma unroll
            for (unsigned i = 0; i < 3; ++i) {
                const unsigned c = (base+i)*2048+tid*8;
                const unsigned local = c-base*hidden;
                if (local < 2*hidden) {
                    const unsigned slot = dot_slot(local/4);
                    const float4 a = val4[slot], b = val4[slot^1u];
                    // The small, read-only weight matrix is reused by every token.
                    const auto* weights = reinterpret_cast<const uint4*>(next_inject)+c/8;
                    #pragma unroll
                    for (unsigned j = 0; j < 4; ++j) {
                        const uint4 wt = __ldg(weights+j*(H4/8));
                        inj_acc[j] = dot4(dot4(inj_acc[j],a,wt.x,wt.y),b,wt.z,wt.w);
                    }
                }
            }
            if (!base) __syncthreads();
        }
    }

    if constexpr (FuseNextInject) {
        #pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const float v = warp_reduce(inj_acc[j]);
            if (!lane) inj_partial[j][warp] = v;
        }
        __syncthreads();
        if (warp < 4u) {
            const float v = warp_reduce<false, 8>(inj_partial[warp][tid & 7u]);
            if (!lane) inject_out[uint64_t(r) * 4u + warp] = v;
        }
    }
#if HDLAB_FAST_FMAD
    if constexpr (Quantize) {
        static_assert(FastNormBf16 && RegisterRms);
        auto* q=reinterpret_cast<int8_t*>(out)+2*gridDim.x*H4;
        __syncthreads(); // retire values before reusing it for warp maxima
        peak=row8::warp_peak(peak);
        if(!lane) values[warp]=peak;
        __syncthreads();
        peak=row8::warp_peak(values[lane%8]);
        const float s=peak ? peak/127.f : 1.f;
        if(!tid) reinterpret_cast<float*>(q+gridDim.x*H4)[r]=s;
        #pragma unroll
        for(unsigned i=0;i<H4/1024;++i) {
            const unsigned j=i*256+tid;
            const uint2 bits=stripe && i==reg_base/256 ? reg_bits : cached[!stripe || j<reg_base ? j : j-256];
            reinterpret_cast<char4*>(q)[r*(H4/4)+j]=hc_quant4(exact_unpack(bits.x,bits.y),1.f/s);
        }
    }
#endif
}

// 3-stage 1-barrier pipelined HC down + inject + SiLU kernel (T=16 per plane, grid.z = planes).
// SMEM = 7.68 KiB (vs 32.3 KiB legacy -> 8 CTAs/SM), 48 regs, 0 rematerialization,
// skips OOB bottom-half activation loads at n <= 8 / 17..24, 100% 0-diff bit-exact to hc_down_inject_act_16!
// EvictFirst=true for planes==1 (n<=16, protects L2 activations); EvictFirst=false for planes==2
// (n=17..32, 640 CTAs = 5.0 exact waves on 128 SMs, 40 parallel winners, plane 1 hits 6.55 MB down in L2!).
template<bool EvictFirst>
__global__ __launch_bounds__(128, 8) void hc_down_inject_act_sm80(
        const uint8_t* down, const uint8_t* inject, const float* x, float* part,
        unsigned* cnt, float* low, float* injection, unsigned n) {
    constexpr unsigned width = 10240u, span = width / hc_splits;
    constexpr unsigned steps = span / 64u; // 10
    static_assert(span == 640u && steps == 10u && 2u * hc_tiles <= exact_counters);

    union Smem {
        alignas(16) uint32_t w[3][20][32]; // 7,680 B
        float red[4][16][25];              // 6,400 B
    };
    __shared__ Smem sm;
    __shared__ unsigned last;

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned tile = blockIdx.x, split = blockIdx.y, plane = blockIdx.z;
    const unsigned base = split * span;
    const bool extra = !tile && inject;
    const uint64_t policy = EvictFirst ? hc_l2_evict_first() : 0ull;

    const unsigned dr = tid >> 3, dc = (tid & 7u) * 8u;
    const unsigned ds = hc_pair(dr, dc >> 1);
    const uint8_t* down_base = down + 2ULL * (uint64_t(tile * 16u + dr) * width + base + dc);

    const unsigned ir = tid >> 3, ic = (tid & 7u) * 8u;
    const unsigned is = hc_pair(ir, ic >> 1);
    const uint8_t* inj_base = extra ? (inject + 2ULL * (uint64_t(ir) * width + base + ic)) : nullptr;

    auto copy_w = [&](void* dst, const void* src) {
        if constexpr (EvictFirst) hc_copy16_evict(dst, src, policy);
        else exact_copy16(dst, src);
    };

    auto stage_w = [&](unsigned st, unsigned k) {
        copy_w(&sm.w[st][dr][ds], down_base + 2ULL * k);
        if (extra && tid < 32u)
            copy_w(&sm.w[st][16u + ir][is], inj_base + 2ULL * k);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage_w(0u, 0u);
    stage_w(1u, 64u);

    const unsigned r0 = plane * 16u + g, r1 = r0 + 8u;
    const bool v0 = r0 < n, v1 = r1 < n;
    const unsigned j_sm = warp * 8u + t;
    const auto* a = reinterpret_cast<const float2*>(x + uint64_t(v0 ? r0 : 0u) * width + base) + j_sm;
    const auto* b = reinterpret_cast<const float2*>(x + uint64_t(v1 ? r1 : 0u) * width + base) + j_sm;

    float d[3][4]{};
    unsigned cur = 0u, nxt = 2u;

    #pragma unroll 1
    for (unsigned step = 0; step < steps; ++step) {
        if (step + 1u < steps) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (step + 2u < steps) stage_w(nxt, (step + 2u) * 64u);

        const uint32_t a0 = v0 ? exact_pair(a[0]) : 0u;
        const uint32_t a1 = v1 ? exact_pair(b[0]) : 0u;
        const uint32_t a2 = v0 ? exact_pair(a[4]) : 0u;
        const uint32_t a3 = v1 ? exact_pair(b[4]) : 0u;
        a += 32;
        b += 32;

        #pragma unroll
        for (unsigned h = 0; h < 3u; ++h) {
            if (h == 2u && !extra) continue;
            const unsigned r = (h == 2u) ? (16u + (g & 3u)) : (h * 8u + g);
            const unsigned s0 = hc_pair(r, j_sm);
            auto& v = d[h];
            mma_m16n8k16_f32_bf16(v[0], v[1], v[2], v[3], a0, a1, a2, a3,
                                  sm.w[cur][r][s0], sm.w[cur][r][s0 ^ 4u]);
        }
        cur = (cur == 2u) ? 0u : (cur + 1u);
        nxt = (nxt == 2u) ? 0u : (nxt + 1u);
    }

    __syncthreads();
    #pragma unroll
    for (unsigned h = 0; h < 3u; ++h) {
        if (h == 2u && (!extra || t >= 2u)) continue;
        #pragma unroll
        for (unsigned i = 0; i < 4u; ++i)
            sm.red[warp][g + 8u * (i >> 1)][8u * h + 2u * t + (i & 1u)] = d[h][i];
    }
    __syncthreads();

    const unsigned stride = inject ? (hc_rank + 4u) : hc_rank;
    auto* out = part + (uint64_t(split) * n + plane * 16u) * stride;
    #pragma unroll
    for (unsigned i = 0; i < 3u; ++i) {
        if (i == 2u && (!extra || tid >= 64u)) continue;
        const unsigned r = (i == 2u) ? (tid >> 2) : (i * 8u + (tid >> 4));
        const unsigned j = (i == 2u) ? (16u + (tid & 3u)) : (tid & 15u);
        const unsigned c = (i == 2u) ? (hc_rank + (tid & 3u)) : (tile * 16u + j);
        if (plane * 16u + r < n)
            out[r * stride + c] = sm.red[0][r][j] + sm.red[1][r][j] + sm.red[2][r][j] + sm.red[3][r][j];
    }

    const unsigned id = plane * hc_tiles + tile;
    __threadfence();
    __syncthreads();
    if (!tid) last = atomicAdd(cnt + id, 1u) == hc_splits - 1u;
    __syncthreads();
    if (!last) return;

    for (unsigned i = tid; i < (extra ? 320u : 256u); i += 128u) {
        const bool inj = i >= 256u;
        const unsigned r = plane * 16u + (inj ? ((i - 256u) >> 2) : (i >> 4));
        if (r >= n) continue;
        const unsigned c = inj ? (hc_rank + (i & 3u)) : (tile * 16u + (i & 15u));
        float sum = 0.f;
        #pragma unroll
        for (unsigned sp = 0; sp < hc_splits; ++sp)
            sum += __ldcg(part + (uint64_t(sp) * n + r) * stride + c);
        if (inj) injection[r * 4u + (i & 3u)] = sum;
        else {
            const float act = .25f * sum;
            low[r * hc_rank + c] = act * sigmoid(act);
        }
    }
    __syncthreads();
    if (!tid) cnt[id] = 0u;
}

// Double-buffered 1-barrier HC up + sigmoid + mix kernel (T=16 per plane, grid.y = planes).
// Halves K-loop barriers (10 -> 5), uses float4 LDG.128 / uint2 STS.64 for low activations,
// preserves exact 4 interleaved K16 sums d[4][4] (100% 0-diff bit-exact to hc_up_mix_16!).
// EvictFirst=true for planes==1 (n=2..16); EvictFirst=false for planes==2 (n=17..32, 640 CTAs =
// 5.0 exact waves on 128 SMs, plane 1 hits 6.55 MB up weights in 40 MiB L2!).
template<bool EvictFirst>
__global__ __launch_bounds__(128, 8) void hc_up_mix_sm80(
        const uint8_t* up, const float* low, const float* normalized, float* x, unsigned n) {
    constexpr unsigned steps = hc_rank / 64u; // 5
    static_assert(steps == 5u);

    union Smem {
        struct alignas(16) Pipe {
            uint32_t w[2][32][32]; // 8,192 B
            uint32_t a[2][16][32]; // 4,096 B
        } pipe;
        float gates[4][16][8];     // 2,048 B
    };
    __shared__ Smem sm;

    const unsigned tid = threadIdx.x, h = tid >> 5, lane = tid & 31u;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned c0 = blockIdx.x * 8u, r0 = blockIdx.y * 16u;
    const uint64_t policy = EvictFirst ? hc_l2_evict_first() : 0ull;

    const unsigned wrow = tid >> 2, wj = (tid & 3u) * 8u;
    const uint8_t* wbase = up + 2ULL * (uint64_t((h * hidden + c0 + (wrow & 7u))) * hc_rank + wj);
    const unsigned ws0 = hc_pair(wrow, wj >> 1);
    const unsigned ws1 = hc_pair(wrow, (wj + 32u) >> 1);

    auto copy_w = [&](void* dst, const void* src) {
        if constexpr (EvictFirst) hc_copy16_evict(dst, src, policy);
        else exact_copy16(dst, src);
    };

    auto stage_w = [&](unsigned st, unsigned k) {
        copy_w(&sm.pipe.w[st][wrow][ws0], wbase + 2ULL * k);
        copy_w(&sm.pipe.w[st][wrow][ws1], wbase + 2ULL * (k + 32u));
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const unsigned arow0 = tid >> 4, acol4 = tid & 15u;
    auto stage_a = [&](unsigned st, unsigned k) {
        #pragma unroll
        for (unsigned i = 0; i < 2u; ++i) {
            const unsigned row = arow0 + 8u * i;
            const unsigned r = r0 + row;
            uint2 packed{0u, 0u};
            if (r < n) {
                const float4 fv = *reinterpret_cast<const float4*>(low + uint64_t(r) * hc_rank + k + 4u * acol4);
                packed.x = exact_pair(make_float2(fv.x, fv.y));
                packed.y = exact_pair(make_float2(fv.z, fv.w));
            }
            *reinterpret_cast<uint2*>(&sm.pipe.a[st][row][hc_pair(row, 2u * acol4)]) = packed;
        }
    };

    stage_w(0u, 0u);
    stage_a(0u, 0u);

    // Preserve the four interleaved K16 sums and left-to-right join (0-diff vs hc_up_mix_16).
    float d[4][4]{};
    #pragma unroll 1
    for (unsigned step = 0; step < steps; ++step) {
        const unsigned cur = step & 1u, nxt = cur ^ 1u;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (step + 1u < steps) {
            stage_w(nxt, (step + 1u) * 64u);
            stage_a(nxt, (step + 1u) * 64u);
        }
        #pragma unroll
        for (unsigned q = 0; q < 4u; ++q) {
            const unsigned j = hc_pair(g, q * 8u + t);
            auto& v = d[q];
            mma_m16n8k16_f32_bf16(v[0], v[1], v[2], v[3],
                                  sm.pipe.a[cur][g][j], sm.pipe.a[cur][g + 8u][j],
                                  sm.pipe.a[cur][g][j ^ 4u], sm.pipe.a[cur][g + 8u][j ^ 4u],
                                  sm.pipe.w[cur][h * 8u + g][j], sm.pipe.w[cur][h * 8u + g][j ^ 4u]);
        }
    }

    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
        sm.gates[h][g + 8u * (i >> 1)][2u * t + (i & 1u)] = sigmoid(d[0][i] + d[1][i] + d[2][i] + d[3][i]);
    __syncthreads();

    const unsigned row = tid >> 3, r = r0 + row, c = c0 + (tid & 7u);
    if (r < n) {
        float sum = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < 4u; ++i)
            sum += normalized[uint64_t(r) * H4 + i * hidden + c] * sm.gates[i][row][tid & 7u];
        x[uint64_t(r) * hidden + c] = .25f * sum;
    }
}

#if HDLAB_FAST_FMAD
__device__ __forceinline__ int hc_dot16(uint4 w,uint4 a,int acc) {
    acc=__dp4a(int(w.x),int(a.x),acc);
    acc=__dp4a(int(w.y),int(a.y),acc);
    acc=__dp4a(int(w.z),int(a.z),acc);
    return __dp4a(int(w.w),int(a.w),acc);
}

__global__ __launch_bounds__(640,2) void hc_down_gemv_n1_i8_kernel(
        const uint8_t* down,const uint8_t* inject,const float* normalized,float* low,float* injection) {
    constexpr unsigned threads=H4/16, warps=threads/32;
    static_assert(threads==640);
    __shared__ int partial[warps];
    const unsigned row=blockIdx.x, tid=threadIdx.x, lane=tid%32;
    const auto* v=reinterpret_cast<const uint4*>(normalized);
    const auto policy=hc_l2_evict_first();
    auto load=[&](const uint4* p) {
        uint4 w;
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(w.x),"=r"(w.y),"=r"(w.z),"=r"(w.w) : "l"(p),"l"(policy));
        return w;
    };
    if(row<hc_rank) {
        const uint4 w=load(reinterpret_cast<const uint4*>(down)+row*threads+tid);
        const int dot=hc_dot16(w,v[H4/8+tid],0);
        const int sum=__reduce_add_sync(0xffffffff,dot);
        if(!lane) partial[tid/32]=sum;
        __syncthreads();
        if(tid<32) {
            // Five warps cover each stream. Apply its scale after integer reduction.
            static_assert(warps==4*5);
            const float scaled=lane<warps ? float(partial[lane])*normalized[3*H4/4+lane/5] : 0.f;
            const float acc=warp_reduce(scaled);
            if(!lane) low[row]=hc_activate(acc*reinterpret_cast<const float*>(down+H4*hc_rank)[row]);
        }
    } else {
        // Injection remains BF16 and uses the original normalized vector.
        const auto* weights=reinterpret_cast<const uint4*>(inject)+(row-hc_rank)*(H4/8);
        float sum=0;
        #pragma unroll
        for(unsigned k=tid;k<H4/8;k+=threads) {
            const uint4 w=load(weights+k), a=v[k];
            sum=exact_fma4(sum,exact_unpack(w.x,w.y),exact_unpack(a.x,a.y));
            sum=exact_fma4(sum,exact_unpack(w.z,w.w),exact_unpack(a.z,a.w));
        }
        sum=warp_reduce(sum);
        if(!lane) partial[tid/32]=__float_as_int(sum);
        __syncthreads();
        if(tid<32) {
            const float total=warp_reduce(lane<warps ? __int_as_float(partial[lane]) : 0.f);
            if(!lane) injection[row-hc_rank]=total;
        }
    }
}

__global__ __launch_bounds__(128,8) void hc_up_mix_gemv_n1_i8_kernel(
        const uint8_t* up,const float* low,const float* normalized,float* x,
        uint16_t* packed=nullptr,const uint16_t* router=nullptr) {
    __shared__ __align__(16) char4 q[hc_rank/4];
    __shared__ float peaks[4], dots[8];
    const unsigned tid=threadIdx.x, lane=tid%32;
    const float4 v=tid<hc_rank/4 ? reinterpret_cast<const float4*>(low)[tid] : float4{};
    float peak=row8::warp_peak(hc_peak4(v));
    if(!lane) peaks[tid/32]=peak;
    __syncthreads();
    peak=fmaxf(fmaxf(peaks[0],peaks[1]),fmaxf(peaks[2],peaks[3]));
    const float scale=peak ? peak/127.f : 1.f;
    if(tid<hc_rank/4) q[tid]=hc_quant4(v,1.f/scale);
    const unsigned c=blockIdx.x*8+tid/16, row=(lane/4%4)*hidden+c;
    const float norm=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(normalized)[row]);
    const auto* w=reinterpret_cast<const uint4*>(up)+row*(hc_rank/16);
    __syncthreads();
    int acc=0;
    #pragma unroll
    for(unsigned k=lane%4;k<hc_rank/16;k+=4)
        acc=hc_dot16(__ldcs(w+k),reinterpret_cast<const uint4*>(q)[k],acc);
    acc+=__shfl_xor_sync(0xffffffff,acc,1);
    acc+=__shfl_xor_sync(0xffffffff,acc,2);
    float y=norm*sigmoid(float(acc)*reinterpret_cast<const float*>(up+H4*hc_rank)[row]*scale);
    y+=__shfl_xor_sync(0xffffffff,y,4);
    y+=__shfl_xor_sync(0xffffffff,y,8);
    y*=.25f;
    if(!(lane%16)) {
        x[c]=y;
        if(packed) {
            packed[c]=__bfloat16_as_ushort(__float2bfloat16_rn(y));
            dots[tid/16]=y*quant::from_bf16(router[c]);
        }
    }
    if(packed) {
        __syncthreads();
        if(tid<32) {
            float dot=warp_reduce<false,8>(dots[lane%8]);
            if(!tid) reinterpret_cast<float*>(packed+hidden)[blockIdx.x]=dot;
        }
    }
}
#endif
