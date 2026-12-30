// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <cuda/atomic>
#if HDLAB_ENABLE_QUANT_FITQ20
#include "quant/fitq20/fitq_rht_block.cuh"
#endif
namespace hdlab::epilogue {
// Preserve the original 256-way tree, but use warp shuffles for its last
// five stages. The caller passes a transport-independent row reader.
__device__ __forceinline__ float sum256(float value, float* scratch) {
    const unsigned t = threadIdx.x;
    scratch[t] = value;
#pragma unroll
    for (unsigned n = 128; n >= 32; n >>= 1) {
        __syncthreads();
        if (t < n) scratch[t] = __fadd_rn(scratch[t], scratch[t+n]);
    }
    if (t < 32) {
        float acc = scratch[t];
#pragma unroll
        for (int n = 16; n; n >>= 1)
            acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, n));
        if (!t) scratch[0] = acc;
    }
    __syncthreads();
    return scratch[0];
}

// Keep the original addition order for both moments. The final CTA has
// at most one warp of stripe pairs, so it needs no shared-memory tree.
template<bool StripeTotals>
__device__ __forceinline__ float2 sum_moments(float2 v, float2* scratch) {
    const unsigned t = threadIdx.x;
    if constexpr (!StripeTotals) {
        scratch[t] = v;
#pragma unroll
        for (unsigned n = 128; n >= 32; n >>= 1) {
            __syncthreads();
            if (t < n) {
                const auto b = scratch[t+n];
                v.x = __fadd_rn(v.x,b.x);
                v.y = __fadd_rn(v.y,b.y);
                scratch[t] = v;
            }
        }
    }
    if (t < 32) {
#pragma unroll
        for (int n=16; n; n>>=1) {
            v.x = __fadd_rn(v.x,__shfl_down_sync(0xffffffff,v.x,n));
            v.y = __fadd_rn(v.y,__shfl_down_sync(0xffffffff,v.y,n));
        }
        if (!t) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
}

#if HDLAB_ENABLE_QUANT_FITQ20
// CE prefill consumes one scale per row. Keep the BF16 rounding boundary
// and the same signed transform as prequant_rht_a8. Store transformed values
// in the retired mix slab, so the second pass needs no new global loads.
template<class Args>
__device__ __forceinline__ void pack_mhc_row(const Args& a, float* mix, float* sums,
                                            unsigned width, unsigned row) {
    const unsigned t = threadIdx.x, lane = t%32, warp = t/32;
    MatrixView view{mix,4ull*width,4ull*width,1,width,16,Dtype::F32};
    float peak = 1e-8f;
    for (unsigned j=t; j<width/4; j+=256) {
        auto v = fitq20::gpu::load_signed_input4(view,0,j,a.signs);
        fitq20::gpu::warp_fwht_128(v,lane,a.rotation);
        reinterpret_cast<float4*>(mix)[j] = v;
        peak = fmaxf(peak,fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w))));
    }
    for (int d=16; d; d>>=1) peak = fmaxf(peak,__shfl_xor_sync(~0u,peak,d));
    if (!lane) sums[warp] = peak;
    __syncthreads();
    peak = sums[lane%8];
    for (int d=4; d; d>>=1) peak = fmaxf(peak,__shfl_xor_sync(~0u,peak,d));
    const float inv = __fdiv_rn(127.f,peak), scale = __fdiv_rn(peak,127.f);
    auto* dst = reinterpret_cast<unsigned*>(a.xq + size_t(row)*width);
    int sum = 0;
    for (unsigned j=t; j<width/4; j+=256)
        dst[j] = fitq20::gpu::pack_a8_4(reinterpret_cast<float4*>(mix)[j],inv,sum);
    for (int d=16; d; d>>=1) sum += __shfl_xor_sync(~0u,sum,d);
    __syncthreads();
    if (!lane) sums[warp] = __int2float_rn(sum);
    __syncthreads();
    if (!warp) {
        float total = lane<8 ? sums[lane] : 0.f;
        for (int d=4; d; d>>=1) total = __fadd_rn(total,__shfl_xor_sync(~0u,total,d));
        if (!lane) {
            a.scales[row] = scale;
            a.weighted_sum[row] = __fmul_rn(scale,total);
        }
    }
}
#endif

template<bool Norm, bool Multi = false, bool SingleRowCta = false>
struct MhcPost {
template<class Args, class Read>
__device__ __forceinline__ static bool apply(const Args& a, unsigned width, Read read, unsigned first, unsigned end,
                                              unsigned row = blockIdx.x, unsigned stripe = blockIdx.y) {
    const unsigned t = threadIdx.x;
    const size_t base = size_t(row) * width;
    const bool striped = !SingleRowCta && gridDim.y > 1;
    extern __shared__ __align__(16) float mix[];
    __shared__ float sums[256];
    auto *residual = static_cast<__nv_bfloat16 *>(a.residual);
    auto *activation = static_cast<__nv_bfloat16 *>(a.activation);
    auto *norm = static_cast<const __nv_bfloat16 *>(a.norm);
    const unsigned blocks = width / 128;
    const unsigned bases = a.second_rotation ? 2u : 1u;
#if HDLAB_ENABLE_QUANT_FITQ20
    bool parallel = Norm && gridDim.y > 1 && a.block_sums && a.weighted_sum &&
                    norm && blocks * bases <= 256;
#else
    (void)blocks;
    (void)bases;
    constexpr bool parallel = false;
#endif
    float sum = 0, residual_sum = 0;
    bool bad = false;
    // Each thread owns eight adjacent columns. Snapshot all four streams
    // before overwriting any of them. Only the two RMS reductions change
    // summation order, never a dot product or a BF16 rounding boundary.
    const uintptr_t alignment = uintptr_t(residual) | (striped ? uintptr_t(activation) : 0);
    constexpr bool quads = requires { read.quad; };
    if constexpr (quads) {
        // The TP2 sender owns a full warp per 128 columns. Feed the
        // signed rotation directly from the collapsed register fragment.
        const unsigned d=first+4*t;
        if (d<end) {
            auto* ptr=reinterpret_cast<uint2*>(residual+4*base+d);
            uint2 h[4];
#pragma unroll
            for (unsigned k=0;k<4;++k) h[k]=ptr[k*(width/4)];
            float4 x{};
#pragma unroll
            for (unsigned s=0;s<4;++s) {
                uint2 out{};
#pragma unroll
                for (unsigned j=0;j<4;++j) {
                    float z=0;
#pragma unroll
                    for (unsigned k=0;k<4;++k)
                        z=__fmaf_rn(a.comb[16*row+4*k+s],float(reinterpret_cast<__nv_bfloat16*>(&h[k])[j]),z);
                    const auto u=__float2bfloat16_rn(reinterpret_cast<const float*>(&read.quad)[j]);
                    z=__fmaf_rn(a.post[4*row+s],float(u),z);
                    const auto bf=__float2bfloat16_rn(z);
                    bad |= !isfinite(float(bf));
                    reinterpret_cast<__nv_bfloat16*>(&out)[j]=bf;
                    if constexpr (Norm) {
                        residual_sum=__fmaf_rn(float(bf),float(bf),residual_sum);
                        auto& v=reinterpret_cast<float*>(&x)[j];
                        v=__fmaf_rn(a.next_pre[4*row+s],float(bf),v);
                    }
                }
                ptr[s*(width/4)]=out;
            }
            if constexpr (Norm) {
                uint2 collapsed{};
#pragma unroll
                for (unsigned j=0;j<4;++j) {
                    auto& v=reinterpret_cast<float*>(&x)[j];
                    const auto bf=__float2bfloat16_rn(v);
                    reinterpret_cast<__nv_bfloat16*>(&collapsed)[j]=bf;
                    sum=__fmaf_rn(float(bf),float(bf),sum);
                    v=__fmul_rn(float(bf),float(norm[d+j]));
                }
                *reinterpret_cast<uint2*>(activation+base+d)=collapsed;
#if HDLAB_ENABLE_QUANT_FITQ20
                if (parallel) for (unsigned g=0;g<bases;++g) {
                    auto u=x;
#pragma unroll
                    for (unsigned j=0;j<4;++j) {
                        auto& v=reinterpret_cast<float*>(&u)[j];
                        v=fitq20::gpu::apply_sign_bit(v,g ? a.second_signs : a.signs,d+j);
                    }
                    const size_t target=row+g*a.rows, i=target*blocks+d/128;
                    fitq20::gpu::quantize_rht128(u,t%32,g ? a.second_rotation : a.rotation,
                        reinterpret_cast<unsigned*>(a.xq+target*width)+d/4,a.scales+i,a.block_sums+i);
                }
#endif
            }
        }
    } else if ((Multi || SingleRowCta) && residual && !((first | width | end) & 7) && !(alignment & 15)) {
        for (unsigned d = first + 8*t; d < end; d += 8*256) {
            auto* dst = reinterpret_cast<uint4*>(residual + 4*base + d);
            uint4 h[4];
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) h[k] = dst[k*(width/8)];
            uint4 ar;
            if constexpr (requires { read.packet(d); }) {
                ar = read.packet(d);
            } else {
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    reinterpret_cast<__nv_bfloat16*>(&ar)[j] = __float2bfloat16_rn(read(d+j));
            }
            float x[8]{};
            // Finish one stream at a time so the four output vectors
            // do not have to be live alongside all four inputs.
#pragma unroll (SingleRowCta ? 4 : 1)
            for (unsigned s = 0; s < 4; ++s) {
                uint4 out;
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) {
                    float z = 0;
#pragma unroll
                    for (unsigned k = 0; k < 4; ++k) {
                        const float v = float(reinterpret_cast<const __nv_bfloat16*>(&h[k])[j]);
                        z = __fmaf_rn(a.comb[16*row + 4*k + s], v, z);
                    }
                    const float u = float(reinterpret_cast<const __nv_bfloat16*>(&ar)[j]);
                    z = __fmaf_rn(a.post[4*row + s], u, z);
                    bad |= !isfinite(z);
                    const auto bf = __float2bfloat16_rn(z);
                    reinterpret_cast<__nv_bfloat16*>(&out)[j] = bf;
                    if constexpr (Norm) {
                        residual_sum = __fmaf_rn(float(bf), float(bf), residual_sum);
                        x[j] = __fmaf_rn(a.next_pre[4*row + s], float(bf), x[j]);
                    }
                }
                dst[s*(width/8)] = out;
            }
            if constexpr (Norm) {
                uint4 collapsed;
                float4 values[2];
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) {
                    const auto bf = __float2bfloat16_rn(x[j]);
                    if (parallel) mix[d+j] = __fmul_rn(float(bf), float(norm[d+j]));
                    if (striped) reinterpret_cast<__nv_bfloat16*>(&collapsed)[j] = bf;
                    else reinterpret_cast<float*>(&values[j/4])[j%4] = float(bf);
                    sum = __fmaf_rn(float(bf), float(bf), sum);
                }
                if (striped) reinterpret_cast<uint4*>(activation + base + d)[0] = collapsed;
                else {
                    reinterpret_cast<float4*>(mix + d)[0] = values[0];
                    reinterpret_cast<float4*>(mix + d)[1] = values[1];
                }
            }
        }
    } else for (unsigned d = first + t; d < end; d += 256) {
        float ar = read(d), h[4], x = 0;
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            auto index = 4*base + k*width + d;
            h[k] = residual ? float(residual[index]) : a.h_in[index];
        }
        if (residual) ar = float(__float2bfloat16(ar));
#pragma unroll
        for (unsigned s = 0; s < 4; ++s) {
            float z = 0;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
                z = __fmaf_rn(a.comb[16*row + (residual ? 4*k + s : 4*s + k)], h[k], z);
            z = __fmaf_rn(a.post[4*row + s], ar, z);
            bad |= !isfinite(z);
            if (residual) {
                z = float(__float2bfloat16(z));
                residual[4*base + s*width + d] = z;
                residual_sum = __fmaf_rn(z, z, residual_sum);
            } else a.h_out[4*base + s*width + d] = z;
            if constexpr (Norm) x = __fmaf_rn(a.next_pre[4*row + s], z, x);
        }
        if constexpr (Norm) {
            if (residual) x = float(__float2bfloat16(x));
            if (parallel) mix[d] = __fmul_rn(x, float(norm[d]));
            if (striped) activation[base+d] = x;
            else mix[d] = x;
            sum = __fmaf_rn(x, x, sum);
        }
    }
    if constexpr (Norm) {
        if (striped) {
            // The positive row multiplier cancels in x / peak. Keep each
            // stripe in shared memory until its packed bytes, raw scales
            // and signed integer sums have been published together.
#if HDLAB_ENABLE_QUANT_FITQ20
            if (!quads && parallel) {
                __syncthreads();
                MatrixView view{mix,4ull*width,4ull*width,1,width,16,Dtype::F32};
                for (unsigned b = first/128 + t/32; b < end/128; b += 8) {
                    const unsigned col = 32*b + t%32;
                    for (unsigned basis = 0; basis < bases; ++basis) {
                        const size_t target = row + basis*a.rows;
                        const size_t i = target*blocks + b;
                        const auto v = fitq20::gpu::load_signed_input4(view,0,col,basis ? a.second_signs : a.signs);
                        fitq20::gpu::quantize_rht128(v,t%32,basis ? a.second_rotation : a.rotation,
                            reinterpret_cast<uint32_t*>(a.xq + target*width) + col,
                            a.scales+i, a.block_sums+i);
                    }
                }
            }
#endif
            // Every rank owns a stream-ordered ticket per row. Earlier CTAs
            // retire without spinning, the final one normalizes and packs.
            // The ticket holder may run on another SM. Publish every
            // lane's BF16 store before lane zero releases the stripe.
            __threadfence();
            if (__syncthreads_or(bad)) return false;
            auto* stats = reinterpret_cast<float2*>(a.moments) + row * gridDim.y;
            float rs, xs;
            if constexpr (Multi) {
                __shared__ float2 scratch[256];
                const auto pair = sum_moments<false>(make_float2(residual_sum,sum),scratch);
                rs = pair.x;
                xs = pair.y;
            } else {
                rs = sum256(residual_sum, sums);
                __syncthreads();
                xs = sum256(sum, sums);
            }
            __shared__ bool last;
            if (!t) {
                stats[stripe] = make_float2(rs, xs);
                cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(a.completed[row]);
                last = count.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.y - 1;
                if (last) count.store(0, cuda::memory_order_release);
            }
            __syncthreads();
            if (!last) return true;
            const auto v = t < gridDim.y ? stats[t] : make_float2(0.f, 0.f);
            if constexpr (Multi) {
                __shared__ float2 result;
                const auto total = sum_moments<true>(v,&result);
                residual_sum = total.x;
                sum = total.y;
            } else {
                residual_sum = v.x;
                sum = v.y;
            }
        }
        if (residual) {
            const float total = Multi ? residual_sum : sum256(residual_sum, sums);
            if (!t) a.inv_rms[row] = rsqrtf(total / (4 * width) + 1e-20f);
            __syncthreads();
        }
        const float total = Multi ? sum : sum256(sum, sums);
        bad |= !isfinite(total);
        float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(width)), 1e-20f)));
#if HDLAB_ENABLE_QUANT_FITQ20
        if (parallel) {
            const bool live = t < bases*blocks;
            const size_t i = (row + size_t(t/blocks)*a.rows)*blocks + t%blocks;
            const float raw = live ? __ldcg(a.scales+i) : 0.f;
            const float scale = __fmul_rn(raw,inv);
            // The quantizer's minimum peak breaks scale invariance. Repack
            // such rows from normalized BF16, including exact all-zero rows.
            constexpr float floor = 1.e-8f/127.f;
            parallel = !__syncthreads_or(live && (!(raw > floor) || !(scale > floor) || !isfinite(scale)));
            if (parallel) {
                if (live) {
                    a.scales[i] = scale;
                    sums[t] = __fmul_rn(scale,float(__ldcg(a.block_sums+i)));
                }
                __syncthreads();
                if (t/32 < bases) {
                    const unsigned lane = t%32, basis = t/32;
                    float acc = 0.f;
                    if (lane < 8)
                        for (unsigned b = lane; b < blocks; b += 8)
                            acc = __fadd_rn(acc,sums[basis*blocks+b]);
#pragma unroll
                    for (int d=4; d; d>>=1)
                        acc = __fadd_rn(acc,__shfl_xor_sync(0xffffffff,acc,d));
                    if (!lane) a.weighted_sum[row + basis*a.rows] = acc;
                }
            }
        }
        // The final stripe can normalize and sign each BF16 packet in
        // registers, without writing the normalized row to shared memory.
        if (striped && !parallel && a.rows<=32 && a.weighted_sum && a.xq && activation &&
            norm && width%128==0 && !((uintptr_t(activation)|uintptr_t(norm))&7)) {
            const unsigned lane=t%32, warp=t/32;
            float partial[2]{};
            for (unsigned b=warp; b<blocks; b+=8) {
                const unsigned col=b*32+lane;
                auto* ptr=reinterpret_cast<uint2*>(activation+base)+col;
                uint2 pair=__ldcg(ptr);
                float4 v;
#pragma unroll
                for (unsigned j=0; j<4; ++j) {
                    auto& z=reinterpret_cast<__nv_bfloat16*>(&pair)[j];
                    z=__float2bfloat16_rn(__fmul_rn(__fmul_rn(float(z),inv),float(norm[4*col+j])));
                    bad |= !isfinite(float(z));
                    reinterpret_cast<float*>(&v)[j]=float(z);
                }
                *ptr=pair;
                for (unsigned g=0; g<bases; ++g) {
                    float4 u=v;
#pragma unroll
                    for (unsigned j=0; j<4; ++j) {
                        auto& z=reinterpret_cast<float*>(&u)[j];
                        z=fitq20::gpu::apply_sign_bit(z,g ? a.second_signs : a.signs,4*col+j);
                    }
                    const unsigned dst=row+g*a.rows;
                    float term=fitq20::gpu::quantize_rht128(u,lane,g ? a.second_rotation : a.rotation,
                        reinterpret_cast<unsigned*>(a.xq+dst*width)+col,a.scales+dst*blocks+b);
                    if (!lane) {
                        if (g) partial[1]+=term;
                        else partial[0]+=term;
                    }
                }
            }
            if (!lane) { sums[warp]=partial[0]; sums[8+warp]=partial[1]; }
            if (__syncthreads_or(bad)) return false;
            if (warp<bases) {
                float acc=lane<8 ? sums[8*warp+lane] : 0.f;
                for (int d=4; d; d>>=1) acc=__fadd_rn(acc,__shfl_xor_sync(~0u,acc,d));
                if (!lane) a.weighted_sum[row+warp*a.rows]=acc;
            }
            return true;
        }
#endif
        // A stripe may have been published by another SM. Keep the
        // acquire and L1 bypass, but fetch two 16-byte packets ahead.
        // Round only after both multiplies, as on the scalar path.
        if ((striped || SingleRowCta) && norm && activation && width % 8 == 0 &&
            !((uintptr_t(activation) | uintptr_t(norm)) & 15)) {
            auto* row8 = reinterpret_cast<uint4*>(activation + base);
            auto* gain8 = reinterpret_cast<const uint4*>(norm);
            const unsigned packets = width / 8;
            auto normalize = [&](unsigned i, uint4 x, uint4 w) {
                auto pair = [&](unsigned a0, unsigned w0, unsigned offset) {
                    // CE prefill has one CTA per row. Its input is still
                    // FP32 in shared memory, never reload stale activation.
                    const float2 a2 = striped
                        ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0))
                        : reinterpret_cast<const float2*>(mix)[4*i + offset];
                    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0));
                    const float lo = __fmul_rn(__fmul_rn(a2.x, inv), w2.x);
                    const float hi = __fmul_rn(__fmul_rn(a2.y, inv), w2.y);
                    bad |= !isfinite(lo) || !isfinite(hi);
                    const auto bf = __floats2bfloat162_rn(lo, hi);
                    if (!parallel && (a.xq || a.weighted_sum))
                        reinterpret_cast<float2*>(mix)[4*i + offset] =
                            a.weighted_sum ? __bfloat1622float2(bf) : make_float2(lo, hi);
                    return *reinterpret_cast<const unsigned*>(&bf);
                };
                row8[i] = make_uint4(pair(x.x,w.x,0), pair(x.y,w.y,1),
                                     pair(x.z,w.z,2), pair(x.w,w.w,3));
            };
            for (unsigned i = t; i < packets; i += 512) {
                const uint4 x0 = striped ? __ldcg(row8 + i) : uint4{}, w0 = gain8[i];
                const bool more = i + 256 < packets;
                const uint4 x1 = more && striped ? __ldcg(row8 + i + 256) : uint4{};
                const uint4 w1 = more ? gain8[i + 256] : uint4{};
                normalize(i, x0, w0);
                if (more) normalize(i + 256, x1, w1);
            }
        } else for (unsigned d = t; d < width; d += 256) {
            const float x = striped
                ? float(__ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(activation) + base + d)))
                : mix[d];
            float value = __fmul_rn(__fmul_rn(x, inv), norm ? float(norm[d]) : a.next_norm[d]);
            bad |= !isfinite(value);
            if (activation) activation[base+d] = value;
            else a.x[base+d] = value;
            if (a.xq && !a.weighted_sum) mix[d] = value;
            if (a.weighted_sum) mix[d] = float(__float2bfloat16_rn(value));
        }
    }
    if (__syncthreads_or(bad)) return false;
    if constexpr (Norm) {
        if (parallel || !a.xq) return true;
#if HDLAB_ENABLE_QUANT_FITQ20
        if constexpr (SingleRowCta) {
            if (a.ce_row_a8) {
                pack_mhc_row(a,mix,sums,width,row);
                return true;
            }
        }
        if (a.weighted_sum) {
            // Pack the normalized BF16 values from CTA-local storage.
            // mix aliases the gather slab, now retired after the ticket
            // barriers. In the single-CTA case each lane reuses its own slot.
            const unsigned lane = t % 32, warp = t / 32, blocks = width / 128;
            for (unsigned basis = 0; basis < (a.second_rotation ? 2u : 1u); ++basis) {
                const size_t target = row + basis * a.rows;
                float acc = 0.f;
                MatrixView view{mix, 4ull * width, 4ull * width, 1, width, 16, Dtype::F32};
                for (unsigned b = warp; b < blocks; b += 8) {
                    const unsigned col = b * 32 + lane;
                    auto v = fitq20::gpu::load_signed_input4(view, 0, col, basis ? a.second_signs : a.signs);
                    const float term = fitq20::gpu::quantize_rht128(v, lane, basis ? a.second_rotation : a.rotation,
                        reinterpret_cast<uint32_t*>(a.xq + target * width) + col, a.scales + target * blocks + b);
                    if (!lane) acc = __fadd_rn(acc, term);
                }
                if (!lane) sums[warp] = acc;
                __syncthreads();
                if (!warp) {
                    acc = lane < 8 ? sums[lane] : 0.f;
#pragma unroll
                    for (int off = 4; off; off >>= 1)
                        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, off));
                    if (!lane) a.weighted_sum[target] = acc;
                }
                if (a.second_rotation && !basis) __syncthreads();
            }
            return true;
        }
#endif
        // Each warp owns four consecutive 32-wide strips of one A8 block.
        const unsigned lane = t % 32;
        for (unsigned j = (t / 32) * 128; j < width; j += 8 * 128) {
            float peak = 0;
#pragma unroll
            for (unsigned i = 0; i < 128; i += 32)
                if (j+i+lane < width) peak = fmaxf(peak, fabsf(mix[j+i+lane]));
            for (int d = 16; d; d >>= 1)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
            if (!lane) a.scales[row * ((width+127)/128) + j/128] = peak ? __fdiv_rn(peak, 127.f) : 1.f;
#pragma unroll
            for (unsigned i = 0; i < 128; i += 32) {
                unsigned d = j+i+lane;
                if (d < width)
                    a.xq[base+d] = peak ? __float2int_rn(__fmul_rn(__fdiv_rn(mix[d], peak), 127.f)) : 0;
            }
        }
    }
    return true;
}
};
} // namespace hdlab::epilogue
