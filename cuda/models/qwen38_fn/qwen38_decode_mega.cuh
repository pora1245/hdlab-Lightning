#pragma once
// Included inside forward's private namespace after the layer operators.
namespace decode {
static_assert(hidden == 2560 && state_dim == 128 && hidden == 4*expert_width);

// One CTA per token. Share the combined row across all four HC streams.
__global__ __launch_bounds__(512,2) void post_moe(const float* down,const Route* routes,
        const __grid_constant__ Inject residual,const __grid_constant__ Tensor gain,float* normalized) {
    __shared__ __align__(16) float combined[hidden];
    __shared__ float partial[16];
    const unsigned r = blockIdx.x, tid = threadIdx.x, h = tid/128, lane = tid%128;
    const float scale = sigmoid(residual.scale[r]);
    for (unsigned i = tid; i < hidden/4; i += 512) {
        float4 v = routed::combine4(down,routes,r,i);
        const float4 shared = reinterpret_cast<const float4*>(residual.shared)[r*(hidden/4)+i];
        v.x += scale*shared.x;
        v.y += scale*shared.y;
        v.z += scale*shared.z;
        v.w += scale*shared.w;
        reinterpret_cast<float4*>(combined)[i] = v;
    }
    __syncthreads();
    const unsigned job = 4*r+h;
    const float inject = 2.f*sigmoid(.25f*residual.inject[job]);
    auto* dst = residual.hyper.data+job*hidden;
#if HDLAB_FAST_FMAD
    // Retain the unrounded residual until normalization has consumed it.
    if (residual.hyper.bf16) {
        constexpr unsigned stripes = hidden/(128*4);
        static_assert(hidden == stripes*128*4);
        float4 values[stripes];
        float ss = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < stripes; ++i) {
            const unsigned j = lane+128*i, k = job*(hidden/4)+j;
            const float4 y = reinterpret_cast<const float4*>(combined)[j];
            float4 x = hc_load4(residual.hyper,k);
            x.x += inject*y.x;
            x.y += inject*y.y;
            x.z += inject*y.z;
            x.w += inject*y.w;
            hc_store4(residual.hyper,k,x);
            values[i] = x;
            ss = exact_fma4(ss,x,x);
        }
        if (!normalized) return;
        ss = warp_reduce(ss);
        if (!(tid%32)) partial[tid/32] = ss;
        __syncthreads();
        const float inv = 1.f/::sqrtf(warp_reduce<false,4>(partial[4*h+tid%4])/hidden+1.e-6f);
        #pragma unroll
        for (unsigned i = 0; i < stripes; ++i) {
            const unsigned j = lane+128*i, k = job*(hidden/4)+j;
            const auto g = hc_gain4(gain,(gain.cols == hidden ? 0 : h*hidden)+4*j);
            const float4 x = values[i];
            const float4 v{x.x*inv*g.x,x.y*inv*g.y,x.z*inv*g.z,x.w*inv*g.w};
            reinterpret_cast<float4*>(normalized)[k] = v;
        }
        return;
    }
#endif
    float sum = 0.f;
#pragma unroll 1
    for (unsigned j = lane; j < hidden; j += 128) {
        const float x = dst[j]+inject*combined[j];
        dst[j] = x;
        sum = ::fmaf(x,x,sum);
    }
    if (!normalized) return;
    // Match hc_norm_small_kernel's 128-lane FMA and XOR order per stream.
    sum = warp_reduce(sum);
    if (!(tid%32)) partial[tid/32] = sum;
    __syncthreads();
    const float inv = 1.f/::sqrtf(warp_reduce<false,4>(partial[4*h+tid%4])/hidden+1.e-6f);
#pragma unroll 1
    for (unsigned j = lane; j < hidden; j += 128)
        normalized[job*hidden+j] = dst[j]*inv*gain.gain((gain.cols == hidden ? 0 : h*hidden)+j);
}

} // namespace decode
