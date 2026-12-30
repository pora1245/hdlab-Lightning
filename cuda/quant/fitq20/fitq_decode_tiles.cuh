// SPDX-License-Identifier: Apache-2.0
#pragma once

__device__ __forceinline__ void gate_epilogue(float* gate, float* up, unsigned base, unsigned slot,
        const Fitq20ExpertSlot* e, RhtA8Rows down, float limit, DownBasis basis, unsigned* counters) {
    const unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (unsigned p = 0; p < 2; ++p) {
        const auto& w = p ? e->up : e->gate;
        auto* data = reinterpret_cast<float4*>(p ? up : gate);
        float4 v = data[lane];
        warp_fwht_128(v, lane, w.rot_out);
        const unsigned i = base + 4 * lane;
        v.x = apply_sign_bit(v.x, w.out_signs, i);
        v.y = apply_sign_bit(v.y, w.out_signs, i + 1);
        v.z = apply_sign_bit(v.z, w.out_signs, i + 2);
        v.w = apply_sign_bit(v.w, w.out_signs, i + 3);
        data[lane] = v;
    }
    basis = basis.resolve(e->down);
    const RoutedInput gu{gate, up, e, base};
    const float4 v = load_epilogue4<true>(gu, 0, lane, basis.signs, nullptr, limit);
    auto dst = a8_row(down, slot, e->gate.rows, 128);
    const float term = quantize_rht128(v, lane, basis.rot,
        reinterpret_cast<uint32_t*>(dst.xq + base) + lane, dst.scales + base / 128);
    publish_down(dst, base / 128, term, counters, slot);
}

// Reuse the common signed inverse rotation and BF16/SwiGLU boundary. Only
// full 128-channel tiles with tile-local rotations enter this specialization.
template<bool Pair, bool Low = false, bool Atomic = false>
__global__ __launch_bounds__(256, Low ? 3 : 2)
void routed_stream_decode(DeviceRoutes routes, RhtA8Rows input, RhtA8Rows down,
                          float* partial, float limit, DownBasis basis, unsigned* counters, float* scratch = nullptr, unsigned* tickets = nullptr,
                          float* sum_out = nullptr) {
    const unsigned s = blockIdx.y, tile = blockIdx.x, base = tile * 128;
    // Clear each FP32 destination exactly once, including empty EP ranks.
    // Down starts on this stream only after all Gate/Up CTAs have retired.
    if constexpr (Pair && Atomic) {
        const unsigned block = (blockIdx.z * gridDim.y + s) * gridDim.x + tile;
        for (unsigned i = block * blockDim.x + threadIdx.x; i < routes.h;
             i += gridDim.x * gridDim.y * gridDim.z * blockDim.x) sum_out[i] = 0.f;
    }
    const auto* e = routes.slot(s);
    if (!e) return;
    const auto& w = Pair ? e->gate : e->down;
    if (base >= w.rows) return;
    const auto x = a8_row(Pair ? input : down, Pair ? s / routes.k : s, w.cols, 128);
    __shared__ alignas(16) float red[1][2][128];
    const unsigned j = threadIdx.x;
    constexpr unsigned planes = Pair ? 2 : 1;
    const unsigned stride = planes * (Pair ? routes.d : routes.h);
    const size_t offset = size_t(s) * stride + base + j;
    dispatch_device<0, unsigned(Low ? Code::fq4 : Code::invalid)>(w.code, [&]<Code C>() {
        decode_planes<C, Pair, false>(w, e->up.data, x, tile, red);
        return DispatchStatus::Ok;
    });
    __syncthreads();
    if (gridDim.z > 1) {
        if (j < 128)
            for (unsigned p = 0; p < planes; ++p)
                scratch[offset + p * routes.d + size_t(blockIdx.z) * gridDim.y * stride] = red[0][p][j];
        if (!last_split(tickets)) return;
        if (j < 128)
            for (unsigned p = 0; p < planes; ++p) {
                float sum = 0;
                for (unsigned z = 0; z < gridDim.z; ++z)
                    sum += scratch[offset + p * routes.d + size_t(z) * gridDim.y * stride];
                red[0][p][j] = sum;
            }
    }
    if (j < 128) {
        const float centre = effective_centre(w.code) * *x.weighted_sum;
#pragma unroll
        for (int p = 0; p < (Pair ? 2 : 1); ++p) {
            const auto& plane = p ? e->up : w;
            float v = red[0][p][j];
            red[0][p][j] = (v - centre) * plane.unit * plane.s_row[base + j];
        }
    }
    __syncthreads();
    if (j >= 32) return;
    if constexpr (!Pair && Atomic) {
        // The final K arrival owns the full reduction. Preserve the per-expert BF16
        // boundary before weighting. Only FP32 addition order may vary.
        float4 v = reinterpret_cast<float4*>(red[0][0])[j];
        warp_fwht_128(v, j, w.rot_out);
        const unsigned col = base + 4*j;
        auto add = [&](float value, unsigned i) {
            const float signed_v = apply_sign_bit(value, w.out_signs, col+i);
            const float rounded = __bfloat162float(__float2bfloat16_rn(signed_v));
            atomicAdd(sum_out + col+i, __fmul_rn(rounded, routes.weights[s]));
        };
        add(v.x,0); add(v.y,1); add(v.z,2); add(v.w,3);
    } else if constexpr (!Pair) {
        MatrixView out{partial + size_t(s) * routes.h, 4ull * routes.h, 4ull * routes.h,
                       1, routes.h, 16, Dtype::F32};
        sm80::warp_fwht_store_row(red[0][0], j, 0, base, w, out);
    } else {
        gate_epilogue(red[0][0], red[0][1], base, s, e, down, limit, basis, counters);
    }
}

// Unit routed expert passed by value. Its descriptor never needs a device
// copy or route map. Gate and Up consume the same A8 fragment.
__global__ __launch_bounds__(256, 3)
void shared_pair(const __grid_constant__ Fitq20ExpertSlot e, RhtA8Rows x, RhtA8Rows dst,
                 float limit, unsigned* counters) {
    __shared__ alignas(16) float red[1][2][128];
    const unsigned base = blockIdx.x * 128, t = threadIdx.x;
    dispatch_device<0, unsigned(Code::fq4)>(e.gate.code, [&]<Code C>() {
        decode_planes<C,true,false>(e.gate, e.up.data, x, blockIdx.x, red);
        return DispatchStatus::Ok;
    });
    __syncthreads();
    const auto& w = t < 128 ? e.gate : e.up;
    float& v = red[0][t/128][t%128];
    v = (v-effective_centre(w.code)*x.weighted_sum[0])*w.unit*w.s_row[base+t%128];
    __syncthreads();
    if (t < 32) gate_epilogue(red[0][0],red[0][1],base,0,&e,dst,limit,
                              {e.down.sign_in,e.down.rot_in},counters);
}
