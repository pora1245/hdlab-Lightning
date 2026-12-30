// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included by the packed IMMA adapter. Layout [split,group,row,channel].
// A group can be another output of the same input or an independent input.
struct SplitProjection {
    struct {
        enum { count = 1 };
        const Segment* segments;
    } tab;
    unsigned chunk_end[1];
    float* partial;
    unsigned pitch;
};

// Counter storage is per ordered stream. The final arrival acquires all
// prior releases, resets for the next launch and owns the epilogue.
__device__ __forceinline__ bool last_arrival(unsigned* ticket, unsigned count) {
    __shared__ unsigned last;
    __syncthreads();
    if (!threadIdx.x) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> word(*ticket);
        last = word.fetch_add(1, cuda::memory_order_acq_rel) == count - 1;
        if (last) word.store(0, cuda::memory_order_release);
    }
    __syncthreads();
    return last;
}

__device__ __forceinline__ bool last_split(unsigned* tickets) {
    return last_arrival(tickets + blockIdx.y * gridDim.x + blockIdx.x, gridDim.z);
}

#include "quant/fitq20/fitq_decode_pipe.cuh"

// Adapter included in the FITQ 2.0 GPU namespace. Like stream_imma, eight
// warps own 128 output channels. The routed tile needs just one token, so
// retain only the two live accumulators per plane and reduce inside the CTA.
template<Code C, bool Pair, bool Compact = false>
__device__ __forceinline__ void decode_planes(const Fitq20Weight& w, const void* up, RhtA8Rows x,
                                               unsigned tile, float (*red)[2][128]) {
    const unsigned lane = threadIdx.x % 32, wn = (threadIdx.x / 32) % 8;
    const unsigned t = lane % 4, col = (lane / 4) * 16 + wn * 2;
    constexpr unsigned packet = sm80::packet_bytes<C>();
    constexpr unsigned chunk = sm80::chunk_k_bytes<C>(32);
    sm80::SlicePlan<C> plan;
    plan.init(wn, 32 * packet);
    constexpr int planes = Pair ? 2 : 1;
    float sums[planes][2]{};
    const auto* a = reinterpret_cast<const uint8_t*>(x.xq) + t * 16;
    const auto* first = static_cast<const uint8_t*>(w.data);
    const auto* second = static_cast<const uint8_t*>(up);
    const unsigned start = x.num_blocks * blockIdx.z / gridDim.z;
    const unsigned stop = x.num_blocks * (blockIdx.z + 1) / gridDim.z;
    // Prefetch the next 64-wide slice before issuing the current MMA.
    sm80::LaneSlice<C> current[planes];
    auto fetch = [&](unsigned h) {
        const size_t offset = (size_t(tile) * (w.cols / 64) + h) * chunk + lane * packet;
#pragma unroll
        for (int p = 0; p < planes; ++p)
            current[p] = sm80::load_slice_fast<C, false>((p ? second : first) + offset, plan);
    };
    if (!Compact && start < stop) fetch(2 * start);
    for (unsigned b = start; b < stop; ++b) {
        int32_t dot[planes][4]{};
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const uint4 v = sm80::ld_nc_v4(a + b * 128 + half * 64);
            // For paired low-bit routes, limit the live payload to one
            // K64 slice so both planes fit without local storage.
            if constexpr (Compact) fetch(2*b + half);
            sm80::LaneSlice<C> previous[planes];
#pragma unroll
            for (int p = 0; p < planes; ++p) previous[p] = current[p];
            if (!Compact && (!half || b + 1 < stop)) fetch(b * 2 + half + 1);
#pragma unroll
            for (int p = 0; p < planes; ++p) {
                uint32_t lo[4], hi[4];
                sm80::decode_slice_mma<C>(previous[p], wn, plan.sh, lo, hi);
                row8::mma_m16n8k32_s8(dot[p], lo[0], lo[1], lo[2], lo[3], v.x, v.y);
                row8::mma_m16n8k32_s8(dot[p], hi[0], hi[1], hi[2], hi[3], v.z, v.w);
            }
        }
        const float scale = x.scales[b];
#pragma unroll
        for (int p = 0; p < planes; ++p) {
            sums[p][0] += scale * float(dot[p][0]);
            sums[p][1] += scale * float(dot[p][2]);
        }
    }
    if (!t) {
#pragma unroll
        for (int p = 0; p < planes; ++p) {
            red[0][p][col] = sums[p][0];
            red[0][p][col + 1] = sums[p][1];
        }
    }
}

// One warp per route. Only its leader publishes a weighted block sum.
// The final tile observes every earlier release and reconstructs the same
// eight-way tree used by the independent A8 packer.
__device__ __forceinline__ void publish_down(RhtA8Rows dst, unsigned tile, float term,
                                              unsigned* counters, unsigned slot) {
    const unsigned lane = threadIdx.x % 32;
    bool last = false;
    if (!lane) {
        dst.scales[dst.num_blocks + tile] = term;
        if (counters) {
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(counters[slot]);
            last = count.fetch_add(1, cuda::memory_order_acq_rel) == dst.num_blocks - 1;
            if (last) count.store(0, cuda::memory_order_release);
        }
    }
    if (!__any_sync(0xffffffff, last)) return;
    __syncwarp();
    float acc = 0;
    if (lane < 8)
        for (unsigned b = lane; b < dst.num_blocks; b += 8)
            acc = __fadd_rn(acc, dst.scales[dst.num_blocks + b]);
#pragma unroll
    for (int off = 4; off; off >>= 1)
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, off));
    if (!lane) *dst.weighted_sum = acc;
}

// Keep the same 256-lane reduction and the BF16 boundary of the
// standalone RMSNorm. The last tile sees all row writes via its ticket.
__device__ __forceinline__ void norm_pack_m1(MatrixView row, M1Pack pack, float* sums) {
    auto* x = static_cast<__nv_bfloat16*>(row.data);
    const auto* w = static_cast<const __nv_bfloat16*>(pack.norm);
    const unsigned t = threadIdx.x, width = pack.dst.cols;
    float v = 0;
#pragma unroll 4
    for (unsigned i = t; i < width; i += 256) {
        const float a = float(x[i]);
        v = __fadd_rn(v, __fmul_rn(a, a));
    }
    sums[t] = v;
#pragma unroll
    for (unsigned n = 128; n; n >>= 1) {
        __syncthreads();
        if (t < n) sums[t] = __fadd_rn(sums[t], sums[t+n]);
    }
    __syncthreads();
    const float inv = rsqrtf(sums[0] / width + 1e-20f);
#pragma unroll 4
    for (unsigned i = t; i < width; i += 256)
        x[i] = (float(x[i]) * inv) * float(w[i]);
    __syncthreads();
    rht_a8_fast128_row<false>(0, row, pack.signs, pack.rotation, pack.dst, nullptr, 0.f);
}

// Reuse the routed one-token IMMA loop. Stage just the live lane
// pairs in shared memory, then publish a contiguous 512-byte partial.
// The winning CTA consumes all splits and applies inverse RHT once.
template<Code C>
__global__ __launch_bounds__(256, 3)
void dense_m1(const __grid_constant__ SegTab tab, RhtA8Rows x, float* partial,
              bool independent, unsigned* tickets, M1Pack pack) {
    const unsigned g = blockIdx.y, base = blockIdx.x * 128, j = threadIdx.x;
    const auto& seg = tab.segments[g];
    const auto& w = seg.weight;
    if (base >= w.rows) return;
    if (independent) x = group_input(x, g);
    __shared__ alignas(16) float red[1][2][128];
    decode_planes<C, false>(w, nullptr, x, blockIdx.x, red);
    __syncthreads();
    const unsigned pitch = tab.segments[0].weight.rows;
    const size_t stride = size_t(pitch) * tab.count;
    const size_t idx = size_t(g) * pitch + base + j;
    if (j < 128) partial[blockIdx.z * stride + idx] = red[0][0][j];
    if (!last_split(tickets)) return;
    if (j < 128) {
        float sum = 0;
#pragma unroll 4
        for (unsigned z = 0; z < gridDim.z; ++z)
            sum = __fadd_rn(sum, partial[z * stride + idx]);
        const float centre = effective_centre(C) * *x.weighted_sum;
        red[0][0][j] = (sum - centre) * w.unit * w.s_row[base + j];
    }
    __syncthreads();
    auto* completion = tickets + gridDim.x * gridDim.y;
    if (!pack.dst.xq || pack.norm) {
        if (j < 32) sm80::warp_fwht_store_row(red[0][0], j, 0, base, w, seg.output);
        if (pack.norm && !g && last_arrival(completion, gridDim.x))
            norm_pack_m1(seg.output, pack, reinterpret_cast<float*>(red));
        return;
    }
    if (j >= 32) return;
    const unsigned tile = g * gridDim.x + blockIdx.x;
    float4 v = reinterpret_cast<float4*>(red[0][0])[j];
    warp_fwht_128(v, j, w.rot_out);
    auto stage = [&](float a, unsigned i) {
        const unsigned col = base + 4*j + i;
        const auto bf = __float2bfloat16_rn(apply_sign_bit(a, w.out_signs, col));
        static_cast<__nv_bfloat16*>(seg.output.data)[col] = bf;
        return apply_sign_bit(float(bf), pack.signs, g*pitch + col);
    };
    v = make_float4(stage(v.x,0), stage(v.y,1), stage(v.z,2), stage(v.w,3));
    const float term = quantize_rht128(v, j, pack.rotation,
        reinterpret_cast<uint32_t*>(pack.dst.xq) + tile*32 + j, pack.dst.scales + tile);
    publish_down(pack.dst, tile, term, completion, 0);
}

template<Code C, unsigned WK, unsigned NT = 1>
__global__ __launch_bounds__(256 * WK, NT == 2 ? 2 : (WK == 1 && C == Code::plain8) ? 4 : 1)
void split_product(const __grid_constant__ SegTab tab, RhtA8Rows x,
                              float* partial, bool independent, unsigned* tickets) {
    const unsigned g = blockIdx.y % tab.count;
    const unsigned row = blockIdx.y / tab.count * (8 * NT);
    if (blockIdx.x * 128 >= tab.segments[g].weight.rows) return;
    const unsigned n = tab.segments[0].weight.rows;
    const size_t offset = ((size_t(blockIdx.z) * tab.count + g) * x.rows + row) * n;
    SplitProjection seg{{tab.segments + g}, {}, partial + offset, n};
    if (independent) x = group_input(x, g);
    auto a = a8_row(x, row, x.cols, 128);
    a.rows = min(8u * NT, x.rows - row);
    sm80::stream_imma_sm80_tile<C, WK, NT>(seg, a);
    if (!last_split(tickets)) return;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto& w = tab.segments[g].weight;
    const unsigned base = blockIdx.x * 128;
    const unsigned stride = tab.count * x.rows * n;
    __shared__ alignas(16) float values[8][128];
    for (unsigned r = warp; r < a.rows; r += 8 * WK) {
        const float c = effective_centre(w.code) * x.weighted_sum[row + r];
#pragma unroll
        for (unsigned j = lane; j < 128; j += 32) {
            const unsigned idx = (g * x.rows + row + r) * n + base + j;
            float v = 0;
            for (unsigned z = 0; z < gridDim.z; ++z)
                v = __fadd_rn(v, partial[size_t(z) * stride + idx]);
            values[warp][j] = (v - c) * w.unit * w.s_row[base + j];
        }
        __syncwarp();
        sm80::warp_fwht_store_row(values[warp], lane, row + r, base, w, tab.segments[g].output);
        __syncwarp();
    }
}

inline DispatchStatus try_split(const SegTab& tab, RhtA8Rows x, unsigned sms, void* scratch,
                                uint64_t bytes, cudaStream_t st, bool independent, bool window = false, M1Pack pack = {}) {
    using S = DispatchStatus;
    if (!decode_policy.split || !scratch || (uintptr_t(scratch) & 15) || x.b_a8 != 128)
        return S::Unsupported;
    const auto& first = tab.segments[0].weight;
    // A short projection on the side stream already overlaps the main
    // branch. Keep its K reduction within a CTA and avoid partial traffic.
    if (decode_policy.auxiliary && st == decode_policy.auxiliary && x.rows <= 8)
        return S::Unsupported;
    const auto plan = fitq::plan_decode_split(x.rows, first.rows, x.cols, tab.count, sms,
                                        decode_policy.resident, bytes, 1, 0, decode_policy.short_wide);
    auto* tickets = decode_policy.counters(st);
    if (!plan.tiles || !tickets || plan.tiles > DecodePolicy::ticket_count) return S::Unsupported;
    for (unsigned i = 0; i < tab.count; ++i) {
        const auto& w = tab.segments[i].weight;
        if (w.rows > first.rows || w.rows % 128 || w.code != first.code || w.layout != 1 || w.rot_out > 128 ||
            !w.rot_out || (window ? w.cols < x.cols : w.cols != x.cols)) return S::Unsupported;
    }
    if (decode_policy.dense16 && x.rows > 1 && x.rows <= 32 && first.code < Code::invalid) {
        const auto i = unsigned(first.code);
        const unsigned tile = x.rows > 8;
        const auto& occ = decode_policy.m1;
        auto p = fitq::plan_dense_wave(x.rows, first.rows, x.cols, tab.count, sms,
                                             occ.split[tile][i], bytes);
        // Retain the original reduction tree on narrow grids. Never
        // introduce a direct M16 launch below two hardware waves.
        const bool staged = decode_policy.pipe16 && p.tiles && x.rows == 16 &&
                            fitq::pipeline_splits(p,x.rows,first.rows,x.cols,tab.count,sms,bytes);
        if (p.tiles) {
            const dim3 grid(first.rows / 128, tab.count * ((x.rows + 15) / 16), p.splits);
            const auto resident = p.splits > 1 ? occ.split[tile][i] : occ.direct[tile][i];
            if (tile) {
                ++decode_policy.tiles16;
                decode_policy.wave16 += fitq::fits_wave(uint64_t(p.tiles)*p.splits, sms, resident);
            }
            return dispatch_code(first.code, [&]<Code C>() {
                if (staged) {
                    decode_policy.dense += p.splits > 1;
                    dense_pipe16<C><<<grid,256,0,st>>>(tab,x,static_cast<float*>(scratch),independent,tickets);
                    return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
                }
                auto launch = [&]<unsigned NT>() {
                    if (p.splits > 1) {
                        ++decode_policy.dense;
                        split_product<C,1,NT><<<grid,256,0,st>>>(tab,x,static_cast<float*>(scratch),independent,tickets);
                    } else independent_stream<C,1,NT><<<grid,256,0,st>>>(tab,x,independent);
                };
                if (tile) launch.template operator()<2>();
                else launch.template operator()<1>();
                return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
            });
        }
    }
    if (x.rows == 1 && decode_policy.m1_dense && first.code < Code::invalid) {
        const unsigned splits = fitq::m1_splits(x.cols, plan.tiles, sms, decode_policy.m1.dense[unsigned(first.code)],
                                                bytes, 4ull * first.rows * tab.count);
        if (splits > 1) {
            const dim3 grid(first.rows / 128, tab.count, splits);
            if (pack.dst.xq) {
                const auto& row = tab.segments[0].output;
                const unsigned groups = pack.norm ? 1 : tab.count;
                bool valid = plan.tiles < DecodePolicy::ticket_count && pack.dst.cols == groups * first.rows &&
                             !(uintptr_t(row.data) & 7);
                for (unsigned g = 0; g < groups; ++g) {
                    const auto& out = tab.segments[g].output;
                    valid &= out.dtype == Dtype::Bf16 && out.columns == first.rows &&
                             uintptr_t(out.data) == uintptr_t(row.data) + 2ull*g*first.rows;
                }
                if (!valid) pack = {};
            }
            return dispatch_code(first.code, [&]<Code C>() {
                dense_m1<C><<<grid,256,0,st>>>(tab, x, static_cast<float*>(scratch), independent, tickets, pack);
                if (pack.dst.xq) {
                    decode_policy.source = tab.segments[0].output.data;
                    decode_policy.prepacked = pack.dst;
                    decode_policy.signs = pack.signs;
                    decode_policy.rotation = pack.rotation;
                    decode_policy.second_rotation = 0;
                    if (pack.norm) ++decode_policy.fused_norm;
                    else ++decode_policy.fused_pack;
                }
                ++decode_policy.dense;
                ++decode_policy.compact_dense;
                decode_policy.dense_wave += fitq::fits_wave(uint64_t(plan.tiles)*splits, sms,
                                                             decode_policy.m1.dense[unsigned(C)]);
                return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
            });
        }
    }
    if (plan.splits == 1) {
        if (x.rows <= 16 && !independent) return S::Unsupported;
        const dim3 grid(first.rows / 128, tab.count * ((x.rows + 7) / 8));
        return dispatch_code(first.code, [&]<Code C>() {
            independent_stream<C, 1, 1><<<grid,256,0,st>>>(tab, x, independent);
            return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
        });
    }
    auto* buf = static_cast<float*>(scratch);
    const dim3 grid(first.rows / 128, tab.count * ((x.rows + 7) / 8), plan.splits);
    return dispatch_code(first.code, [&]<Code C>() {
        if (plan.threads == 512) split_product<C,2><<<grid,512,0,st>>>(tab, x, buf, independent, tickets);
        else split_product<C,1><<<grid,256,0,st>>>(tab, x, buf, independent, tickets);
        ++decode_policy.dense;
        return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
    });
}
