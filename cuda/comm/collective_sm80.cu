#include "collective_sm80.cuh"

#ifdef __CUDACC__
#include <algorithm>

namespace hdlab::comm::detail {
namespace {
constexpr uint32_t threads = 256;
constexpr uint32_t warps = threads / 32;

__global__ void acquire_ticket(const __grid_constant__ Batch b) { begin(b); }
__global__ void acquire_local_only(const __grid_constant__ Batch b) { begin_local_only(b); }
__global__ void sync_phase(const __grid_constant__ Batch b, Phase phase) { barrier(b, phase); }

__global__ void sync_ring(const __grid_constant__ Batch b, uint32_t phase) {
    ring_barrier(b, phase);
}
__global__ void ring_work(const __grid_constant__ Batch b, uint32_t step) {
    if (failed(b)) return;
    const auto part = ring_slice(b, step);
    for (uint64_t k = uint64_t(blockIdx.x) * threads + threadIdx.x;
         k < part.size; k += uint64_t(gridDim.x) * threads) ring_element(b, step, k);
}
__global__ void mirror_host_ticket(const __grid_constant__ Batch b) { mirror_sequence(b); }

// Vectorized BF16 scatter helper: 4 FP32 -> 4 BF16 in one 8-byte store.
__device__ __forceinline__ void bf16_pack_vec4(const Batch& b, uint16_t* dst_base, uint64_t vec_idx) {
    const float4 v = reinterpret_cast<const float4*>(b.values)[vec_idx];
    if (!finite(v.x) || !finite(v.y) || !finite(v.z) || !finite(v.w)) {
        fence_group(b);
        return;
    }
    const uint16_t b0 = bf16(v.x);
    const uint16_t b1 = bf16(v.y);
    const uint16_t b2 = bf16(v.z);
    const uint16_t b3 = bf16(v.w);
    if (!finite(widen(b0)) || !finite(widen(b1)) || !finite(widen(b2)) || !finite(widen(b3))) {
        fence_group(b);
        return;
    }
    const uint64_t packed = uint64_t(b0) | (uint64_t(b1) << 16) |
                            (uint64_t(b2) << 32) | (uint64_t(b3) << 48);
    reinterpret_cast<uint64_t*>(dst_base)[vec_idx] = packed;
}

// Vectorized BF16 gather helper: ring-ordered 16-byte (8 BF16) reads, canonical 0..count-1 FP32 sum.
__device__ __forceinline__ void bf16_gather_vec8(const Batch& b, bool staged, uint64_t vec_idx) {
    uint4 r0{}, r1{}, r2{}, r3{};
    for (uint32_t step = 0; step < b.count; ++step) {
        const uint32_t src = (b.rank + step) % b.count;
        const uint4* ptr = staged ? reinterpret_cast<const uint4*>(b.staging_bf16(src))
                                  : b.bank<uint4>(src);
        const uint4 v = ptr[vec_idx];
        if (src == 0) r0 = v;
        else if (src == 1) r1 = v;
        else if (src == 2) r2 = v;
        else r3 = v;
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
    for (uint32_t src = 0; src < b.count; ++src) {
        const uint4 w = src == 0 ? r0 : (src == 1 ? r1 : (src == 2 ? r2 : r3));
        const float x0 = widen(static_cast<uint16_t>(w.x));
        const float x1 = widen(static_cast<uint16_t>(w.x >> 16));
        const float x2 = widen(static_cast<uint16_t>(w.y));
        const float x3 = widen(static_cast<uint16_t>(w.y >> 16));
        const float x4 = widen(static_cast<uint16_t>(w.z));
        const float x5 = widen(static_cast<uint16_t>(w.z >> 16));
        const float x6 = widen(static_cast<uint16_t>(w.w));
        const float x7 = widen(static_cast<uint16_t>(w.w >> 16));
        if (!src) {
            s0 = x0; s1 = x1; s2 = x2; s3 = x3;
            s4 = x4; s5 = x5; s6 = x6; s7 = x7;
        } else {
            s0 += x0; s1 += x1; s2 += x2; s3 += x3;
            s4 += x4; s5 += x5; s6 += x6; s7 += x7;
        }
    }
    if (finite(s0) && finite(s1) && finite(s2) && finite(s3) &&
        finite(s4) && finite(s5) && finite(s6) && finite(s7)) {
        auto* out = reinterpret_cast<float4*>(b.values) + 2 * vec_idx;
        out[0] = make_float4(s0, s1, s2, s3);
        out[1] = make_float4(s4, s5, s6, s7);
    } else {
        fence_group(b);
    }
}

// Graph collectives use stream ordering instead of sharing the reusable
// CTA-arrival counter across pack and gather. The previous Done is acquired
// in begin_local_only before a source reuses its fixed landing slot.
// Each CTA writes aligned packets to the same source slot on every rank.
template<bool Reduce>
__global__ void graph_push(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    if (failed(b)) return;
    const auto packets = Reduce ? b.elements() / 8 : b.send_count / 2;
    for (uint64_t i = uint64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < packets;
         i += uint64_t(gridDim.x)*blockDim.x) {
        uint4 packet{};
        if constexpr (Reduce) {
            float4 a, c;
            memcpy(&a,b.values + i*8,16);
            memcpy(&c,b.values + i*8+4,16);
            auto pack = [&](float lo, float hi) {
                const auto l = bf16(lo), h = bf16(hi);
                if (!finite(lo) || !finite(hi) || !finite(widen(l)) || !finite(widen(h)))
                    fence_group(b);
                return uint32_t(l) | (uint32_t(h)<<16);
            };
            packet = make_uint4(pack(a.x,a.y),pack(a.z,a.w),pack(c.x,c.y),pack(c.z,c.w));
        } else memcpy(&packet,static_cast<const uint64_t*>(x.send)+2*i,16);
        for (unsigned peer = 0; peer < b.count; ++peer)
            reinterpret_cast<uint4*>(b.payload(peer,2+b.rank))[i] = packet;
    }
    __threadfence_system();
}

__global__ void graph_ready(const __grid_constant__ Batch b) {
    barrier_ready_with_ticket(b);
}

__global__ void graph_done(const __grid_constant__ Batch b) {
    publish_done_only(b);
}

template<bool Reduce>
__global__ void graph_receive(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    if (failed(b)) return;
    const auto packets = Reduce ? b.elements() / 8 : b.send_count / 2;
    for (uint64_t i = uint64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < packets;
         i += uint64_t(gridDim.x)*blockDim.x) {
        float sums[8]{};
        for (unsigned src = 0; src < b.count; ++src) {
            const auto v = __ldcg(reinterpret_cast<const uint4*>(b.payload(b.rank,2+src))+i);
            if constexpr (Reduce) {
                const unsigned words[] = {v.x,v.y,v.z,v.w};
#pragma unroll
                for (unsigned k=0; k<8; ++k) {
                    const float value = widen(uint16_t(words[k/2] >> (16*(k%2))));
                    sums[k] = src ? sums[k] + value : value;
                }
            } else memcpy(static_cast<uint64_t*>(x.recv)+2*(src*packets+i),&v,16);
        }
        if constexpr (Reduce) {
#pragma unroll
            for (auto value : sums) if (!finite(value)) { fence_group(b); return; }
            memcpy(b.values+8*i,sums,sizeof(sums));
        }
    }
}

// Single-CTA 1-launch fused Bf16 direct AllReduce for M=1 (elements <= 5120).
// 1 launch, 1 Ready PCIe round-trip, 0 Offer barrier, 0 Done wait.
__global__ void fused_bf16_direct(const __grid_constant__ Batch b) {
    if (!threadIdx.x) begin_local_only(b);
    if (__syncthreads_or(failed(b))) return;
    const bool vec8 = (b.elements() & 7) == 0 && (b.stride & 15) == 0 &&
                      (reinterpret_cast<uintptr_t>(b.values) & 15) == 0 &&
                      (reinterpret_cast<uintptr_t>(b.bank<uint16_t>(b.rank)) & 15) == 0;
    if (vec8) {
        auto* dst = b.bank<uint16_t>(b.rank);
        const uint64_t n4 = b.elements() >> 2;
        for (uint64_t i = threadIdx.x; i < n4; i += blockDim.x)
            bf16_pack_vec4(b, dst, i);
    } else {
        for (uint64_t i = threadIdx.x; i < b.elements(); i += blockDim.x)
            send_float(b, i);
    }
    __syncthreads();
    if (!threadIdx.x) barrier_ready_with_ticket(b);
    if (__syncthreads_or(failed(b))) return;
    if (vec8) {
        const uint64_t n8 = b.elements() >> 3;
        for (uint64_t i = threadIdx.x; i < n8; i += blockDim.x)
            bf16_gather_vec8(b, false, i);
    } else {
        for (uint64_t i = threadIdx.x; i < b.elements(); i += blockDim.x)
            finish_element(b, i);
    }
    __syncthreads();
    if (!threadIdx.x && !failed(b)) publish_done_only(b);
}

// Multi-CTA fused scatter + Ready+Ticket for Bf16 direct (M=2..5, keeps 4-CTA PCIe concurrency).
__global__ void fused_bf16_scatter_ready(const __grid_constant__ Batch b) {
    __shared__ int s_ok;
    if (!threadIdx.x) s_ok = !failed(b);
    __syncthreads();
    if (s_ok) {
        const bool vec4 = (b.elements() & 3) == 0 && (b.stride & 7) == 0 &&
                          (reinterpret_cast<uintptr_t>(b.values) & 15) == 0 &&
                          (reinterpret_cast<uintptr_t>(b.bank<uint16_t>(b.rank)) & 7) == 0;
        if (vec4) {
            auto* dst = b.bank<uint16_t>(b.rank);
            const uint64_t n4 = b.elements() >> 2;
            for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < n4; i += uint64_t(gridDim.x) * blockDim.x)
                bf16_pack_vec4(b, dst, i);
        } else {
            for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < b.elements(); i += uint64_t(gridDim.x) * blockDim.x)
                send_float(b, i);
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        __threadfence();
        auto& arrive = b.slots[b.rank]->arrive;
        if (atomicAdd(&arrive, 1u) == gridDim.x - 1) {
            arrive = 0;
            barrier_ready_with_ticket(b);
        }
    }
}

// Multi-CTA fused ring-ordered gather + deferred Done for Bf16 direct (M=2..5).
__global__ void fused_bf16_gather_done(const __grid_constant__ Batch b) {
    __shared__ int s_ok;
    if (!threadIdx.x) s_ok = !failed(b);
    __syncthreads();
    if (s_ok) {
        const bool vec8 = (b.elements() & 7) == 0 && (b.stride & 15) == 0 &&
                          (reinterpret_cast<uintptr_t>(b.values) & 15) == 0 &&
                          (reinterpret_cast<uintptr_t>(b.bank<uint16_t>(b.rank)) & 15) == 0;
        if (vec8) {
            const uint64_t n8 = b.elements() >> 3;
            for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < n8; i += uint64_t(gridDim.x) * blockDim.x)
                bf16_gather_vec8(b, false, i);
        } else {
            for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < b.elements(); i += uint64_t(gridDim.x) * blockDim.x)
                finish_element(b, i);
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        __threadfence();
        auto& arrive = b.slots[b.rank]->arrive;
        if (atomicAdd(&arrive, 1u) == gridDim.x - 1) {
            arrive = 0;
            if (!failed(b)) publish_done_only(b);
        }
    }
}

// Single-CTA 1-launch fused small AllGather.
__global__ void fused_allgather_direct(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    if (!threadIdx.x) begin_local_only(b);
    if (__syncthreads_or(failed(b))) return;
    for (uint64_t i = threadIdx.x; i < b.send_words(); i += blockDim.x)
        send_item(b, x, i);
    __syncthreads();
    if (!threadIdx.x) barrier_ready_with_ticket(b);
    if (__syncthreads_or(failed(b))) return;
    for (uint64_t i = threadIdx.x; i < b.send_count; i += blockDim.x) {
        uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        for (uint32_t step = 0; step < b.count; ++step) {
            const uint32_t src = (b.rank + step) % b.count;
            const uint64_t v = read_field(b.gather_words(src)[i]);
            if (src == 0) w0 = v;
            else if (src == 1) w1 = v;
            else if (src == 2) w2 = v;
            else w3 = v;
        }
        for (uint32_t src = 0; src < b.count; ++src) {
            const uint64_t v = src == 0 ? w0 : (src == 1 ? w1 : (src == 2 ? w2 : w3));
            store_gather_word(b, x, src, i, v);
        }
    }
    __syncthreads();
    if (!threadIdx.x && !failed(b)) publish_done_only(b);
}

// Multi-CTA fused pack + Ready+Ticket for all staged CE collectives (M=6..prefill).
__global__ void fused_staged_pack_ready_multi(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    __shared__ int s_ok;
    if (!threadIdx.x) s_ok = !failed(b);
    __syncthreads();
    if (s_ok) {
        if (b.path == Path::BlockInt8) {
            constexpr unsigned mask = 0xffffffffu;
            const unsigned lane = threadIdx.x & 31;
            const unsigned n_warps = blockDim.x >> 5;
            auto* send_base = b.staging(b.rank);
            for (uint64_t k = uint64_t(blockIdx.x) * n_warps + (threadIdx.x >> 5);
                 k < b.blocks(); k += uint64_t(gridDim.x) * n_warps) {
                const uint64_t row = k / b.blocks_per_row();
                const uint64_t col = (k % b.blocks_per_row()) * 64;
                const float* src = b.values + row * b.op.columns + col;
                const float v0 = col + lane < b.op.columns ? src[lane] : 0.f;
                const float v1 = col + lane + 32 < b.op.columns ? src[lane + 32] : 0.f;
                if (__any_sync(mask, !finite(v0) || !finite(v1))) {
                    if (!lane) fence_group(b);
                    break;
                }
                float peak = fmaxf(magnitude(v0), magnitude(v1));
#pragma unroll
                for (int off = 16; off; off /= 2)
                    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, off));
                const float scale = block_scale(peak);
                const int8_t a = col + lane < b.op.columns ? quantize(v0, scale) : 0;
                const int8_t d = col + lane + 32 < b.op.columns ? quantize(v1, scale) : 0;
                auto& send = send_base[k];
                if (!lane) send.scale = scale;
                send.codes[lane] = a;
                send.codes[lane + 32] = d;
            }
        } else if (b.path == Path::Bf16Staged) {
            const bool vec4 = (b.elements() & 3) == 0 && (b.stride & 7) == 0 &&
                              (reinterpret_cast<uintptr_t>(b.values) & 15) == 0 &&
                              (reinterpret_cast<uintptr_t>(b.staging_bf16(b.rank)) & 7) == 0;
            if (vec4) {
                auto* dst = b.staging_bf16(b.rank);
                const uint64_t n4 = b.elements() >> 2;
                for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                     i < n4; i += uint64_t(gridDim.x) * blockDim.x)
                    bf16_pack_vec4(b, dst, i);
            } else {
                for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                     i < b.elements(); i += uint64_t(gridDim.x) * blockDim.x)
                    send_float(b, i);
            }
        } else if (b.path == Path::AllGatherInt8) {
            constexpr unsigned mask = 0xffffffffu;
            const unsigned lane = threadIdx.x & 31;
            const unsigned n_warps = blockDim.x >> 5;
            for (uint64_t k = uint64_t(blockIdx.x) * n_warps + (threadIdx.x >> 5);
                 k < b.groups(); k += uint64_t(gridDim.x) * n_warps) {
                const auto col = k % b.groups_per_row() * 32 + lane;
                const auto i = k / b.groups_per_row() * b.op.columns + col;
                const float value = col < b.op.columns ? widen(static_cast<const uint16_t*>(x.send)[i]) : 0.f;
                if (__any_sync(mask, !finite(value))) {
                    if (!lane) fence_group(b);
                    break;
                }
                float peak = magnitude(value);
#pragma unroll
                for (int offset = 16; offset; offset /= 2)
                    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, offset));
                if (!lane) b.peaks(b.rank)[k] = bf16(peak);
                if (col < b.op.columns) b.codes(b.rank)[i] = quantize(value, block_scale(peak));
            }
        } else if (b.path == Path::AllGatherStaged) {
            for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < b.send_words(); i += uint64_t(gridDim.x) * blockDim.x)
                send_item(b, x, i);
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        __threadfence();
        auto& arrive = b.slots[b.rank]->arrive;
        if (atomicAdd(&arrive, 1u) == gridDim.x - 1) {
            arrive = 0;
            barrier_ready_with_ticket(b);
        }
    }
}

// Multi-CTA fused gather/decode + deferred Done for all staged CE collectives.
__global__ void fused_staged_gather_done(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    __shared__ int s_ok;
    if (!threadIdx.x) s_ok = !failed(b);
    __syncthreads();
    if (s_ok) {
        if (b.path == Path::BlockInt8) {
            // Warp-per-Block64 gather: zero 64-bit div/mod, 1 scale load per warp, contiguous codes.
            const unsigned lane = threadIdx.x & 31;
            const unsigned n_warps = blockDim.x >> 5;
            const uint64_t bpr = b.blocks_per_row();
            for (uint64_t k = uint64_t(blockIdx.x) * n_warps + (threadIdx.x >> 5);
                 k < b.blocks(); k += uint64_t(gridDim.x) * n_warps) {
                const uint64_t row = k / bpr;
                const uint64_t col = (k - row * bpr) * 64;
                float sum0 = 0.f, sum1 = 0.f;
                for (uint32_t src = 0; src < b.count; ++src) {
                    const auto& q = b.staging(src)[k];
                    const float sc = q.scale;
                    sum0 += block_value(q.codes[lane], sc);
                    sum1 += block_value(q.codes[lane + 32], sc);
                }
                float* dst = b.values + row * b.op.columns + col;
                if (col + lane < b.op.columns) {
                    if (finite(sum0)) dst[lane] = sum0;
                    else fence_group(b);
                }
                if (col + lane + 32 < b.op.columns) {
                    if (finite(sum1)) dst[lane + 32] = sum1;
                    else fence_group(b);
                }
            }
        } else if (b.path == Path::Bf16Staged) {
            const bool vec8 = (b.elements() & 7) == 0 && (b.stride & 15) == 0 &&
                              (reinterpret_cast<uintptr_t>(b.values) & 15) == 0 &&
                              (reinterpret_cast<uintptr_t>(b.staging_bf16(b.rank)) & 15) == 0;
            if (vec8) {
                const uint64_t n8 = b.elements() >> 3;
                for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                     i < n8; i += uint64_t(gridDim.x) * blockDim.x)
                    bf16_gather_vec8(b, true, i);
            } else {
                for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                     i < b.elements(); i += uint64_t(gridDim.x) * blockDim.x)
                    finish_element(b, i);
            }
        } else if (b.path == Path::AllGatherInt8) {
            const unsigned lane = threadIdx.x & 31;
            const unsigned n_warps = blockDim.x >> 5;
            for (uint64_t k = uint64_t(blockIdx.x) * n_warps + (threadIdx.x >> 5);
                 k < b.groups(); k += uint64_t(gridDim.x) * n_warps) {
                const auto col = k % b.groups_per_row() * 32 + lane;
                if (col >= b.op.columns) continue;
                const auto i = k / b.groups_per_row() * b.op.columns + col;
                for (uint32_t src = 0; src < b.count; ++src)
                    decode_group_item(b, x, k, i, src);
            }
        } else if (b.path == Path::AllGatherStaged) {
            for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < b.send_count; i += uint64_t(gridDim.x) * blockDim.x)
                receive_item(b, x, i);
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        __threadfence();
        auto& arrive = b.slots[b.rank]->arrive;
        if (atomicAdd(&arrive, 1u) == gridDim.x - 1) {
            arrive = 0;
            if (!failed(b)) publish_done_only(b);
        }
    }
}

// A guarded UVA push on the copy stream keeps the bank choice on device.
// A queued transfer after a ticket failure must never write a peer bank.
__global__ void push_bank(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    if (failed(b)) return;
    for (uint64_t i = uint64_t(blockIdx.x) * threads + threadIdx.x;
         i < b.send_words(); i += uint64_t(gridDim.x) * threads)
        send_item(b, x, i);
}

__global__ void unpack_bank(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    if (failed(b)) return;
    const uint64_t incoming = b.allgather() ? b.send_count : b.slots[b.rank]->incoming;
    if (b.exchange() && x.received && !blockIdx.x && !threadIdx.x) *x.received = incoming;
    for (uint64_t i = uint64_t(blockIdx.x) * threads + threadIdx.x;
         i < b.transfer_size(incoming); i += uint64_t(gridDim.x) * threads)
        receive_item(b, x, i);
}

__global__ void scatter(const __grid_constant__ Batch b) {
    if (failed(b)) return;
    for (uint64_t i = uint64_t(blockIdx.x) * threads + threadIdx.x;
         i < b.elements(); i += uint64_t(gridDim.x) * threads)
        send_float(b, i);
}

__global__ void local_reduce(const __grid_constant__ Batch b) {
    if (failed(b)) return;
    for (uint64_t i = uint64_t(blockIdx.x) * threads + threadIdx.x;
         i < b.elements(); i += uint64_t(gridDim.x) * threads)
        sum_owned(b, i);
}

constexpr unsigned push_threads = 128;

// Each lane owns eight consecutive BF16 words. The stride is padded to
// 64 bytes, so the final store can zero-fill the last partial vector.
__global__ void push_bf16(const __grid_constant__ Batch b) {
    if (failed(b)) return;
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         v * 8 < b.elements(); v += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t pairs[4]{};
        bool valid = true;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const auto i = v * 8 + j;
            const float x = i < b.elements() ? b.values[i] : 0.f;
            const uint16_t word = bf16(x);
            valid &= finite(x) && finite(widen(word));
            pairs[j / 2] |= uint32_t(word) << (16 * (j % 2));
        }
        if (!valid) {
            fence_group(b);
            return;
        }
        const uint4 data = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
        for (uint32_t dst = 0; dst < b.count; ++dst)
            b.inbox<uint4>(dst, b.rank)[v] = data;
    }
}

// One warp per 32-word group. Padding lanes participate in the reduction
// but never read or write across row boundaries.
__global__ void encode_rows(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    constexpr unsigned mask = 0xffffffffu;
    const unsigned lane = threadIdx.x % 32;
    if (__any_sync(mask, lane == 0 && failed(b))) return;
    for (uint64_t k = uint64_t(blockIdx.x) * warps + threadIdx.x / 32;
         k < b.groups(); k += uint64_t(gridDim.x) * warps) {
        const auto col = k % b.groups_per_row() * 32 + lane;
        const auto i = k / b.groups_per_row() * b.op.columns + col;
        const float value = col < b.op.columns ? widen(static_cast<const uint16_t*>(x.send)[i]) : 0.f;
        if (__any_sync(mask, !finite(value))) {
            if (!lane) fence_group(b);
            return;
        }
        float peak = magnitude(value);
#pragma unroll
        for (int offset = 16; offset; offset /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(mask, peak, offset));
        if (!lane) b.peaks(b.rank)[k] = bf16(peak);
        if (col < b.op.columns) b.codes(b.rank)[i] = quantize(value, block_scale(peak));
    }
}

__global__ void decode_rows(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    if (failed(b)) return;
    for (uint64_t k = uint64_t(blockIdx.x) * warps + threadIdx.x / 32;
         k < b.groups(); k += uint64_t(gridDim.x) * warps) {
        const auto col = k % b.groups_per_row() * 32 + threadIdx.x % 32;
        if (col >= b.op.columns) continue;
        const auto i = k / b.groups_per_row() * b.op.columns + col;
        for (uint32_t src = 0; src < b.count; ++src) decode_group_item(b, x, k, i, src);
    }
}

// One warp per row block. Both halves stay in registers through the max
// reduction. A tail never borrows elements from the next row.
__global__ void pack_block64_int8(const __grid_constant__ Batch b) {
    constexpr unsigned mask = 0xffffffffu;
    const unsigned lane = threadIdx.x % 32;
    if (__any_sync(mask, lane == 0 && failed(b))) return;
    auto* packed = b.bank<Block64>(b.rank);
    for (uint64_t k = uint64_t(blockIdx.x) * warps + threadIdx.x / 32;
         k < b.blocks(); k += uint64_t(gridDim.x) * warps) {
        const auto row = k / b.blocks_per_row();
        const auto col = (k % b.blocks_per_row()) * 64 + lane;
        const uint64_t i = row * b.op.columns + col;
        const float x = col < b.op.columns ? b.values[i] : 0.0f;
        const float y = col + 32 < b.op.columns ? b.values[i + 32] : 0.0f;
        if (__any_sync(mask, !finite(x) || !finite(y))) {
            if (lane == 0) fence_group(b);
            return;
        }
        float peak = fmaxf(magnitude(x), magnitude(y));
#pragma unroll
        for (int offset = 16; offset; offset /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(mask, peak, offset));
        const float scale = block_scale(peak);
        const auto a = quantize(x, scale);
        const auto d = quantize(y, scale);
        if (lane == 0) packed[k].scale = scale;
        packed[k].codes[lane] = a;
        packed[k].codes[lane + 32] = d;
        if (b.path == Path::BlockInt8Push) {
            for (uint32_t dst = 0; dst < b.count; ++dst) {
                if (dst == b.rank) continue;
                auto& peer = b.inbox<Block64>(dst, b.rank)[k];
                if (!lane) peer.scale = scale;
                peer.codes[lane] = a;
                peer.codes[lane + 32] = d;
            }
        } else if (b.stage_data()) {
            auto& send = b.staging(b.rank)[k];
            if (lane == 0) send.scale = scale;
            send.codes[lane] = a;
            send.codes[lane + 32] = d;
        }
    }
}

__global__ void gather(const __grid_constant__ Batch b) {
    if (failed(b)) return;
    const uint64_t first = uint64_t(blockIdx.x) * threads + threadIdx.x;
    const uint64_t step = uint64_t(gridDim.x) * threads;
    if (b.path == Path::Bf16) {
        // Consume all four components of each aligned PCIe read. Ready
        // has already acquired the payload, which is immutable until Done.
        for (uint64_t i = first; 4 * i < b.elements(); i += step) {
            float sum[4]{};
            for (uint32_t src = 0; src < b.count; ++src) {
                const auto word = b.bank<uint64_t>(src)[i];
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float x = widen(static_cast<uint16_t>(word >> (16 * j)));
                    sum[j] = src ? sum[j] + x : x;
                }
            }
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if (4 * i + j >= b.elements()) break;
                if (finite(sum[j])) b.values[4 * i + j] = sum[j];
                else fence_group(b);
            }
        }
        return;
    }
    for (uint64_t i = first; i < b.elements(); i += step) finish_element(b, i);
}

uint32_t grid(uint64_t count, uint32_t per_cta, uint32_t sms) {
    return static_cast<uint32_t>(std::min((count + per_cta - 1) / per_cta, uint64_t(sms) * 4));
}

bool handoff(cudaStream_t from, cudaStream_t to, void* event) {
    auto ready = static_cast<cudaEvent_t>(event);
    return cudaEventRecord(ready, from) == cudaSuccess &&
           cudaStreamWaitEvent(to, ready, 0) == cudaSuccess;
}

// The acquire on each peer's ready happens before the stream handoff. CE
// reads fixed send addresses and writes only private receive scratch. Even
// on a device timeout, queued copies cannot publish values or touch a bank.
bool pull_peers(const Batch& b, const RankBuffers& local, cudaStream_t compute) {
    auto copy = static_cast<cudaStream_t>(local.copy_stream);
    if (!handoff(compute, copy, local.pack_done)) return false;
    // Stagger peer pulls in ring order so no two ranks pull from the same
    // source PCIe TX link simultaneously (3-way full ring = 60 GB/s aggregate).
    for (uint32_t step = 1; step < b.count; ++step) {
        const uint32_t src = (b.rank + step) % b.count;
        // UVA + peer access is verified by Transport::bind; cudaMemcpyAsync uses the
        // same hardware P2P CE DMA engine while also supporting CUDA graph capture.
        if (cudaMemcpyAsync(b.staging(src), b.payload(src, 2 + src),
                            b.staging_bytes(), cudaMemcpyDefault, copy) != cudaSuccess)
            return false;
    }
    return handoff(copy, compute, local.copy_done);
}

bool launched() { return cudaGetLastError() == cudaSuccess; }

bool launch_ring(const Batch& b, const RankBuffers& local, cudaStream_t compute, uint32_t sms) {
    const auto copy = static_cast<cudaStream_t>(local.copy_stream);
    const auto next = (b.rank + 1) % b.count;
    for (uint32_t step = 0; step < 2 * b.count - 1; ++step) {
        const auto size = ring_slice(b, step).size;
        if (size) {
            ring_work<<<grid(size, threads, sms), threads, 0, compute>>>(b, step);
            if (!launched()) return false;
        }
        if (step == 2 * (b.count - 1)) break;
        sync_ring<<<1, 1, 0, compute>>>(b, 2 * step + 1);
        if (!launched()) return false;
        // Even on abort queued DMA targets scratch only. Empty slices still
        // participate in both barriers. UVA copies allow stream capture.
        const auto bytes = ring_words(b, step) * sizeof(float);
        if (bytes && (!handoff(compute, copy, local.pack_done) ||
                      cudaMemcpyAsync(ring_in(b, next), ring_out(b, step), bytes,
                                      cudaMemcpyDefault, copy) != cudaSuccess ||
                      !handoff(copy, compute, local.copy_done))) return false;
        sync_ring<<<1, 1, 0, compute>>>(b, 2 * step + 2);
        if (!launched()) return false;
    }
    sync_phase<<<1, 1, 0, compute>>>(b, Phase::Done);
    return launched();
}
} // namespace

// Lazy kernel loading can synchronize the context while an earlier
// kernel is waiting for another rank. Resolve every entry before launch.
bool preload_kernels() {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, graph_push<true>) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, graph_push<false>) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, graph_ready) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, graph_receive<true>) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, graph_receive<false>) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, graph_done) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, sync_ring) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, ring_work) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, mirror_host_ticket) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, acquire_ticket) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, acquire_local_only) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, fused_bf16_direct) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, fused_bf16_scatter_ready) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, fused_bf16_gather_done) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, fused_allgather_direct) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, fused_staged_pack_ready_multi) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, fused_staged_gather_done) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, sync_phase) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, push_bank) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, unpack_bank) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, push_bf16) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, encode_rows) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, decode_rows) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, scatter) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, local_reduce) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, pack_block64_int8) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, gather) == cudaSuccess;
}

bool launch(const Batch& b, const Exchange& x, const RankBuffers& local, void* stream,
            uint32_t local_sms, uint32_t min_sms) {
    auto compute = static_cast<cudaStream_t>(stream);
    const auto shared_grid = grid(b.elements(), threads, min_sms);
    // The predicates must match on every rank, including when send/recv
    // only have the minimum API alignment. Use the stream-ordered protocol
    // for the whole captured operation or the generic barrier path below.
    const bool graph_vector = b.base_seq && b.count >= 2 && b.local_mailbox && !b.device_header &&
        ((b.path == Path::Bf16 && b.elements() > 5120 && !(b.elements() % 8)) ||
         ((b.path == Path::AllGatherStaged || b.path == Path::AllGather) && !(b.send_count % 2)));
    if (graph_vector) {
        acquire_local_only<<<1,1,0,compute>>>(b);
        if (!launched()) return false;
        const bool reduce = b.path == Path::Bf16;
        const unsigned blocks = grid(reduce ? b.elements()/8 : b.send_count/2, threads, local_sms);
        if (reduce) graph_push<true><<<blocks,threads,0,compute>>>(b,x);
        else graph_push<false><<<blocks,threads,0,compute>>>(b,x);
        if (!launched()) return false;
        graph_ready<<<1,1,0,compute>>>(b);
        if (!launched()) return false;
        if (reduce) graph_receive<true><<<blocks,threads,0,compute>>>(b,x);
        else graph_receive<false><<<blocks,threads,0,compute>>>(b,x);
        if (!launched()) return false;
        graph_done<<<1,1,0,compute>>>(b);
        return launched();
    }
    if (b.local_mailbox && !b.device_header && b.count >= 2 &&
        (b.path == Path::Bf16 || b.allgather() || b.path == Path::BlockInt8 ||
         b.path == Path::Bf16Staged ||
         b.path == Path::AllGatherInt8)) {
        // 1-kernel fused Bf16 direct for M=1 (<= 5120 elems), multi-CTA 4-way for M=2..5.
        if (b.path == Path::Bf16 && b.elements() <= 5120) {
            fused_bf16_direct<<<1, 512, 0, compute>>>(b);
            return launched();
        }
        if (b.path == Path::Bf16) {
            acquire_local_only<<<1, 1, 0, compute>>>(b);
            if (!launched()) return false;
            const auto pgrid = grid((b.elements() + 3) >> 2, threads, local_sms);
            fused_bf16_scatter_ready<<<pgrid, threads, 0, compute>>>(b);
            if (!launched()) return false;
            const auto ggrid = std::min(4u, grid((b.elements() + 7) >> 3, threads, min_sms));
            fused_bf16_gather_done<<<ggrid, threads, 0, compute>>>(b);
            return launched();
        }
        if (b.direct_gather() && b.send_count <= 4096) {
            fused_allgather_direct<<<1, 512, 0, compute>>>(b, x);
            return launched();
        }
        // Multi-CTA fused staged CE DMA paths (0 Offer barrier, 0 Done wait).
        if (uses_staging(b.count, b.path)) {
            acquire_local_only<<<1, 1, 0, compute>>>(b);
            if (!launched()) return false;
            const auto pgrid = b.path == Path::BlockInt8 ? grid(b.blocks(), warps, local_sms)
                             : b.path == Path::AllGatherInt8 ? grid(b.groups(), warps, local_sms)
                             : b.path == Path::AllGatherStaged ? grid(b.send_count, threads, local_sms)
                             : grid((b.elements() + 3) >> 2, threads, local_sms);
            fused_staged_pack_ready_multi<<<pgrid, threads, 0, compute>>>(b, x);
            if (!launched()) return false;
            if (!pull_peers(b, local, compute)) return false;
            const auto ggrid = b.path == Path::BlockInt8 ? grid(b.blocks(), warps, local_sms)
                             : b.path == Path::AllGatherInt8 ? grid(b.groups(), warps, local_sms)
                             : b.path == Path::AllGatherStaged ? grid(b.send_count, threads, local_sms)
                             : grid((b.elements() + 7) >> 3, threads, local_sms);
            fused_staged_gather_done<<<ggrid, threads, 0, compute>>>(b, x);
            return launched();
        }
    }
    acquire_ticket<<<1, 1, 0, compute>>>(b);
    if (!launched()) return false;
    if (b.path == Path::Bf16Push) {
        const auto blocks = std::min(local_sms, grid(b.elements(), push_threads * 8, local_sms));
        push_bf16<<<blocks, push_threads, 0, compute>>>(b);
    } else if (b.path == Path::AllGatherInt8) {
        encode_rows<<<grid(b.groups(), warps, local_sms), threads, 0, compute>>>(b, x);
    } else if (b.allgather()) {
        push_bank<<<grid(b.send_count, threads, local_sms), threads, 0, compute>>>(b, x);
    } else if (b.exchange()) {
        if (b.device_header && b.send_count) {
            push_bank<<<grid(b.send_words(), threads, local_sms), threads, 0, compute>>>(b, x);
        } else if (b.send_count) {
            auto copy = static_cast<cudaStream_t>(local.copy_stream);
            if (!handoff(compute, copy, local.pack_done)) return false;
            const auto blocks = grid(b.send_words(), threads, local_sms);
            push_bank<<<blocks, threads, 0, copy>>>(b, x);
            if (!launched() || !handoff(copy, compute, local.copy_done)) return false;
        }
    } else if (b.block_wire())
        pack_block64_int8<<<grid(b.blocks(), warps, local_sms), threads, 0, compute>>>(b);
    else
        scatter<<<shared_grid, threads, 0, compute>>>(b);
    if (!launched()) return false;
    sync_phase<<<1, 1, 0, compute>>>(b, Phase::Ready);
    if (!launched()) return false;
    if (b.path == Path::CeRing) return launch_ring(b, local, compute, local_sms);
    if (b.stage_data()) {
        if (!pull_peers(b, local, compute)) return false;
    } else if (b.path == Path::SplitFloat) {
        local_reduce<<<grid(b.elements(), threads, local_sms), threads, 0, compute>>>(b);
        if (!launched()) return false;
        sync_phase<<<1, 1, 0, compute>>>(b, Phase::Sums);
        if (!launched()) return false;
    }
    if (b.path == Path::AllGatherInt8) {
        decode_rows<<<grid(b.groups(), warps, local_sms), threads, 0, compute>>>(b, x);
    } else if (b.allgather()) {
        unpack_bank<<<grid(b.send_count, threads, local_sms), threads, 0, compute>>>(b, x);
    } else if (b.exchange()) {
        // Publish the count even when both lists are empty.
        const auto blocks = grid(b.transfer_size(b.recv_capacity), threads, local_sms);
        unpack_bank<<<std::max(1u, blocks), threads, 0, compute>>>(b, x);
    } else {
        // Bound direct peer reads for every multi-rank BF16 transfer.
        const bool direct = b.path == Path::Bf16;
        const bool pushed = b.path == Path::Bf16Push || b.path == Path::BlockInt8Push;
        const auto blocks = pushed ? std::min(local_sms, grid(b.elements(), threads, local_sms))
                          : direct ? std::min(4u, shared_grid) : shared_grid;
        gather<<<blocks, threads, 0, compute>>>(b);
    }
    if (!launched()) return false;
    sync_phase<<<1, 1, 0, compute>>>(b, Phase::Done);
    if (b.device_header) {
        if (!launched()) return false;
        mirror_host_ticket<<<1, 1, 0, compute>>>(b);
    }
    return launched();
}

} // namespace hdlab::comm::detail
#endif
