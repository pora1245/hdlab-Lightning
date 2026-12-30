#pragma once
#include "quant/fitq10/fitq10_route_queue.cuh"
#include "quant/fitq10/fitq10_moe_common.cuh"
#include "quant/fitq10/fitq10_stream_pair.cuh"
#include "quant/fitq10/fitq10_routed_stream.cuh"

#ifdef __CUDACC__
namespace hdlab::fitq10::routed {
using namespace sm80;

template<class Shape,bool Queued = false>
__device__ __forceinline__ Task gather_rows(const Route* routes,Queue* queue,unsigned slots,
                                            RhtRows& rows,bool gu,unsigned job) {
    const auto task = (Queued || queue) ? queue->tasks(slots)[job] :
                                          Task{routes[job].expert,job,1};
    rows.rows = task.count;
    rows.fanout = gu ? Shape::top_k : 1;
    if (Queued || queue) rows.slots = queue->indices()+task.first;
    else {
        const unsigned src = task.first/rows.fanout;
        rows.xq += src*rows.stride;
        rows.xsum += src;
        rows.xamax += src;
    }
    return task;
}

template<bool OtherOnly = false,class Compute>
__device__ __forceinline__ void dispatch_code(Code code,Compute compute) {
    switch (code) {
    case Code::t2: compute.template operator()<Code::t2>(); break;
    case Code::t2p5: compute.template operator()<Code::t2p5>(); break;
    case Code::t3: compute.template operator()<Code::t3>(); break;
    case Code::t3p5: compute.template operator()<Code::t3p5>(); break;
    case Code::t4:
        if constexpr (!OtherOnly) compute.template operator()<Code::t4>();
        break;
    case Code::t5:
        if constexpr (!OtherOnly) compute.template operator()<Code::t5>();
        break;
    case Code::t6: compute.template operator()<Code::t6>(); break;
    case Code::plain8: compute.template operator()<Code::plain8>(); break;
    default: return;
    }
}

// A half warp owns one output row. Each lane consumes a whole 16-column
// file tile, so the four trellis steps are shared by all tokens in the job.
template<unsigned T>
struct alignas(16) GemvStage {
    uint32_t tiles[16][stride_u32(64)];
    uint32_t x[T][64];
};

template<Code C,unsigned T>
__device__ __forceinline__ void fetch_gemv(GemvStage<T>& s,const fitq10::Sm80Weight& w,
                                         const int8_t* activation,unsigned k) {
    const unsigned tid = threadIdx.x, block = blockIdx.x/8;
    const unsigned kt = w.layout.k_tiles();
    // Four consecutive file lanes per K block, interleaved by packet.
    if (tid < 4*tile_words(C) && k+tid%16/4 < kt) {
        const unsigned lane = 4*(blockIdx.x%8)+tid%4;
        const auto off = w.layout.offset(block,k+tid%16/4,tid/16,lane);
        stream16(s.tiles[tid%16]+4*(tid/16),w.data+off);
    }
    if (activation && k+tid%16/4 < kt) {
        const auto* src = activation+k*64;
        auto* dst = s.x[tid/16]+4*(tid%16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<Code C,unsigned T>
__device__ __forceinline__ void dot_gemv(GemvStage<T> (&stage)[2],const fitq10::Sm80Weight& w,
                                        RhtRows rows,int (&sum)[T]) {
    const unsigned tid = threadIdx.x, lane = tid%16, kt = w.layout.k_tiles();
    // Resolve the indirect slot once per loader across all K stages.
    const int8_t* activation = nullptr;
    if (tid < 16*rows.rows)
        activation = rows.xq+rows.source(tid/16)*rows.stride+lane*16;
    fetch_gemv<C>(stage[0],w,activation,0);
    for (unsigned k = 0; k < kt; k += 4) {
        const unsigned bank = k/4%2;
        if (k+4 < kt) {
            fetch_gemv<C>(stage[1-bank],w,activation,k+4);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k+lane/4 < kt) {
            const auto& s = stage[bank];
            const auto* tile = reinterpret_cast<const uint8_t*>(s.tiles[lane]);
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const auto a = decode_step<C>(tile,4*(tid/16)+j);
#pragma unroll
                for (unsigned t = 0; t < T; ++t) {
                    if (t < rows.rows) {
                        // Mixed unsigned weights and signed activations.
                        asm("dp4a.u32.s32 %0, %1, %2, %0;"
                            : "+r"(sum[t]) : "r"(a), "r"(s.x[t][4*lane+j]));
                    }
                }
            }
        }
        __syncthreads();
    }
}

template<class Shape,unsigned T>
__global__ __launch_bounds__(256,3)
void grouped_gemv(const ExpertDesc* table,const Route* routes,Queue* queue,unsigned slots,
                  RhtRows rows,float* raw,bool gu) {
    const unsigned job = blockIdx.y;
    if (queue && job >= queue->size) return;
    const auto task = gather_rows<Shape>(routes,queue,slots,rows,gu,job);
    if (task.expert >= Shape::local_experts) return;
    const auto& expert = table[task.expert];
    const auto& w = gu ? expert.gate_up : expert.down;
    __shared__ GemvStage<T> stage[2];
    int sum[T]{};
    auto compute = [&]<Code C>() { dot_gemv<C>(stage,w,rows,sum); };
    dispatch_code(w.layout.code,compute);
    const unsigned r = blockIdx.x*16+threadIdx.x/16;
#pragma unroll
    for (unsigned t = 0; t < T; ++t) {
        if (t >= rows.rows) break;
        int dot = sum[t];
#pragma unroll
        for (unsigned d = 8; d; d /= 2) dot += __shfl_down_sync(0xffffffff,dot,d,16);
        if (!(threadIdx.x%16)) {
            const unsigned src = rows.source(t), slot = queue ? rows.target(t) : task.first;
            raw[slot*w.layout.rows+r] = epi_fitq_rne(dot,rows.xsum[src],rows.xamax[src],w,r);
        }
    }
}

// The inverse rotation can cross eight GEMV CTAs. Finish a whole 128-row
// chunk together, with the same increasing butterfly steps as smem_h_out.
template<class Shape,bool Gu>
__global__ void finish_gemv(const ExpertDesc* table,const Route* routes,float* raw,float* output) {
    const unsigned slot = blockIdx.y;
    constexpr unsigned width = Gu ? Shape::expert_width : Shape::hidden;
    if (routes[slot].expert >= Shape::local_experts) return;
    const auto& expert = table[routes[slot].expert];
    const auto& w = Gu ? expert.gate_up : expert.down;
    const unsigned col = blockIdx.x*M_CTA+threadIdx.x;
    __shared__ float y[M_CTA];
    float gate = 0;
#pragma unroll
    for (unsigned pass = 0; pass < (Gu ? 2u : 1u); ++pass) {
        const unsigned r = col+pass*width;
        float z = raw[slot*w.layout.rows+r];
        for (unsigned step = 1; step < w.rot_out; step *= 2) {
            float peer;
            if (step < 32) peer = __shfl_xor_sync(0xffffffff,z,step);
            else {
                y[threadIdx.x] = z;
                __syncthreads();
                peer = y[threadIdx.x^step];
                __syncthreads();
            }
            z = (r & step) ? __fsub_rn(peer,z) : __fadd_rn(z,peer);
        }
        if (w.rot_out > 1) z = fneg_if(z,w.data+w.out_offset(),r);
        if (Gu && !pass) gate = z;
        else output[slot*width+col] = Gu ? OptionalSwiGLU{w.clamp_limit}.combine(gate,z) : z;
    }
}

template<unsigned P>
__device__ __forceinline__ uint32_t rk_t6_step(uint32_t prev, uint32_t cur, uint32_t fine) {
    constexpr auto g = fitq10::geometry(Code::t6);
    constexpr uint32_t mask = 0x0f0f0f0fu;
    const uint32_t state = __funnelshift_lc(cur, prev, 8u * (P + 1u));
    const uint32_t a = state * fitq10::K_FITQ10_0(P);
    const uint32_t coarse = (a & mask) + ((a >> 4) & mask) + ((state * fitq10::K_FITQ10_1(P)) & mask);
    return coarse * g.sc + ((fine >> (4u * (P & 1u))) & mask) * g.delta;
}
template<unsigned P>
__device__ __forceinline__ uint32_t rk_t3p5_step(uint32_t state24, uint32_t fine_word) {
    constexpr uint32_t mask = 0x0f0f0f0fu;
    const uint32_t a = state24 * fitq10::K_FITQ10_0(P);
    const uint32_t coarse = (a & mask) + ((a >> 4) & mask);
    return coarse + ((fine_word >> (2u * P)) & 0x03030303u) * 4u;
}
template<unsigned P>
__device__ __forceinline__ uint32_t rk_t3_step(uint32_t state) {
    const uint32_t r = state * fitq10::K_T2(P);
    return r + (r & fitq10::syav_mask) * fitq10::syav_mul;
}

template<Code C>
__device__ __forceinline__ void rk_decode_frags(const uint32_t* bank, unsigned lane, unsigned j,
                                                Frag& lo, Frag& hi) {
    if constexpr (C == Code::t4 || C == Code::t5) {
        const auto pair = trellis_pair<C>(bank, lane, j);
        lo = pair.fragment(0);
        hi = pair.fragment(1);
    } else if constexpr (C == Code::t6) {
        const auto* tile = bank + lane * stride_u32(48u);
        const unsigned packet = j >> 1;
        const auto c = shared_packet(tile + 4u * packet);
        const uint32_t prev = (j & 1u) ? c.y : shared_packet(tile + 4u * ((packet + 3u) & 3u)).w;
        const uint32_t even = (j & 1u) ? c.z : c.x;
        const uint32_t odd = (j & 1u) ? c.w : c.y;
        const auto fine = shared_packet(tile + 16u + 4u * j);
        lo = {rk_t6_step<0>(prev, even, fine.x), rk_t6_step<0>(even, odd, fine.z),
              rk_t6_step<1>(prev, even, fine.x), rk_t6_step<1>(even, odd, fine.z)};
        hi = {rk_t6_step<2>(prev, even, fine.y), rk_t6_step<2>(even, odd, fine.w),
              rk_t6_step<3>(prev, even, fine.y), rk_t6_step<3>(even, odd, fine.w)};
    } else if constexpr (C == Code::t3p5) {
        const auto* tile = bank + lane * stride_u32(28u);
        const unsigned p = j >> 1;
        const uint32_t f0 = tile[12u + 2u * j], f1 = tile[13u + 2u * j];
        uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
        if (!(j & 1u)) {
            const uint32_t wp = tile[(3u * p + 11u) % 12u];
            const uint32_t w0 = tile[3u * p], w1 = tile[3u * p + 1u];
            d0 = rk_t3p5_step<0>(__funnelshift_lc(w0, wp, 6u) & 0xffffffu, f0);
            d1 = rk_t3p5_step<1>(__funnelshift_lc(w0, wp, 12u) & 0xffffffu, f0);
            d2 = rk_t3p5_step<2>(__funnelshift_lc(w0, wp, 18u) & 0xffffffu, f0);
            d3 = rk_t3p5_step<3>((w0 >> 8) & 0xffffffu, f0);
            d4 = rk_t3p5_step<0>((w0 >> 2) & 0xffffffu, f1);
            d5 = rk_t3p5_step<1>(__funnelshift_lc(w1, w0, 4u) & 0xffffffu, f1);
            d6 = rk_t3p5_step<2>(__funnelshift_lc(w1, w0, 10u) & 0xffffffu, f1);
            d7 = rk_t3p5_step<3>(__funnelshift_lc(w1, w0, 16u) & 0xffffffu, f1);
        } else {
            const uint32_t wp = tile[3u * p];
            const uint32_t w0 = tile[3u * p + 1u], w1 = tile[3u * p + 2u];
            d0 = rk_t3p5_step<0>(__funnelshift_lc(w0, wp, 22u) & 0xffffffu, f0);
            d1 = rk_t3p5_step<1>((w0 >> 4) & 0xffffffu, f0);
            d2 = rk_t3p5_step<2>(__funnelshift_lc(w1, w0, 2u) & 0xffffffu, f0);
            d3 = rk_t3p5_step<3>(__funnelshift_lc(w1, w0, 8u) & 0xffffffu, f0);
            d4 = rk_t3p5_step<0>(__funnelshift_lc(w1, w0, 14u) & 0xffffffu, f1);
            d5 = rk_t3p5_step<1>(__funnelshift_lc(w1, w0, 20u) & 0xffffffu, f1);
            d6 = rk_t3p5_step<2>(__funnelshift_lc(w1, w0, 26u) & 0xffffffu, f1);
            d7 = rk_t3p5_step<3>(w1 & 0xffffffu, f1);
        }
        lo = {d0, d4, d1, d5};
        hi = {d2, d6, d3, d7};
    } else if constexpr (C == Code::t3) {
        const auto* tile = bank + lane * stride_u32(24u);
        t3_pair(tile, j).fragments(lo, hi);
    } else if constexpr (C == Code::plain8) {
        const auto* pair = reinterpret_cast<const uint4*>(bank + lane * stride_u32(64u)) + 2u * j;
        const uint4 even = pair[0], odd = pair[1];
        lo = {even.x, odd.x, even.y, odd.y};
        hi = {even.z, odd.z, even.w, odd.w};
    } else {
        const auto* tile = reinterpret_cast<const uint8_t*>(bank + lane * stride_u32(fitq10::tile_words(C)));
        lo = u8_fragment<C, false>(tile, j, 0u);
        hi = u8_fragment<C, false>(tile, j, 1u);
    }
}

// Fits strictly inside sizeof(Stage<T>) so callers and occupancy checks remain unchanged.
// Uses 3-stage cp.async for t4/t5 inside T<=16 (including Code::invalid t4/t5 fast path at c=32)
// and double-buffered z[2] with warp-register FWHT-128 (cuts epilogue barriers 9x).
template<unsigned T>
struct alignas(16) RoutedFastStage {
    uint32_t src[T];
    uint32_t target[T];
    int32_t xsum[T];
    float xamax[T];
    float h[T][M_CTA];
    union {
        struct {
            uint32_t weights[2][32u * stride_u32(64u)];
            uint32_t x[2][T][16];
        } p2;
        struct {
            uint32_t weights[3][32u * stride_u32(40u)];
            uint32_t x[3][T][16];
        } p3;
        float z[2][8][132];
    } u;
};
static_assert(sizeof(RoutedFastStage<8>) <= sizeof(Stage<8>));
static_assert(sizeof(RoutedFastStage<16>) <= sizeof(Stage<16>));
static_assert(sizeof(RoutedFastStage<32>) <= sizeof(Stage<32>));

__device__ __forceinline__ void rk_stream16(void* dst, const void* src) {
    const uint32_t addr = __cvta_generic_to_shared(dst);
    // CUDA 13.1 ptxas can encode an invalid LDGSTS descriptor on sm_120.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(addr), "l"(src) : "memory");
#else
    asm volatile("{\n\t.reg .b64 policy;\n\t"
                 "createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n\t"
                 "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, policy;\n}"
                 :: "r"(addr), "l"(src) : "memory");
#endif
}

template<Code C, unsigned T>
__device__ __forceinline__ void rk_accumulate(RoutedFastStage<T>& s, const uint8_t* w_base,
                                              unsigned end, unsigned lanes, const int8_t* x_src,
                                              unsigned n_rows, Acc (&d)[T / 8u][Stage<T>::groups]) {
    constexpr unsigned Threads = Stage<T>::threads;
    constexpr unsigned J = Stage<T>::groups;
    constexpr unsigned W = fitq10::tile_words(C), Stride = stride_u32(W);
    constexpr unsigned TotalPkts = 32u * W / 4u;
    constexpr bool Use3 = (T <= 16u) && (C == Code::t4 || C == Code::t5);
    constexpr unsigned Stages = Use3 ? 3u : 2u;
    static_assert(Threads >= 4u * T);
    if constexpr (C == Code::t4)
        static_assert(sizeof(s.u.p3.weights[0]) >= 32u * 32u * sizeof(uint32_t) &&
                      sizeof(s.u.p2.weights[0]) >= 32u * 32u * sizeof(uint32_t));
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned x_row = tid >> 2, x_col4 = (tid & 3u) * 4u;

    auto w_bank = [&](unsigned st) -> uint32_t* {
        if constexpr (Use3) return s.u.p3.weights[st];
        else return s.u.p2.weights[st];
    };
    auto x_bank = [&](unsigned st, unsigned r) -> uint32_t* {
        if constexpr (Use3) return s.u.p3.x[st][r];
        else return s.u.p2.x[st][r];
    };

    // Pre-zero inactive rows and lanes once across all stages.
    if (tid < 4u * T && !x_src) {
#pragma unroll
        for (unsigned st = 0; st < Stages; ++st)
            *reinterpret_cast<uint4*>(x_bank(st, x_row) + x_col4) = make_uint4(0, 0, 0, 0);
    }
    if (lane >= lanes) {
#pragma unroll
        for (unsigned st = 0; st < Stages; ++st) {
#pragma unroll
            for (unsigned i = tid; i < TotalPkts; i += Threads) {
                const unsigned pkt = i >> 5;
                auto* dst = w_bank(st) + (C == Code::t4 ? t4_offset(lane, pkt) : lane * Stride + pkt * 4u);
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    }

    const uint64_t k_w_bytes = uint64_t(lanes) * (W * 4u);
    auto load_stage = [&](unsigned st, unsigned k) {
        const auto* w_src = w_base + uint64_t(k) * k_w_bytes;
        if (lane < lanes) {
            constexpr unsigned FullIters = TotalPkts / Threads;
            constexpr unsigned Rem = TotalPkts % Threads;
            if constexpr (FullIters > 0u) {
#pragma unroll
                for (unsigned it = 0; it < FullIters; ++it) {
                    const unsigned idx = it * Threads + tid;
                    const unsigned pkt = idx >> 5;
                    auto* dst = w_bank(st) + (C == Code::t4 ? t4_offset(lane, pkt) : lane * Stride + pkt * 4u);
                    rk_stream16(dst, w_src + (pkt * lanes + lane) * 16u);
                }
            }
            if constexpr (Rem > 0u) {
                if (tid < Rem) {
                    const unsigned idx = FullIters * Threads + tid;
                    const unsigned pkt = idx >> 5;
                    auto* dst = w_bank(st) + (C == Code::t4 ? t4_offset(lane, pkt) : lane * Stride + pkt * 4u);
                    rk_stream16(dst, w_src + (pkt * lanes + lane) * 16u);
                }
            }
        }
        if (x_src) {
            auto* b = x_bank(st, x_row) + x_col4;
            const auto* src = x_src + uint64_t(k) * 64u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(uint32_t(__cvta_generic_to_shared(b))), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (!end) return;
    load_stage(0u, 0u);
    if constexpr (Use3) {
        if (1u < end) load_stage(1u, 1u);
    }

    unsigned cur_st = 0u, next_st = Use3 ? 2u : 1u;
    for (unsigned k = 0; k < end; ++k) {
        if constexpr (Use3) {
            if (k + 1u < end) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 2u < end) load_stage(next_st, k + 2u);
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 1u < end) load_stage(next_st, k + 1u);
        }

        const auto* bank = w_bank(cur_st);
        const auto* x_base = reinterpret_cast<const uint4*>(x_bank(cur_st, g)) + t;
#pragma unroll
        for (unsigned a = 0; a < J; ++a) {
            const unsigned j = J * warp + a;
            Frag lo, hi;
            rk_decode_frags<C>(bank, lane, j, lo, hi);
#pragma unroll
            for (unsigned v = 0; v < T / 8u; ++v) {
                if (v && 8u * v >= n_rows) break;
                const uint4 b = x_base[32u * v];
                mma_u8s8(d[v][a], lo, b.x, b.y);
                mma_u8s8(d[v][a], hi, b.z, b.w);
            }
        }
        if constexpr (Use3) {
            cur_st = (cur_st == 2u) ? 0u : cur_st + 1u;
            next_st = (next_st == 2u) ? 0u : next_st + 1u;
        } else {
            cur_st ^= 1u;
            next_st ^= 1u;
        }
    }
    __syncthreads();
}

struct alignas(8) RsGate4 {
    __nv_bfloat162 xy, zw;
};

template<unsigned T, bool Gu, bool Compact = false>
struct alignas(16) RoutedStreamSmem;

template<unsigned T, bool Compact>
struct alignas(16) RoutedStreamSmem<T, false, Compact> {
    uint32_t src[T];
    uint32_t target[T];
    int32_t xsum[T];
    float xamax[T];
    uint32_t expert;
    uint32_t n_rows;
    alignas(16) float z[8][132];
};

template<unsigned T, bool Compact>
struct alignas(16) RoutedStreamSmem<T, true, Compact> {
    uint32_t src[T];
    uint32_t target[T];
    int32_t xsum[T];
    float xamax[T];
    uint32_t expert;
    uint32_t n_rows;
    // Use the alignment gap before h to keep partial addresses out of
    // registers while the mixed-codec K loop is live.
    unsigned first, job;
    alignas(16) std::conditional_t<Compact, RsGate4, float4> h[T][M_CTA/4];
    alignas(16) float z[8][132];
};

static_assert(sizeof(RoutedStreamSmem<16,true,true>) == 8592);
static_assert(sizeof(RoutedStreamSmem<16,true>) == 12688);

#if HDLAB_FAST_FMAD
template<class Shape,unsigned T, Code Fixed, bool Gu, bool Decode, bool Adaptive, bool Queued, bool FastRs, bool FastSwiglu>
#else
template<class Shape,unsigned T, Code Fixed, bool Gu, bool Decode, bool Adaptive, bool Queued, bool FastRs>
#endif
__device__ __forceinline__ void rs_job(const ExpertDesc*, const Route*, Queue*,
                                       unsigned, RhtRows, MatrixView, unsigned, unsigned = 1, bool = false, bool = false);

template<class Shape,unsigned T, Code Fixed, bool Bucketed>
constexpr bool stream_tail = Bucketed && T == 16 && Shape::expert_width % M_CTA == 0 && Shape::hidden % M_CTA == 0;

#if HDLAB_FAST_FMAD
template<class Shape,unsigned T,Code Fixed,bool Bucketed = false,bool TailGu = Bucketed,bool FastRs = false, bool FastSwiglu = false>
#else
template<class Shape,unsigned T,Code Fixed,bool Bucketed = false,bool TailGu = Bucketed,bool FastRs = false>
#endif
__global__ __launch_bounds__((stream_tail<Shape,T,Fixed,Bucketed> ? 256 : Stage<T>::threads),
                            hdlab::sm90_relax_blocks(stream_tail<Shape,T,Fixed,Bucketed> ? 4 : 512/Stage<T>::threads, 2))
void routed_kernel(const ExpertDesc* table,const Route* routes,Queue* queue,
                   unsigned slots,RhtRows rows,MatrixView output,bool gu
#if HDLAB_FAST_FMAD
                   ,bool enable_tail_fast = false
#endif
                   ) {
    if constexpr (stream_tail<Shape,T,Fixed,Bucketed>) {
        // Specializing the projection avoids keeping both epilogues live.
        constexpr bool Gu = TailGu;
        const unsigned count = queue->count[0];
#if HDLAB_FAST_FMAD
        // Each expert contributes at most one short final job. Cover the
        // entire mixed GU list so no loop state survives the paired K loop.
        if constexpr (FastRs && Gu && Fixed == Code::invalid) {
            if (blockIdx.y < count) {
                const unsigned job = queue->list(slots,0)[blockIdx.y];
                rs_job<Shape,T,Fixed,Gu,false,false,true,FastRs,FastSwiglu>(table,routes,queue,slots,rows,output,job,1,
                    enable_tail_fast,enable_tail_fast);
            }
        } else
#endif
        {
            for (unsigned i = blockIdx.y; i < count; i += gridDim.y) {
                const unsigned job = queue->list(slots,0)[i];
#if HDLAB_FAST_FMAD
                rs_job<Shape,T,Fixed,Gu,false,false,true,FastRs,FastSwiglu>(table,routes,queue,slots,rows,output,job
#else
                rs_job<Shape,T,Fixed,Gu,false,false,true,FastRs>(table,routes,queue,slots,rows,output,job
#endif
#if HDLAB_FAST_FMAD
                    ,1,FastRs && enable_tail_fast,FastRs && enable_tail_fast
#endif
                    );
                if (i + gridDim.y < count) __syncthreads();
            }
        }
        return;
    }
    constexpr bool OtherOnly = Bucketed && Fixed == Code::invalid;
    constexpr unsigned Threads = Stage<T>::threads;
    constexpr unsigned J = Stage<T>::groups;
    constexpr unsigned nwarps = Threads / 32u;
    unsigned job = blockIdx.y;
    if constexpr (Bucketed) {
        constexpr auto population = T == 32 ? Population::large : Population::small;
        const unsigned b = bucket(Fixed,gu,population);
        if (job >= queue->count[b]) return;
        job = queue->list(slots,b)[job];
    } else if (queue && job >= queue->size) return;
    const auto task = gather_rows<Shape,Bucketed>(routes,queue,slots,rows,gu,job);
    const unsigned n_rows = rows.rows;
    if (!n_rows) return;
    if (task.expert >= Shape::local_experts) return;
    const auto& expert = table[task.expert];
    const auto& w = gu ? expert.gate_up : expert.down;
    extern __shared__ __align__(16) unsigned char storage[];
    auto& stage = *reinterpret_cast<RoutedFastStage<T>*>(storage);

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2;
    // Cache per-row metadata once in SMEM (kills runtime /fanout divisions and 16x global loads).
    if (tid < n_rows) {
        const unsigned src = rows.source(tid);
        const unsigned tgt = (Bucketed || queue) ? rows.target(tid) : job;
        stage.src[tid] = src;
        stage.target[tid] = tgt;
        stage.xsum[tid] = rows.xsum[src];
        stage.xamax[tid] = rows.xamax[src];
    }
    __syncthreads();

    const unsigned x_row = tid >> 2;
    const int8_t* x_src = (tid < 4u * T && x_row < n_rows)
        ? rows.xq + uint64_t(stage.src[x_row]) * rows.stride + (tid & 3u) * 16u
        : nullptr;

    const Code runtime_code = Fixed != Code::invalid ? Fixed : w.layout.code;
    const unsigned w_words = Fixed != Code::invalid ? fitq10::tile_words(Fixed) : fitq10::tile_words(runtime_code);
    const unsigned k_tiles = w.layout.k_tiles();
    const uint8_t* w_data = w.data;

    unsigned rounds = gu ? 2u : 1u;
    if constexpr (!Bucketed) {
        const fitq10::Segment seg{w,output,gu};
        rounds = passes(seg,blockIdx.x);
    }
    const unsigned col0 = out_col(lane, 0u), col1 = out_col(lane, 1u);
    const unsigned sign_shift = (lane & 1u) << 2;

    for (unsigned pass = 0; pass < rounds; ++pass) {
        Slice part;
        unsigned tile;
        if constexpr (Bucketed) {
            tile = blockIdx.x + pass * (Shape::expert_width / M_CTA);
            const unsigned base = blockIdx.x * M_CTA + pass * Shape::expert_width;
            part = {base, base, M_CTA};
        } else {
            const fitq10::Segment seg{w,output,gu};
            part = slice(seg,blockIdx.x,pass);
            tile = part.base / M_CTA;
        }
        const unsigned lanes = w.layout.lanes(tile);
        const uint8_t* w_base = w_data + uint64_t(tile) * 32ull * k_tiles * w_words * 4ull;

        // Keep the slice descriptor out of the unrolled dequantization loop.
        __shared__ unsigned saved_base;
        if constexpr (T == 8) {
            if (!tid) saved_base = part.base;
            __syncthreads();
        }
        Acc d[T / 8u][J]{};
        if constexpr (Fixed != Code::invalid) {
            rk_accumulate<Fixed, T>(stage, w_base, k_tiles, lanes, x_src, n_rows, d);
        } else {
            auto compute = [&]<Code C>() {
                rk_accumulate<C, T>(stage, w_base, k_tiles, lanes, x_src, n_rows, d);
            };
            dispatch_code<OtherOnly>(runtime_code, compute);
        }

        if constexpr (T == 8) part.base = saved_base;
        // Hoist FP16 row scales and output sign bits across all slices of this pass.
        const unsigned w_rows = w.layout.rows;
        const unsigned rot_out = w.rot_out;
        const float w_g = w.g;
        const float centre = Fixed != Code::invalid
            ? (Fixed == Code::plain8 ? 128.f : fitq10::geometry(Fixed).centre)
            : (runtime_code == Code::plain8 ? 128.f : fitq10::geometry(runtime_code).centre);
        const uint64_t scale_base = uint64_t(w_rows) * k_tiles * w_words;
        const uint64_t out_sign_off = rot_out > 1u ? w.out_offset() : 0ull;
        float s0[J], s1[J];
#pragma unroll
        for (unsigned a = 0; a < J; ++a) {
            const unsigned j = J * warp + a;
            const unsigned r_lo = part.base + mrow(j, g, 0u);
            const unsigned r_hi = part.base + mrow(j, g, 1u);
            s0[a] = (Bucketed || part.contains(r_lo)) ? quant::from_fp16(quant::load16(w_data + scale_base + 2ull * r_lo)) : 0.f;
            s1[a] = (Bucketed || part.contains(r_hi)) ? quant::from_fp16(quant::load16(w_data + scale_base + 2ull * r_hi)) : 0.f;
        }
        const unsigned r_out0 = part.base + (lane << 2);
        const uint8_t sbyte = (rot_out > 1u && r_out0 < w_rows) ? w_data[out_sign_off + (part.base >> 3) + (lane >> 1)] : 0u;
        const unsigned sbits = (sbyte >> sign_shift) & 0xfu;

#pragma unroll
        for (unsigned v = 0; v < T / 8u; ++v) {
            const unsigned row_base = 8u * v;
            if (row_base >= n_rows) break;
            float* z_buf = &stage.u.z[v & 1u][0][0];
            const unsigned r0 = row_base + col0, r1 = row_base + col1;
            const bool act0 = r0 < n_rows, act1 = r1 < n_rows;
            const float csum0 = act0 ? __fmul_rn(centre, __int2float_rn(stage.xsum[r0])) : 0.f;
            const float gx0 = act0 ? __fmul_rn(stage.xamax[r0], w_g) : 0.f;
            const float csum1 = act1 ? __fmul_rn(centre, __int2float_rn(stage.xsum[r1])) : 0.f;
            const float gx1 = act1 ? __fmul_rn(stage.xamax[r1], w_g) : 0.f;
#pragma unroll
            for (unsigned a = 0; a < J; ++a) {
                const unsigned j = J * warp + a;
                const unsigned local0 = mrow(j, g, 0u), local1 = mrow(j, g, 1u);
                const bool in0 = Bucketed || part.contains(part.base + local0);
                const bool in1 = Bucketed || part.contains(part.base + local1);
                const Acc acc_v = d[v][a];
                z_buf[col0 * 132u + local0] = (act0 && in0) ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.x), csum0), __fmul_rn(gx0, s0[a])) : 0.f;
                z_buf[col1 * 132u + local0] = (act1 && in0) ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.y), csum1), __fmul_rn(gx1, s0[a])) : 0.f;
                z_buf[col0 * 132u + local1] = (act0 && in1) ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.z), csum0), __fmul_rn(gx0, s1[a])) : 0.f;
                z_buf[col1 * 132u + local1] = (act1 && in1) ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.w), csum1), __fmul_rn(gx1, s1[a])) : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (unsigned row = warp; row < 8u; row += nwarps) {
                const unsigned t_idx = row_base + row;
                if (t_idx < n_rows) {
                    float4 val = rht_warp128(reinterpret_cast<const float4*>(z_buf + row * 132u)[lane], lane, rot_out);
                    if (Bucketed || part.contains(r_out0)) {
                        if (rot_out > 1u) {
                            val.x = __uint_as_float(__float_as_uint(val.x) ^ ((sbits & 1u) << 31));
                            val.y = __uint_as_float(__float_as_uint(val.y) ^ (((sbits >> 1) & 1u) << 31));
                            val.z = __uint_as_float(__float_as_uint(val.z) ^ (((sbits >> 2) & 1u) << 31));
                            val.w = __uint_as_float(__float_as_uint(val.w) ^ (((sbits >> 3) & 1u) << 31));
                        }
                        if (gu) {
                            auto* h4 = reinterpret_cast<float4*>(stage.h[t_idx] + (r_out0 - part.first));
                            if (!pass) {
                                *h4 = val;
                            } else {
                                const float4 gv = *h4;
                                val = {OptionalSwiGLU{w.clamp_limit}.combine(gv.x, val.x),
                                       OptionalSwiGLU{w.clamp_limit}.combine(gv.y, val.y),
                                       OptionalSwiGLU{w.clamp_limit}.combine(gv.z, val.z),
                                       OptionalSwiGLU{w.clamp_limit}.combine(gv.w, val.w)};
                            }
                        }
                        if (!gu || pass) {
                            uint64_t offset;
                            if constexpr (Bucketed) {
                                offset = uint64_t(stage.target[t_idx]) * (gu ? Shape::expert_width : Shape::hidden) +
                                         blockIdx.x * M_CTA + (lane << 2);
                            } else {
                                offset = uint64_t(stage.target[t_idx]) * output.columns +
                                         r_out0 - (pass ? output.columns : 0u);
                            }
#if HDLAB_FAST_FMAD
                            if (gu && output.dtype == Dtype::Bf16)
                                __stcs(reinterpret_cast<uint2*>(output.data) + (offset >> 2), fitq10::prefill::pack_down(val));
                            else
#endif
                                reinterpret_cast<float4*>(output.data)[offset >> 2] = val;
                        }
                    }
                }
            }
        }
        // Ensure all z[] reads finish before next pass reuses unioned pipe.
        if (pass + 1u < rounds) __syncthreads();
    }
}

// ============================================================================
// Wave 28J: Zero-SMEM-K-Loop HBM-Streaming IMMA.16832 Routed MoE Kernels
// ============================================================================
// Eliminates weight/activation SMEM staging, cp.async, and all K-loop barriers
// in Fast aligned routed MoE. Each of eight warps owns 16 output channels.
// Single-use fine packets bypass L1. Coarse words shared by neighboring
// warps retain L1 allocation, with early L2 eviction for both streams.
__device__ __forceinline__ uint32_t rs_fine_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}
__device__ __forceinline__ uint2 rs_fine_v2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}
__device__ __forceinline__ uint4 rs_fine_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}

// Coarse packets share L1 sectors across warps. Activations below
// deliberately use the default L2 policy across output chunks.
__device__ __forceinline__ uint4 rs_coarse_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}
__device__ __forceinline__ uint4 rs_ld_nc_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 rs_ld_nc_v2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}
__device__ __forceinline__ uint32_t rs_ld_nc_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}

template<Code C>
struct RoutedPack;

template<> struct RoutedPack<Code::t4>     { uint32_t prev, even, odd, f0, f1; };
template<> struct RoutedPack<Code::t5>     { uint32_t prev, even, odd, f0, f1, f2; };
template<> struct RoutedPack<Code::t3p5>   { uint32_t wp, w0, w1, f0, f1; };
template<> struct RoutedPack<Code::t6>     { uint32_t prev, even, odd; uint4 fine; };
template<> struct RoutedPack<Code::t3>     { uint32_t wp, w0, w1, w2; };
template<> struct RoutedPack<Code::plain8> { uint4 even, odd; };
template<> struct RoutedPack<Code::t2>     { uint32_t prev, even, odd; };
template<> struct RoutedPack<Code::t2p5>   { uint32_t wp, w0, w1, w2; };

__device__ __forceinline__ unsigned rs_word_off(unsigned idx) {
    return ((idx >> 2) << 9) + ((idx & 3u) << 2);
}

template<Code C>
__device__ __forceinline__ void rs_decode_pack(const RoutedPack<C>& wp, unsigned wn,
                                               Frag& lo, Frag& hi) {
    if constexpr (C == Code::t4) {
        const TrellisPair<Code::t4> pair{wp.prev, wp.even, wp.odd, wp.f0, wp.f1, 0u};
        lo = pair.fragment(0);
        hi = pair.fragment(1);
    } else if constexpr (C == Code::t5) {
        const TrellisPair<Code::t5> pair{wp.prev, wp.even, wp.odd, wp.f0, wp.f1, wp.f2};
        lo = pair.fragment(0);
        hi = pair.fragment(1);
    } else if constexpr (C == Code::t6) {
        lo = {rk_t6_step<0>(wp.prev, wp.even, wp.fine.x), rk_t6_step<0>(wp.even, wp.odd, wp.fine.z),
              rk_t6_step<1>(wp.prev, wp.even, wp.fine.x), rk_t6_step<1>(wp.even, wp.odd, wp.fine.z)};
        hi = {rk_t6_step<2>(wp.prev, wp.even, wp.fine.y), rk_t6_step<2>(wp.even, wp.odd, wp.fine.w),
              rk_t6_step<3>(wp.prev, wp.even, wp.fine.y), rk_t6_step<3>(wp.even, wp.odd, wp.fine.w)};
    } else if constexpr (C == Code::t3p5) {
        uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
        if (!(wn & 1u)) {
            d0 = rk_t3p5_step<0>(__funnelshift_lc(wp.w0, wp.wp, 6u) & 0xffffffu, wp.f0);
            d1 = rk_t3p5_step<1>(__funnelshift_lc(wp.w0, wp.wp, 12u) & 0xffffffu, wp.f0);
            d2 = rk_t3p5_step<2>(__funnelshift_lc(wp.w0, wp.wp, 18u) & 0xffffffu, wp.f0);
            d3 = rk_t3p5_step<3>((wp.w0 >> 8) & 0xffffffu, wp.f0);
            d4 = rk_t3p5_step<0>((wp.w0 >> 2) & 0xffffffu, wp.f1);
            d5 = rk_t3p5_step<1>(__funnelshift_lc(wp.w1, wp.w0, 4u) & 0xffffffu, wp.f1);
            d6 = rk_t3p5_step<2>(__funnelshift_lc(wp.w1, wp.w0, 10u) & 0xffffffu, wp.f1);
            d7 = rk_t3p5_step<3>(__funnelshift_lc(wp.w1, wp.w0, 16u) & 0xffffffu, wp.f1);
        } else {
            d0 = rk_t3p5_step<0>(__funnelshift_lc(wp.w0, wp.wp, 22u) & 0xffffffu, wp.f0);
            d1 = rk_t3p5_step<1>((wp.w0 >> 4) & 0xffffffu, wp.f0);
            d2 = rk_t3p5_step<2>(__funnelshift_lc(wp.w1, wp.w0, 2u) & 0xffffffu, wp.f0);
            d3 = rk_t3p5_step<3>(__funnelshift_lc(wp.w1, wp.w0, 8u) & 0xffffffu, wp.f0);
            d4 = rk_t3p5_step<0>(__funnelshift_lc(wp.w1, wp.w0, 14u) & 0xffffffu, wp.f1);
            d5 = rk_t3p5_step<1>(__funnelshift_lc(wp.w1, wp.w0, 20u) & 0xffffffu, wp.f1);
            d6 = rk_t3p5_step<2>(__funnelshift_lc(wp.w1, wp.w0, 26u) & 0xffffffu, wp.f1);
            d7 = rk_t3p5_step<3>(wp.w1 & 0xffffffu, wp.f1);
        }
        lo = {d0, d4, d1, d5};
        hi = {d2, d6, d3, d7};
    } else if constexpr (C == Code::t3) {
        T3Pair{wp.wp, wp.w0, wp.w1, wp.w2}.fragments(lo, hi);
    } else if constexpr (C == Code::plain8) {
        lo = {wp.even.x, wp.odd.x, wp.even.y, wp.odd.y};
        hi = {wp.even.z, wp.odd.z, wp.even.w, wp.odd.w};
    } else if constexpr (C == Code::t2) {
        lo = {rk_t3_step<0>(__funnelshift_lc(wp.even, wp.prev, 8u)),
              rk_t3_step<0>(__funnelshift_lc(wp.odd, wp.even, 8u)),
              rk_t3_step<1>(__funnelshift_lc(wp.even, wp.prev, 16u)),
              rk_t3_step<1>(__funnelshift_lc(wp.odd, wp.even, 16u))};
        hi = {rk_t3_step<2>(__funnelshift_lc(wp.even, wp.prev, 24u)),
              rk_t3_step<2>(__funnelshift_lc(wp.odd, wp.even, 24u)),
              rk_t3_step<3>(wp.even),
              rk_t3_step<3>(wp.odd)};
    } else {
        static_assert(C == Code::t2p5);
        uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
        if (!(wn & 1u)) {
            d0 = rk_t3_step<0>(__funnelshift_lc(wp.w0, wp.wp, 10u));
            d1 = rk_t3_step<1>(__funnelshift_lc(wp.w0, wp.wp, 20u));
            d2 = rk_t3_step<2>(__funnelshift_lc(wp.w0, wp.wp, 30u));
            d3 = rk_t3_step<3>(__funnelshift_lc(wp.w1, wp.w0, 8u));
            d4 = rk_t3_step<0>(__funnelshift_lc(wp.w1, wp.w0, 18u));
            d5 = rk_t3_step<1>(__funnelshift_lc(wp.w1, wp.w0, 28u));
            d6 = rk_t3_step<2>(__funnelshift_lc(wp.w2, wp.w1, 6u));
            d7 = rk_t3_step<3>(__funnelshift_lc(wp.w2, wp.w1, 16u));
        } else {
            d0 = rk_t3_step<0>(__funnelshift_lc(wp.w0, wp.wp, 26u));
            d1 = rk_t3_step<1>(__funnelshift_lc(wp.w1, wp.w0, 4u));
            d2 = rk_t3_step<2>(__funnelshift_lc(wp.w1, wp.w0, 14u));
            d3 = rk_t3_step<3>(__funnelshift_lc(wp.w1, wp.w0, 24u));
            d4 = rk_t3_step<0>(__funnelshift_lc(wp.w2, wp.w1, 2u));
            d5 = rk_t3_step<1>(__funnelshift_lc(wp.w2, wp.w1, 12u));
            d6 = rk_t3_step<2>(__funnelshift_lc(wp.w2, wp.w1, 22u));
            d7 = rk_t3_step<3>(wp.w2);
        }
        lo = {d0, d4, d1, d5};
        hi = {d2, d6, d3, d7};
    }
}

template<class Shape,Code C, unsigned T, bool Direct = false, bool Full = false>
__device__ __forceinline__ void rs_accumulate(const uint8_t* w_base, unsigned total,
                                              const uint8_t* x0,
                                              const int32_t* dx, unsigned count,
                                              unsigned wn, unsigned lane,
                                              Acc* d, bool pipe_t5 = false, bool pair_gu = false, bool pipe_down = false) {
    constexpr unsigned W = fitq10::tile_words(C);
    constexpr unsigned TileBytes = 32u * W * 4u;
    constexpr unsigned Slices = T / 8u;

    // Prevent LICM from hoisting per-codec offsets across the outer gate/up pass loop
    // (keeps each codec branch lifetime disjoint under Code::invalid; 0 SASS instructions).
    asm("" : "+r"(wn));
    const unsigned pkt_c = wn >> 1;
    const bool odd_j = (wn & 1u) != 0u;
    const uint8_t* w_load = w_base + lane * 16u;
    if constexpr (C == Code::plain8) w_load += (2u * wn) * 512u;
    else if constexpr (C == Code::t4 || C == Code::t5 || C == Code::t6) w_load += pkt_c * 512u;

    // Warp-uniform byte offsets precomputed once outside the K-loop (0 inner IMADs).
    int32_t d_prev = 0;
    unsigned o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    if constexpr (C == Code::t4 || Direct) {
        // Address each warp's two coarse words directly. Only the first
        // word of a packet needs a predecessor from the previous packet.
        w_load += odd_j ? 8u : 0u;
        d_prev = odd_j ? -4 : (pkt_c == 0u ? 1548 : -500);
        if constexpr (C == Code::t5) {
            // Each warp consumes three consecutive fine words. The aligned
            // pair comes first on even warps and last on odd warps.
            const unsigned origin = rs_word_off(2u*wn);
            o2 = rs_word_off(16u + 3u*wn + unsigned(odd_j)) - origin;
            o3 = rs_word_off(16u + 3u*wn + (odd_j ? 0u : 2u)) - origin;
            asm volatile("" : "+r"(o2), "+r"(o3));
        } else if constexpr (C == Code::t6) {
            o2 = (4u + wn)*512u - rs_word_off(2u*wn);
        }
    } else if constexpr (C == Code::t5) {
        d_prev = (pkt_c == 0u) ? 1548 : -500;
        const unsigned base_f = 4u + 3u * (wn >> 2);
        const unsigned sub = wn & 3u;
        o2 = (sub == 0u || sub == 3u)
            ? ((base_f + (sub == 3u ? 2u : 0u) - pkt_c) * 512u)
            : ((sub == 1u) ? ((base_f - pkt_c) * 512u + 12u) : ((base_f + 2u - pkt_c) * 512u));
        o3 = (base_f + 1u - pkt_c) * 512u + ((sub == 2u) ? 8u : 0u);
        asm volatile("" : "+r"(o2), "+r"(o3));
    } else if constexpr (C == Code::t6) {
        d_prev = (pkt_c == 0u) ? 1548 : -500;
        o2 = (4u + wn - pkt_c) * 512u;
    } else if constexpr (C == Code::t3p5) {
        const unsigned idx_wp = odd_j ? (3u * pkt_c) : ((3u * pkt_c + 11u) % 12u);
        const unsigned idx_w0 = odd_j ? (3u * pkt_c + 1u) : (3u * pkt_c);
        const unsigned idx_w1 = odd_j ? (3u * pkt_c + 2u) : (3u * pkt_c + 1u);
        o0 = rs_word_off(idx_wp);
        o1 = rs_word_off(idx_w0);
        o2 = rs_word_off(idx_w1);
        o3 = (3u + pkt_c) * 512u + (odd_j ? 8u : 0u);
    } else if constexpr (C == Code::t3) {
        o0 = rs_word_off((3u * wn + 23u) % 24u);
        o1 = rs_word_off(3u * wn);
        o2 = rs_word_off(3u * wn + 1u);
        o3 = rs_word_off(3u * wn + 2u);
    } else if constexpr (C == Code::t2) {
        // Same two-word coarse packet as t4, without a fine plane.
        w_load += rs_word_off(2u * wn);
        d_prev = odd_j ? -4 : (pkt_c == 0u ? 1548 : -500);
    } else if constexpr (C == Code::t2p5) {
        o0 = rs_word_off(odd_j ? (5u * pkt_c + 1u) : ((5u * pkt_c + 19u) % 20u));
        o1 = rs_word_off(odd_j ? (5u * pkt_c + 2u) : (5u * pkt_c));
        o2 = rs_word_off(odd_j ? (5u * pkt_c + 3u) : (5u * pkt_c + 1u));
        o3 = rs_word_off(odd_j ? (5u * pkt_c + 4u) : (5u * pkt_c + 2u));
    }

    auto load_w = [&](const uint8_t* p) -> RoutedPack<C> {
        if constexpr (C == Code::t4) {
            const uint2 c = rs_ld_nc_v2(p);
            const uint32_t prev = rs_ld_nc_u32(p + d_prev);
            const uint2 f = rs_fine_v2(p + 2048u);
            return {prev, c.x, c.y, f.x, f.y};
        } else if constexpr (C == Code::t5) {
            if constexpr (Direct) {
                const uint2 c = rs_ld_nc_v2(p);
                const uint32_t prev = rs_ld_nc_u32(p + d_prev);
#if HDLAB_FAST_FMAD && HDLAB_ROUTED_STREAM_V2
                const uint2 pair = routed_fine_pair(p + o2);
                return {prev, c.x, c.y, pair.x, pair.y, routed_fine_word(p + o3)};
#else
                // Neighboring warps share sectors. Keep L1 allocation and
                // defer reordering until the packet reaches the consumer.
                const uint2 pair = rs_ld_nc_v2(p + o2);
                return {prev, c.x, c.y, pair.x, pair.y, rs_ld_nc_u32(p + o3)};
#endif
            }
            RoutedPack<Code::t5> wp;
            if (odd_j) {
                const uint4 c = rs_coarse_v4(p);
                wp.prev = c.y; wp.even = c.z; wp.odd = c.w;
            } else {
                const uint2 c2 = rs_ld_nc_v2(p);
                wp.even = c2.x; wp.odd = c2.y;
                wp.prev = rs_ld_nc_u32(p + d_prev);
            }
            const unsigned sub = wn & 3u;
            if (sub == 0u || sub == 3u) {
#if HDLAB_FAST_FMAD
                const uint4 a = rs_coarse_v4(p + o2);
#else
                const uint4 a = rs_fine_v4(p + o2);
#endif
                wp.f0 = (sub == 0u) ? a.x : a.y;
                wp.f1 = (sub == 0u) ? a.y : a.z;
                wp.f2 = (sub == 0u) ? a.z : a.w;
            } else {
#if HDLAB_FAST_FMAD
                const uint32_t u = rs_ld_nc_u32(p + o2);
                const uint2 v2 = rs_ld_nc_v2(p + o3);
#else
                const uint32_t u = rs_fine_u32(p + o2);
                const uint2 v2 = rs_fine_v2(p + o3);
#endif
                wp.f0 = (sub == 1u) ? u : v2.x;
                wp.f1 = (sub == 1u) ? v2.x : v2.y;
                wp.f2 = (sub == 1u) ? v2.y : u;
            }
            return wp;
        } else if constexpr (C == Code::t6) {
            if constexpr (Direct) {
                const uint2 c = rs_ld_nc_v2(p);
                return {rs_ld_nc_u32(p + d_prev), c.x, c.y, rs_fine_v4(p + o2)};
            }
            RoutedPack<Code::t6> wp;
            wp.fine = rs_fine_v4(p + o2);
            if (odd_j) {
                const uint4 c = rs_coarse_v4(p);
                wp.prev = c.y; wp.even = c.z; wp.odd = c.w;
            } else {
                const uint2 c2 = rs_ld_nc_v2(p);
                wp.even = c2.x; wp.odd = c2.y;
                wp.prev = rs_ld_nc_u32(p + d_prev);
            }
            return wp;
        } else if constexpr (C == Code::t3p5) {
            const uint2 f = rs_ld_nc_v2(p + o3);
            return {rs_ld_nc_u32(p + o0), rs_ld_nc_u32(p + o1), rs_ld_nc_u32(p + o2), f.x, f.y};
        } else if constexpr (C == Code::t3) {
            return {rs_ld_nc_u32(p + o0), rs_ld_nc_u32(p + o1), rs_ld_nc_u32(p + o2), rs_ld_nc_u32(p + o3)};
        } else if constexpr (C == Code::plain8) {
            return {rs_fine_v4(p), rs_fine_v4(p + 512u)};
        } else if constexpr (C == Code::t2) {
            const uint2 c = rs_ld_nc_v2(p);
            return {rs_ld_nc_u32(p + d_prev), c.x, c.y};
        } else {
            return {rs_ld_nc_u32(p + o0), rs_ld_nc_u32(p + o1), rs_ld_nc_u32(p + o2), rs_ld_nc_u32(p + o3)};
        }
    };

    auto decode = [&](const RoutedPack<C>& wp, Frag& lo, Frag& hi) {
        if constexpr (Direct && C == Code::t5) {
            const RoutedPack<C> ordered{wp.prev, wp.even, wp.odd,
                odd_j ? wp.f2 : wp.f0, odd_j ? wp.f0 : wp.f1, odd_j ? wp.f1 : wp.f2};
            rs_decode_pack<C>(ordered, wn, lo, hi);
        } else rs_decode_pack<C>(wp, wn, lo, hi);
    };
#if HDLAB_FAST_FMAD
    if (pair_gu) {
        // Up follows all Gate chunks. Retire Gate before fetching the
        // next Gate packet so only two packets and one X vector are live.
        constexpr unsigned up_offset = Shape::gu_chunks * (Shape::hidden/64) * TileBytes;
        auto gate = load_w(w_load);
#pragma unroll 1
        for (unsigned k = 0; k < total; ++k) {
            const uint4 b = rs_ld_nc_v4(x0);
            const auto up = load_w(w_load + up_offset);
            Frag lo, hi;
            decode(gate,lo,hi);
            mma_u8s8(d[0],lo,b.x,b.y);
            mma_u8s8(d[0],hi,b.z,b.w);
            w_load += TileBytes;
            if (k+1 < total) gate = load_w(w_load);
            decode(up,lo,hi);
            mma_u8s8(d[1],lo,b.x,b.y);
            mma_u8s8(d[1],hi,b.z,b.w);
            x0 += 64u;
        }
        return;
    }
#else
    (void)pair_gu;
    (void)pipe_down;
#endif
    auto consume = [&](const RoutedPack<C>& wp) {
        Frag lo, hi;
#if HDLAB_FAST_FMAD
        const uint4 b0 = rs_ld_nc_v4(x0);
        decode(wp,lo,hi);
#else
        decode(wp,lo,hi);
        const uint4 b0 = rs_ld_nc_v4(x0);
#endif
        mma_u8s8(d[0], lo, b0.x, b0.y);
        mma_u8s8(d[0], hi, b0.z, b0.w);
#pragma unroll
        for (unsigned i = 1; i < Slices; ++i) {
            if (Full || count > 8u*i) {
                const uint4 v = rs_ld_nc_v4(x0 + dx[i]);
                mma_u8s8(d[i], lo, v.x, v.y);
                mma_u8s8(d[i], hi, v.z, v.w);
            }
        }
        x0 += 64u;
    };

    // Rotate two packets at a time so the next pair overlaps decode.
    if ((Direct && (C == Code::t4 || (C == Code::t5 && T == 8 && pipe_t5)))
#if HDLAB_FAST_FMAD
        || (pipe_down && (C == Code::t3p5 || C == Code::t6))
#endif
        ) {
        auto a = load_w(w_load);
        auto b = load_w(w_load + TileBytes);
#pragma unroll 1
        for (unsigned it = 2; it < total; it += 2) {
            w_load += 2 * TileBytes;
            const auto next_a = load_w(w_load);
            consume(a);
            const auto next_b = load_w(w_load + TileBytes);
            consume(b);
            a = next_a;
            b = next_b;
        }
        consume(a);
        consume(b);
        return;
    }
    // Limit live packets for mixed codecs and non-decode tiles.
    auto wp = load_w(w_load);
#pragma unroll 1
    for (unsigned it = 1; it < total; ++it) {
        w_load += TileBytes;
        const auto next = load_w(w_load);
        consume(wp);
        wp = next;
    }
    consume(wp);
}

// Every routed tile has 128 rows. Each lane group owns an aligned
// even/odd pair, and the loader accepts only finite half scales.
__device__ __forceinline__ float2 rs_scales(const uint8_t* scales, unsigned row) {
    const unsigned pair = reinterpret_cast<const uint32_t*>(scales)[row/2];
    return {__half2float(__ushort_as_half(pair)), __half2float(__ushort_as_half(pair >> 16))};
}

// Each live row reserves M_CTA ints. Full pairs share an interleaved
// int4 layout and odd tails use int2. All row starts are 16-byte aligned,
// and the four planes precede the output in scratch. Callers with a
// dedicated split layout also reserve counter space after the tasks.
template<class Shape>
struct SplitLayout : Shape {
    static constexpr unsigned partial_words = 4*Shape::expert_width;
    static constexpr unsigned counter_bytes = Shape::gu_chunks*sizeof(unsigned);
    static constexpr unsigned queue_stride = sizeof(unsigned) + sizeof(Task) + counter_bytes;
};

// Ordinary callers reuse the down buffer and the prefill lists. A caller
// opting into SplitLayout provisions both regions independently.
template<class Shape>
inline constexpr bool split_fits = Shape::hidden >= 4*Shape::expert_width &&
    Shape::gu_chunks*sizeof(unsigned) <= lists*sizeof(uint16_t);
template<class Shape>
inline constexpr bool split_fits<SplitLayout<Shape>> = true;

template<class Shape>
__device__ __forceinline__ int2* rs_partial(MatrixView output, unsigned slots,
        unsigned plane, unsigned chunk, unsigned row) {
    auto* end = reinterpret_cast<int2*>(output.data);
    return end - (4u-plane)*slots*(Shape::expert_width/2) + chunk*slots*(M_CTA/2)
               + row*(M_CTA/2);
}

#if HDLAB_FAST_FMAD
template<class Shape,unsigned T, Code Fixed, bool Gu, bool Decode, bool Adaptive, bool Queued, bool FastRs, bool FastSwiglu>
#else
template<class Shape,unsigned T, Code Fixed, bool Gu, bool Decode, bool Adaptive, bool Queued, bool FastRs>
#endif
__device__ __forceinline__ void rs_job(const ExpertDesc* table, const Route* routes, Queue* queue,
                          unsigned slots, RhtRows rows, MatrixView output, unsigned job, unsigned planes, bool pipe_t5, bool fast_decode) {
    static_assert(!Adaptive || (Decode && Gu));
    const unsigned Planes = Adaptive ? planes : 1;
    const bool Split = Planes != 1;
    const unsigned Parts = Planes == 4 ? 2 : 1;
    static_assert(T == 8 || T == 16);
    static_assert(T != 0 && Shape::expert_width % M_CTA == 0 && Shape::hidden % M_CTA == 0);
    static_assert(T != 0 && 65535ull * (Shape::hidden + 63u) <= INT32_MAX);
    static_assert(!Adaptive || (split_fits<Shape> && Shape::hidden%128 == 0));
    constexpr unsigned Slices = T / 8u;
    constexpr unsigned Width = Gu ? Shape::expert_width : Shape::hidden;
    const unsigned chunk = blockIdx.x;
    const unsigned plane = blockIdx.y & (Planes-1);
    const Task task = (Queued || queue) ? queue->tasks(slots)[job] : Task{routes[job].expert, job, 1u};
    if (task.expert >= Shape::local_experts) return;
    const unsigned n_rows = task.count;
    // Each row reinterpreted as float4 must be aligned independently of the struct.
    using Smem = RoutedStreamSmem<T, Gu, FastRs>;
    static_assert(offsetof(Smem, z) % alignof(float4) == 0 && sizeof(Smem::z[0]) % alignof(float4) == 0);
    if constexpr (Gu) {
        static_assert(offsetof(Smem, h) % alignof(float4) == 0 && sizeof(Smem::h[0]) % alignof(float4) == 0);
    }
    // All plane counts in this kernel use the same CTA-local storage.
    extern __shared__ __align__(16) unsigned char storage[];
    Smem& s = *reinterpret_cast<Smem*>(storage);
    const unsigned tid = threadIdx.x;
    if (tid == 0u) {
        s.expert = task.expert;
        s.n_rows = n_rows;
        if constexpr (Adaptive) {
            s.first = task.first;
            s.job = job;
        }
    }
    if (tid < n_rows) {
        const unsigned tgt = (Queued || queue) ? queue->indices()[task.first + tid] : job;
        const unsigned src = Gu ? (tgt / Shape::top_k) : tgt;
        s.src[tid] = src;
        s.target[tid] = tgt;
        s.xsum[tid] = rows.xsum[src];
        s.xamax[tid] = rows.xamax[src];
    }
    __syncthreads();

#if HDLAB_FAST_FMAD
    constexpr bool can_pair = Decode || Queued;
#else
    constexpr bool can_pair = Decode;
#endif
    const bool pair_gu = Gu && FastRs && can_pair && Fixed == Code::invalid &&
                         fast_decode && !Split && n_rows <= 8;
#pragma unroll 1
    for (unsigned pass = 0u; pass < (Gu && !Split && !pair_gu ? 2u : 1u); ++pass) {
        // Keep lane-derived addresses local to this pass. Hoisting them
        // across both mixed-codec loops spills the grid-stride bound.
        unsigned ktid = threadIdx.x;
        if constexpr (FastRs) asm volatile("" : "+r"(ktid));
        const unsigned wn = ktid >> 5;
        const unsigned lane = ktid & 31u;
        const unsigned g = lane >> 2;
        const unsigned t = lane & 3u;
        const unsigned kn_rows = s.n_rows;

        // Decode has many singletons. Repeat a live row in each partial
        // fragment so inactive lanes request no extra activation sectors.
        // Keep the shorter address calculation for the two-pass prefill loop.
        const unsigned src0 = (Decode || pair_gu) ? s.src[g < kn_rows ? g : 0u]
                                                  : (g < kn_rows ? s.src[g] : 0u);
        constexpr unsigned K = Gu ? Shape::hidden : Shape::expert_width;
        constexpr unsigned tiles = (K+63)/64;
        const unsigned k_tiles = Parts == 2 ? tiles/2 : tiles;
        const unsigned start = (plane & (Parts-1))*k_tiles;
        const uint8_t* const x0 = reinterpret_cast<const uint8_t*>(rows.xq) +
            uint64_t(src0) * rows.stride + t * 16u + start*64u;
        int32_t dx[Slices]{};
#pragma unroll
        for (unsigned i = 1; i < Slices; ++i) {
            const unsigned idx = 8*i+g;
            const unsigned src = Decode && kn_rows > 8*i ? s.src[idx < kn_rows ? idx : 8*i]
                                                         : (idx < kn_rows ? s.src[idx] : src0);
            dx[i] = (int(src)-int(src0))*int(rows.stride);
        }

        const auto& kw = Gu ? table[s.expert].gate_up : table[s.expert].down;
        const Code runtime_code = Fixed != Code::invalid ? Fixed : kw.layout.code;
#if HDLAB_FAST_FMAD && HDLAB_ROUTED_STREAM_V2
        const unsigned tile = chunk + (Split ? (plane >> (Parts-1)) : pass)*Shape::gu_chunks;
        // Fold the tile stride into each codec arm. Keep the epilogue
        // shared so split GU jobs stay within the register budget.
        constexpr bool specialize_stride = Decode && FastRs && Fixed == Code::invalid;
        auto weight_base = [&](unsigned words) {
            return kw.data + (uint64_t(tile)*tiles + start) * 32ull * words * 4ull;
        };
        const auto* common_base = specialize_stride ? nullptr : weight_base(
            Fixed != Code::invalid ? fitq10::tile_words(Fixed) : routed_words(runtime_code));
#else
        const unsigned w_words = Fixed != Code::invalid
            ? fitq10::tile_words(Fixed) : routed_words(runtime_code);
        // Each projection owns one or two consecutive planes.
        const unsigned tile = chunk + (Split ? (plane >> (Parts-1)) : pass)*Shape::gu_chunks;
        const uint8_t* const w_base = kw.data + (uint64_t(tile)*tiles + start) * 32ull * w_words * 4ull;
#endif

        constexpr bool paired = tiles % (Adaptive ? 4 : 2) == 0;
        Acc d[Slices]{};
        // Select the fragment count once per job/pass. In the two-fragment
        // specialization both activation vectors are always live.
        auto compute = [&]<Code C>() {
#if HDLAB_FAST_FMAD && HDLAB_ROUTED_STREAM_V2
            const auto* w_base = specialize_stride ? weight_base(fitq10::tile_words(C)) : common_base;
#endif
            constexpr bool direct = Fixed == Code::invalid
                ? C == Code::t4 || (Queued && (C == Code::t6 || C == Code::t5))
                : !Gu && C == Code::t4;
            constexpr bool use_direct = T == 16 && direct && paired;
            if constexpr (FastRs) {
                static_assert(T == 16);
                if (kn_rows <= 8)
                    rs_accumulate<Shape,C,8,use_direct>(w_base,k_tiles,x0,dx,kn_rows,wn,lane,d,
                        pipe_t5,pair_gu,!Gu && can_pair && paired && fast_decode);
                else
                    rs_accumulate<Shape,C,16,use_direct,true>(w_base,k_tiles,x0,dx,kn_rows,wn,lane,d);
            } else {
                rs_accumulate<Shape,C,T,use_direct>(w_base,k_tiles,x0,dx,kn_rows,wn,lane,d);
            }
        };
        if constexpr (Fixed != Code::invalid) compute.template operator()<Fixed>();
        else dispatch_code<>(runtime_code, compute);

        if constexpr (Gu) {
            if (Split) {
                // The partials may alias the down buffer. Down only
                // starts after this kernel and the intermediate quantization.
#pragma unroll
                for (unsigned i = 0; i < Slices; ++i) {
                    const unsigned row = 8*i + out_col(threadIdx.x%32,0);
                    if (row < s.n_rows) {
                        auto* ptr = rs_partial<Shape>(output,slots,plane,chunk,s.first+row);
                        // Interleave full row pairs. A singleton has only half
                        // the space, so keep its two M halves together.
                        if (row+1 < s.n_rows)
                            reinterpret_cast<int4*>(ptr)[tid/4] = make_int4(d[i].x,d[i].y,d[i].z,d[i].w);
                        else ptr[tid/4] = make_int2(d[i].x,d[i].z);
                    }
                }
                __shared__ unsigned last;
                if (!arrive(rs_counters(queue,slots)+s.job*Shape::gu_chunks+chunk,Planes,last)) return;
            }
#pragma unroll 1
            for (unsigned part = 0; part < (Split || pair_gu ? 2u : 1u); ++part) {
                const unsigned projection = Split || pair_gu ? part : pass;
#pragma unroll 1
                for (unsigned v = 0u; v < Slices; ++v) {
                    const unsigned en_rows = s.n_rows;
                    const unsigned row_base = 8u * v;
                    if (row_base >= en_rows) break;
                    Acc acc_v{};
                    if (Split) {
                        const unsigned row = row_base + out_col(threadIdx.x%32,0);
                        if (row < en_rows) {
                            auto* ptr = rs_partial<Shape>(output,slots,Parts*projection,chunk,s.first+row);
                            const unsigned stride = slots*(Shape::expert_width/2);
                            if (row+1 < en_rows) {
                                const int4 a = reinterpret_cast<int4*>(ptr)[tid/4];
                                const int4 b = Parts == 2 ? reinterpret_cast<int4*>(ptr+stride)[tid/4] : int4{};
                                acc_v.x = a.x+b.x;
                                acc_v.y = a.y+b.y;
                                acc_v.z = a.z+b.z;
                                acc_v.w = a.w+b.w;
                            } else {
                                const int2 a = ptr[tid/4], b = Parts == 2 ? ptr[stride+tid/4] : int2{};
                                acc_v.x = a.x+b.x;
                                acc_v.z = a.y+b.y;
                            }
                        }
                    } else {
                        acc_v = d[0];
                        if constexpr (Slices > 1u) { if (v == 1u || (pair_gu && part)) acc_v = d[1]; }
                    }
                    const unsigned etid = threadIdx.x;
                    const unsigned ewn = etid >> 5;
                    const unsigned elane = etid & 31u;
                    const auto& w = table[s.expert].gate_up;
                    const unsigned part_base = chunk * M_CTA + projection * Shape::expert_width;
                    const Code ecode = Fixed != Code::invalid ? Fixed : w.layout.code;
                    const unsigned scale_base = 2*Shape::expert_width * tiles * routed_words(ecode);
                    {
                        const unsigned eg = elane >> 2;
                        const unsigned local0 = mrow(ewn, eg, 0u);
                        const unsigned local1 = mrow(ewn, eg, 1u);
                        const float centre = (ecode == Code::plain8) ? 128.f : fitq10::geometry(ecode).centre;
                        const float w_g = w.g;
                        const uint8_t* const w_data = w.data;
                        const auto [s0,s1] = rs_scales(w_data + scale_base, part_base + local0);
                        const unsigned lc0 = out_col(elane,0);
                        const unsigned lc1 = lc0 + 1u;
                        const unsigned ri0 = row_base + lc0;
                        const unsigned ri1 = row_base + lc1;
                        const bool a0 = ri0 < en_rows, a1 = ri1 < en_rows;
                        const float csum0 = a0 ? __fmul_rn(centre, __int2float_rn(s.xsum[ri0])) : 0.f;
                        const float gx0 = a0 ? __fmul_rn(s.xamax[ri0], w_g) : 0.f;
                        const float csum1 = a1 ? __fmul_rn(centre, __int2float_rn(s.xsum[ri1])) : 0.f;
                        const float gx1 = a1 ? __fmul_rn(s.xamax[ri1], w_g) : 0.f;
                        s.z[lc0][local0] = a0 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.x), csum0), __fmul_rn(gx0, s0)) : 0.f;
                        s.z[lc1][local0] = a1 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.y), csum1), __fmul_rn(gx1, s0)) : 0.f;
                        s.z[lc0][local1] = a0 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.z), csum0), __fmul_rn(gx0, s1)) : 0.f;
                        s.z[lc1][local1] = a1 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.w), csum1), __fmul_rn(gx1, s1)) : 0.f;
                    }
                    __syncthreads();
                    if (row_base + ewn < en_rows) {
                        const unsigned t_idx = row_base + ewn;
                        const unsigned rot_out = w.rot_out;
                        float4 val = rht_warp128(reinterpret_cast<const float4*>(s.z[ewn])[elane], elane, rot_out);
                        if (rot_out > 1u) {
                            const unsigned sign_base = scale_base + 4*Shape::expert_width + (w.rot_in > 1 ? Shape::hidden/8 : 0);
                            const uint8_t sbyte = w.data[sign_base + (part_base >> 3) + (elane >> 1)];
                            const unsigned sbits = (sbyte >> ((elane & 1u) << 2)) & 0xfu;
                            val.x = __uint_as_float(__float_as_uint(val.x) ^ ((sbits & 1u) << 31));
                            val.y = __uint_as_float(__float_as_uint(val.y) ^ (((sbits >> 1) & 1u) << 31));
                            val.z = __uint_as_float(__float_as_uint(val.z) ^ (((sbits >> 2) & 1u) << 31));
                            val.w = __uint_as_float(__float_as_uint(val.w) ^ (((sbits >> 3) & 1u) << 31));
                        }
                        auto& packet = s.h[t_idx][elane];
                        if (projection == 0u) {
                            if constexpr (FastRs)
                                packet = {__floats2bfloat162_rn(val.x,val.y),
                                          __floats2bfloat162_rn(val.z,val.w)};
                            else packet = val;
                        } else {
                            float4 gv;
                            if constexpr (FastRs) {
                                const float2 xy = __bfloat1622float2(packet.xy);
                                const float2 zw = __bfloat1622float2(packet.zw);
                                gv = {xy.x,xy.y,zw.x,zw.y};
                            } else gv = packet;
#if HDLAB_FAST_FMAD
                            if constexpr (FastRs && FastSwiglu) {
                                val = {OptionalSwiGLU{w.clamp_limit}.combine_fast(gv.x, val.x),
                                       OptionalSwiGLU{w.clamp_limit}.combine_fast(gv.y, val.y),
                                       OptionalSwiGLU{w.clamp_limit}.combine_fast(gv.z, val.z),
                                       OptionalSwiGLU{w.clamp_limit}.combine_fast(gv.w, val.w)};
                            } else
#endif
                            val = {OptionalSwiGLU{w.clamp_limit}.combine(gv.x, val.x),
                                   OptionalSwiGLU{w.clamp_limit}.combine(gv.y, val.y),
                                   OptionalSwiGLU{w.clamp_limit}.combine(gv.z, val.z),
                                   OptionalSwiGLU{w.clamp_limit}.combine(gv.w, val.w)};
                            const uint64_t off4 = (uint64_t(s.target[t_idx]) * Width + chunk * M_CTA) >> 2;
#if HDLAB_FAST_FMAD
                            if (output.dtype == Dtype::Bf16)
                                __stcs(reinterpret_cast<uint2*>(output.data) + (off4 + elane), fitq10::prefill::pack_down(val));
                            else
#endif
                                reinterpret_cast<float4*>(output.data)[off4 + elane] = val;
                        }
                    }
                    if (row_base + 8u < en_rows || projection == 0u) __syncthreads();
                }
            }
        } else {
            const unsigned etid = threadIdx.x;
            const unsigned ewn = etid >> 5;
            const unsigned elane = etid & 31u;
            const unsigned eg = elane >> 2;
            const unsigned en_rows = s.n_rows;
            const auto& w = table[s.expert].down;
            const Code ecode = Fixed != Code::invalid ? Fixed : w.layout.code;
            const float centre = (ecode == Code::plain8) ? 128.f : fitq10::geometry(ecode).centre;
            const float w_g = w.g;
            const unsigned rot_out = w.rot_out;
            const uint8_t* const w_data = w.data;
            const unsigned scale_base = Shape::hidden * tiles * routed_words(ecode);
            const unsigned part_base = chunk * M_CTA;
            const unsigned local0 = mrow(ewn, eg, 0u);
            const unsigned local1 = mrow(ewn, eg, 1u);
            const auto [s0,s1] = rs_scales(w_data + scale_base, part_base + local0);
            const unsigned sign_base = scale_base + 2*Shape::hidden + (w.rot_in > 1 ? Shape::expert_width/8 : 0);
            const uint8_t sbyte = (rot_out > 1u) ? w_data[sign_base + (part_base >> 3) + (elane >> 1)] : 0u;
            const unsigned sbits = (sbyte >> ((elane & 1u) << 2)) & 0xfu;
            const unsigned col0 = out_col(elane, 0u), col1 = out_col(elane, 1u);
#pragma unroll 1
            for (unsigned v = 0u; v < Slices; ++v) {
                const unsigned row_base = 8u * v;
                if (row_base >= en_rows) break;
                const unsigned r0 = row_base + col0, r1 = row_base + col1;
                const bool a0 = r0 < en_rows, a1 = r1 < en_rows;
                const float csum0 = a0 ? __fmul_rn(centre, __int2float_rn(s.xsum[r0])) : 0.f;
                const float gx0 = a0 ? __fmul_rn(s.xamax[r0], w_g) : 0.f;
                const float csum1 = a1 ? __fmul_rn(centre, __int2float_rn(s.xsum[r1])) : 0.f;
                const float gx1 = a1 ? __fmul_rn(s.xamax[r1], w_g) : 0.f;
                Acc acc_v = d[0];
#pragma unroll
                for (unsigned i = 1; i < Slices; ++i) if (v == i) acc_v = d[i];
                s.z[col0][local0] = a0 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.x), csum0), __fmul_rn(gx0, s0)) : 0.f;
                s.z[col1][local0] = a1 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.y), csum1), __fmul_rn(gx1, s0)) : 0.f;
                s.z[col0][local1] = a0 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.z), csum0), __fmul_rn(gx0, s1)) : 0.f;
                s.z[col1][local1] = a1 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.w), csum1), __fmul_rn(gx1, s1)) : 0.f;
                __syncthreads();
                if (row_base + ewn < en_rows) {
                    const unsigned t_idx = row_base + ewn;
                    float4 val = rht_warp128(reinterpret_cast<const float4*>(s.z[ewn])[elane], elane, rot_out);
                    if (rot_out > 1u) {
                        val.x = __uint_as_float(__float_as_uint(val.x) ^ ((sbits & 1u) << 31));
                        val.y = __uint_as_float(__float_as_uint(val.y) ^ (((sbits >> 1) & 1u) << 31));
                        val.z = __uint_as_float(__float_as_uint(val.z) ^ (((sbits >> 2) & 1u) << 31));
                        val.w = __uint_as_float(__float_as_uint(val.w) ^ (((sbits >> 3) & 1u) << 31));
                    }
                    const uint64_t off4 = (uint64_t(s.target[t_idx]) * Width + chunk * M_CTA) >> 2;
                    if (output.dtype == Dtype::Bf16) {
                        __stcs(reinterpret_cast<uint2*>(output.data) + off4 + elane, fitq10::prefill::pack_down(val));
                    } else {
                        auto* dst = reinterpret_cast<float4*>(output.data) + off4 + elane;
                        if constexpr (Decode) __stcs(dst, val);
                        else *dst = val;
                    }
                }
                if constexpr (Slices > 1u) {
                    if (v + 1u < Slices && row_base + 8u < en_rows) __syncthreads();
                }
            }
        }
    }
}

// Expose a second wave to the scheduler before reusing the first (heaviest)
// CTAs by grid stride. K splitting still targets a single resident wave.
constexpr unsigned decode_waves = 2;
#if HDLAB_FAST_FMAD
template<class Shape,unsigned T, Code Fixed, bool Gu, bool Decode, bool FastRs = false, bool FastSwiglu = false>
#else
template<class Shape,unsigned T, Code Fixed, bool Gu, bool Decode, bool FastRs = false>
#endif
// The four-chunk gate/up fallback needs more than 64 registers per thread
// on Ampere. Leave the decode and register-streaming occupancy unchanged.
__global__ __launch_bounds__(256, hdlab::sm90_relax_blocks((Shape::gu_chunks == 4 && T == 16 && Gu && !Decode && !FastRs) ? 3 : 4, 2))
void routed_stream_kernel(const ExpertDesc* table, const Route* routes, Queue* queue,
                          unsigned slots, RhtRows rows, MatrixView output,unsigned wave
#if HDLAB_FAST_FMAD
                          ,bool pipe_t5,bool fast_decode,bool wave_split
#endif
                          ) {
#if !HDLAB_FAST_FMAD
    constexpr bool pipe_t5 = false, fast_decode = false;
#endif
    const unsigned jobs = (Decode || queue) ? queue->size : slots;
    // Split gate/up and then K only when needed to fill a resident wave.
    // A split job list occupies at most two waves. Cover the unsplit list
    // too so adaptive GU never carries grid-stride state across the K loop.
    constexpr bool adaptive = Decode && Gu && split_fits<Shape>;
    if constexpr (adaptive) {
#if HDLAB_FAST_FMAD
        // Grid Y also covers the unsplit list. Never drop the second half
        // of a split job when the launch cannot cover both halves.
        const unsigned shift = (jobs >= (wave_split ? decode_waves*wave : wave) || 2*jobs > gridDim.y)
            ? 0u : 2*jobs >= wave ? 1u : 2u;
#else
        const unsigned shift = jobs >= wave ? 0u : 2*jobs >= wave ? 1u : 2u;
#endif
        const unsigned job = blockIdx.y >> shift;
        if (job < jobs)
#if HDLAB_FAST_FMAD
            rs_job<Shape,T,Fixed,true,true,true,true,FastRs,FastSwiglu>(table,routes,queue,slots,rows,output,job,1u << shift,pipe_t5,fast_decode);
#else
            rs_job<Shape,T,Fixed,true,true,true,true,FastRs>(table,routes,queue,slots,rows,output,job,1u << shift,pipe_t5,fast_decode);
#endif
    } else {
        for (unsigned job = blockIdx.y; job < jobs; job += gridDim.y) {
#if HDLAB_FAST_FMAD
            rs_job<Shape,T,Fixed,Gu,Decode,false,Decode,FastRs,FastSwiglu>(table,routes,queue,slots,rows,output,job,1,pipe_t5,fast_decode);
#else
            rs_job<Shape,T,Fixed,Gu,Decode,false,Decode,FastRs>(table,routes,queue,slots,rows,output,job,1,pipe_t5,fast_decode);
#endif
            if (job + gridDim.y < jobs) __syncthreads();
        }
    }
}
} // namespace hdlab::fitq10::routed
#endif
