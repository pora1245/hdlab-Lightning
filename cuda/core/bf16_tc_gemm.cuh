#pragma once
#include "core/sm80_common.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace hdlab::bf16_tc {

struct MultiSeg {
    const __nv_bfloat16* w{};
    uint32_t N{};
    __nv_bfloat16* out{};
};

namespace detail {
using BF = __nv_bfloat16;

inline bool aligned(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

template<class T>
__device__ __forceinline__ void store(T* dst, float v) {
    if constexpr (std::is_same_v<T, float>) *dst = v;
    else *dst = __float2bfloat16_rn(v);
}

__device__ __forceinline__ float swiglu(float g, float u, float clamp_limit) {
    if (clamp_limit > 0.0f) {
        g = isnan(g) ? g : fminf(g, clamp_limit);
        u = isnan(u) ? u : fminf(fmaxf(u, -clamp_limit), clamp_limit);
    }
    return (g / (1.0f + __expf(-g))) * u;
}

template<class T, bool Fuse>
static __global__ void scalar(const BF* w, const BF* up, const BF* x, unsigned M,
                              unsigned N, unsigned K, T* y, float clamp_limit) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < uint64_t(M) * N; i += uint64_t(gridDim.x) * blockDim.x) {
        const auto a = (i / N) * K;
        const auto b = (i % N) * K;
        float g = 0, u = 0;
        for (unsigned k = 0; k < K; ++k) {
            const float v = __bfloat162float(x[a + k]);
            g = __fmaf_rn(v, __bfloat162float(w[b + k]), g);
            if constexpr (Fuse) u = __fmaf_rn(v, __bfloat162float(up[b + k]), u);
        }
        store(y + i, Fuse ? swiglu(g, u, clamp_limit) : g);
    }
}

// Each row contains four 16-byte vectors. Flip the low column bits
// every two rows so an eight-row ldmatrix group visits all 32 banks.
__device__ __forceinline__ unsigned swizzle(unsigned row, unsigned vec) {
    return row * 4 + (vec ^ ((row >> 1) & 3));
}

// Each thread copies one vector per Threads/4 rows. Invalid rows read
// zero bytes from row zero, keeping their source addresses in range.
template<int Rows, int Threads>
struct CopyTile {
    static constexpr int count = Rows * 4 / Threads;
    static_assert(Rows * 4 == count * Threads);
    const BF* src[count];
    unsigned bytes[count];
    unsigned offset;

    __device__ __forceinline__ CopyTile(const BF* base, unsigned start, unsigned rows,
                                         unsigned K, unsigned tid) {
        const unsigned v = tid % 4;
        offset = swizzle(tid / 4, v);
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            const unsigned row = start + tid / 4 + i * (Threads / 4);
            bytes[i] = row < rows ? 16 : 0;
            src[i] = base + uint64_t(row < rows ? row : 0) * K + (v * 8 < K ? v * 8 : 0);
        }
    }

    template<bool Tail = false>
    __device__ __forceinline__ void issue(uint4* tile, unsigned k, unsigned K = 0) const {
        const bool valid = !Tail || k + (threadIdx.x % 4) * 8 < K;
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            const auto addr = unsigned(__cvta_generic_to_shared(tile + offset + i * Threads));
            const BF* p = src[i] + (valid ? k : 0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(addr), "l"(p), "r"(valid ? bytes[i] : 0) : "memory");
        }
    }
};

// Four 8x8 matrices, ordered by row block first, then K block.
__device__ __forceinline__ uint4 load(const uint4* tile, unsigned row, unsigned half_k) {
    const unsigned lane = threadIdx.x % 32;
    const auto addr = unsigned(__cvta_generic_to_shared(
        tile + swizzle(row + lane % 16, half_k * 2 + lane / 16)));
    uint4 f;
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w) : "r"(addr));
    return f;
}

__device__ __forceinline__ void mma(float* c, uint4 a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template<int R, int C, bool Fuse>
struct Accum {
    static constexpr int count = R * C * 8 * (Fuse ? 2 : 1);
    float data[count];

    __device__ __forceinline__ void update(const uint4* tile, unsigned height,
                                            unsigned width, unsigned r, unsigned c) {
        constexpr int J = C * (Fuse ? 2 : 1);
        static_assert(R <= J);
        uint4 a[2][R], b[2][J];
        #pragma unroll
        for (int i = 0; i < R; ++i) a[0][i] = load(tile, r + 16 * i, 0);
        #pragma unroll
        for (int j = 0; j < J; ++j)
            b[0][j] = load(tile, height + c + (j % C) * 16 + (j / C) * width, 0);

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int j = 0; j < J; ++j) {
                // Interleave the next half's loads with independent MMAs.
                if (h == 0 && j < R) a[1][j] = load(tile, r + 16 * j, 1);
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    float* d = data + (j * R + i) * 8;
                    const auto f = b[h][j];
                    mma(d, a[h][i], f.x, f.z);
                    mma(d + 4, a[h][i], f.y, f.w);
                }
                if (h == 0)
                    b[1][j] = load(tile, height + c + (j % C) * 16 + (j / C) * width, 1);
            }
        }
    }

    template<class T>
    __device__ __forceinline__ void write(T* out, unsigned M, unsigned N, unsigned r, unsigned c, float clamp_limit) {
        const unsigned lane = threadIdx.x % 32;
        const bool paired = !(N & 1) && !(reinterpret_cast<uintptr_t>(out) & (2 * sizeof(T) - 1));
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                #pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    const unsigned m = r + 16 * i + lane / 4 + (t & 2) * 4;
                    const unsigned n = c + 16 * j + (lane % 4) * 2 + (t & 4) * 2;
                    if (m >= M || n >= N) continue;
                    const int idx = (j * R + i) * 8 + t;
                    float v0 = data[idx], v1 = data[idx + 1];
                    if constexpr (Fuse) {
                        v0 = swiglu(v0, data[idx + R * C * 8], clamp_limit);
                        v1 = swiglu(v1, data[idx + R * C * 8 + 1], clamp_limit);
                    }
                    T* dst = out + uint64_t(m) * N + n;
                    if (paired) { // n and N are even, so both elements are in range.
                        if constexpr (std::is_same_v<T, float>)
                            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                        else
                            *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    } else {
                        store(dst, v0);
                        if (n + 1 < N) store(dst + 1, v1);
                    }
                }
            }
        }
    }
};

template<int BM, int BN, int Threads, class T, bool Fuse>
static __device__ __forceinline__ void prefill_tile(
    const BF* w, const BF* up, const BF* x, unsigned M, unsigned N, unsigned K, T* out, float clamp_limit = 0.0f) {
    constexpr int stride = 4 * (BM + BN * (Fuse ? 2 : 1));
    static_assert(3 * stride * sizeof(uint4) <= 48 * 1024);
    __shared__ uint4 buf[3][stride];
    // Sweep a band of eight M tiles per N tile, including the short final band.
    const unsigned cols = (N - 1) / BN + 1, rows = (M - 1) / BM + 1;
    const unsigned base = blockIdx.x / (8 * cols) * 8;
    const unsigned band = rows - base < 8 ? rows - base : 8;
    const unsigned id = blockIdx.x - base * cols;
    const unsigned m = (base + id % band) * BM, n = id / band * BN;
    constexpr int R = BM / (Threads / 64) / 16, C = BN / 32;
    const unsigned r = (threadIdx.x / 64) * (16 * R);
    const unsigned c = (threadIdx.x / 32 % 2) * (16 * C);
    Accum<R, C, Fuse> acc{};
    CopyTile<BM, Threads> a(x, m, M, K, threadIdx.x);
    CopyTile<BN, Threads> b(w, n, N, K, threadIdx.x);
    CopyTile<BN, Threads> u(Fuse ? up : w, n, N, K, threadIdx.x);
    auto stage = [&](unsigned slot, unsigned k) {
        a.issue(buf[slot], k);
        b.issue(buf[slot] + BM * 4, k);
        if constexpr (Fuse) u.issue(buf[slot] + (BM + BN) * 4, k);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    if (K >= 64) stage(1, 32);
    // Each barrier publishes the current tile and retires all reads of
    // the previous one before that slot is reused two steps ahead.
    auto step = [&](unsigned cur, unsigned write, unsigned k) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        stage(write, k);
        acc.update(buf[cur], BM, BN, r, c);
    };
    unsigned k = 64;
    #pragma unroll 1
    for (unsigned groups = K >= 64 ? (K - 64) / 96 : 0; groups; --groups, k += 96) {
        step(0, 2, k);
        step(1, 0, k + 32);
        step(2, 1, k + 64);
    }
    unsigned cur = 0, next = 1;
    if (k < K) {
        step(0, 2, k);
        cur = 1;
        next = 2;
        if (k + 32 < K) {
            step(1, 0, k + 32);
            cur = 2;
            next = 0;
        }
    }
    // No more overwrites. One wait and barrier cover both remaining tiles.
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    acc.update(buf[cur], BM, BN, r, c);
    if (K >= 64) acc.update(buf[next], BM, BN, r, c);
    acc.write(out, M, N, m + r, n + c, clamp_limit);
}

template<int BM, int BN, int Threads, class T, bool Fuse>
static __global__ __launch_bounds__(Threads, (BM == 128 && BN == 64 && !Fuse ? hdlab::sm90_relax_blocks(3) : 2)) void prefill(
    const BF* w, const BF* up, const BF* x, unsigned M, unsigned N, unsigned K, T* out, float clamp_limit = 0.0f) {
    prefill_tile<BM, BN, Threads, T, Fuse>(w, up, x, M, N, K, out, clamp_limit);
}

// A pair of independent projection planes shares one launch and input.
// Keep the original tensor core reduction and FP32 output for both.
template<class T>
static __global__ __launch_bounds__(256, 2) void prefill_pair(
    const BF* a, const BF* b, const BF* x, unsigned M, unsigned N, unsigned K, T* y, T* z) {
    prefill_tile<64,64,256,T,false>(blockIdx.y ? b : a, nullptr, x, M, N, K, blockIdx.y ? z : y);
}

struct Batch { MultiSeg a, b, c, d; };

template<class T>
__device__ __forceinline__ void select_segment(MultiSeg s, unsigned& tile, const BF*& w,
                                               T*& out, unsigned& N) {
    if (N) return;
    const unsigned tiles = s.N / 32 + (s.N % 32 != 0);
    if (tile < tiles) {
        N = s.N;
        w = s.w;
        out = s.out;
    } else tile -= tiles;
}

// Four warps split K in 32-element stripes. Each owns a double buffer
// and the same 16x32 output coordinates. Reduce once after the K loop.
template<class T, bool Fuse, bool Multi>
static __global__ __launch_bounds__(128) void decode(const BF* w, const BF* up, const BF* x,
                                                     unsigned M, unsigned N, unsigned K,
                                                     T* out, Batch batch, float clamp_limit = 0.0f) {
    unsigned tile = blockIdx.x;
    if constexpr (Multi) {
        select_segment(batch.a, tile, w, out, N);
        select_segment(batch.b, tile, w, out, N);
        select_segment(batch.c, tile, w, out, N);
        select_segment(batch.d, tile, w, out, N);
    }
    const unsigned m = blockIdx.y * 16, n = tile * 32;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    constexpr int stride = 4 * (16 + (Fuse ? 64 : 32));
    __shared__ uint4 buf[4][2][stride];
    Accum<1, 2, Fuse> acc{};
    CopyTile<16, 32> a(x, m, M, K, lane);
    CopyTile<32, 32> b(w, n, N, K, lane);
    CopyTile<32, 32> u(Fuse ? up : w, n, N, K, lane);
    auto issue = [&](unsigned page, unsigned k, bool tail) {
        auto* dst = buf[warp][page];
        if (tail) {
            a.issue<true>(dst, k, K);
            b.issue<true>(dst + 64, k, K);
            if constexpr (Fuse) u.issue<true>(dst + 192, k, K);
        } else {
            a.issue(dst, k);
            b.issue(dst + 64, k);
            if constexpr (Fuse) u.issue(dst + 192, k);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    unsigned page = 0;
    unsigned k = warp * 32;
    if (k < K) {
        issue(page, k, K - k < 32);
        while (K - k > 128) {
            k += 128;
            issue(page ^ 1, k, K - k < 32);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncwarp();
            acc.update(buf[warp][page], 16, 32, 0, 0);
            __syncwarp();
            page ^= 1;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        acc.update(buf[warp][page], 16, 32, 0, 0);
        __syncwarp();
    }
    // Reuse each warp's first page for its FP32 partials.
    auto* partial = reinterpret_cast<float*>(buf[warp][0]);
    #pragma unroll
    for (int i = 0; i < acc.count; ++i) partial[i * 32 + lane] = acc.data[i];
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int i = 0; i < acc.count; ++i) {
            #pragma unroll
            for (int j = 1; j < 4; ++j)
                acc.data[i] += reinterpret_cast<float*>(buf[j][0])[i * 32 + lane];
        }
        acc.write(out, M, N, m, n, clamp_limit);
    }
}

template<class T, bool Fuse>
inline bool launch(cudaStream_t st, unsigned sms, const BF* w, const BF* up, const BF* x,
                   unsigned M, unsigned N, unsigned K, T* out, float clamp_limit = 0.0f) {
    if (!w || !x || !out || (Fuse && !up) || !M || !N || !K) return false;
    const auto tiles = [=](unsigned bm, unsigned bn) {
        return uint64_t((M - 1) / bm + 1) * ((N - 1) / bn + 1);
    };
    // Prefer smaller tiles for underfilled grids and short final waves.
    // Keep wide tiles when the grid nearly fills two waves (e.g. 208 on 108 SMs).
    const auto use_medium = [&] {
        const auto wide = tiles(128, 128);
        return N <= 640 || wide * 2 < 3ull * sms ||
               (wide > 2ull * sms && wide * 2 < 5ull * sms);
    };
    const bool tc = aligned(w) && aligned(x) && aligned(up);
    if (tc && M <= 32 && K % 16 == 0) {
        const dim3 grid((N - 1) / 32 + 1, (M + 15) / 16);
        decode<T, Fuse, false><<<grid, 128, 0, st>>>(w, up, x, M, N, K, out, Batch{}, clamp_limit);
    } else if (tc && M > 32 && K % 32 == 0 && tiles(64, 64) <= 0x7fffffffU) {
        if constexpr (Fuse) {
            if (M >= 96)
                prefill<128, 64, 256, T, true><<<unsigned(tiles(128, 64)), 256, 0, st>>>(w, up, x, M, N, K, out, clamp_limit);
            else
                prefill<64, 64, 256, T, true><<<unsigned(tiles(64, 64)), 256, 0, st>>>(w, up, x, M, N, K, out, clamp_limit);
        } else if (N <= 64 && tiles(32, 64) <= 0x7fffffffU) {
            prefill<32, 64, 128, T, false><<<unsigned(tiles(32, 64)), 128, 0, st>>>(w, up, x, M, N, K, out, clamp_limit);
        } else if (M < 96) {
            prefill<64, 64, 256, T, false><<<unsigned(tiles(64, 64)), 256, 0, st>>>(w, up, x, M, N, K, out, clamp_limit);
        } else if (use_medium()) {
            prefill<128, 64, 256, T, false><<<unsigned(tiles(128, 64)), 256, 0, st>>>(w, up, x, M, N, K, out, clamp_limit);
        } else {
            prefill<128, 128, 256, T, false><<<unsigned(tiles(128, 128)), 256, 0, st>>>(w, up, x, M, N, K, out, clamp_limit);
        }
    } else {
        const uint64_t blocks = (uint64_t(M) * N - 1) / 256 + 1;
        scalar<T, Fuse><<<blocks > 65535 ? 65535 : unsigned(blocks), 256, 0, st>>>(w, up, x, M, N, K, out, clamp_limit);
    }
    return cudaGetLastError() == cudaSuccess;
}
} // namespace detail

template<class OutT>
inline bool launch_gemm(cudaStream_t st, unsigned sms, const __nv_bfloat16* w, const __nv_bfloat16* x,
                        uint32_t M, uint32_t N, uint32_t K, OutT* out) {
    return detail::launch<OutT, false>(st, sms, w, nullptr, x, M, N, K, out);
}

inline bool launch_swiglu_bf16(cudaStream_t st, unsigned sms, const __nv_bfloat16* w_gate,
                               const __nv_bfloat16* w_up, const __nv_bfloat16* x,
                               uint32_t M, uint32_t N, uint32_t K, __nv_bfloat16* out, float clamp_limit = 0.0f) {
    return detail::launch<__nv_bfloat16, true>(st, sms, w_gate, w_up, x, M, N, K, out, clamp_limit);
}

inline bool launch_multi_bf16(cudaStream_t st, unsigned sms, const MultiSeg* segs, uint32_t seg_count,
                              uint32_t total_N, uint32_t K, const __nv_bfloat16* x, uint32_t M) {
    if (!segs || !seg_count || seg_count > 4 || !x || !M || M > 16 || !K) return false;
    uint64_t rows = 0;
    unsigned tiles = 0;
    bool tc = detail::aligned(x) && K % 16 == 0;
    MultiSeg args[4]{};
    for (unsigned i = 0; i < seg_count; ++i) {
        const auto s = segs[i];
        if (!s.w || !s.N || !s.out) return false;
        rows += s.N;
        tiles += (s.N - 1) / 32 + 1;
        tc &= detail::aligned(s.w);
        args[i] = s;
    }
    if (rows != total_N) return false;
    if (!tc) {
        for (unsigned i = 0; i < seg_count; ++i)
            if (!launch_gemm(st, sms, args[i].w, x, M, args[i].N, K, args[i].out)) return false;
        return true;
    }
    const detail::Batch batch{args[0], args[1], args[2], args[3]};
    detail::decode<__nv_bfloat16, false, true><<<tiles, 128, 0, st>>>(nullptr, nullptr, x, M, 0, K, nullptr, batch);
    return cudaGetLastError() == cudaSuccess;
}
} // namespace hdlab::bf16_tc
