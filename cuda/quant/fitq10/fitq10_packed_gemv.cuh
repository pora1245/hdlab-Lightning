#pragma once

// Included inside hdlab::fitq10::sm80 after fitq10_plain8_gemv.cuh.
// Shared 3-stage cp.async DP4A GEMV for dense t4, t5 and t6 projections at n <= 4
// (non-SwiGLU, rot_out <= 128, full 128-row chunks). Accelerates Qwen3.8-FN t6 attention,
// GLM-5.3-Flash t5/t6 attention (~88% of layers), DeepSeek-V4.1-Flash, DSpark t5, and TP shards.
template<Code C, unsigned N>
struct alignas(16) PackedBank {
    static_assert(C == Code::t4 || C == Code::t5 || C == Code::t6);
    static_assert(N == 1 || N == 4 || N == 8);
    uint32_t tile[32][stride_u32(tile_words(C))];
    uint32_t x[N][16];
};

template<Code C, unsigned N>
union PackedStage {
    PackedBank<C, N> bank[3];
    float exchange[128];
    int reduce[128];
};

template<Code C, unsigned N, unsigned Threads>
__device__ __forceinline__ void packed_fetch(PackedBank<C, N>& bank, const Sm80Weight& w,
                                             unsigned block, RhtRows x, unsigned k, uint64_t policy) {
    constexpr unsigned W = tile_words(C);
    const unsigned tid = threadIdx.x;
    const auto* src = w.data + w.layout.offset(block, k);
#pragma unroll
    for (unsigned i = tid; i < 32 * W / 4; i += Threads)
        stream16_policy(bank.tile[i % 32] + 4 * (i / 32), src + i * 16, policy);
    if (tid < 4 * N) {
        const unsigned t = tid >> 2, sub = tid & 3u;
        const unsigned row = t < x.rows ? t : 0u;
        const uint32_t dst_addr = __cvta_generic_to_shared(bank.x[t] + 4 * sub);
        const void* src_x = x.xq + uint64_t(row) * x.stride + k * 64 + sub * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_addr), "l"(src_x) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<unsigned P>
__device__ __forceinline__ uint32_t packed_t6_word(unsigned prev, unsigned cur, unsigned fine_word) {
    constexpr unsigned mask = 0x0f0f0f0fu;
    const unsigned state = __funnelshift_lc(cur, prev, 8u * (P + 1u));
    const unsigned a = state * K_FITQ10_0(P);
    const unsigned coarse = (a & mask) + ((a >> 4) & mask) + ((state * K_FITQ10_1(P)) & mask);
    const unsigned fine = (fine_word >> (4u * (P & 1u))) & mask;
    return coarse * 4u + fine * 3u;
}

template<Code C>
__device__ __forceinline__ Frag packed_weights(const uint32_t* tile, unsigned row) {
    const unsigned prev = tile[(row + 15u) & 15u], cur = tile[row];
    if constexpr (C == Code::t4) {
        return packed_t4_weights(tile, row);
    } else if constexpr (C == Code::t5) {
        const auto* f = tile + 16u + 3u * (row >> 1);
        const unsigned a = f[0], b = f[1], c = f[2];
        const unsigned tail = ((a >> 6) & 0x03030303u) | ((b >> 4) & 0x0c0c0c0cu) |
                              ((c >> 2) & 0x30303030u);
        const TrellisPair<Code::t5> pair{prev, cur, 0, (row & 1u) ? c : a, (row & 1u) ? tail : b, 0};
        return {pair.template decode<0>(), pair.template decode<1>(),
                pair.template decode<2>(), pair.template decode<3>()};
    } else {
        // tile is 16B-aligned (stride_u32(48)=52); 16+2*row is always 8B-aligned.
        // Single LDS.64 eliminates the 2-way bank conflict on f0/f1 across half-warps.
        const uint2 f = *reinterpret_cast<const uint2*>(tile + 16u + 2u * row);
        return {packed_t6_word<0>(prev, cur, f.x), packed_t6_word<1>(prev, cur, f.x),
                packed_t6_word<2>(prev, cur, f.y), packed_t6_word<3>(prev, cur, f.y)};
    }
}

__device__ __forceinline__ int packed_dot16(int sum, Frag a, const uint32_t* x) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x);
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(sum) : "r"(a.x), "r"(xv.x));
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(sum) : "r"(a.y), "r"(xv.y));
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(sum) : "r"(a.z), "r"(xv.z));
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(sum) : "r"(a.w), "r"(xv.w));
    return sum;
}

// N == 1 uses 256 threads (Sub-Split-2: half 0 owns K16 sub-tiles 0..1, half 1 owns 2..3),
// doubling active warps/SM for the same SMEM footprint. N == 4 keeps 128 threads.
template<Code C, unsigned N, bool Split>
__global__ __launch_bounds__(N == 1 ? 256 : 128, N == 1 ? 4 : 5)
void packed_gemv_kernel(const __grid_constant__ SegTab table, RhtRows x, SplitK split,
                        const uint32_t* skip) {
    if (skip && *skip) return;
    constexpr unsigned Threads = N == 1 ? 256u : 128u;
    __shared__ PackedStage<C, N> stage;
    __shared__ uint32_t last;
    unsigned chunk = blockIdx.x, index = 0;
    while (chunk >= ceil_div(table.segments[index].output.columns, M_CTA)) {
        const auto& prior = table.segments[index++];
        chunk -= ceil_div(prior.output.columns, M_CTA);
        if constexpr (Split)
            split.ws += uint64_t(prior.weight.layout.rows) * x.rows * split.splits;
    }
    const auto& seg = table.segments[index];
    const auto& w = seg.weight;
    const unsigned tid = threadIdx.x;
    const unsigned rtid = Threads == 256u ? (tid & 127u) : tid;
    const unsigned sub_begin = Threads == 256u ? ((tid >> 7) * 2u) : 0u;
    const unsigned sub_end = Threads == 256u ? (sub_begin + 2u) : 4u;
    const unsigned begin = Split ? (x.stride / 64) * blockIdx.z / split.splits : 0u;
    const unsigned end = Split ? (x.stride / 64) * (blockIdx.z + 1) / split.splits : (x.stride / 64);
    int acc[N]{};
    auto consume = [&](const PackedBank<C, N>& b) {
#pragma unroll 1
        for (unsigned sub = sub_begin; sub < sub_end; ++sub) {
            const auto* tile = b.tile[4 * (rtid >> 4) + sub];
            const Frag a = packed_weights<C>(tile, rtid & 15u);
            acc[0] = packed_dot16(acc[0], a, b.x[0] + 4 * sub);
            if constexpr (N > 1) {
#pragma unroll
                for (unsigned t = 1; t < N; ++t)
                    if (x.rows > t) acc[t] = packed_dot16(acc[t], a, b.x[t] + 4 * sub);
            }
        }
    };
    const uint64_t policy = l2_evict_first_policy();
    if (end - begin >= 2u) {
        packed_fetch<C, N, Threads>(stage.bank[0], w, chunk, x, begin, policy);
        packed_fetch<C, N, Threads>(stage.bank[1], w, chunk, x, begin + 1u, policy);
        unsigned cur = 0, refill = 2;
#pragma unroll 1
        for (unsigned k = begin; k < end; ++k) {
            if (k + 1u < end) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 2u < end) packed_fetch<C, N, Threads>(stage.bank[refill], w, chunk, x, k + 2u, policy);
            consume(stage.bank[cur]);
            refill = cur;
            cur = cur == 2u ? 0u : cur + 1u;
        }
    } else if (begin < end) {
        packed_fetch<C, N, Threads>(stage.bank[0], w, chunk, x, begin, policy);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        consume(stage.bank[0]);
    }
    __syncthreads();
    if constexpr (Threads == 256u) {
        if (tid >= M_CTA) stage.reduce[rtid] = acc[0];
        __syncthreads();
        if (tid < M_CTA) acc[0] += stage.reduce[rtid];
        __syncthreads();
    }
    const unsigned r = chunk * M_CTA + rtid;
    const bool valid = tid < M_CTA && r < seg.output.columns;
    if constexpr (Split) {
        if (valid) {
#pragma unroll
            for (unsigned t = 0; t < N; ++t) {
                if (t < x.rows)
                    split.ws[(uint64_t(blockIdx.z) * x.rows + t) * w.layout.rows + r] = acc[t];
            }
        }
        if (!arrive(split.cnt + blockIdx.x, split.splits, last)) return;
        reset_counter(split.cnt + blockIdx.x);
    }
#pragma unroll
    for (unsigned t = 0; t < N; ++t) {
        if (t >= x.rows) break;
        float y = 0.f;
        if (valid) {
            int dot = 0;
            if constexpr (!Split) {
                dot = acc[t];
            } else {
#pragma unroll 4
                for (unsigned k = 0; k < split.splits; ++k)
                    dot += split.ws[(uint64_t(k) * x.rows + t) * w.layout.rows + r];
            }
            y = epi_fitq_rne(dot, x.xsum[t], x.xamax[t], w, r);
        }
        if (tid < M_CTA) y = warp_hadamard(y, w.rot_out);
        for (unsigned step = 32; step < w.rot_out; step *= 2) {
            if (tid < M_CTA) stage.exchange[tid] = y;
            __syncthreads();
            if (tid < M_CTA) {
                const float b = stage.exchange[tid ^ step];
                y = tid & step ? __fsub_rn(b, y) : __fadd_rn(y, b);
            }
            __syncthreads();
        }
        if (valid) {
            if (w.rot_out > 1) y = fneg_if(y, w.data + w.out_offset(), r);
            quant::write_output(seg.output, t, r, y);
        }
    }
}
