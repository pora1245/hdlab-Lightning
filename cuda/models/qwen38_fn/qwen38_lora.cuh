#pragma once
#include "qwen38_lora.hpp"
#include <cuda_runtime.h>
namespace hdlab::qwen38::lora {
inline const Pair *load(const Plan &plan, uint8_t *base) {
    auto actual = visit(plan.spec, [&](uint64_t off, const safetensors::TensorView *t, const Pair *table,
                                       uint64_t bytes) {
        check(off + bytes <= plan.bytes);
        const void *src = table;
        std::vector<uint16_t> converted;
        if (t) {
            using D = safetensors::Dtype;
            const auto count = t->numel();
            if (t->dtype != D::BF16)
                converted.resize(count);
            for (size_t j = 0; j < count; ++j) {
                uint16_t bits;
                if (t->dtype == D::BF16)
                    bits = quant::load16(t->data + j * 2);
                else {
                    float value = t->dtype == D::F16 ? quant::from_fp16(quant::load16(t->data + j * 2))
                                                    : quant::as_float(quant::load32(t->data + j * 4));
                    bits = converted[j] = quant::to_bf16(value);
                }
                check((bits & 0x7f80) != 0x7f80, "LoRA weight is NaN, Inf or overflows BF16");
            }
            src = converted.empty() ? static_cast<const void *>(t->data) : converted.data();
        }
        check(cudaMemcpy(base + off, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        return reinterpret_cast<const uint16_t *>(base + off);
    });
    check(actual.bytes == plan.bytes && actual.max_rank == plan.max_rank && actual.mask == plan.mask &&
          actual.has_full_qg == plan.has_full_qg);
    return reinterpret_cast<const Pair *>(base);
}
struct Rows {
    const Pair *table{};
    uint16_t *slots{};
    float *scales{}, *tmp{};
    unsigned pitch{};
};
// Compact independent projections sharing x. Each gets a disjoint rank slice.
struct Group {
    static constexpr unsigned capacity = 4;
    struct Target {
        float *y;
        unsigned index, first, end;
    } targets[capacity];
};
// Reuse each four-weight load across the active rows of one slot.
template <unsigned lanes, unsigned height>
__device__ __forceinline__ void dot_rows(float (&sum)[height], unsigned mask, const uint16_t *w,
                                         const float *x, unsigned pitch, unsigned size) {
    unsigned lane = threadIdx.x % lanes;
    unsigned packed = 0;
    if (!(uintptr_t(w) & 7) && !(uintptr_t(x) & 15) && (height == 1 || !(pitch & 3))) {
        packed = size & ~3u;
        for (unsigned j = lane * 4; j < packed; j += lanes * 4) {
            uint2 bits = *reinterpret_cast<const uint2 *>(w + j);
            float a = quant::from_bf16(uint16_t(bits.x)), b = quant::from_bf16(bits.x >> 16);
            float c = quant::from_bf16(uint16_t(bits.y)), d = quant::from_bf16(bits.y >> 16);
#pragma unroll
            for (unsigned t = 0; t < height; ++t) {
                if (!(mask & (1u << t)))
                    continue;
                float4 v = *reinterpret_cast<const float4 *>(x + t * pitch + j);
                sum[t] = fmaf(a, v.x, sum[t]);
                sum[t] = fmaf(b, v.y, sum[t]);
                sum[t] = fmaf(c, v.z, sum[t]);
                sum[t] = fmaf(d, v.w, sum[t]);
            }
        }
    }
    // Also covers unaligned columns and arbitrary adapter ranks.
    for (unsigned j = packed + lane; j < size; j += lanes) {
        float weight = quant::from_bf16(w[j]);
#pragma unroll
        for (unsigned t = 0; t < height; ++t)
            if (mask & (1u << t))
                sum[t] = fmaf(weight, x[t * pitch + j], sum[t]);
    }
}
static __global__ void lora_a_kernel(Rows rows, const __grid_constant__ Group group, const float *x, unsigned in) {
    const unsigned index = group.targets[blockIdx.z].index;
    unsigned row = blockIdx.y, r = blockIdx.x;
    unsigned slot = rows.slots[row];
    if (!slot || rows.scales[row] == 0)
        return;
    auto w = rows.table[(slot - 1) * stride + index];
    if (r >= pair_rank(w.rank))
        return;
    float sums[1]{};
    dot_rows<128>(sums, 1, w.a + r * in, x + row * in, in, in);
    float sum = sums[0];
    for (int i = 16; i; i /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, i);
    __shared__ float partial[4];
    if (!(threadIdx.x % 32))
        partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (!threadIdx.x)
        rows.tmp[(blockIdx.z * gridDim.y + row) * rows.pitch + r] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
}
static __global__ void lora_b_add_kernel(Rows rows, const __grid_constant__ Group group, unsigned cols) {
    unsigned row = blockIdx.y, col = blockIdx.x * 32 + threadIdx.x / 4, lane = threadIdx.x % 4;
    if (col >= cols)
        return;
    unsigned k = 0;
    while (col >= group.targets[k].end)
        ++k;
    auto [y, index, first, end] = group.targets[k];
    unsigned j = col - first, out = end - first;
    bool qg = index % Count == Query;
    unsigned slot = rows.slots[row];
    float sc = rows.scales[row];
    if (!slot || sc == 0)
        return;
    auto w = rows.table[(slot - 1) * stride + index];
    unsigned rank = pair_rank(w.rank);
    bool legacy = qg && !pair_full_qg(w.rank);
    if (!rank || (legacy && j >= qg_width / 2))
        return;
    float sums[1]{};
    dot_rows<4>(sums, 1, w.b + j * rank, rows.tmp + (k * gridDim.y + row) * rows.pitch, rows.pitch, rank);
    float sum = sums[0];
    for (int i = 2; i; i /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, i, 4);
    if (!lane)
        y[row * (qg ? qg_width : out) + j + (legacy ? j / 256 * 256 : 0)] += sc * w.scaling * sum;
}
constexpr unsigned tile_rows = 8;

// The first height lanes hold the tile's row metadata. Each iteration removes
// every row sharing the first remaining active slot.
template <unsigned height> struct RowTile {
    unsigned slot = 0;
    float scale = 0;
    unsigned remaining;

    __device__ RowTile(Rows rows, unsigned row0, unsigned n) {
        unsigned lane = threadIdx.x % 32;
        if (lane < height && row0 + lane < n) {
            slot = rows.slots[row0 + lane];
            scale = rows.scales[row0 + lane];
        }
        remaining = __ballot_sync(0xffffffff, slot && scale != 0);
    }
    __device__ unsigned next(unsigned &mask) {
        unsigned id = __shfl_sync(0xffffffff, slot, __ffs(remaining) - 1);
        mask = remaining & __ballot_sync(0xffffffff, slot == id);
        remaining &= ~mask;
        return id;
    }
};

static __global__ void lora_a_tiled_kernel(Rows rows, const __grid_constant__ Group group, const float *x,
                                           unsigned in, unsigned n) {
    unsigned row0 = blockIdx.y * tile_rows, r = blockIdx.x;
    RowTile<tile_rows> tile(rows, row0, n);
    __shared__ float partial[tile_rows][4];
    while (tile.remaining) {
        unsigned mask;
        unsigned slot = tile.next(mask);
        auto w = rows.table[(slot - 1) * stride + group.targets[blockIdx.z].index];
        if (r >= pair_rank(w.rank))
            continue;
        float sum[tile_rows]{};
        dot_rows<128>(sum, mask, w.a + r * in, x + row0 * in, in, in);
#pragma unroll
        for (unsigned t = 0; t < tile_rows; ++t) {
            if (!(mask & (1u << t)))
                continue;
            for (int i = 16; i; i /= 2)
                sum[t] += __shfl_down_sync(0xffffffff, sum[t], i);
            if (!(threadIdx.x % 32))
                partial[t][threadIdx.x / 32] = sum[t];
        }
        __syncthreads();
        // Disjoint masks never reuse a partial row.
        unsigned t = threadIdx.x;
        if (t < tile_rows && (mask & (1u << t))) {
            auto p = partial[t];
            rows.tmp[(blockIdx.z * n + row0 + t) * rows.pitch + r] = (p[0] + p[1]) + (p[2] + p[3]);
        }
    }
}

static __global__ void lora_b_add_tiled_kernel(Rows rows, const __grid_constant__ Group group, unsigned n) {
    unsigned row0 = blockIdx.y * tile_rows, lane = threadIdx.x % 4;
    RowTile<tile_rows> tile(rows, row0, n);
    if (!tile.remaining)
        return;
    // All projection widths are multiples of 16, so the CTA shares one target.
    unsigned col = blockIdx.x * 16 + threadIdx.x / 4, k = 0;
    while (col >= group.targets[k].end)
        ++k;
    auto [y, index, first, end] = group.targets[k];
    unsigned out = end - first;
    bool qg = index % Count == Query;
    while (tile.remaining) {
        unsigned mask;
        unsigned slot = tile.next(mask);
        auto w = rows.table[(slot - 1) * stride + index];
        unsigned rank = pair_rank(w.rank);
        bool legacy = qg && !pair_full_qg(w.rank);
        // Each 16-column block lies entirely on one side of the legacy boundary.
        if (!rank || (legacy && col - first >= qg_width / 2))
            continue;
        unsigned j = col - first;
        float sum[tile_rows]{};
        dot_rows<4>(sum, mask, w.b + j * rank, rows.tmp + (k * n + row0) * rows.pitch, rows.pitch, rank);
#pragma unroll
        for (unsigned t = 0; t < tile_rows; ++t) {
            if (!(mask & (1u << t)))
                continue;
            for (int i = 2; i; i /= 2)
                sum[t] += __shfl_down_sync(0xffffffff, sum[t], i, 4);
            float sc = __shfl_sync(0xffffffff, tile.scale, t);
            unsigned row = row0 + t;
            if (!lane)
                y[row * (qg ? qg_width : out) + j + (legacy ? j / 256 * 256 : 0)] += sc * w.scaling * sum[t];
        }
    }
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool Tail>
__device__ __forceinline__ unsigned activation_pair(const float *x, unsigned pitch, unsigned t,
                                                    unsigned mask, unsigned k, unsigned size) {
    if (!(mask & (1u << t)) || (Tail && k >= size))
        return 0;
    const float *p = x + t * pitch + k;
    float hi = Tail && k + 1 >= size ? 0.f : p[1];
    unsigned bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(hi), "f"(p[0]));
    return bits;
}

template <bool Tail>
__device__ __forceinline__ unsigned weight_pair(const uint16_t *w, unsigned k, unsigned size) {
    if constexpr (Tail) {
        if (k >= size)
            return 0;
        // Odd ranks can also misalign every other weight row.
        return unsigned(w[k]) | (k + 1 < size ? unsigned(w[k + 1]) << 16 : 0u);
    }
    return *reinterpret_cast<const unsigned *>(w + k);
}

// As in bf16_tc_gemm.cuh, A advances by 8 rows before advancing by 8 K.
// One contiguous weight row supplies a column of the transposed B operand.
template <bool Tail = false>
__device__ __forceinline__ void lora_mma(float (&d)[4], const float *x, unsigned pitch, unsigned mask,
                                         const uint16_t *weights, unsigned size, unsigned k) {
    unsigned t = threadIdx.x % 32 / 4;
    k += threadIdx.x % 4 * 2;
    const uint16_t *w = weights + t * size;
    unsigned a0 = activation_pair<Tail>(x, pitch, t, mask, k, size);
    unsigned a1 = activation_pair<Tail>(x, pitch, t + 8, mask, k, size);
    unsigned a2 = activation_pair<Tail>(x, pitch, t, mask, k + 8, size);
    unsigned a3 = activation_pair<Tail>(x, pitch, t + 8, mask, k + 8, size);
    unsigned b0 = weight_pair<Tail>(w, k, size), b1 = weight_pair<Tail>(w, k + 8, size);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

static __global__ void lora_a_tc_kernel(Rows rows, const __grid_constant__ Group group, const float *x,
                                        unsigned in, unsigned n) {
    unsigned row0 = blockIdx.y * 16, r0 = blockIdx.x * 8;
    RowTile<16> tile(rows, row0, n);
    if (!tile.remaining)
        return;
    unsigned active = tile.remaining, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    x += row0 * in;
    float *tmp = rows.tmp + (blockIdx.z * n + row0) * rows.pitch;
    while (tile.remaining) {
        unsigned mask;
        unsigned slot = tile.next(mask);
        auto w = rows.table[(slot - 1) * stride + group.targets[blockIdx.z].index];
        unsigned rank = pair_rank(w.rank);
        if (r0 >= rank)
            continue;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (mask == active && r0 + 8 <= rank && !(in & 15)) {
            float d[4]{};
            for (unsigned k = warp * 16; k < in; k += 64)
                lora_mma(d, x, in, mask, w.a + r0 * in, in, k);
            __shared__ float smem[4][16][8];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                smem[warp][lane / 4 + i / 2 * 8][lane % 4 * 2 + i % 2] = d[i];
            __syncthreads();
            unsigned t = threadIdx.x / 8, c = threadIdx.x % 8;
            if (mask & (1u << t))
                tmp[t * rows.pitch + r0 + c] = (smem[0][t][c] + smem[1][t][c]) +
                                               (smem[2][t][c] + smem[3][t][c]);
            return;
        }
#endif
        // One warp per rank, including partial tiles and mixed adapters.
        for (unsigned r = r0 + warp; r < r0 + 8 && r < rank; r += 4) {
            for (unsigned bits = mask; bits; bits &= bits - 1) {
                unsigned t = __ffs(bits) - 1;
                float sum[1]{};
                dot_rows<32>(sum, 1, w.a + r * in, x + t * in, in, in);
                for (int i = 16; i; i /= 2)
                    sum[0] += __shfl_down_sync(0xffffffff, sum[0], i);
                if (!lane)
                    tmp[t * rows.pitch + r] = sum[0];
            }
        }
    }
}

static __global__ void lora_b_add_tc_kernel(Rows rows, const __grid_constant__ Group group, unsigned n) {
    unsigned row0 = blockIdx.y * 16, col0 = blockIdx.x * 16;
    RowTile<16> tile(rows, row0, n);
    if (!tile.remaining)
        return;
    unsigned active = tile.remaining, target = 0;
    while (col0 >= group.targets[target].end)
        ++target;
    auto [y, index, first, end] = group.targets[target];
    unsigned j0 = col0 - first, warp_col = j0 + threadIdx.x / 32 * 8;
    bool qg = index % Count == Query;
    unsigned out = qg ? qg_width : end - first;
    const float *tmp = rows.tmp + (target * n + row0) * rows.pitch;
    while (tile.remaining) {
        unsigned mask;
        unsigned slot = tile.next(mask);
        auto w = rows.table[(slot - 1) * stride + index];
        unsigned rank = pair_rank(w.rank);
        bool legacy = qg && !pair_full_qg(w.rank);
        // Both the legacy limit and each interleaved gate start on tile boundaries.
        if (!rank || (legacy && j0 >= qg_width / 2))
            continue;
        unsigned offset = legacy ? j0 / 256 * 256 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (mask == active) {
            float d[4]{};
            const uint16_t *b = w.b + warp_col * rank;
            for (unsigned k = 0; k < rank; k += 16) {
                if (!(rank & 1) && k + 16 <= rank)
                    lora_mma(d, tmp, rows.pitch, mask, b, rank, k);
                else
                    lora_mma<true>(d, tmp, rows.pitch, mask, b, rank, k);
            }
            unsigned j = warp_col + threadIdx.x % 4 * 2;
#pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                unsigned t = threadIdx.x % 32 / 4 + i * 8;
                float sc = __shfl_sync(0xffffffff, tile.scale, t);
                if (mask & (1u << t)) {
                    float *dst = y + (row0 + t) * out + j + offset;
                    dst[0] += sc * w.scaling * d[2 * i];
                    dst[1] += sc * w.scaling * d[2 * i + 1];
                }
            }
            return;
        }
#endif
        unsigned j = j0 + threadIdx.x / 4;
        for (unsigned bits = mask; bits; bits &= bits - 1) {
            unsigned t = __ffs(bits) - 1;
            float sum[1]{};
            dot_rows<4>(sum, 1, w.b + j * rank, tmp + t * rows.pitch, rows.pitch, rank);
            for (int i = 2; i; i /= 2)
                sum[0] += __shfl_down_sync(0xffffffff, sum[0], i, 4);
            float sc = __shfl_sync(0xffffffff, tile.scale, t);
            if (!(threadIdx.x % 4))
                y[(row0 + t) * out + j + offset] += sc * w.scaling * sum[0];
        }
    }
}

inline bool apply_group(cudaStream_t st, Rows rows, unsigned n, unsigned layer, unsigned mask,
                        const float *x, std::initializer_list<std::pair<Module, float *>> outputs,
                        bool full_qg_grid = false) {
    Group group{};
    unsigned count = 0, cols = 0;
    unsigned in = 0;
    for (auto [m, y] : outputs) {
        if (!(mask & (1u << m)))
            continue;
        if (count == Group::capacity || (count && shapes[m].in != in) || shapes[m].out % 16)
            return false;
        in = shapes[m].in;
        unsigned width = m == Query && full_qg_grid ? qg_width : shapes[m].out;
        group.targets[count++] = {y, layer * Count + m, cols, cols + width};
        cols += width;
    }
    if (!count)
        return true;
    if (n < tile_rows) {
        lora_a_kernel<<<dim3(rows.pitch, n, count), 128, 0, st>>>(rows, group, x, in);
        lora_b_add_kernel<<<dim3((cols + 31) / 32, n), 128, 0, st>>>(rows, group, cols);
    } else {
        unsigned tiles = (n + tile_rows - 1) / tile_rows;
        unsigned tiles16 = (n + 15) / 16;
        if (n >= 64)
            lora_a_tc_kernel<<<dim3((rows.pitch + 7) / 8, tiles16, count), 128, 0, st>>>(rows, group, x, in, n);
        else
            lora_a_tiled_kernel<<<dim3(rows.pitch, tiles, count), 128, 0, st>>>(rows, group, x, in, n);
        if (n >= 16)
            lora_b_add_tc_kernel<<<dim3(cols / 16, tiles16), 64, 0, st>>>(rows, group, n);
        else
            lora_b_add_tiled_kernel<<<dim3(cols / 16, tiles), 64, 0, st>>>(rows, group, n);
    }
    return cudaGetLastError() == cudaSuccess;
}
inline bool apply(cudaStream_t st, Rows rows, unsigned n, unsigned layer, Module m, const float *x,
                  float *y, bool full_qg_grid = false) {
    return apply_group(st, rows, n, layer, 1u << m, x, {{m, y}}, full_qg_grid);
}
} // namespace hdlab::qwen38::lora
