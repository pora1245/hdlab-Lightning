#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HDLAB_HD __host__ __device__ __forceinline__
#else
#define HDLAB_HD inline
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "FITQ10/SM80 kernels require NVIDIA Ampere (sm_80) or newer"
#endif

namespace hdlab {

enum class ExecMode : uint32_t { Strict, Fast };

inline constexpr unsigned sm_arch = 80;
inline constexpr int sm80_carveout_percent = 75; // 132 KiB SMEM / 60 KiB L1
inline constexpr unsigned warp_width = 32;
inline constexpr unsigned max_cta_threads = 1024;
inline constexpr unsigned page_tokens = 64;

// The host test build measures the compiled core objects before building tests.
#ifdef HDLAB_CORE_BSS_BYTES
static_assert(HDLAB_CORE_BSS_BYTES == 0, "Core scratch must use arena workspace, never .bss");
#endif

HDLAB_HD constexpr uint32_t smem_stride_u32(uint32_t w) {
    return w + ((w % 8u == 0u) ? 4u : 0u);
}
HDLAB_HD constexpr unsigned lane_id(unsigned thread) { return thread % warp_width; }
HDLAB_HD constexpr unsigned warp_id(unsigned thread) { return thread / warp_width; }
HDLAB_HD constexpr bool valid_cta(unsigned threads) {
    return threads && threads <= max_cta_threads && lane_id(threads) == 0;
}
// Hopper (sm_90) and Blackwell (sm_100/103/120/121) ptxas in CUDA 13 needs a few
// extra registers on tight SM80 launch bounds. Relax min-CTA bounds only on sm_90+
// so sm_80/86/87/89 machine code stays untouched while eliminating sm_90+ spills.
HDLAB_HD constexpr unsigned sm90_relax_blocks(unsigned blocks, [[maybe_unused]] unsigned delta = 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return blocks > delta ? blocks - delta : 1u;
#else
    return blocks;
#endif
}
#ifdef __CUDACC__
// Configure once at initialization. Only larger kernels need the dynamic SMEM opt-in.
inline cudaError_t configure_sm80_kernel_attrs(const void* fn, std::size_t dynamic_smem_bytes) {
    if (!fn || dynamic_smem_bytes > INT_MAX) return cudaErrorInvalidValue;
    const auto status = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             sm80_carveout_percent);
    if (status != cudaSuccess || dynamic_smem_bytes <= 48u * 1024u) return status;
    return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(dynamic_smem_bytes));
}

__device__ __forceinline__ unsigned cta_thread() {
    return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
}
#endif

HDLAB_HD constexpr bool power_of_two(uint64_t x) { return x && !(x & (x - 1)); }
HDLAB_HD constexpr bool checked_add(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > UINT64_MAX - a) return false;
    out = a + b;
    return true;
}
HDLAB_HD constexpr bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (a && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}
HDLAB_HD constexpr bool align_up(uint64_t bytes, uint64_t alignment, uint64_t& out) {
    uint64_t sum = 0;
    if (!power_of_two(alignment) || !checked_add(bytes, alignment - 1, sum)) return false;
    out = sum & ~(alignment - 1);
    return true;
}
HDLAB_HD constexpr uint64_t ceil_div(uint64_t x, uint64_t divisor) {
    return x / divisor + (x % divisor != 0);
}
HDLAB_HD constexpr bool fits(uint64_t start, uint64_t size, uint64_t capacity) {
    return start <= capacity && size <= capacity - start;
}

} // namespace hdlab
