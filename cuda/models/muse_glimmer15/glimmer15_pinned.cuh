#pragma once
#include <cuda_runtime.h>

namespace hdlab::glimmer15 {
// Fixed-size DMA storage. Lifetime is bounded by init/cleanup, including
// partial initialization failures. The owner drains its stream before reset.
template<class T>
struct PinnedArray {
    T* ptr{};
    PinnedArray() = default;
    PinnedArray(const PinnedArray&) = delete;
    ~PinnedArray() { reset(); }
    void reset() {
        if (ptr) cudaFreeHost(ptr);
        ptr = nullptr;
    }
    bool allocate(size_t n) {
        reset();
        return !n || cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocDefault) == cudaSuccess;
    }
    T* data() { return ptr; }
    T& operator[](size_t i) { return ptr[i]; }
};
} // namespace hdlab::glimmer15
