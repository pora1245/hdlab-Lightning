#pragma once
#include "sampling_ops.hpp"
#include <cuda_runtime_api.h>
#include <cstdlib>

namespace hdlab {
inline bool parallel_sampler_enabled() {
    static const bool enabled = [] {
        const char* s = std::getenv("HDLAB_PARALLEL_SAMPLER");
        return !s || s[0] != '0';
    }();
    return enabled;
}

// Each row owns a disjoint Candidate span. Smaller spans use a block-local
// selection path. No host reads of device descriptors, including in capture.
inline unsigned sampling_parts(unsigned rows, unsigned sms = 0) {
    const unsigned cap = rows <= 4 ? 64 : rows <= 256 ? 256 / rows : 1;
    if (!sms || !rows || rows > 256) return cap;
    const unsigned waves = rows * cap / sms;
    // Avoid losing more than a quarter of the available parallelism.
    const unsigned parts = waves * sms / rows;
    return parts * 4 >= cap * 3 ? parts : cap;
}
cudaError_t launch_sample_parallel(const SampleInput*, const SampleBuffers*, SampleOutput*,
                                   SampleStatus*, unsigned rows, cudaStream_t, bool has_proposal = true,
                                   unsigned sms = 0);
} // namespace hdlab
