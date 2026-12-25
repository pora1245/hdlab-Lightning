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
inline unsigned sampling_parts(unsigned rows) {
    return rows <= 4 ? 64 : rows <= 256 ? 256 / rows : 1;
}
cudaError_t launch_sample_parallel(const SampleInput*, const SampleBuffers*, SampleOutput*,
                                   SampleStatus*, unsigned rows, cudaStream_t, bool has_proposal = true);
} // namespace hdlab
