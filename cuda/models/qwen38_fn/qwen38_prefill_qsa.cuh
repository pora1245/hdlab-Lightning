#pragma once
#include "qwen38_sm80.cuh"

#ifdef __CUDACC__
namespace hdlab::qwen38 {
// Each resident block leases two score rows, reused across query pairs.
cudaError_t prefill_index(const BatchRow* rows,unsigned n,unsigned layer,const float* index,
                          float* scores,unsigned capacity,Selection* groups,bool bf16,cudaStream_t stream);
}
#endif
