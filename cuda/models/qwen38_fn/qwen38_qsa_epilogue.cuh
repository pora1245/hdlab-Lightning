#pragma once
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST) && defined(__CUDACC__)
#include "qwen38_sm80.cuh"
#include "quant/fitq10/fitq10_sm80.cuh"

namespace hdlab::qwen38 {
struct QsaEpilogue {
    fitq10::sm80::PrequantPlan plan{};
    const uint8_t* signs{};
    bool short_decode{};
    bool produced{};
};

void configure_qsa_splits();
const void* qsa_epilogue_kernel_ptr();
cudaError_t launch_attention_epi(const BatchRow*,unsigned,unsigned,const Selection*,const float*,
                                 float*,const float*,RhtKvPolicy,cudaStream_t,void*,uint64_t,
                                 bool,bool,unsigned,const BatchRow*,QsaEpilogue&);
}
#endif
