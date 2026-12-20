#pragma once
#include "fitq10_sm80.cuh"

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST) && defined(__CUDACC__)
namespace hdlab::fitq10::sm80 {
// Keep scratch live until integer_mma consumes it with prequantized=true
// and out.splits. Order the streams explicitly if the consumer moves.
DispatchStatus launch_prequant_rht(MatrixView input, const SegTab& table, Workspace scratch,
                                   LaunchOptions options, PrequantPlan& out);
}
#endif
