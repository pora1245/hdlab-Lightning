// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_s8_imma.cuh"
#include "quant/fitq20/fitq20_dense_lt_core.cuh"

namespace hdlab::fitq20::gpu {
struct DenseFinish {
    const DenseGroup* group;
    const RhtA8Rows* a;
    unsigned first, col;
    __device__ void operator()(unsigned i, int4 z, int4) const {
        const unsigned j=col+4*(threadIdx.x%32), row=first+i;
        auto* dst=static_cast<__nv_bfloat16*>(group->output.data)+size_t(row)*(group->output.stride_bytes/2);
        pf::store_bf16x4(dst+j,s8_result(group->weight,*a,row,j,z));
    }
};
} // namespace hdlab::fitq20::gpu
