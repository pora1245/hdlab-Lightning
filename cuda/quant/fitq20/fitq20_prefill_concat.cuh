// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_s8_imma.cuh"

namespace hdlab::fitq20::prefill::s8 {
// Adjacent, unequal output planes with one prequantized input. Expanded
// weights are contiguous, but each output retains its own basis and stride.
template<class Batch,class Finish>
__global__ __launch_bounds__(256,2)
void dense_concat(const __grid_constant__ Batch batch,const int8_t* weights) {
    __shared__ Panel<false,3> s;
    const unsigned col=128*blockIdx.x,row=128*blockIdx.y,split=batch.group[0].weight.rows;
    const auto& g=batch.group[col>=split];
    const auto& a=batch.a[0];
    product(s,{a.xq+size_t(row)*a.cols,weights+size_t(col)*a.cols,nullptr,
               a.cols,min(128u,a.rows-row)},Finish{&g,&a,row,col>=split ? col-split : col});
}
} // namespace hdlab::fitq20::prefill::s8
