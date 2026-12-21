#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
"${NVCC:-nvcc}" -std=c++20 -gencode=arch=compute_80,code=sm_80 -O2 --fmad=false --ftz=false \
    -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off,-pthread -Iinclude -Icuda \
    -DHDLAB_HAS_CUDA=1 -DHDLAB_ENABLE_QUANT_FITQ10=1 \
    cuda/core/platform_os.cpp cuda/quant/fitq10/fitq10_{loader.cpp,decode.cpp,kernels.cu} tests/quant/test_prefill_u8_gpu.cu \
    -o "$work/parity"
"$work/parity"

"${NVCC:-nvcc}" -std=c++20 -gencode=arch=compute_80,code=sm_80 -O2 --fmad=true --ftz=false \
    -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=fast,-pthread -Iinclude -Icuda \
    -DHDLAB_HAS_CUDA=1 -DHDLAB_ENABLE_QUANT_FITQ10=1 -DHDLAB_FAST_FMAD=1 -DHDLAB_TEST_DENSE_128T=1 \
    cuda/core/platform_os.cpp cuda/quant/fitq10/fitq10_{loader.cpp,decode.cpp,kernels.cu} tests/quant/test_prefill_u8_gpu.cu \
    -o "$work/h128"
for mode in 0 1; do
    HDLAB_TOLERANCE_MODE=1 HDLAB_FWHT_INTERLEAVE=1 HDLAB_GATE128_FAST=1 HDLAB_H128_HALF2=$mode \
        "$work/h128" "$work/reference.bin"
done
