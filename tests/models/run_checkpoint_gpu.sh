#!/usr/bin/env bash
# Explicit GPU-only numerical gate. compile_sm80.sh stays compile-only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(mktemp -d /tmp/hdlab-checkpoint-gpu.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"
nvcc=${NVCC:-nvcc}
flags=(-std=c++20 -gencode=arch=compute_80,code=sm_80 --fmad=false --ftz=false -O2
       -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off,-pthread
       -Iinclude -Icuda -DHDLAB_HAS_CUDA=1 -DHDLAB_QWEN38_SCALED_TEST=1
       -DHDLAB_ENABLE_MODEL_QWEN38=1 -DHDLAB_ENABLE_QUANT_FITQ10=1
       -DHDLAB_ENABLE_VISION=1 -DHDLAB_ENABLE_DRAFTER=1)
sources=(cuda/core/{platform_os,timetable,static_arena,staging_ring,sampling_ops,verify_rollback,tap_vision_hooks}.cpp
         cuda/abi/abi_shim.cpp cuda/table_store/{tiered_table_store,io_uring_reader}.cpp
         cuda/quant/fitq10/fitq10_{loader.cpp,decode.cpp,kernels.cu}
         cuda/capabilities/{vision/vision_encoder,drafter/drafter_suite}.cpp
         cuda/models/registry.cpp cuda/models/qwen38_fn/qwen38_{descriptor,driver,ops,weights}.cpp
         cuda/models/qwen38_fn/qwen38_{kernels,forward}.cu tests/models/test_checkpoint.cpp)
for src in "${sources[@]}"; do
    lang=c++
    case "$src" in
        *.cu|cuda/core/sampling_ops.cpp|cuda/core/staging_ring.cpp|cuda/core/tap_vision_hooks.cpp|\
        cuda/table_store/tiered_table_store.cpp|cuda/capabilities/*/*.cpp) lang=cu ;;
    esac
    "$nvcc" "${flags[@]}" -x "$lang" -c "$src" -o "$work/$(basename "$src").o"
done
"$nvcc" "${flags[@]}" -cudart shared "$work"/*.o -o "$work/checkpoint"
gcc -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC ci/preload_alloc_guard.c -ldl -o "$work/device.so"
g++ -std=c++20 -O2 -Wall -Wextra -Werror -shared -fPIC tests/models/guard.cpp -o "$work/host.so"
python3 -B tests/models/checkpoint.py "$work/assets"
python3 -B tests/models/oracle.py "$work/assets"
CUDA_MODULE_LOADING=EAGER LD_PRELOAD="$work/device.so:$work/host.so" "$work/checkpoint" "$work/assets"
