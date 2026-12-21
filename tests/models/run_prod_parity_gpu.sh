#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(mktemp -d /tmp/hdlab-prod-parity.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"
nvcc=${NVCC:-nvcc}
flags=(-std=c++20 -gencode=arch=compute_80,code=sm_80 --fmad=false --ftz=false -O2
       -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off,-pthread
       -Iinclude -Icuda -DHDLAB_HAS_CUDA=1 -DHDLAB_ENABLE_MODEL_QWEN38=1
       -DHDLAB_ENABLE_QUANT_FITQ10=1 -DHDLAB_ENABLE_VISION=1 -DHDLAB_ENABLE_DRAFTER=1)
model=cuda/models/qwen38_fn
test_src=tests/models/test_prod_parity_gpu.cu
compile() {
    local dir=$1 src=$2 lang=c++
    shift 2
    case "$src" in
        *.cu|cuda/core/sampling_ops.cpp|cuda/core/staging_ring.cpp|cuda/core/tap_vision_hooks.cpp|\
        cuda/table_store/tiered_table_store.cpp|cuda/capabilities/*/*.cpp) lang=cu ;;
    esac
    local ptxas=()
    if [[ $lang == cu ]]; then ptxas=(-Xptxas=-v); fi
    local obj="$work/$dir/${src##*/}.o"
    "$nvcc" "${flags[@]}" "$@" -x "$lang" "${ptxas[@]}" -c "$src" -o "$obj" >"$obj.log" 2>&1 ||
        { cat "$obj.log" >&2; exit 1; }
    if grep -Ei 'warning[: ]|[1-9][0-9]* bytes (stack frame|spill stores|spill loads|gmem)' "$obj.log"; then
        echo "Unexpected compiler diagnostics in $src" >&2
        exit 1
    fi
}
mkdir "$work"/{common,prod,graph,gdn32}
for src in cuda/core/{platform_os,timetable,static_arena,staging_ring,sampling_ops,verify_rollback,tap_vision_hooks}.cpp \
           cuda/table_store/{tiered_table_store,io_uring_reader}.cpp \
           cuda/quant/fitq10/fitq10_{loader.cpp,decode.cpp,kernels.cu} \
           cuda/capabilities/{vision/vision_encoder,drafter/drafter_suite}.cpp; do
    compile common "$src"
done
for mode in prod graph; do
    defs=(-DHDLAB_QWEN38_PROD_PARITY=1)
    if [[ $mode == graph ]]; then
        defs=(-DHDLAB_QWEN38_SCALED_TEST=1 -DPROD_PARITY_GRAPH_TEST=1)
    fi
    for src in cuda/abi/abi_shim.cpp cuda/models/registry.cpp \
               "$model"/qwen38_{descriptor,driver,ops,weights}.cpp "$model"/qwen38_{kernels,forward}.cu "$test_src"; do
        compile "$mode" "$src" "${defs[@]}"
    done
    "$nvcc" "${flags[@]}" -cudart shared "$work/common/"*.o "$work/$mode/"*.o -o "$work/$mode.bin" -ldl
done
# The shipped model uses 48 value heads. Also qualify the requested 32-head
# geometry in isolation, keeping all objects within each binary consistent.
for src in "$model/qwen38_kernels.cu" "$test_src"; do
    compile gdn32 "$src" -DHDLAB_QWEN38_TEST_GDN32=1
done
"$nvcc" "${flags[@]}" -cudart shared "$work/common/sampling_ops.cpp.o" "$work/gdn32/"*.o -o "$work/gdn32.bin"
gcc -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC ci/preload_alloc_guard.c -ldl -o "$work/device.so"
python3 -B tests/models/checkpoint.py "$work/assets"
export CUDA_MODULE_LOADING=EAGER
# Respect an existing container/device mapping. Select GPU 3 on an unmapped host.
if [[ -z ${NVIDIA_VISIBLE_DEVICES:-} || ${NVIDIA_VISIBLE_DEVICES} == all ]]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-3}
fi
"$work/gdn32.bin"
"$work/prod.bin"
LD_PRELOAD="$work/device.so" "$work/graph.bin" "$work/assets"
