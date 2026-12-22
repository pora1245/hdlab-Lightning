#!/usr/bin/env bash
# Compile, link and inspect the serving library without loading it or probing a device.
set -euo pipefail
export LC_ALL=C
nvcc=${NVCC:-nvcc}
dump=${CUOBJDUMP:-cuobjdump}
if ! command -v "$nvcc" >/dev/null || ! "$nvcc" --version | grep -E 'release 13\.0([, ]|$)'; then
    echo "CUDA 13.0 nvcc is required for the sm_80 build" >&2
    exit 1
fi
nvcc=$(realpath "$(command -v "$nvcc")")
cuda_root=$(dirname "$(dirname "$nvcc")")
if [[ -z ${CUOBJDUMP:-} && -x $cuda_root/bin/cuobjdump ]]; then
    dump="$cuda_root/bin/cuobjdump"
fi
command -v "$dump" >/dev/null || { echo "cuobjdump is required" >&2; exit 1; }
dump=$(realpath "$(command -v "$dump")")

out=${OUT_DIR:-/tmp/hdlab-build-sm80}
mkdir -p -- "$out"
out=$(realpath "$out")
work=$(mktemp -d "$out/build.XXXXXXXX")
if [[ ${KEEP_WORK:-0} != 1 ]]; then
    trap 'rm -rf -- "$work"' EXIT
fi
export TMPDIR="$work"
echo "Build directory: $work (set KEEP_WORK=1 to retain audit evidence)"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

case ${HDLAB_FAST_FMAD-0} in
    0) fmad=false; contract=off ;;
    1) fmad=true; contract=fast ;;
    *) echo "HDLAB_FAST_FMAD must be 0 or 1" >&2; exit 2 ;;
esac
flags=(-gencode=arch=compute_80,code=sm_80 -std=c++20 --fmad="$fmad" --ftz=false -Xptxas=-v -Xcompiler -fPIC
       -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract="$contract",-pthread -O2
       -Iinclude -Icuda -DHDLAB_HAS_CUDA=1 -DHDLAB_FAST_FMAD="${HDLAB_FAST_FMAD-0}" -UHDLAB_ENABLE_HW_FP8_KV)
features=(-DHDLAB_ENABLE_MODEL_QWEN38=1 -DHDLAB_ENABLE_MODEL_QWEN4_35B=1 -DHDLAB_ENABLE_QUANT_FITQ10=1
          -DHDLAB_ENABLE_VISION=1 -DHDLAB_ENABLE_DRAFTER=1 -DHDLAB_ENABLE_GGUF_CODECS=1
          -DHDLAB_QWEN38_LINK_BATCH=1)

# Match the active CMake modules, including the drafter's row codecs alone.
shopt -s nullglob
sources=(cuda/{core,comm,dma,table_store}/*.{cpp,cu}
         cuda/quant/{common,bf16,fitq10}/*.{cpp,cu} cuda/quant/gguf/gguf_codecs.cpp
         cuda/models/registry.cpp cuda/models/qwen38_fn/*.{cpp,cu}
         cuda/capabilities/{vision,drafter}/*.{cpp,cu} cuda/abi/abi_shim.cpp)
objects=()
logs=()
for src in "${sources[@]}"; do
    base="$work/${src//\//_}"
    opts=()
    case "$src" in
        cuda/abi/*) opts+=(-DHDLAB_LINK_REGISTRY=1) ;;
        cuda/models/*|cuda/capabilities/*|cuda/quant/*) opts+=("${features[@]}") ;;
    esac
    # Only kernel-bearing .cpp files need the CUDA frontend. Model drivers
    # use nvcc's host C++20 path with HDLAB_HAS_CUDA and the toolkit headers.
    case "$src" in
        *.cu|cuda/core/sampling_ops.cpp|cuda/core/staging_ring.cpp|cuda/core/tap_vision_hooks.cpp|\
        cuda/comm/*.cpp|cuda/dma/*.cpp|cuda/table_store/tiered_table_store.cpp|\
        cuda/capabilities/*/*.cpp) opts+=(-x cu) ;;
    esac
    echo "Compiling $src"
    "$nvcc" "${flags[@]}" "${opts[@]}" -c "$src" -o "$base.o" 2>&1 | tee "$base.log"
    objects+=("$base.o")
    logs+=("--log=$base.log")
done

for src in cuda/models/qwen38_fn/*.{cpp,cu}; do
    base="$work/qwen4_35b_${src//\//_}"
    opts=("${features[@]}" -DHDLAB_MODEL_QWEN4_35B=1 -Dqwen38=qwen4_35b)
    [[ "$src" == *.cu ]] && opts+=(-x cu)
    echo "Compiling $src (qwen4_35b)"
    "$nvcc" "${flags[@]}" "${opts[@]}" -c "$src" -o "$base.o" 2>&1 | tee "$base.log"
    objects+=("$base.o")
    logs+=("--log=$base.log")
done

# Only resolve the compatibility factory if the registry didn't supply one.
"$nvcc" "${flags[@]}" -c cuda/abi/registry_compat.cpp -o "$work/registry_compat.o" \
    2>&1 | tee "$work/registry_compat.log"
ar rcs "$work/registry_compat.a" "$work/registry_compat.o"
logs+=("--log=$work/registry_compat.log")

# The toolkit's link-time driver stubs suffice on hosts without a GPU.
link=()
for dir in "$cuda_root/lib64/stubs" "$cuda_root/targets/x86_64-linux/lib/stubs"; do
    if [[ -f $dir/libcuda.so ]]; then link+=("-L$dir"); break; fi
done
lib="$work/libhdlab_backend.so"
# Leave the runtime calls interposable by the post-seal LD_PRELOAD guard.
"$nvcc" "${flags[@]}" -shared -cudart shared "${objects[@]}" "$work/registry_compat.a" "${link[@]}" -lcuda \
    -Xlinker -z -Xlinker defs -o "$lib" 2>&1 | tee "$work/link.log"
nm -D --undefined-only "$lib" | awk '$1 == "U" {sub(/@.*/, "", $2); print $2}' > "$work/imports"
for api in cudaMalloc cudaFree cudaMallocManaged cudaHostAlloc; do
    grep -Fxq "$api" "$work/imports" || { echo "Missing dynamic import: $api" >&2; exit 1; }
done
if grep -iq cublas "$work/imports"; then echo "Unexpected cuBLAS import" >&2; exit 1; fi
if grep -Ei 'warning[: ]|[1-9][0-9]* bytes (stack frame|spill stores|spill loads|gmem)' "$work"/*.log; then
    echo "Unexpected compiler diagnostics" >&2
    exit 1
fi
"$dump" --dump-resource-usage "$lib" > "$work/resources"
"$dump" --dump-elf-symbols "$lib" > "$work/device.symbols"
"$dump" --dump-elf "$lib" > "$work/device.elf"
nm -C --defined-only "$lib" > "$work/host.symbols"
{ sed -nE 's/^(StatusC|uint32_t) (hdlab_[a-z_]+)\(.*/\2/p' include/hdlab_backend_abi.h
  echo hdlab_timetable_install; } | sort > "$work/abi.expected"
nm -D --defined-only "$lib" | awk '$3 ~ /^hdlab_/ {print $3}' | sort > "$work/abi.exported"
diff -u "$work/abi.expected" "$work/abi.exported"
python3 ci/check_spill_and_regs.py --build-only "${logs[@]}" --log="$work/link.log" \
    --resources "$work/resources" --elf "$work/device.elf" \
    --symbols "$work/device.symbols" --host-symbols "$work/host.symbols"
mv -- "$lib" "$out/libhdlab_backend.so"
sha256sum "$out/libhdlab_backend.so"
