#!/usr/bin/env bash
# CPU only. Compile CUDA objects and link them, never execute CUDA code.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=""
export HDLAB_DSV41_CONFIG_DIR="$PWD/configs"
work=$(mktemp -d "${TMPDIR:-/tmp}/hdlab-dsv41.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"
d=cuda/models/deepseek_v41_flash
cuda=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
flags=(-std=c++20 -DHDLAB_FAST_FMAD=0 -Iinclude -Icuda -I"$d" -I"$cuda/include" -DHDLAB_ENABLE_QUANT_FITQ10=1
       -DHDLAB_ENABLE_QUANT_FITQ20=1 -DHDLAB_ENABLE_MODEL_DEEPSEEK_V41=1 -DHDLAB_LINK_REGISTRY=1
       -DHDLAB_DSV41_QUANT_FITQ20=1 -DHDLAB_DSV41_QUANT_MXFP=1 -DHDLAB_DSV41_DRAFTER=1 -DHDLAB_DSV41_EXPERIMENTAL=1)
host=(-O1 -pthread -UNDEBUG "${flags[@]}")
mkdir "$work/device"
# Match CMake's CUDA language overrides for .cpp transport and core units.
compile() {
    local src=$1
    echo "Compiling $src"
    nvcc -gencode=arch=compute_80,code=sm_80 --expt-relaxed-constexpr -Xcompiler=-fPIC \
        -DHDLAB_HAS_CUDA=1 "${flags[@]}" "${@:2}" -c "$src" -o "$work/device/$(basename "$src").o"
}
# The two large kernel units each occupy one of the six compiler slots.
quant_pids=()
for src in cuda/quant/fitq10/fitq10_kernels.cu cuda/quant/fitq20/fitq20_kernels.cu cuda/quant/fitq20/fitq20_smem_reuse.cu; do
    compile "$src" &
    quant_pids+=("$!")
done
trap 'wait 2>/dev/null || true; rm -rf -- "$work"' EXIT

# Test the ABI with a synthetic CUDA probe, and real host topology validation.
for src in "$d"/dsv41_{config,hash,fitq_loader,marlin_repack,dspark,ram_kv,ext_drafter,fitq20_loader,backend}.cpp \
           cuda/quant/{fitq10/fitq10,fitq20/fitq20}_{loader,decode}.cpp \
           cuda/core/{green_context,platform_os,sampling_ops,timetable}.cpp cuda/abi/abi_shim.cpp \
           cuda/models/registry.cpp cuda/comm/{topology_probe,collective}.cpp; do
    extra=()
    case "$src" in
        */registry.cpp) extra=(-DHDLAB_HAS_CUDA=1);;
        */topology_probe.cpp) extra=(-Dprobe_cuda=unavailable_probe_cuda);;
    esac
    g++ "${host[@]}" "${extra[@]}" -c "$src" -o "$work/$(basename "$src").o"
done
ar rcs "$work/host.a" "$work"/*.o
export HDLAB_DSV41_HOST_FIXTURE="$work/fixture"
python3 -B tests/models/dsv41_host_fixture.py "$HDLAB_DSV41_HOST_FIXTURE"
for test in tests/core/test_green_context.cpp tests/models/test_dsv41_{*host,registry}.cpp; do
    echo "Testing $test"
    g++ "${host[@]}" "$PWD/$test" "$work/host.a" -o "$work/test"
    (cd "$work" && ./test)
done

pids=()
drain() {
    local failed=0 pid
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    pids=()
    return "$failed"
}
for src in "$d"/*.{cu,cpp} cuda/comm/*.{cu,cpp} cuda/quant/{fitq10/fitq10,fitq20/fitq20}_{loader.cpp,decode.cpp} \
           cuda/core/{green_context,platform_os,timetable,sampling_ops}.cpp cuda/table_store/*.cpp \
           cuda/models/registry.cpp cuda/abi/abi_shim.cpp; do
    lang=()
    case "$src" in
        cuda/comm/*.cpp|*/sampling_ops.cpp|*/tiered_table_store.cpp) lang=(-x cu);;
    esac
    compile "$src" "${lang[@]}" &
    pids+=("$!")
    if (( ${#pids[@]} == 4 )); then drain; fi
done
drain
for pid in "${quant_pids[@]}"; do wait "$pid"; done
ar rcs "$work/libdsv41.a" "$work/device"/*.o
g++ -shared -pthread -Wl,-z,defs,--whole-archive "$work/libdsv41.a" -Wl,--no-whole-archive \
    -L"$cuda/lib64" -L"$cuda/lib64/stubs" -lcudart -lcuda -o "$work/libdsv41.so"
echo "Green context and twelve model host tests and complete SM80 archive link passed"
