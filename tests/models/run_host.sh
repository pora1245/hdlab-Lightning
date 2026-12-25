#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(mktemp -d "${TMPDIR:-/tmp}/hdlab-models.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"
cxx="${CXX:-g++}"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -pthread -Iinclude -Icuda)
if [[ ${SANITIZE:-0} == 1 ]]; then
    flags+=(-O1 -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie)
    export UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=1}
fi
on=(-DHDLAB_QWEN38_HOST_TEST=1 -DHDLAB_ENABLE_QUANT_FITQ10=1 -DHDLAB_ENABLE_MODEL_QWEN38=1 -DHDLAB_ENABLE_VISION=1 -DHDLAB_ENABLE_DRAFTER=1)
model=cuda/models/qwen38_fn
mkdir "$work/core"
for unit in platform_os timetable static_arena staging_ring sampling_ops verify_rollback tap_vision_hooks; do
    src="cuda/core/$unit.cpp"
    "$cxx" "${flags[@]}" -MMD -MF "$work/core/$unit.d" -c "$src" -o "$work/core/$unit.o"
    "$cxx" "${flags[@]}" -E "$src" -o "$work/core/$unit.ii"
done
python3 -B ci/check_tier2_isolation.py . -I include -I cuda --build-dir "$work/core" --objects
"$cxx" "${flags[@]}" "${on[@]}" -Itests/models/fitq_host -c cuda/quant/fitq10/fitq10_loader.cpp \
    -o "$work/fitq10_loader.cpp.o"
for src in cuda/quant/fitq10/fitq10_{decode.cpp,kernels.cu} cuda/abi/abi_shim.cpp \
           cuda/table_store/{tiered_table_store,io_uring_reader}.cpp \
           cuda/capabilities/{vision/vision_encoder,drafter/drafter_suite}.cpp; do
    "$cxx" "${flags[@]}" "${on[@]}" -x c++ -c "$src" -o "$work/$(basename "$src").o"
done
units=(cuda/models/registry.cpp "$model"/qwen38_{descriptor,ops,driver,weights}.cpp
       "$model"/qwen38_{kernels,forward}.cu)
mkdir "$work/scaled"
for src in "${units[@]}"; do
    "$cxx" "${flags[@]}" "${on[@]}" -DHDLAB_QWEN38_SCALED_TEST=1 -x c++ -c "$src" -o "$work/scaled/$(basename "$src").o" &
    scaled_pid=$!
    "$cxx" "${flags[@]}" "${on[@]}" -x c++ -c "$src" -o "$work/$(basename "$src").o"
    wait "$scaled_pid"
done
for name in model driver prefill_layout; do
    "$cxx" "${flags[@]}" "${on[@]}" "tests/models/test_$name.cpp" "$work"/*.o "$work"/core/*.o -o "$work/$name"
    "$work/$name"
done
"$cxx" "${flags[@]}" -c "$model/qwen38_driver.cpp" -o "$work/text.o"
"$cxx" "${flags[@]}" -c cuda/models/registry.cpp -o "$work/disabled.o"
nm -C "$work/text.o" "$work/disabled.o" > "$work/stripped.symbols"
if grep -Eq 'VisionEncoder|DFlash2TapClient|BlockTapDrafter|ExternalMtpDrafter|SuffixDrafter' "$work/stripped.symbols"; then
    echo "Disabled adapter reference" >&2
    exit 1
fi
"$cxx" "${flags[@]}" -x c++ - -x none "$work/disabled.o" -o "$work/off" <<'CPP'
#include "models/registry.hpp"
int main() { return hdlab::models::make_driver("qwen38-fn") ? 1 : 0; }
CPP
"$work/off"
python3 -B tests/models/checkpoint.py "$work/assets"
pids=()
for mode in 0 1 2; do
    python3 -B tests/models/oracle.py "$work/assets" "$mode" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$cxx" "${flags[@]}" "${on[@]}" -DHDLAB_QWEN38_SCALED_TEST=1 tests/models/test_checkpoint.cpp \
    "$work"/scaled/*.o "$work"/core/*.o "$work"/{fitq10_*,abi_shim.*,tiered_table_store.*,io_uring_reader.*,vision_encoder.*,drafter_suite.*}.o \
    -o "$work/checkpoint"
if [[ ${SANITIZE:-0} == 1 ]]; then
    "$work/checkpoint" "$work/assets"
else
    "$cxx" "${flags[@]}" -fPIC -shared tests/models/guard.cpp -o "$work/guard.so"
    LD_PRELOAD="$work/guard.so" "$work/checkpoint" "$work/assets"
fi
nm -C "$work"/{qwen38*,drafter_suite.*,vision_encoder.*}.o > "$work/kv.symbols"
if grep -Ei 'fp8_kv|e4m3_(value|code)' "$work/kv.symbols"; then
    echo "Software FP8 KV codec in sm_80 model or adapter" >&2
    exit 1
fi
echo "Disabled factory and stripped adapter checks passed"
