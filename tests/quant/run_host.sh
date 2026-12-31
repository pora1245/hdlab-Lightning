#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(mktemp -d /tmp/hdlab-quant.XXXXXXXX)
trap 'rm -r -- "$work"' EXIT
export TMPDIR="$work"
cxx="${CXX:-g++}"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -DHDLAB_ENABLE_QUANT_FP8=1 -DHDLAB_ENABLE_FITQ20_MOE=1 -Iinclude -Icuda)
if [[ "${SANITIZE:-0}" == 1 ]]; then
    flags+=(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie)
fi
fitq=(-DHDLAB_ENABLE_QUANT_FITQ10=1)
quant=cuda/quant
test=tests/quant
python3 "$test/fixtures.py" "$work"
dictionary="${FITQ_CODES_JSON:-../../refs/fitq10/codes_fitq10.json}"
if [[ -f "$dictionary" ]]; then
    python3 "$test/generate_codes.py" "$dictionary" > "$work/generated.hpp"
    cmp "$work/generated.hpp" "$quant/fitq10/fitq10_codes.hpp"
fi

compile() { "$cxx" "${flags[@]}" "$@"; }
compile -x c++ -fsyntax-only "$test/compile_device.cu"
# Check the device guard even for force-inlined helpers that leave no symbol.
    compile -D__CUDA_ARCH__=800 -E -P -x c++ - > "$work/fp8-sm80.i" <<'CPP'
#include "quant/fp8/fp8.hpp"
CPP
    if grep -Eq '[^[:space:]]' "$work/fp8-sm80.i"; then
        echo "FP8 KV declarations exposed on sm_80" >&2
        exit 1
    fi
compile -x c++ -fsyntax-only - <<'CPP'
#include "quant/common/dispatch.hpp"
using namespace hdlab;
using F = QuantFormatId;
static_assert(!EpilogueTraits<F::FitqPacked, IdentityEpilogue>::built);
static_assert(!EpilogueTraits<F::MxFp4, IdentityEpilogue>::built);
CPP
for name in fp8 rht_kv; do
    compile "$test/test_$name.cpp" -o "$work/$name"
    "$work/$name"
done
compile -c cuda/core/platform_os.cpp -o "$work/platform_os.o"
for src in fitq10_loader.cpp fitq10_decode.cpp fitq10_kernels.cu; do
    compile "${fitq[@]}" -x c++ -c "$quant/fitq10/$src" -o "$work/$src.o"
done
for name in fitq dispatch sm80 stream_pair; do
    compile "${fitq[@]}" "$test/test_$name.cpp" "$work"/*.o -o "$work/$name"
    "$work/$name" "$work"
done

compile -DHDLAB_ENABLE_QUANT_FITQ20=1 "$test/test_fitq20.cpp" "$quant/fitq20/fitq20_loader.cpp" \
    "$quant/fitq20/fitq20_decode.cpp" "$work/platform_os.o" -pthread -o "$work/fitq20"
"$work/fitq20"
compile "$test/test_dsv41_topk.cpp" -o "$work/dsv41_topk"
"$work/dsv41_topk"
