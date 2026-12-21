#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(mktemp -d /tmp/hdlab-quant.XXXXXXXX)
trap 'rm -r -- "$work"' EXIT
export TMPDIR="$work"
cxx="${CXX:-g++}"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -Iinclude -Icuda)
if [[ "${SANITIZE:-0}" == 1 ]]; then
    flags+=(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie)
fi
fitq=(-DHDLAB_ENABLE_QUANT_FITQ10=1)
codecs=(-DHDLAB_ENABLE_DRAFTER=1 -DHDLAB_ENABLE_GGUF_CODECS=1)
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
for opt in -UHDLAB_ENABLE_HW_FP8_KV -DHDLAB_ENABLE_HW_FP8_KV=1; do
    compile -D__CUDA_ARCH__=800 "$opt" -E -P -x c++ - > "$work/fp8-sm80.i" <<'CPP'
#include "quant/fp8/fp8.hpp"
CPP
    if grep -Eq '[^[:space:]]' "$work/fp8-sm80.i"; then
        echo "FP8 KV declarations exposed on sm_80" >&2
        exit 1
    fi
done
compile "${codecs[@]}" -x c++ -fsyntax-only - <<'CPP'
#include "quant/common/dispatch.hpp"
#include "quant/gguf/gguf_loader.hpp"
using namespace hdlab;
using F = QuantFormatId;
static_assert(!EpilogueTraits<F::FitqPacked, IdentityEpilogue>::built);
static_assert(EpilogueTraits<F::GgufCompat, IdentityEpilogue>::built);
static_assert(!EpilogueTraits<F::MxFp4, IdentityEpilogue>::built);
CPP
for name in fp8 rht_kv; do
    compile -DHDLAB_ENABLE_HW_FP8_KV=1 "$test/test_$name.cpp" -o "$work/$name"
    "$work/$name"
done
compile "${codecs[@]}" "$test/test_gguf.cpp" "$quant/gguf/gguf_codecs.cpp" -o "$work/row"
"$work/row"
compile -DHDLAB_ENABLE_QUANT_GGUF=1 "$test/test_gguf.cpp" \
    "$quant/gguf/gguf_codecs.cpp" "$quant/gguf/gguf_loader.cpp" -o "$work/gguf"
"$work/gguf"

compile -c cuda/core/platform_os.cpp -o "$work/platform_os.o"
for src in fitq10_loader.cpp fitq10_decode.cpp fitq10_kernels.cu; do
    compile "${fitq[@]}" -x c++ -c "$quant/fitq10/$src" -o "$work/$src.o"
done
for name in fitq dispatch sm80 stream_pair; do
    compile "${fitq[@]}" "${codecs[@]}" "$test/test_$name.cpp" "$work"/*.o -o "$work/$name"
    "$work/$name" "$work"
done
