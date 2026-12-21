#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=$(mktemp -d /tmp/hdlab-capabilities.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"
python3 -B tests/quant/fixtures.py "$work"
flags=(-O2)
if [[ ${SANITIZE:-0} == 1 ]]; then
    flags=(-O0 -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie)
    export UBSAN_OPTIONS=halt_on_error=1 ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=1}
fi
flags+=(-std=c++20 -Wall -Wextra -Werror -ffp-contract=off -Iinclude -Icuda -DHDLAB_ENABLE_QUANT_FITQ10=1)
"${CXX:-g++}" "${flags[@]}" -Itests/models/fitq_host -c cuda/quant/fitq10/fitq10_loader.cpp -o "$work/loader.o"
"${CXX:-g++}" "${flags[@]}" \
    tests/capabilities/test_adapters.cpp cuda/capabilities/vision/vision_encoder.cpp \
    cuda/capabilities/drafter/drafter_suite.cpp cuda/core/tap_vision_hooks.cpp \
    cuda/core/platform_os.cpp cuda/core/verify_rollback.cpp cuda/quant/fitq10/fitq10_decode.cpp "$work/loader.o" -o "$work/adapters"
"$work/adapters" "$work/good.fitq" "$(cat "$work/digest")"
python3 -B ci/check_tier2_isolation.py . -I include -I cuda
