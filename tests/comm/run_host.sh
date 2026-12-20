#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
build=$(mktemp -d /tmp/hdlab-comm.XXXXXXXX)
trap 'rm -r -- "$build"' EXIT
export TMPDIR="$build"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -pthread -Iinclude -Icuda)
for header in topology_probe.hpp collective.hpp collective_sm80.cuh; do
    g++ "${flags[@]}" -x c++ -include "comm/$header" -fsyntax-only /dev/null
done
for unit in topology_probe collective; do
    g++ "${flags[@]}" -MMD -save-temps=obj -c "cuda/comm/$unit.cpp" -o "$build/$unit.o"
done
g++ "${flags[@]}" -x c++ -c cuda/comm/collective_sm80.cu -o "$build/collective_sm80.o"
# Keep submission free of heap allocation and static scratch.
nm -u -C "$build/collective.o" > "$build/imports"
if grep -E ' U (operator new|malloc|calloc|realloc|aligned_alloc|posix_memalign)' "$build/imports"; then
    exit 1
fi
size -A -d "$build"/collective*.o | awk '$1 ~ /^\.bss(\.|$)/ && $2 != 0 { print; exit 1 }'
g++ "${flags[@]}" tests/comm/test_comm.cpp "$build"/*.o -o "$build/test_comm"
(cd "$build" && ./test_comm)
python3 ci/check_tier2_isolation.py .
python3 ci/check_tier2_isolation.py . --build-dir "$build" --objects
# The source-only CI pass skips comments. Check raw files and split names too.
if grep -rinE 'q_?wen|g_?lm|deep_?seek|d_?spark|m_?la|k_?pool|c_?ed|cuda/(models|capabilities)/' \
        cuda/comm tests/comm; then
    exit 1
fi
