#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
build=/tmp/w5_test
mkdir -p "$build"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -pthread -Iinclude -Icuda)
for unit in tiered_table_store io_uring_reader; do
    g++ "${flags[@]}" -MMD -c "cuda/table_store/$unit.cpp" -o "$build/$unit.o"
done
g++ "${flags[@]}" tests/table_store/test_table_store.cpp "$build/tiered_table_store.o" \
    "$build/io_uring_reader.o" cuda/core/static_arena.cpp -o "$build/test_tables"
"$build/test_tables"
g++ "${flags[@]}" tests/table_store/test_ring.cpp "$build/tiered_table_store.o" \
    "$build/io_uring_reader.o" -Wl,--wrap=syscall -o "$build/test_ring"
"$build/test_ring"
python3 ci/check_tier2_isolation.py .
