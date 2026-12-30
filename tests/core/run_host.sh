#!/usr/bin/env bash
# Standalone C++20 test entry point for hosts without a CUDA toolkit or CMake.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
build_dir=$(mktemp -d /tmp/hdlab-core.XXXXXXXX)
trap 'rm -r -- "$build_dir"' EXIT

flags=(-std=c++20 -Wall -Wextra -Werror -ffp-contract=off -Iinclude -Icuda)
modules=(green_context static_arena staging_ring verify_rollback sampling_ops tap_vision_hooks)
for module in "${modules[@]}"; do
    "${CXX:-g++}" "${flags[@]}" -c "cuda/core/$module.cpp" -o "$build_dir/$module.o"
done

# Measure only core objects, excluding test fixtures and runtime startup data.
bss_bytes=$(size -A -d "$build_dir"/*.o |
    awk '$1 ~ /^\.bss(\.|$)/ { bytes += $2 } END { printf "%.0f", bytes }')
flags+=("-DHDLAB_CORE_BSS_BYTES=$bss_bytes")

for module in "${modules[@]}"; do
    "${CXX:-g++}" "${flags[@]}" "tests/core/test_$module.cpp" "$build_dir"/*.o -o "$build_dir/$module"
    "$build_dir/$module" --self-test
done
