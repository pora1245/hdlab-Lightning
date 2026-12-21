#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
build=/tmp/w5_test
mkdir -p "$build"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -pthread -Iinclude -Icuda)
g++ "${flags[@]}" -MMD -c cuda/dma/bounce_dma.cpp -o "$build/bounce_dma.o"
g++ "${flags[@]}" tests/dma/test_bounce_dma.cpp cuda/core/platform_os.cpp "$build/bounce_dma.o" -o "$build/test_dma"
"$build/test_dma"
python3 ci/check_tier2_isolation.py .
