#!/usr/bin/env bash
# Exercise the interposer and the compiled-object lint on an ordinary CPU host.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d "${TMPDIR:-/tmp}/hdlab-ci.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work"
flags=(-O2 -Wall -Wextra -Werror)
gcc -std=c11 -shared -fPIC "${flags[@]}" ci/preload_alloc_guard.c -ldl -o "$work/guard.so"
gcc -std=c11 -rdynamic "${flags[@]}" ci/preload_alloc_guard_test.c -ldl -o "$work/test"
LD_PRELOAD="$work/guard.so" "$work/test"

# Independent check of actual RTLD_NEXT lookup, with a separate C++20 provider
# and no dlsym shim in the consumer. Reuse the compiler output for Tier 2 lint.
src="$work/cuda/core/provider.cpp"
build="$work/build"
mkdir -p "$work"/cuda/{core,dma,comm,table_store} "$work/include/hdlab" "$build"
for dir in cuda/dma cuda/comm cuda/table_store include/hdlab; do
    echo '#pragma once' > "$work/$dir/contract.h"
done
cat > "$src" <<'CPP'
#include <cstddef>
extern "C" int cudaMalloc(void **p, std::size_t bytes) {
    static int marker;
    *p = &marker;
    return bytes == 123 ? 17 : 1;
}
CPP
g++ -std=c++20 "${flags[@]}" -fPIC -MMD -MF "$build/provider.o.d" -c "$src" -o "$build/provider.o"
g++ -std=c++20 "${flags[@]}" -E "$src" -o "$build/provider.ii"
g++ -shared "$build/provider.o" -o "$build/libprovider.so"
g++ -std=c++20 "${flags[@]}" -x c++ - -L"$build" -Wl,-rpath,"$build" -lprovider -o "$work/forward" <<'CPP'
#include <cstddef>
extern "C" int cudaMalloc(void **, std::size_t);
extern "C" unsigned long long hdlab_alloc_guard_calls() __attribute__((weak));
int main() {
    void *p = nullptr;
    return !hdlab_alloc_guard_calls || cudaMalloc(&p, 123) != 17 ||
           !p || hdlab_alloc_guard_calls() != 1;
}
CPP
LD_PRELOAD="$work/guard.so" "$work/forward"

lint=(python3 -B -Werror ci/check_tier2_isolation.py "$work" --build-dir "$build" --require-coverage)
"${lint[@]}"
reject() {
    if "${lint[@]}" > "$work/lint.txt" 2>&1 || ! grep -Fq "$1" "$work/lint.txt"; then
        cat "$work/lint.txt" >&2
        echo "expected Tier 2 rejection for $1" >&2
        exit 1
    fi
}
# Contaminate just the object, leaving the source and preprocessed text clean.
g++ -std=c++20 "${flags[@]}" -x c++ -c - -o "$build/provider.o" <<< 'void qwen38_gate() {}'
reject 'qwen38_gate'
g++ -std=c++20 "${flags[@]}" -x c++ -c - -o "$build/provider.o" <<< 'const char *key = "GLM53";'
reject 'GLM53'
rm "$build/provider.o.d"
reject 'incomplete .d coverage'
echo 'C++20 forwarding, object symbols, strings and coverage checks passed'
