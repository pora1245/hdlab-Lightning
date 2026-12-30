#!/usr/bin/env bash
# Compile-only check. No device initialization or kernel execution.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
build=$(mktemp -d /tmp/hdlab-comm-cuda.XXXXXXXX)
trap 'rm -r -- "$build"' EXIT
export TMPDIR="$build"
flags=(-gencode=arch=compute_80,code=sm_80 -std=c++20 -O2 --fmad=false --ftz=false -Xptxas=-v
       -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off -Iinclude -Icuda -x cu)
for unit in topology_probe.cpp collective.cpp collective_sm80.cu; do
    nvcc "${flags[@]}" -c "cuda/comm/$unit" -o "$build/$unit.o" 2>&1 | tee "$build/$unit.log"
done
# Exercise inline helpers as device code without adding production kernels.
cat > "$build/merges.cu" <<'CU'
#include "comm/collective.hpp"
using namespace hdlab::comm;
__global__ void check_pair_merge(const ScoredPair* a, const ScoredPair* b, ScoredPair* out,
                                 uint64_t n, uint64_t m, uint64_t k, uint64_t* written) {
    *written = merge_topk_pairs(a, n, b, m, out, k);
}
__global__ void check_head_merge(float a, float b, uint16_t u, uint16_t v,
                                 float self, float peer, float* out) {
    const auto weights = head_weights(self, peer);
    out[0] = weights.merge(a, b);
    out[1] = weights.merge_bf16(u, v);
}
CU
nvcc "${flags[@]}" -c "$build/merges.cu" -o "$build/merges.o" 2>&1 | tee "$build/merges.log"
for obj in "$build/collective_sm80.cu.o" "$build/merges.o"; do
    cuobjdump --dump-elf "$obj" >> "$build/device.elf"
done
if grep -E '\.(bss|nv\.global)([.[:space:]]|$)' "$build/device.elf"; then
    echo "Unexpected device scratch section" >&2
    exit 1
fi
python3 -B - "$build/collective_sm80.cu.log" "$build/merges.log" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "ci")
from check_spill_and_regs import parse_ptxas

entries = parse_ptxas("\n".join(Path(path).read_text() for path in sys.argv[1:]))
expected = ("acquire_ticket", "sync_phase", "scatter", "local_reduce", "pack_block64_int8",
            "gather", "push_bf16", "encode_rows", "decode_rows", "push_bank", "unpack_bank", "check_pair_merge", "check_head_merge")
if len(entries) != len(expected) or any(
    sum(name in symbol for symbol in entries) != 1 for name in expected
):
    sys.exit(f"Unexpected kernel inventory: {list(entries)}")
print(f"sm_80 compile: {len(entries)} entries, 0 B spill stores and loads, no device .bss")
PY
