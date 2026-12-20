#!/usr/bin/env bash
# Compile-only CUDA check. No GPU access or container is required.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
nvcc=${NVCC:-nvcc}
if ! command -v "$nvcc" >/dev/null; then
    echo "CUDA 13.0 nvcc is required for the sm_80 compile and spill checks" >&2
    exit 1
fi
work=$(mktemp -d /tmp/hdlab-sm80.XXXXXXXX)
trap 'rm -r -- "$work"' EXIT
export TMPDIR="$work"
dump=${CUOBJDUMP:-cuobjdump}
if [[ -z ${CUOBJDUMP:-} && -x $(dirname "$(command -v "$nvcc")")/cuobjdump ]]; then
    dump="$(dirname "$(command -v "$nvcc")")/cuobjdump"
fi
command -v "$dump" >/dev/null || { echo "cuobjdump is required" >&2; exit 1; }
flags=(-gencode=arch=compute_80,code=sm_80 -std=c++20 -DHDLAB_HAS_CUDA=1
       -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off,-pthread
       -DHDLAB_ENABLE_MODEL_QWEN38=1 -DHDLAB_ENABLE_DRAFTER=1 -DHDLAB_ENABLE_VISION=1
       -Iinclude -Icuda -DHDLAB_ENABLE_QUANT_FITQ10=1 -O2)
model=cuda/models/qwen38_fn
for src in "$model/qwen38_kernels.cu" "$model/qwen38_forward.cu" \
           cuda/capabilities/{vision/vision_encoder,drafter/drafter_suite}.cpp; do
    name=$(basename "$src")
    "$nvcc" "${flags[@]}" --fmad=false --ftz=false -Xptxas=-v -x cu -c "$src" \
        -o "$work/$name.o" 2>&1 | tee "$work/$name.log"
done
# Host C++20 units (no __global__ kernels) match CMake & ci/build_cuda_sm80.sh.
for src in cuda/models/registry.cpp "$model"/qwen38_{descriptor,driver,ops,weights}.cpp; do
    name=$(basename "$src")
    "$nvcc" "${flags[@]}" \
        -x c++ -c "$src" -o "$work/$name.o" 2>&1 | tee "$work/$name.log"
done
python3 -B - "$work" "$dump" <<'PY'
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, "ci")
from check_spill_and_regs import parse_ptxas, verify_build
required = {"qwen38_forward.cu.log": ("Rope", "routed_kernel", "score_groups", "select_groups_kernel"),
            "qwen38_kernels.cu.log": ("attention_kernel", "scan_kernel"),
            "drafter_suite.cpp.log": ("ring_attention", "append_vectors")}
for log in sorted(Path(sys.argv[1]).glob("*.log")):
    contents = log.read_text()
    if log.name in required:
        entries = parse_ptxas(contents)
        for kernel in required.pop(log.name):
            if not any(kernel in name for name in entries):
                raise SystemExit(f"{log.name} missing ptxas entry for {kernel}")
    if "Compiling entry function" in contents or log.name.startswith(
            ("qwen38_kernels.", "qwen38_forward.", "vision_encoder.", "drafter_suite.")):
        obj = log.with_suffix(".o")
        def output(*command):
            return subprocess.check_output([*command, obj], text=True)
        count = verify_build([contents], output(sys.argv[2], "--dump-resource-usage"),
                             output(sys.argv[2], "--dump-elf"),
                             output(sys.argv[2], "--dump-elf-symbols"),
                             output("nm", "-C", "--defined-only"))
        print(f"{obj.name} passed spill, stack, device-global and KV codec checks for {count} kernels")
if required:
    raise SystemExit(f"Missing ptxas logs for {sorted(required)}")
PY
