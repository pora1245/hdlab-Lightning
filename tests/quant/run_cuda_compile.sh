#!/usr/bin/env bash
# Compile only. No device probing, runtime initialization or kernel launch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
nvcc="${NVCC:-nvcc}"
cuobjdump="${CUOBJDUMP:-cuobjdump}"
if ! "$nvcc" --version | grep -q 'release 13\.0,'; then
    echo 'CUDA 13.0 nvcc is required for the sm_80 compile check' >&2
    exit 1
fi
work=$(mktemp -d /tmp/hdlab-quant-cuda.XXXXXXXX)
trap 'rm -r -- "$work"' EXIT
export TMPDIR="$work"
flags=(-gencode=arch=compute_80,code=sm_80 -O2 -std=c++20 --fmad=false --ftz=false -Xptxas=-v -Xcompiler=-Wall,-Wextra,-Werror
       -Iinclude -Icuda -DHDLAB_ENABLE_QUANT_FITQ10=1 -DHDLAB_ENABLE_GGUF_CODECS=1
       -DHDLAB_ENABLE_QUANT_GGUF=1)
for src in cuda/quant/fitq10/fitq10_{loader.cpp,decode.cpp,kernels.cu} \
           cuda/quant/gguf/gguf_{loader,codecs}.cpp tests/quant/compile_device.cu; do
    base=$(basename "$src")
    "$nvcc" "${flags[@]}" -x cu -c "$src" -o "$work/$base.o" 2>&1 | tee "$work/$base.log"
done
python3 -B - "$work" "$cuobjdump" <<'PY'
from pathlib import Path
import re
import subprocess
import sys
sys.path.insert(0, "ci")
from check_spill_and_regs import parse_ptxas
forbidden = re.compile(r"e4m3fn|QsaFp8|MlaFp8|pack_mla|pack_group|pack_plane|ue8m0_scale|fp16_scale", re.I)
codecs = ("check_rht_128", "check_rht_256", "check_rht_512")
for path in Path(sys.argv[1]).glob("*.log"):
    text = path.read_text()
    if path.name.endswith(".cu.log") or "Compiling entry function" in text:
        evidence = parse_ptxas(text)
        obj = path.with_suffix(".o")
        symbols = subprocess.check_output([sys.argv[2], "--dump-elf-symbols", obj], text=True)
        if not all(kernel in symbols for kernel in evidence):
            raise SystemExit(f"{obj.name}: missing sm_80 device symbols")
        for line in symbols.splitlines():
            if forbidden.search(line):
                raise SystemExit(f"{obj.name}: software FP8 KV symbol: {line}")
        if path.name == "fitq10_kernels.cu.log":
            if re.search(r"\bwarning\b", text, re.I):
                raise SystemExit("FITQ kernel compiler warning")
            for symbol, count in (("mma_kernel", 4), ("routed_kernel", 4), ("rht_hq", 1),
                                  ("canonical_i8", 1), ("moe_combine", 1), ("grouped", 8)):
                if sum(symbol in k for k in evidence) < count:
                    raise SystemExit("missing FITQ specialization for " + symbol)
            if re.search(r"\b[1-9]\d* bytes stack frame", text):
                raise SystemExit("nonzero FITQ stack frame")
            for kernel, registers in evidence.items():
                if registers > (80 if "rht_hq" in kernel else 128):
                    raise SystemExit(f"{kernel} uses {registers} registers")
        if path.name == "compile_device.cu.log":
            for symbol in (*codecs, "grouped", "reduce_routes"):
                if not any(symbol in k for k in evidence):
                    raise SystemExit("missing " + symbol)
            for entry in text.split("Compiling entry function")[1:]:
                if any(symbol in entry.splitlines()[0] for symbol in codecs):
                    if re.search(r"\b[1-9]\d* bytes (stack frame|smem)", entry):
                        raise SystemExit("RHT KV uses stack or shared memory")
        print(f"{path.name} verified {len(evidence)} sm_80 kernels with zero spill bytes")
print("sm_80 device ELF verified zero software E4M3FN KV symbols")
PY
