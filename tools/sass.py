"""Offline SM80 code comparison. No CUDA context or runtime is needed."""
from collections import Counter
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile


def canonical(name):
    # Ignore nvcc's translation-unit ID, never edit an instruction byte.
    name = re.sub(r"\d{2}_GLOBAL__N__[0-9a-f]+_\d+_(\w+?)_cu_[0-9a-f]{8}", r"{anon:\1}", name)
    # internal-begin
    # The standalone card uses "joint" in these private CUDA identifiers.
    name = name.replace("_n1_joint_kernel", "_n1_fused_kernel")
    name = name.replace("joint_swiglu_rht_a8_", "fused_swiglu_rht_a8_")
    # Rht=false never reads the optional trailing plan, rotation or signs.
    # Only this specialization loses those arguments in the standalone driver.
    if name.startswith("_ZN5hdlab9glimmer1512fitq_kernels25decode_res_prenorm_kernelILb0EEE"):
        name = name.removesuffix("NS_6fitq104sm8012PrequantPlanEjPKh")
    # Same shared KV operation, moved out of the speculative decoder namespace.
    name = name.replace("hdlab_dspark_kv_sm80", "hdlab_window_kv_sm80")
    name = name.replace("dspark_kv_norm_rope_fp8_insert_kernel", "window_kv_norm_rope_fp8_insert_kernel")
    name = name.replace("{anon:dsv41_dspark}", "{anon:dsv41_sampling}")
    # internal-end
    return name


def resources(path):
    dump = subprocess.check_output(["cuobjdump", "--dump-resource-usage", path], text=True)
    if set(re.findall(r"arch = (\S+)", dump)) != {"sm_80"}:
        raise ValueError(f"{path}: expected only SM80 cubins")
    rows = re.findall(r"Function (\S+):\s+REG:(\d+) STACK:(\d+)", dump)
    if not rows or len(rows) != dump.count(" Function "):
        raise ValueError(f"{path}: incomplete resource table")
    return [(canonical(n), int(r), int(s)) for n, r, s in rows]


def signatures(path, disassemble=False):
    regs = resources(path)
    code = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["cuobjdump", "--extract-elf", "all", path.resolve()], cwd=tmp,
                       check=True, stdout=subprocess.DEVNULL)
        for cubin in Path(tmp).glob("*.cubin"):
            table = subprocess.check_output(["readelf", "-WS", cubin], text=True,
                                            stderr=subprocess.DEVNULL)
            entries = re.findall(r"\]\s+\.text\.(\S+)\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)", table)
            if not entries:
                continue
            if disassemble:
                asm = subprocess.check_output(["nvdisasm", "-c", "-ndf", "-raw", cubin],
                                              stderr=subprocess.PIPE)
                if asm.count(b".section ") < len(entries):
                    raise ValueError(f"{cubin}: incomplete disassembly")
            data = cubin.read_bytes()
            for name, offset, size in entries:
                lo, length = int(offset, 16), int(size, 16)
                body = data[lo:lo + length]
                if not body or len(body) != length:
                    raise ValueError(f"{name}: invalid text section")
                code[canonical(name), hashlib.sha256(body).digest()] += 1
    if Counter(n for n, _, _ in regs) != Counter(n for n, _ in code.elements()):
        raise ValueError(f"{path}: instruction and resource tables disagree")
    return Counter(regs), code


def compare(path, refs, log):
    regs, code = signatures(path, disassemble=True)
    names = Counter(n for n, _, _ in regs.elements())
    arch = path.parent / "models"
    model = Counter(n for lib in arch.glob("*/libhdlab_*.a") for n, _, _ in resources(lib))
    if not model or model - names:
        raise ValueError("model archives missing or not linked")
    logs = log.read_text()
    clean = Counter(canonical(n) for n in re.findall(
        r"Function properties for (\S+)\s+0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads", logs))
    if names - clean or any(stack for _, _, stack in regs) or re.search(r"[1-9]\d* bytes (stack frame|spill)", logs):
        raise ValueError(f"nonzero or unknown stack/spill usage: {(names - clean).most_common(3)}")
    failed = False
    for ref in refs:
        other, binary = signatures(ref)
        dr, dc = regs - other, code - binary
        print(f"{ref} stack=0 spill=0", flush=True)
        for group, subset in (("model", model), ("total", names)):
            total = subset.total()
            r = (subset & Counter(n for n, _, _ in dr.elements())).total()
            c = (subset & Counter(n for n, _ in dc.elements())).total()
            print(f"{group} registers={total-r}/{total} SASS={total-c}/{total}", flush=True)
        if dr or dc:
            failed = True
            print("unmatched", [key[0] for key in [*dr, *dc][:8]], flush=True)
    if failed:
        raise ValueError("kernel mismatch")
