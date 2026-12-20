#!/usr/bin/env python3
"""P0-G host controls, measured SHM pressure and guarded sm_80 probe launcher."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import mmap
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p0_common import (ROOT, LIMITS, KV_TOK, S_SLOT, MIB, integer, loads, number, percentiles,
                       rejects, require, sha, show)
from p0_verify.host_budget import Sample
sys.path.insert(0, str(ROOT / "ci"))
from check_spill_and_regs import parse_ptxas

SOURCE = Path(__file__).with_name("p0g_sm80_probe.cu").resolve()
TOTAL = 32768 * KV_TOK + S_SLOT
COPIES = {"control320": 1, "scattered": 30721, "coalesced": 513, "staged": 1}
FLAGS = ["-arch=sm_80", "-std=c++20", "-O2", "--fmad=false", "--ftz=false", "-Xptxas=-v",
         "-Xcompiler=-Wall,-Wextra,-Werror,-pthread", "-I"+str(ROOT / "include")]


def pressure(path, amount, directory, mock=False):
    """Prefault before measurement. Hold a real, bounded tmpfs allocation across both readers."""
    size = path.stat().st_size
    require(size >= mmap.PAGESIZE, "table too small")
    def touch(table):
        return sum(table[i] for i in range(0, size, mmap.PAGESIZE))
    ready = threading.Barrier(2, timeout=60)
    def reader():
        ready.wait()
        start = resource.getrusage(resource.RUSAGE_THREAD).ru_majflt
        require(touch(table) == checksum, "table changed under pressure")
        return resource.getrusage(resource.RUSAGE_THREAD).ru_majflt - start

    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as table:
        checksum = touch(table)
        with tempfile.TemporaryFile(dir=directory) as tmp:
            os.posix_fallocate(tmp.fileno(), 0, amount)
            with mmap.mmap(tmp.fileno(), amount) as held:
                for p in range(0, amount, mmap.PAGESIZE):
                    held[p] = 1
                with ThreadPoolExecutor(max_workers=2) as pool:
                    faults = list(pool.map(lambda _: reader(), range(2)))
    require(sum(faults) <= LIMITS["phase_b"]["resident_major_faults_after_warmup"], "major faults")
    return dict(mock=mock, table_bytes=size, pressure_bytes=amount, reader_major_faults=faults)


def live_pressure(args):
    s = loads(args.host_counters.read_bytes())
    # Caller supplies the authority's applicable cgroup, fixed and disjoint pending counters.
    require(set(s) == set(Sample.__dataclass_fields__), "incomplete host reservation snapshot")
    available = next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    stat = os.statvfs("/dev/shm")
    s.update(available=available, shm_free=stat.f_bavail*stat.f_frsize)
    amount = integer(args.pressure_mib, 1) * MIB
    Sample(**s).reserve(amount)
    return pressure(args.ple, amount, "/dev/shm")


def summarize(records, trials):
    fixed, baseline, *copies = records
    require(fixed["event"] == "fixed" and fixed["F"] == fixed["baseline_free"] - fixed["free"]
            and fixed["baseline_free"] >= fixed["context_free"] >= fixed["free"]
            and fixed["F"] >= fixed["workspace"] > 0, "fixed memory evidence")
    require(baseline["event"] == "baseline" and len(baseline["decode_ms"]) >= 100, "decode baseline")
    base = percentiles(baseline["decode_ms"])
    require(base["p99"] > 0, "zero baseline")
    groups = {(mode, direction, load): [] for mode in COPIES for direction in ("H2D", "D2H")
              for load in ("idle", "decode")}
    warmup = False
    for r in copies:
        if r["event"] == "warmup":
            require(not warmup, "consecutive warmup markers")
            warmup = True
            continue
        mode = r["mode"]
        require(r["event"] == "copy" and r["diff"] == 0 and r["copies"] == COPIES[mode]
                and r["bytes"] == (320*MIB if mode == "control320" else TOTAL), "restore coverage")
        require(bool(r["decode_ms"]) == (r["load"] == "decode"), "no concurrent decode progress")
        if not warmup:
            groups[(mode, r["direction"], r["load"])].append(r)
        warmup = False
    require(not warmup, "incomplete warmup")
    summary = []
    for (mode, direction, load), rows in groups.items():
        require(len(rows) == trials, "missing or duplicate trials")
        row = dict(mode=mode, direction=direction, load=load, copies=COPIES[mode], bytes=rows[0]["bytes"])
        for metric in ("cpu_stage_ms", "submit_ms", "dma_envelope_ms", "ready_ms"):
            row[metric] = percentiles([r[metric] for r in rows])
        row["GB_s"] = row["bytes"] / (row["dma_envelope_ms"]["p50"] * 1e6)
        if load == "decode":
            samples = [v for r in rows for v in r["decode_ms"]]
            require(len(samples) >= 100, "insufficient overlapping samples for p99")
            row["itl_ms"] = percentiles(samples)
            change = 100 * (row["itl_ms"]["p99"]/base["p99"] - 1)
            row["increase_pct"] = change
            limit = LIMITS["phase_c"]["transfer_itl_p99_increase_pct_max"]
            row["interference_pass"] = number(row["itl_ms"]["p99"]) <= base["p99"]*(1+limit/100)
        summary.append(row)
    return dict(fixed=fixed, decode_proxy_ms=base, points=summary, trials=trials,
                interference_pass=all(r.get("interference_pass", True) for r in summary),
                restore_claim=False)


def build(directory, host):
    exe = Path(directory)/"probe"
    flags = ["g++", "-x", "c++", "-std=c++20", "-I"+str(ROOT/"include"), "-O2",
             "-Wall", "-Wextra", "-Werror"] if host else ["nvcc", *FLAGS]
    cmd = [*flags, str(SOURCE), "-o", str(exe)] + ([] if host else ["-lcublasLt"])
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.stdout:
        print(proc.stdout, file=sys.stderr, end="")
    proc.check_returncode()
    regs = None
    if not host:
        regs = parse_ptxas(proc.stdout)
        require(set(regs) == {"decode_probe", "scatter_probe"}, "incomplete probe spill inventory")
    return exe, regs


def self_test(tmp):
    exe, _ = build(tmp, True)
    result = loads(subprocess.check_output([exe, "--self-test"]))
    require(result["kv_segments"] == 30720 and result["coalesced_kv"] == 512 and
            result["bytes"] == TOTAL and result["control_bytes"] == 320*MIB, "host transfer plan")
    sample = Path(tmp)/"mock-ple"
    sample.write_bytes(b"ple!"*4096)
    result["pressure"] = pressure(sample, 8192, tmp, True)
    records = [dict(event="fixed", F=10, workspace=4, baseline_free=100, context_free=96, free=90),
               dict(event="baseline", decode_ms=[1]*100)]
    for mode, count in COPIES.items():
        for direction in ("H2D", "D2H"):
            for loaded in (False, True):
                records.append(dict(event="copy", mode=mode, direction=direction, copies=count, diff=0,
                                    load="decode" if loaded else "idle", cpu_stage_ms=1, submit_ms=2,
                                    dma_envelope_ms=20, ready_ms=21, decode_ms=[1.2]*100 if loaded else [],
                                    bytes=320*MIB if mode == "control320" else TOTAL))
    require(summarize(records, 1)["interference_pass"], "inclusive 20 percent")
    records[-1]["decode_ms"] = [1.21]*100
    require(not summarize(records, 1)["interference_pass"], "interference rejection")
    records[-1]["diff"] = 1
    rejects(summarize, records, 1)
    rejects(parse_ptxas, "")
    return dict(result, self_test="PASS", gpu_run=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for op in ("self-test", "dry-run", "run"):
        mode.add_argument("--"+op, action="store_true")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--ple", type=Path)
    p.add_argument("--host-counters", type=Path)
    p.add_argument("--pressure-mib", type=int)
    args = p.parse_args()
    if args.dry_run:
        show(dict(gpu_run=False, compile=["nvcc", *FLAGS, str(SOURCE), "-lcublasLt"], gpu=3,
                  kv_segments=30720, copies=COPIES, trials=args.trials, bytes=TOTAL, control_bytes=320*MIB))
        return
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        if args.self_test:
            show(self_test(tmp))
            return
        if not all((args.ple, args.host_counters, args.pressure_mib)):
            p.error("--run requires --ple, --host-counters, --pressure-mib")
        integer(args.trials, 6)
        exe, registers = build(tmp, False)
        host = live_pressure(args)
        # Record before the CUDA subprocess creates any context. Select by UUID, not ordinal remapping.
        smi = subprocess.check_output(["nvidia-smi", "-i", "3", "--query-gpu=uuid,memory.free",
                                       "--format=csv,noheader,nounits"], text=True)
        uuid, free = smi.strip().split(",")
        raw = subprocess.check_output([exe, "--run", str(args.trials), str(int(free)*MIB)],
                                      env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid.strip()))
        receipts = [loads(line) for line in raw.splitlines()]
        result = summarize(receipts, args.trials)
        show(dict(result, gpu_uuid=uuid, pressure=host, binary_sha256=sha(exe.read_bytes()),
                  registers=registers, spill_bytes=0, baseline_resolution_bytes=MIB, raw=receipts))
        if not result["interference_pass"]:
            raise SystemExit("interference exceeds gate, throttle or slice and retest")


if __name__ == "__main__":
    main()
