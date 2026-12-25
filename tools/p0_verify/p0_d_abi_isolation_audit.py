#!/usr/bin/env python3
"""CPU-only P0-D. Run the frozen ABI, core, serving and adversarial SHM suites."""
import argparse
import hashlib
import mmap
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p0_common import LIMITS, ROOT, rejects, require, show

ROUTES = {
    ("get", "/health"), ("get", "/metrics"), ("get", "/v1/models"),
    ("post", "/v1/completions"), ("post", "/v1/chat/completions"),
    ("get", "/v1/admin/kv/stats"),
    *(("post", "/v1/admin/kv/" + op) for op in ("pin", "drop", "reset")),
}


def check_routes(source):
    # Refuse registration forms this literal inventory cannot resolve.
    registrations = re.findall(r'\.route\s*\(\s*"([^"]+)"\s*,\s*(\w+)\(\w+\)\s*\)', source)
    actual = {(method, path) for path, method in registrations}
    count = len(re.findall(r'\.(?:route|route_service|nest|nest_service|fallback)\s*\(', source))
    require(actual == ROUTES and count == len(ROUTES), f"route drift {actual ^ ROUTES}, count={count}")


# Independent publication fault model. Production ring and process deaths are
# exercised separately by the Rust tests. No writes to the system SHM mount.
HEADER = struct.Struct("<QQQQ32s")


def acquire(memory, generation, epoch, sequence):
    gen, ns, seq, size, checksum = HEADER.unpack_from(memory)
    require((gen, ns, seq) == (generation, epoch, sequence), "stale or reordered")
    require(size <= len(memory) - HEADER.size, "invalid extent")
    payload = memory[HEADER.size:HEADER.size + size]
    require(hashlib.sha256(payload).digest() == checksum, "torn publication")
    return payload


def inject():
    lengths = LIMITS["phase_b"]["boundary_lengths"]
    with mmap.mmap(-1, HEADER.size + max(lengths), flags=mmap.MAP_SHARED) as memory:
        for seq, n in enumerate(lengths, 1):
            payload = bytes([seq]) * n
            memory[HEADER.size:HEADER.size+n] = payload
            rejects(acquire, memory, 5, 2, seq)  # crash before publication
            digest = hashlib.sha256(payload).digest()
            for bad_size in (max(lengths) + 1, 2**64 - 1):
                HEADER.pack_into(memory, 0, 5, 2, seq, bad_size, digest)
                rejects(acquire, memory, 5, 2, seq)
            HEADER.pack_into(memory, 0, 5, 2, seq, n, digest)
            require(acquire(memory, 5, 2, seq) == payload, "SHM roundtrip")
            for expected in ((6, 2, seq), (5, 3, seq), (5, 2, seq+1), (5, 2, seq-1)):
                rejects(acquire, memory, *expected)
            if n:
                memory[HEADER.size + n - 1] ^= 1
                rejects(acquire, memory, 5, 2, seq)
    return len(lengths)


def run(command, env, expected=()):
    print("+", command[0], command[-1] if command[0] == "bash" else " ".join(command[1:]), flush=True)
    proc = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=900)
    print(proc.stdout, end="")
    proc.check_returncode()
    require(not re.search(r'\b[1-9]\d* (ignored|filtered out|failed)\b', proc.stdout), "incomplete test run")
    for name in expected:
        require(re.search(r"test (?:\w+::)*" + re.escape(name) + r" \.\.\. .*?\bok\b",
                          proc.stdout, re.S), f"missing test {name}")


def audit(tmp):
    source = "\n".join(p.read_text() for p in (ROOT / "crates/hdlab-serve/src").rglob("*.rs"))
    check_routes(source)
    rejects(check_routes, source + '.route("/v1/messages", post(messages))')
    rejects(check_routes, source.replace("/health", "/v1/messages"))
    boundaries = inject()
    target = tmp / "target"
    home = tmp / "cargo"
    # Cargo updates its registry database even in offline mode.
    cached = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    shutil.copytree(cached / "registry", home / "registry")
    env = dict(os.environ, TMPDIR=str(tmp), CARGO_HOME=str(home), CARGO_TARGET_DIR=str(target),
               CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", RUST_TEST_THREADS="1",
               CARGO_BUILD_JOBS="12", RUST_TEST_NOCAPTURE="1")
    env.pop("HDLAB_BACKEND_LIB_DIR", None)
    script = "tests/abi/abi_parity.sh"
    # Wave 1 hard-codes its target. Preserve $0, cwd, every command and assertion.
    body = (ROOT / script).read_text().replace(
        "export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/hdlab-cargo-target}"",
        'export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:?}"')
    require("/dev/shm/" not in body, "unexpected ABI scratch path")
    run(["bash", "-c", body, script], env, ["staging_control_and_decode", "transfer_lifetime_and_generation"])
    run(["bash", "tests/core/run_host.sh"], env)
    # allowlist_and_namespace issues both GET and POST /v1/messages and asserts 404.
    run(["cargo", "test", "--offline", "--locked", "-p", "hdlab-serve", "-p", "hdlab-worker",
         "-p", "hdlab-core", "--", "--nocapture"], env,
        ["allowlist_and_namespace", "ordered_stops_and_usage", "shm_p99_round_trip",
         "bounded_priority_and_stale", "isolation_epoch_fencing_and_clean_shutdown",
         "parent_death_discards_rings", "anti_eviction_and_extent"])
    show(dict(p0_d="PASS", mode="host-mock", routes=len(ROUTES), shm_lengths=boundaries,
              messages_status=404))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run all host probes and failure injections")
    parser.parse_args()
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="hdlab-p0d-") as work:
        audit(Path(work))
