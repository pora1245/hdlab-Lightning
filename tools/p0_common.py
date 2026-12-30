"""Shared offline inputs, validation and reporting for the P0 tools."""
import hashlib
import json
import math
import os
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        from pip._vendor import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
REFS = Path(os.environ.get("HDLAB_REFS", "/dev/shm/hdlab-sportscar-ram/refs"))
LIMITS = tomllib.loads((ROOT / "tests/tolerances.toml").read_text())
GIB = 1 << 30
MIB = 1 << 20
QWEN_TABLE = 320_001_536 * (160 + 2)
S_SLOT = 4 * (36 * 48 * 128**2 + 36 * 3 * 10240 + 9 * 10240 + 12 * 4 * 128)
KV_LAYER = 2 * 256 * 2 * 66 // 64 + 128 * 4 // 4
KV_TOK = 12 * KV_LAYER


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rejects(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"invalid input accepted by {function.__name__}")


def integer(n, minimum=0, maximum=(1 << 64) - 1):
    require(type(n) is int and minimum <= n <= maximum, f"invalid integer {n!r}")
    return n


def number(x, minimum=0):
    require(type(x) in (float, int) and math.isfinite(x) and x >= minimum, f"invalid number {x!r}")
    return x


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def loads(text):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON key")
        return result

    def finite(value):
        n = float(value)
        require(math.isfinite(n), "nonfinite number")
        return n

    return json.loads(text, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


def show(record):
    print(json.dumps(record, allow_nan=False, sort_keys=True))


def codes():
    data = (REFS / "fitq10/codes_fitq10.json").read_bytes()
    require(sha(data) == "a2b8695e2fe3dff89b31096cab20804816be7bc4b13b621016d0a02bdd4539eb",
            "unexpected code dictionary")
    document = loads(data)
    return {r["code"]: r["geometry"] for r in document["codes"].values()}, document


def percentiles(samples):
    values = sorted(number(v) for v in samples)
    require(values, "empty latency series")
    return {f"p{p}": values[(p * len(values) - 1) // 100] for p in (50, 95, 99)}
