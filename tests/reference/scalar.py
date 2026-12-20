"""Small scalar building blocks. All reductions are ordered left to right."""
import argparse
import json
import math
from pathlib import Path
import struct

_FLOAT = struct.Struct("<f")
_UINT = struct.Struct("<I")


def f32(x):
    return _FLOAT.unpack(_FLOAT.pack(x))[0]


def bits(x):
    return _UINT.unpack(_FLOAT.pack(x))[0]


def as_float(u):
    return _FLOAT.unpack(_UINT.pack(u))[0]


def bf16_bits(x):
    u = bits(x)
    if (u & 0x7fffffff) > 0x7f800000:
        return (u >> 16) | 0x40
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16


def bf16(x):
    return as_float(bf16_bits(x) << 16)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(x):
    x = f32(x)
    require(math.isfinite(x), "nonfinite FP32 input")
    return x


def add(a, b):
    return f32(a + b)


def mul(a, b):
    return f32(a * b)


def total(values):
    acc = 0.0
    for value in values:
        acc = add(acc, value)
    return acc


def dot(a, b):
    return total(mul(x, y) for x, y in zip(a, b, strict=True))


def sigmoid(x):
    e = f32(math.exp(-abs(x)))
    return f32((1.0 if x >= 0 else e) / add(1.0, e))


def softmax(logits):
    x = list(map(finite, logits))
    m = max(x)
    # A very negative difference can overflow FP32 but its exponential is zero.
    exps = [f32(math.exp(f32(v - m))) if v - m > -105 else 0.0 for v in x]
    z = total(exps)
    return [f32(v / z) for v in exps]


def normalized(row, rms=False, eps=1e-6):
    energy = dot(row, row)
    if rms:
        energy = f32(energy / len(row))
        inv = f32(1 / math.sqrt(add(energy, f32(eps))))
        return [mul(x, inv) for x in row]
    norm = f32(math.sqrt(add(energy, f32(eps))))
    return [f32(x / norm) for x in row]


def rejects(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, OverflowError):
        return
    raise AssertionError(f"{fn.__name__} accepted malformed input")


def emit_dir(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--emit", type=Path, metavar="DIR", help="also export synthetic vectors")
    directory = parser.parse_args().emit
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(directory, name, data):
    if directory:
        (directory / name).write_text(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                                  allow_nan=False) + "\n", encoding="ascii")
