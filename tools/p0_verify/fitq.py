"""Streaming FITQ 1.0 integrity and physical inventory, independent of the loader."""
from collections import Counter
import hashlib
import math
import re
import struct

from p0_common import canonical, codes, integer, loads, require, sha

GEOMETRY, DICTIONARY = codes()
WIDTH = {dtype: size for size, types in (
    (1, "BOOL U8 I8 F8_E4M3 F8_E5M2"), (2, "U16 I16 F16 BF16"),
    (4, "U32 I32 F32"), (8, "U64 I64 F64")) for dtype in types.split()}
COMMON = {"shape", "parts", "kind", "layer", "role"}
ROT = {"rot_in", "rot_out", "sign_in"}
TRELLIS = {"code", "effort", "centre", "unit", "V", "L", "kS"}
FIELDS = {"exact": {"dtype"}, "signs": {"n", "block"}, "int8row": set(),
          "plain8": ROT, "packed": ROT | TRELLIS, "packedrow": TRELLIS}


def alignment(width, block):
    integer(block, 1)
    require(not (block & (block - 1)) and width % block == 0, "invalid rotation")


def sizes(record, tensors):
    kind, shape = record["kind"], record["shape"]
    require(kind in FIELDS and set(record) == COMMON | FIELDS[kind], "unrecognized required record")
    require(isinstance(shape, list) and type(record["layer"]) is int and record["layer"] >= -1
            and isinstance(record["role"], str) and record["role"], "invalid shape, layer or role")
    for d in shape:
        integer(d, 1)
    if kind == "exact":
        require(record["dtype"] in WIDTH, "unknown dtype")
        return {"data": integer(math.prod(shape) * WIDTH[record["dtype"]])}
    if kind == "signs":
        n = integer(record["n"], 1)
        require(shape == [n], "sign width")
        alignment(n, record["block"])
        return {"bits": (n + 31) // 32 * 4}
    require(len(shape) == 2, "matrix required")
    n, k = shape
    if kind in ("packed", "packedrow"):
        require(record["code"] in GEOMETRY and isinstance(record["effort"], str), "invalid code")
        g = GEOMETRY[record["code"]]
        for key in ("V", "L", "kS"):
            require(integer(record[key]) == g[key], "incorrect " + key)
        unit = record["unit"]
        require(record["centre"] == g["centre"] and type(unit) in (int, float) and
                0 < unit <= 3.4028234663852886e38 and
                struct.unpack("<f", struct.pack("<f", unit))[0] == unit, "centre/unit")
    if kind == "int8row":
        return {"scale": n * 2, "u8": n * k}
    if kind == "packedrow":
        require(k % 32 == 0, "partial row alignment")
        words = k // 256 * g["W"] + (k % 256 * g["kS"] + 127) // 128
        return {"scale": n * 2, "streams": 4 * words * n}
    require(n % 16 == k % 16 == 0, "partial tile")
    alignment(k, record["rot_in"])
    alignment(n, record["rot_out"])
    key = record["sign_in"]
    if record["rot_in"] == 1:
        require(key is None, "identity has sign reference")
    else:
        signs = tensors.get(key, {})
        require(signs.get("kind") == "signs" and signs["n"] == k and
                signs["block"] == record["rot_in"], "wrong sign reference")
    parts = {"s_row": 2 * n}
    if kind == "plain8":
        parts["u8"] = n * k
    else:
        parts["streams"] = n * k // 256 * g["W"] * 4
    if record["rot_out"] > 1:
        parts["out_signs"] = (n + 31) // 32 * 4
    return parts


def validate_chunk(record, part, data, at, last):
    if part in ("s_row", "scale"):
        require(all(0 < (s & 0x7fff) < 0x7c00 for s, in struct.iter_unpack("<H", data)),
                "zero or nonfinite scale")
    if part in ("out_signs", "bits") and last and record["shape"][0] % 32:
        require(int.from_bytes(data[-4:], "little") >> (record["shape"][0] % 32) == 0,
                "sign padding")
    if part == "streams" and record["kind"] == "packedrow":
        n, d = record["shape"]
        padding = -(d // 4 * record["kS"]) % 32
        if padding:
            stride = record["parts"][part][1] // n
            # Split codes pad the coarse tail before its complete fine planes.
            fine_bytes = (d % 256)*GEOMETRY[record["code"]].get("f_bits", 0)//8
            for i in range((-at-4-fine_bytes) % stride, len(data), stride):
                require(struct.unpack_from("<I", data, i)[0] % (1 << padding) == 0, "tail padding")


def read_exact(file, n):
    data = file.read(n)
    require(len(data) == n, "truncated file")
    return data


def verify(file, trusted=None, optional=()):
    magic, version, length = struct.unpack("<4sIQ", read_exact(file, 16))
    require((magic, version) == (b"FITQ", 1) and length % 64 == 48 and length < 2**31,
            "bad FITQ prefix")
    raw = read_exact(file, length)
    text = raw.rstrip(b" ")
    doc = loads(text.decode("utf-8"))
    require(canonical(doc) == text and length - len(text) < 64, "noncanonical header")
    require(set(doc) == {"format", "version", "meta", "tensors"} and
            doc["format"] == "FITQ" and integer(doc["version"]) == 1, "invalid header")
    meta, tensors = doc["meta"], doc["tensors"]
    require(meta["partial"] is None and meta["snapshot"] == "1.0" and
            not {"stats", "sizes"}.intersection(meta), "expected complete 1.0 snapshot")
    sig = meta["signature"]
    require(re.fullmatch("[a-f0-9]{64}", sig) and text.count(b'"signature":"') == 1,
            "ambiguous signature")
    unsigned = text.replace(b'"signature":"' + sig.encode(), b'"signature":"' + b"0"*64)
    require(sha(unsigned) == sig, "header integrity")
    digests = meta["tensor_sha256"]
    require(tensors and tensors.keys() == digests.keys(), "digest inventory")
    weights = sha(canonical(dict(tensor_sha256=digests, tensors=tensors)))
    require(weights == meta["weights_sha256"] and trusted in (None, weights), "wrong weights digest")
    end = 0
    inventory = {}
    roles = Counter()
    kinds = Counter()
    for name, r in tensors.items():  # already proven sorted
        kind = r["kind"]
        require(name and kind not in ("plain6", "int6row") and r["parts"], "retired or empty record")
        skip = kind not in FIELDS and name in optional
        expected = None if skip else sizes(r, tensors)
        if not skip:
            require(expected.keys() == r["parts"].keys(), f"wrong parts for {name}")
        digest = hashlib.sha256()
        total = 0
        for part, (offset, count) in r["parts"].items():
            gap = -end % 64
            require(integer(offset) == end + gap and integer(count, 1) and
                    (skip or expected[part] == count), f"extent mismatch {name}/{part}")
            end = integer(offset + count)
            integer(16 + length + end)
            require(read_exact(file, gap) == bytes(gap), "nonzero gap")
            for at in range(0, count, 4 << 20):
                data = read_exact(file, min(count-at, 4 << 20))
                digest.update(data)
                if not skip:
                    validate_chunk(r, part, data, at, at + len(data) == count)
            total += count
        require(digest.hexdigest() == digests[name], "corrupt tensor " + name)
        if not skip:
            roles[r["role"]] += total
            kinds[kind] += total
            inventory[name] = dict(r, bytes=total)
    require(not file.read(1), "trailing data")
    return dict(format="FITQ 1.0", weights_sha256=weights, signature=sig, trusted=trusted is not None,
                file_bytes=16 + length + end, role_bytes=roles, kind_bytes=kinds, tensors=inventory,
                names=meta.get("names"), skipped=sorted(tensors.keys()-inventory.keys()))


def fixture(mutate=None):
    """Construct a small signed container. Fixture sizes are independent constants."""
    records = {}
    payload = bytearray()
    checks = {}

    def add(name, kind, shape, parts, **extra):
        offsets = {}
        digest = hashlib.sha256()
        for key, data in sorted(parts.items()):
            payload.extend(bytes(-len(payload) % 64))
            offsets[key] = [len(payload), len(data)]
            digest.update(data)
            payload.extend(data)
        checks[name] = digest.hexdigest()
        records[name] = dict(kind=kind, shape=shape, role=name, parts=offsets, layer=-1, **extra)

    def fields(code):
        g = GEOMETRY[code]
        return dict(code=code, effort="1x", unit=0.125, **{k: g[k] for k in ("centre", "V", "L", "kS")})

    one = struct.pack("<e", 1)
    add("exact", "exact", [1], {"data": bytes(4)}, dtype="F32")
    add("head", "plain8", [16, 16], {"s_row": one*16, "u8": bytes(256)},
        rot_in=1, rot_out=1, sign_in=None)
    add("input", "signs", [16], {"bits": b"\x05\0\0\0"}, n=16, block=16)
    for code, words in zip(sorted(GEOMETRY), (16, 20, 24, 28, 32, 40, 48), strict=True):
        add("matrix."+code, "packed", [16, 16],
            {"streams": bytes(words*4), "out_signs": bytes(4), "s_row": one*16},
            rot_in=16, rot_out=16, sign_in="input", **fields(code))
    add("rows", "packedrow", [2, 288], {"scale": one*2, "streams": bytes(184)}, **fields("t2p5"))
    add("table", "int8row", [1, 160], {"scale": one, "u8": bytes(160)})
    meta = dict(snapshot="1.0", partial=None, tensor_sha256=checks, signature="0"*64)
    if mutate:
        mutate(records, meta)
    meta["weights_sha256"] = sha(canonical(dict(tensors=records, tensor_sha256=checks)))
    doc = dict(format="FITQ", version=1, tensors=records, meta=meta)
    meta["signature"] = sha(canonical(doc))
    raw = canonical(doc)
    raw += b" " * (-(len(raw)+16) % 64)
    return struct.pack("<4sIQ", b"FITQ", 1, len(raw)) + raw + payload
