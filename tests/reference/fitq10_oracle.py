"""FITQ v1 / snapshot 1.0. Small in-memory, independent CPU fixture codec."""
from copy import deepcopy
import hashlib
import json
import math
import struct

if __package__:
    from .fitq10_codes import CODES, K_T2, K0, K1, MASK, MUL
    from .scalar import emit_dir, f32, mul, rejects, require, write_json
else:
    from fitq10_codes import CODES, K_T2, K0, K1, MASK, MUL
    from scalar import emit_dir, f32, mul, rejects, require, write_json

WIDTH = {d: n for n, names in [(1, "BOOL U8 I8 F8_E4M3 F8_E5M2"),
                                (2, "U16 I16 F16 BF16"), (4, "U32 I32 F32"),
                                (8, "U64 I64 F64")] for d in names.split()}
COMMON = {"kind", "shape", "layer", "role", "parts"}
CODE = {"code", "effort", "centre", "L", "V", "kS", "unit"}
ROT = {"rot_in", "rot_out", "sign_in"}
FIELDS = dict(packed=CODE | ROT, packedrow=CODE, plain8=ROT, int8row=set(),
              exact={"dtype"}, signs={"n", "block"})
DIGESTS = {"signature", "tensor_sha256", "weights_sha256"}
UINT64_MAX = (1 << 64) - 1
PREFIX = struct.Struct("<4sIQ")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def weights_sha256(digests, records):
    return sha(canonical({"tensor_sha256": digests, "tensors": records}))


def signature(header):
    raw = canonical(header)
    marker = b'"signature":"'
    require(raw.count(marker) == 1, "ambiguous signature")
    i = raw.index(marker) + len(marker)
    return sha(raw[:i] + b"0" * 64 + raw[i + 64:])


def _seal(header, payload):
    """Seal records with existing offsets, also used to isolate negative checks."""
    meta = header["meta"]
    meta["weights_sha256"] = weights_sha256(meta["tensor_sha256"], header["tensors"])
    meta["signature"] = "0" * 64
    meta["signature"] = signature(header)
    raw = canonical(header)
    raw += b" " * (-(16 + len(raw)) % 64)
    return PREFIX.pack(b"FITQ", 1, len(raw)) + raw + payload


def _layout(records, meta):
    header = dict(format="FITQ", version=1, meta=deepcopy(meta),
                  tensors={k: deepcopy(t) for k, t in records.items()})
    hashes = header["meta"]["tensor_sha256"] = {}
    payload = bytearray()
    for name, record in sorted(header["tensors"].items()):
        digest = hashlib.sha256()
        for key, blob in sorted(record["parts"].items()):
            payload.extend(bytes(-len(payload) % 64))
            record["parts"][key] = [len(payload), len(blob)]
            payload.extend(blob)
            digest.update(blob)
        hashes[name] = digest.hexdigest()
    return header, payload


def write_fitq(records, meta=None):
    """Input records contain bytes in parts. All offsets and hashes are derived."""
    meta = {"partial": None, "snapshot": "1.0", **(meta or {})}
    require(not DIGESTS.intersection(meta), "writer owns digests")
    for t in records.values():
        if t["kind"] in ("packed", "packedrow"):
            require(t["code"] in CODES and t["unit"] == CODES[t["code"]].unit,
                    "writer unit differs from pinned setting")
    data = _seal(*_layout(records, meta))
    read_fitq(data)
    return data


def integer(n):
    return type(n) is int and 0 <= n <= UINT64_MAX


def block(n, size):
    require(integer(size) and size and size & (size - 1) == 0 and n % size == 0,
            "invalid Hadamard block")


def signs(blob, n):
    word = int.from_bytes(blob, "little")
    require(len(blob) == 4 * ((n + 31) // 32) and word >> n == 0, "sign bits")
    return [1 - 2 * ((word >> j) & 1) for j in range(n)]


def pieces(width):
    for start in range(0, width, 256):
        yield min(width - start, 256)


def ring_bytes(code, count):
    return 4 * ((count // 4 * code.kS + 31) // 32)


def ring(blob, name, count):
    """One independent 16x16 tile or one lookup piece. Emit row-major u8."""
    code = CODES[name]
    require(32 <= count <= 256 and count % 32 == 0 and
            len(blob) == ring_bytes(code, count), "piece length")
    steps = count // 4
    stride = code.kS_c or code.kS
    size = steps * stride
    # MSB-first bit string over *coarse* LE words. The remaining plane is
    # packed per lane, including on short rings with partial coarse words.
    end = 4 * ((size + 31) // 32)
    stream = "".join(f"{word:032b}" for word, in struct.iter_unpack("<I", blob[:end]))
    require("1" not in stream[size:], "nonzero tail padding")
    stream = stream[size - code.L:size] + stream[:size]
    fine = blob[end:]
    result = bytearray()
    for step in range(steps):
        j = (step + 1) * stride
        state = int(stream[j:j + code.L], 2)
        phase = step % 4
        if not code.f_bits:
            r = state * K_T2[phase] & 0xffffffff
            result.extend(struct.pack("<I", (r + (r & MASK) * MUL) & 0xffffffff))
            continue
        for lane in range(4):
            a = (state * K0[phase] >> (8 * lane)) & 255
            coarse = (a & 15) + (a >> 4)
            if code.L == 32:
                coarse += (state * K1[phase] >> (8 * lane)) & 15
            if code.f_bits == 3:
                # Three bytes carry six triples in their low six bits.
                # Concatenating the spare pairs supplies triples six and seven.
                group, s = divmod(step, 8)
                b = fine[group * 12 + lane:group * 12 + 12:4]
                spare = sum((x >> 6) << (2 * i) for i, x in enumerate(b))
                value = ((b[s // 2] if s < 6 else spare) >> (3 * (s % 2))) & 7
            else:
                word, shift = divmod(step * code.f_bits, 8)
                value = (fine[4 * word + lane] >> shift) & ((1 << code.f_bits) - 1)
            result.append(code.sc * coarse + code.delta * value)
    return bytes(result)


def sizes(t, records):
    kind, shape = t["kind"], t["shape"]
    if kind == "exact":
        return {"data": math.prod(shape) * WIDTH[t["dtype"]]}
    require(len(shape) == (1 if kind == "signs" else 2) and all(shape), "invalid shape")
    n = shape[0]
    sign_bytes = 4 * ((n + 31) // 32)
    if kind == "signs":
        require(integer(t["n"]) and t["n"] == n, "sign count")
        block(n, t["block"])
        return {"bits": sign_bytes}
    k = shape[1]
    if kind in ("packed", "packedrow"):
        c = CODES[t["code"]]
        require(all(integer(t[x]) for x in ("L", "V", "kS")) and
                (t["L"], t["V"], t["kS"], t["centre"]) == (c.L, 4, c.kS, c.centre)
                and isinstance(t["effort"], str), "trellis geometry")
        u = t["unit"]
        require(type(u) in (float, int) and 0 < u == f32(u), "unrepresentable unit")
    if kind == "int8row":
        return {"scale": 2 * n, "u8": n * k}
    if kind == "packedrow":
        require(k % 32 == 0, "packedrow width")
        return {"scale": 2 * n, "streams": n * (k // 256 * ring_bytes(c, 256)
                                               + ring_bytes(c, k % 256))}
    require(n % 16 == k % 16 == 0, "matrix dimensions")
    block(k, t["rot_in"])
    block(n, t["rot_out"])
    key = t["sign_in"]
    if t["rot_in"] == 1:
        require(key is None, "identity rotation with signs")
    else:
        s = records.get(key) if isinstance(key, str) else None
        require(s and s["kind"] == "signs" and s["n"] == k and
                s["block"] == t["rot_in"], "missing or incompatible signs")
    parts = {"s_row": 2 * n}
    if kind == "plain8":
        parts["u8"] = n * k
    else:
        parts["streams"] = (n * k // 256) * ring_bytes(c, 256)
    if t["rot_out"] > 1:
        parts["out_signs"] = sign_bytes
    return parts


def _validate(records, need, meta):
    require(need <= records.keys(), "missing required tensor")
    for name in list(need):
        t = records[name]
        if t["kind"] in ("packed", "plain8") and isinstance(t.get("sign_in"), str):
            need.add(t["sign_in"])
    for name, t in records.items():
        kind = t["kind"]
        require(kind not in ("plain6", "int6row"), "retired kind")
        if name not in need:
            continue
        require(kind in FIELDS and set(t) == COMMON | FIELDS[kind], "unknown kind/fields")
        if t["role"] == "experts" and name.endswith((".gate_up", ".down")):
            require(type(meta.get("names")) is dict and meta["names"], "expert names")
        parts = t["parts"]
        require(sizes(t, records) == {p: len(b) for p, b in parts.items()}, "wrong part sizes")
        for p, b in parts.items():
            if p in ("bits", "out_signs"):
                signs(b, t["shape"][0])
            if p in ("s_row", "scale"):
                require(all(math.isfinite(x) and x != 0 for x, in struct.iter_unpack("<e", b)),
                        "invalid FP16 scale")
        if kind == "packedrow":
            # Decode each tail to validate padding even when no row was requested.
            n, k = t["shape"]
            if k % 256:
                stride = len(parts["streams"]) // n
                tail = ring_bytes(CODES[t["code"]], k % 256)
                for end in range(stride, n * stride + 1, stride):
                    ring(parts["streams"][end - tail:end], t["code"], k % 256)


def read_fitq(data, *, trusted=None, need=None):
    """Verify physical layout and all digests before interpreting any required data."""
    require(len(data) >= 16, "truncated prefix")
    magic, version, h = PREFIX.unpack_from(data)
    require(magic == b"FITQ" and version == 1 and 16 + h <= len(data)
            and (16 + h) % 64 == 0, "invalid FITQ prefix")
    stored = data[16:16 + h]
    raw = stored.rstrip(b" ")
    obj = json.loads(raw.decode("ascii"))
    # Byte equality also rejects duplicate keys, nonminimal numbers and alternate escapes.
    require(canonical(obj) == raw and len(stored) - len(raw) < 64, "noncanonical JSON")
    require(type(obj) is dict and set(obj) == {"format", "meta", "version", "tensors"}
            and obj["format"] == "FITQ" and integer(obj["version"]) and obj["version"] == 1,
            "header fields")
    meta, entries = obj["meta"], obj["tensors"]
    require(type(entries) is dict and type(meta) is dict and DIGESTS <= meta.keys()
            and meta.get("partial", False) is None and meta.get("snapshot") == "1.0"
            and not {"sizes", "stats"} & meta.keys(), "snapshot metadata")
    require(meta["signature"] == signature(obj), "signature mismatch")
    digest = weights_sha256(meta["tensor_sha256"], entries)
    require(meta["weights_sha256"] == digest and trusted in (None, digest), "weights digest")
    payload = memoryview(data)[16 + h:]
    cursor, records, hashes = 0, {}, {}
    for name, t in entries.items():
        require(type(t) is dict and COMMON <= t.keys() and type(t["kind"]) is str
                and type(t["role"]) is str and type(t["layer"]) is int
                and type(t["shape"]) is list and all(map(integer, t["shape"]))
                and type(t["parts"]) is dict, "record fields")
        parts, digest = {}, hashlib.sha256()
        for part, span in t["parts"].items():
            require(type(span) is list and len(span) == 2 and all(map(integer, span)), "part span")
            start, size = span
            require(start == (cursor + 63) // 64 * 64 and start + size <= len(payload)
                    and not any(payload[cursor:start]), "offset, extent or gap")
            cursor = start + size
            parts[part] = bytes(payload[start:cursor])
            digest.update(parts[part])
        hashes[name] = digest.hexdigest()
        records[name] = {**t, "parts": parts}
    require(cursor == len(payload) and hashes == meta["tensor_sha256"], "tensor digest or EOF")
    try:
        _validate(records, set(records if need is None else need), meta)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid tensor metadata") from exc
    return meta, records


def qvalues(t):
    if "u8" in t["parts"]:
        return t["parts"]["u8"]
    n, k = t["shape"]
    name = t["code"]
    src = t["parts"]["streams"]
    out = bytearray(n * k)
    cursor = 0

    def take(count):
        nonlocal cursor
        start = cursor
        cursor += ring_bytes(CODES[name], count)
        return ring(src[start:cursor], name, count)

    if t["kind"] == "packedrow":
        for r in range(n):
            out[r * k:(r + 1) * k] = b"".join(take(count) for count in pieces(k))
    else:
        for r in range(0, n, 16):
            for col in range(0, k, 16):
                tile = take(256)
                for i in range(16):
                    start = (r + i) * k + col
                    out[start:start + 16] = tile[16 * i:16 * i + 16]
    return bytes(out)


def hadamard(row, size, sign):
    """FP64 direct Sylvester matrix product, signs on the result."""
    return [sign[i] * math.fsum((-1 if (i & j).bit_count() % 2 else 1) *
                                row[i // size * size + j] for j in range(size)) / math.sqrt(size)
            for i in range(len(row))]


def decode(records, name):
    """Return flat FP32 weights, integer signs, or unchanged exact LE bytes."""
    t = records[name]
    p = t["parts"]
    if t["kind"] == "exact":
        return p["data"]
    if t["kind"] == "signs":
        return signs(p["bits"], t["n"])
    n, k = t["shape"]
    q = qvalues(t)
    scale = [x for x, in struct.iter_unpack("<e", p.get("scale", p.get("s_row")))]
    w = [[mul(mul(f32(q[i * k + j] - t.get("centre", 128)), t.get("unit", 1)), scale[i])
          for j in range(k)] for i in range(n)]
    if t.get("rot_in", 1) > 1:
        s = decode(records, t["sign_in"])
        w = [hadamard(row, t["rot_in"], s) for row in w]
    if t.get("rot_out", 1) > 1:
        s = signs(p["out_signs"], n)
        w = zip(*(hadamard(col, t["rot_out"], s) for col in zip(*w)))
    return [f32(x) for row in w for x in row]


def fixtures():
    """Deterministic small records. No checkpoint weights or converter dependency."""
    prefix = "model.language_model.layers."
    experts = "mlp.experts"
    meta = dict(partial=None, snapshot="1.0", names=dict(layers=prefix, experts=experts),
                synthetic=True, description="FITQ \u03bc \U0001d11e")
    records = {}

    def record(name, kind, shape, parts, role, layer=-1, **extra):
        records[name] = dict(kind=kind, shape=shape, layer=layer, role=role,
                             parts=parts, **extra)

    def scales(n):
        return b"".join(struct.pack("<e", (-1)**i * (7 + i) / 128) for i in range(n))

    def stream(code, count, seed):
        c = CODES[code]
        words = [((j + seed) * 0x9e3779b9 ^ (j + seed)**3) & 0xffffffff
                 for j in range(ring_bytes(c, count) // 4)]
        size = count // 4 * (c.kS_c or c.kS)
        words[(size - 1) // 32] &= 0xffffffff << (-size % 32)
        return struct.pack(f"<{len(words)}I", *words)

    for width in (16, 32, 48):
        key = f"L0.in.test{width}"
        record(key, "signs", [width], {"bits": (0x598e59c3716e % (1 << width)).to_bytes(
            (width + 31) // 32 * 4, "little")}, "signs", 0, n=width, block=8)
    def matrix(name, i, projection, expert):
        c = CODES[name]
        extra = dict(code=name, centre=c.centre, L=c.L, kS=c.kS, V=4, effort="1x", unit=c.unit)
        # Hidden width 16, intermediate width 32. Both fused and separate projections.
        n, k = (16, 32) if projection == "down" else (64 if projection == "gate_up" else 32, 16)
        parts = dict(s_row=scales(n), streams=b"".join(
            stream(name, 256, 11 + i + 37 * j) for j in range(n*k // 256)))
        ri, ro = (1 if i == 0 else 8), (1 if i == 1 else 16)
        if ro > 1:
            parts["out_signs"] = (0x45f7ba6aa347116b % (1 << n)).to_bytes(4*((n+31)//32), "little")
        record(f"{prefix}0.{experts}.{expert}.{projection}", "packed", [n, k], parts,
               "experts", 0, rot_in=ri, rot_out=ro, sign_in=f"L0.in.test{k}" if ri > 1 else None,
               **extra)

    for i, (name, c) in enumerate(CODES.items()):
        matrix(name, i, "gate_up" if i % 2 == 0 else "down", i // 2)
        extra = dict(code=name, centre=c.centre, L=c.L, kS=c.kS, V=4, effort="1x", unit=c.unit)
        for width in (32, 160, 256, 288, 480, 544):
            parts = dict(scale=scales(2), streams=b"".join(
                stream(name, count, 5 + 31 * r + j) for r in range(2)
                for j, count in enumerate(pieces(width))))
            record(f"rows.{name}.{width}", "packedrow", [2, width], parts, "table", **extra)
    matrix("t2p5", 7, "down", 3)
    for i, (name, projection) in enumerate(zip(("t3p5", "t4", "t5"), ("gate", "up", "down"))):
        matrix(name, 8 + i, projection, 4)
    record("lm_head.weight", "plain8", [16, 48],
           dict(s_row=scales(16), out_signs=struct.pack("<I", 0x1873), u8=bytes(range(256)) * 3),
           "head", rot_in=8, rot_out=4, sign_in="L0.in.test48")
    record("embed", "int8row", [2, 5], dict(scale=scales(2), u8=bytes([0, 128, 255, 127, 129] * 2)),
           "embedding")
    for dtype, size in WIDTH.items():
        record(f"exact.{dtype}", "exact", [3], dict(data=bytes(range(3 * size))), "norms", dtype=dtype)
    return meta, records


def expected(records):
    """Per-record raw byte answers. Matrices in row order, signs as signed bytes."""
    out, manifest = bytearray(), {}
    for name, t in sorted(records.items()):
        values = decode(records, name)
        if t["kind"] == "exact":
            buf = values
        elif t["kind"] == "signs":
            buf = struct.pack(f"<{len(values)}b", *values)
        else:
            buf = qvalues(t) + struct.pack(f"<{len(values)}f", *values)
        manifest[name] = dict(offset=len(out), size=len(buf), sha256=sha(buf))
        out.extend(buf)
    return out, manifest


def malformed(meta, records, good):
    h = 16 + PREFIX.unpack_from(good)[2]
    yield "truncate", good[:-1]
    yield "trailer", good + b"\0"
    yield "version", good[:4] + b"\x02" + good[5:]
    yield "overflow", good[:8] + bytes([255]) * 8 + good[16:]
    yield "header_padding", good[:h-1] + b"\t" + good[h:]
    yield "payload_gap", good[:h+4] + b"\x01" + good[h+5:]
    yield "payload_digest", good[:h] + bytes([good[h] ^ 1]) + good[h+1:]
    yield "signature", good.replace(b"synthetic", b"Synthetic", 1)
    # Keep the signature valid to isolate the weights digest comparison.
    header = json.loads(good[16:h])
    header["meta"]["weights_sha256"] = "f" * 64
    header["meta"]["signature"] = signature(header)
    yield "weights", good[:16] + canonical(header).ljust(h-16) + good[h:]
    yield "missing_names", _seal(*_layout(records, {k: v for k, v in meta.items() if k != "names"}))
    # Sign the noncanonical *stored* text. A verifier that only checks the
    # hashes and relies on a permissive JSON decoder would accept these.
    raw = good[16:h].rstrip(b" ")
    for label, text in (("noncanonical", b" " + raw), ("duplicate", b'{"version":1,' + raw[1:])):
        marker = b'"signature":"'
        i = text.index(marker) + len(marker)
        digest = sha(text[:i] + b"0" * 64 + text[i+64:]).encode()
        text = text[:i] + digest + text[i+64:]
        text += b" " * (-(16 + len(text)) % 64)
        yield label, PREFIX.pack(b"FITQ", 1, len(text)) + text + good[h:]
    header, payload = _layout(records, meta)
    header["tensors"]["embed"]["parts"]["scale"][0] += 64
    yield "offset", _seal(header, payload)
    header, payload = _layout(records, meta)
    header["tensors"]["embed"]["parts"]["u8"][1] = UINT64_MAX
    yield "extent", _seal(header, payload)
    for key, value in (("partial", {}), ("sizes", {}), ("stats", {})):
        yield key, _seal(*_layout(records, {**meta, key: value}))
    for name, field, bad in [
            ("embed", "kind", "int6row"), ("lm_head.weight", "kind", "plain6"),
            ("lm_head.weight", "sign_in", "L0.in.test16"), ("lm_head.weight", "rot_in", 3),
            ("exact.F32", "shape", [1 << 63, 8]), ("exact.F16", "dtype", "future"),
            ("rows.t3.32", "unit", 0.1), ("rows.t5.32", "L", 24),
            ("rows.t3p5.32", "centre", 21.25), ("rows.t2p5.32", "kS", 8),
            ("rows.t4.32", "V", 2), ("rows.t6.32", "code", "future")]:
        changed = deepcopy(records)
        changed[name][field] = bad
        yield f"{name}.{field}", _seal(*_layout(changed, meta))
    for name, part, i, mask in [("L0.in.test16", "bits", 3, 128),
                                ("lm_head.weight", "out_signs", 2, 1),
                                ("rows.t2p5.288", "streams", 88, 1),
                                ("rows.t3p5.32", "streams", 4, 1)]:
        changed = deepcopy(records)
        p = changed[name]["parts"]
        blob = bytearray(p[part])
        blob[i] ^= mask
        p[part] = bytes(blob)
        yield f"{name}.padding", _seal(*_layout(changed, meta))
    for u in (0, 0x8000, 0x7c00, 0x7fff):
        changed = deepcopy(records)
        changed["embed"]["parts"]["scale"] = struct.pack("<HH", u, 0x3c00)
        yield f"scale.{u}", _seal(*_layout(changed, meta))


def self_test(directory=None):
    meta, records = fixtures()
    data = write_fitq(records, meta)
    stored, restored = read_fitq(data)
    assert restored == records
    assert data == write_fitq(dict(reversed(list(restored.items()))), meta)
    read_fitq(data, trusted=stored["weights_sha256"])
    rejects(read_fitq, data, trusted="0" * 64)
    rejects(read_fitq, data, need={"missing"})
    assert decode(records, "embed")[:3] == [-7, 0, 127 * 7/128]
    assert hadamard([1, 2, 3, 4], 4, [1, -1, 1, -1]) == [5, 1, -2, 0]
    for c in CODES:
        assert ring(bytes(ring_bytes(CODES[c], 256)), c, 256) == bytes(256)
        code = CODES[c]
        unit_state = struct.pack("<I", 1 << (32 - (code.kS_c or code.kS)))
        first = ring(unit_state.ljust(ring_bytes(code, 32), b"\0"), c, 32)[:4]
        assert first == bytes({0: [174, 17, 96, 77], 6: [16, 10, 11, 14],
                               8: [code.sc * v for v in (25, 11, 17, 24)]}[code.kS_c])
    # T5's two last triples straddle all three spare bit pairs.
    fine = bytes([0x80]*4 + [0xc0]*4 + [0x40]*4)
    assert ring(bytes(8) + fine, "t5", 32) == bytes(24) + bytes([42]*4 + [21]*4)
    # Stored unit is authoritative for the reader, including non-default efforts.
    custom = deepcopy(records["rows.t2.32"])
    custom["unit"] = 0.5
    rejects(write_fitq, {"test": custom})
    other = _seal(*_layout({"test": custom}, meta))
    _, rec = read_fitq(other)
    assert decode(rec, "test")[0] == (qvalues(custom)[0] - custom["centre"]) * 0.5 * 7/128
    future = _seal(*_layout({"test": custom, "future": {**custom, "kind": "new"}}, meta))
    read_fitq(future, need={"test"})
    rejects(read_fitq, future)
    damaged = bytearray(future)
    damaged[16 + PREFIX.unpack_from(future)[2]] ^= 1
    rejects(read_fitq, damaged, need={"test"})
    raw, manifest = expected(restored)
    # Synthetic regression controls, independent of any engine output.
    assert sha(data) == "58e76bc218a70194c1ffddd3cb8ba8b95c61c2c17a0eeef95d894b218a21892a"
    assert sha(raw) == "643bf3619bc7028e2a0f2aea51f8a7f27fef24d86fc97e46cf54ee14c217b0b1"
    if directory:
        (directory / "all.fitq").write_bytes(data)
        (directory / "all.bin").write_bytes(raw)
        (directory / "stored_unit.fitq").write_bytes(other)
        (directory / "stored_unit.bin").write_bytes(expected(rec)[0])
        write_json(directory, "fitq.json", dict(file_sha256=sha(data), output_sha256=sha(raw),
                                                meta=stored, outputs=manifest))
    failures = list(malformed(meta, records, data))
    for label, bad in failures:
        try:
            rejects(read_fitq, bad)
        except AssertionError as exc:
            raise AssertionError(label) from exc
        if directory:
            (directory / (label + ".invalid")).write_bytes(bad)
    print(f"FITQ Python PASS ({len(records)} tensors, {len(failures)} negatives, SHA-256 {sha(data)})")


if __name__ == "__main__":
    self_test(emit_dir(__doc__))
