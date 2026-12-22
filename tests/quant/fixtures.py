"""Independent container writer and signed negative cases (stdlib only)."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys

dst = Path(sys.argv[1])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def record(kind, shape, **kw):
    return dict(kind=kind, shape=shape, layer=-1, role="fixture", **kw)


def halves(n, v):
    return struct.pack("<e", v) * n


def trellis(name, ks, centre, unit, length=32):
    return dict(code=name, kS=ks, L=length, V=4, unit=unit, centre=centre, effort="1x")


table = "layers.2.ff.3.down"
records = {
    "a": (record("signs", [16], n=16, block=4), {"bits": struct.pack("<I", 9)}),
    "b": (record("plain8", [16, 16], rot_in=4, rot_out=2, sign_in="a"),
          {"s_row": halves(16, 0.5), "out_signs": struct.pack("<I", 6), "u8": bytes(range(256))}),
    "c": (record("packed", [16, 32], rot_in=1, rot_out=1, sign_in=None,
                 **trellis("t4", 16, 28.5, 0.125)),
          {"s_row": halves(16, -2), "streams": bytes(128) + bytes([255]) * 128}),
    "d": (record("packedrow", [2, 288], **trellis("t2p5", 10, 126.35546875, 0.020539404824376106)),
          {"scale": halves(2, 2), "streams": bytes(184)}),
    "e": (record("packedrow", [1, 32], **trellis("t3p5", 14, 21.0, 0.25, 24)),
          {"scale": halves(1, 1), "streams": bytes(8) + bytes([255]) * 8}),
    table: (record("int8row", [2, 3]), {"scale": halves(1, 2) + halves(1, -1),
                                       "u8": bytes([0, 128, 255, 99, 129, 131])}),
    "á": (record("exact", [2, 2], dtype="BF16"), {"data": bytes(8)}),
    "😀": (record("exact", [2], dtype="F64"), {"data": struct.pack("<2d", 1.25, 2.5)}),
}
records[table][0]["layer"] = 2


def write(label, source=records, edit=None, raw=None):
    data = bytearray()
    digests = {}
    tensors = {}
    for name, (t, blobs) in sorted(copy.deepcopy(source).items()):
        tensors[name] = t
        t["parts"] = {}
        parts = bytearray()
        for key, blob in sorted(blobs.items()):
            data += bytes(-len(data) % 64)
            t["parts"][key] = [len(data), len(blob)]
            data += blob
            parts += blob
        digests[name] = sha(parts)
    meta = dict(snapshot="1.0", partial=None, signature="0"*64, tensor_sha256=digests,
                names=dict(layers="layers.", experts="ff"), extra=[1e-5, 0.0001, 1e16, 1.0, -0.0])
    if edit:
        edit(tensors, meta)
    meta.setdefault("weights_sha256", sha(canonical(dict(tensor_sha256=digests, tensors=tensors))))
    header = canonical(dict(format="FITQ", meta=meta, tensors=tensors, version=1))
    if raw:
        header = raw(header)
    header = header.replace(b'"signature":"' + b"0"*64, b'"signature":"' + sha(header).encode(), 1)
    header += b" " * (-(16 + len(header)) % 64)
    content = struct.pack("<4sIQ", b"FITQ", 1, len(header)) + header + data
    (dst / (label + ".fitq")).write_bytes(content)
    return content, meta["weights_sha256"], 16 + len(header)


ok, digest, payload = write("good")
(dst / "digest").write_text(digest)
for where, label in [(0, "magic"), (4, "version"), (8, "length"), (payload+4, "gap"),
                     (payload, "payload"), (ok.index(b'"signature":"')+13, "signature")]:
    bad = bytearray(ok)
    bad[where] ^= 1
    (dst / (label + ".fitq")).write_bytes(bad)
(dst / "trailing.fitq").write_bytes(ok + b"0")
(dst / "short.fitq").write_bytes(ok[:-1])
for label, name, change in [
    ("plain6", "b", dict(kind="plain6")), ("int6row", table, dict(kind="int6row")),
    ("ks", "c", dict(kS=14)), ("centre", "c", dict(centre=9)), ("fp64_unit", "c", dict(unit=0.1)),
    ("zero_unit", "c", dict(unit=0.0)), ("sign", "b", dict(sign_in="d")),
    ("block", "b", dict(rot_out=3)), ("size", "á", dict(dtype="F32")),
    ("overflow", "á", dict(shape=[2**63, 4])), ("extra", "a", dict(stat=1)),
    ("bad_code", "c", dict(code="t12")), ("optional", "😀", dict(kind="future"))]:
    write(label, edit=lambda t, m: t[name].update(change))
for label, change in [("partial", dict(partial={})), ("stats", dict(stats=[])), ("sizes", dict(sizes={})),
                      ("weights", dict(weights_sha256="0"*64))]:
    write(label, edit=lambda t, m: m.update(change))
write("offset", edit=lambda t, m: t["a"]["parts"].update(bits=[64, 4]))
write("tensor_hash", edit=lambda t, m: m["tensor_sha256"].update(a="f"*64))
for label, find, repl in [("spacing", b'"version":', b'"version": '),
                          ("duplicate", b'"version":1', b'"version":1,"version":1'),
                          ("order", b'{"format":"FITQ","meta":', b'{"version":1,"format":"FITQ","meta":'),
                          ("float", b'1e-05', b'1.0e-05'), ("nan", b'1e-05', b'NaN'),
                          ("escape", b'"ff"', b'"\\u0066f"')]:
    write(label, raw=lambda b: b.replace(find, repl))
for label, name, part, pos, byte in [
    ("pad", "d", "streams", 88, 1), ("split_pad", "e", "streams", 4, 1),
    ("unused_sign", "a", "bits", 3, 1), ("zero_scale", "b", "s_row", 1, 0),
    ("inf_scale", "d", "scale", 1, 124)]:
    case = copy.deepcopy(records)
    value = bytearray(case[name][1][part])
    value[pos] = byte
    case[name][1][part] = bytes(value)
    write(label, case)

# Check both sides of the SHA-256 padding and block boundaries against hashlib.
(dst / "valid").mkdir()
write("valid/padding", {
    str(n): (record("exact", [n], dtype="U8"), {"data": bytes(range(n))})
    for n in (0, 1, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129)
})

# Keep positive SM80 fixtures separate from the malformed file corpus.
import random

dst = dst / "sm80-fixtures"
dst.mkdir()
rng = random.Random(80)
matrices = {}


def matrix(name, n, k, ri, ro, code=None):
    key = f"signs.{k}.{ri}" if ri > 1 else None
    if key and key not in matrices:
        masks = rng.getrandbits(k).to_bytes((k + 31) // 32 * 4, 'little')
        matrices[key] = (record("signs", [k], n=k, block=ri), {"bits": masks})
    parts = {"s_row": b"".join(halves(1, ((i % 13) - 6.5) / 512) for i in range(n))}
    if ro > 1:
        parts["out_signs"] = rng.getrandbits(n).to_bytes((n + 31) // 32 * 4, 'little')
    if code:
        parts["streams"] = rng.randbytes(n * k * code["kS"] // 32)
    else:
        parts["u8"] = rng.randbytes(n * k)
    matrices[name] = (record("packed" if code else "plain8", [n, k], rot_in=ri,
                             rot_out=ro, sign_in=key, **(code or {})), parts)


for i, (name, ks, centre) in enumerate(zip(
        ["t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"],
        [8, 10, 12, 14, 16, 20, 24], [126.35546875] * 3 + [21, 28.5, 114.5, 112.5])):
    matrix(name, 320, 144, 16, 32 if i else 1, trellis(name, ks, centre, 0.125, 24 if i == 3 else 32))
matrix("plain", 320, 144, 16, 32)
matrix("compact", 48, 48, 8, 16, trellis("t3p5", 14, 21, 0.25, 24))
matrix("full", 256, 128, 64, 128)
matrix("down_a", 144, 160, 32, 16, trellis("t3p5", 14, 21, 0.125, 24))
matrix("down_b", 144, 160, 16, 16, trellis("t4", 16, 28.5, 0.125))
matrix("wide", 16, 8192, 4096, 1)
matrix("wide8192", 16, 8192, 8192, 1)
matrix("too_wide", 16, 16384, 16384, 1)
matrix("too_tall", 256, 16, 1, 256)
matrix("strips", 4112, 4096, 1, 1)
_, digest, _ = write("matrices", matrices)
(dst / "digest").write_text(digest)
