"""VX-P6 compatibility inventory. VXD is GGUF with additional binding metadata."""
from collections import Counter
import math
import struct

from p0_common import integer, require
from p0_verify.fitq import read_exact

# GGML id -> (elements per block, bytes per block)
BLOCKS = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 20: (32, 18), 30: (1, 2),
          **{58+i: (128, b) for i, b in enumerate((34, 42, 50, 58, 66, 82))}}
CORE = {62: 41523609600, 63: 25794969600, 8: 5166346240, 30: 165150720, 0: 10554880, 1: 81920}
DRAFT = {20: 1415577600, 12: 357580800, 8: 73809920, 30: 42112000, 0: 177152}
PLE = 320001536 * 90
BINDING = dict(fingerprint="0b3d4d3268c340a4", tok_tag="70fc704111d8aec3", format=1, n_embd=2560, vocab=248320)


def parse(file, vxd=False):
    def unpack(fmt):
        fmt = "<" + fmt
        return struct.unpack(fmt, read_exact(file, struct.calcsize(fmt)))

    def string():
        return read_exact(file, integer(unpack("Q")[0], 0, 1 << 26)).decode()

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            element, n = unpack("IQ")
            require(element != 9 and n <= 1 << 24, "bad GGUF array")
            for _ in range(n):
                value(element)
            return None
        return unpack("BbHhIif?xxQqd"[integer(t, 0, 12)])[0]

    magic, version, nt, nk = unpack("4sIQQ")
    require(magic == b"GGUF" and version in (2, 3) and nt, "GGUF prefix")
    meta = {}
    for _ in range(nk):
        key = string()
        require(key not in meta, "duplicate metadata")
        meta[key] = value(unpack("I")[0])
    align = integer(meta.get("general.alignment", 32), 1)
    require(align & (align-1) == 0, "GGUF alignment")
    tensors = {}
    tally = Counter()
    for _ in range(nt):
        name = string()
        require(name and name not in tensors, "tensor name")
        dims = unpack("Q" * integer(unpack("I")[0], 1, 4))
        kind, off = unpack("IQ")
        require(kind in BLOCKS, "unrecognized GGML type")
        width, size = BLOCKS[kind]
        require(min(dims) and dims[0] % width == 0, "GGUF block tail")
        n = integer(math.prod(dims) // width * size)
        tensors[name] = (off, n, dims, kind)
        tally[kind] += n
    header = file.tell() + (-file.tell() % align)
    end = 0
    for off, size, _, _ in sorted(tensors.values()):
        require(off == end + (-end % align), "GGUF overlap or gap")
        end = integer(off + size)
    file_size = file.seek(0, 2)
    require(header + end <= file_size <= header + end + (-end % align), "GGUF file size")
    if vxd:
        for k, expected in BINDING.items():
            actual = meta.get("vx.drafter." + k)
            if k in ("fingerprint", "tok_tag") and type(actual) is int:
                actual = f"{actual:016x}"
            require(actual == expected, "VXD binding " + k)
        require(nt == 34 and align == 256 and tally == DRAFT and file_size == 1889259776, "VXD inventory")
        require(Counter(t[-1] for t in tensors.values()) == {20:3, 12:1, 8:11, 30:10, 0:9},
                "VXD tensor counts")
    return dict(file_bytes=file_size, payload_bytes=sum(tally.values()), ggml_bytes=tally,
                tensors=nt, binding=BINDING if vxd else None,
                ple=tensors.get("per_layer_token_embd.weight"))


def audit_vx(directory, manifest):
    total = Counter()
    result = {}
    require(len(manifest["shards"]) == 5, "expected five shards")
    for i, shard in enumerate(manifest["shards"], 1):
        path = directory / shard["file"]
        with path.open("rb") as f:
            item = parse(f)
        require((item["tensors"], item["file_bytes"]) == (shard["tensors"], shard["bytes"]), path.name)
        if i < 5:
            total.update(item["ggml_bytes"])
        else:
            require(item["ple"] == (0, PLE, (160, 320001536), 20), "wrong PLE")
        result[path.name] = item
    require(total == CORE and sum(total.values()) == manifest["core_bytes"], "wrong core")
    with (directory / "mtp.vxd").open("rb") as f:
        result["mtp.vxd"] = parse(f, True)
    return result
