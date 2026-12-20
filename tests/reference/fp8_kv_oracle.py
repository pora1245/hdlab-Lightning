"""E4M3FN, QSA and split MLA reference vectors, little-endian on the wire."""
import bisect
from dataclasses import dataclass
import math
import struct

if __package__:
    from .scalar import (as_float, bf16_bits, bits, emit_dir, f32, finite, mul,
                         rejects, require, write_json)
else:
    from scalar import (as_float, bf16_bits, bits, emit_dir, f32, finite, mul,
                        rejects, require, write_json)


def e4m3fn_decode(code):
    require(0 <= code <= 255 and code & 127 != 127, "invalid E4M3FN code")
    exp, frac = divmod(code & 127, 8)
    v = math.ldexp(frac + (8 if exp else 0), max(1, exp) - 10)
    return -v if code & 128 else v


_MAG = tuple(map(e4m3fn_decode, range(127)))


def e4m3fn_encode(x):
    """Nearest distinct representable neighbors. Even low bit wins exact ties."""
    x = finite(x)
    v = abs(x)
    hi = bisect.bisect_left(_MAG, v)
    if hi == len(_MAG):
        code = 126
    elif hi == 0:
        return 0
    else:
        midpoint = (_MAG[hi - 1] + _MAG[hi]) / 2
        code = hi - int(v < midpoint or (v == midpoint and hi % 2))
    return code | (128 if x < 0 and code else 0)


def half(word):
    return struct.unpack("<e", struct.pack("<H", word))[0]


def fp16_scale(amax):
    """Return the stored binary16 word. Search by FP32 coverage, avoiding double rounding."""
    x = finite(amax)
    require(0 <= x <= 448 * 65504, "FP16 scale out of range")
    if x == 0:
        return 0x3c00
    lo, hi = 0x400, 0x7bff
    while lo < hi:
        m = (lo + hi) // 2
        if mul(448, half(m)) >= x:
            hi = m
        else:
            lo = m + 1
    return lo


def ue8m0_scale(amax):
    x = finite(amax)
    require(x >= 0, "negative amax")
    if x == 0:
        return 127
    # frexp is exact, even for FP32 subnormals. Compare against 448 = 0.875 * 2^9.
    frac, power = math.frexp(x)
    exponent = power - 9 + int(frac > 0.875)
    require(-127 <= exponent <= 127, "UE8M0 scale out of range")
    return exponent + 127


def scale_value(word, ue8m0):
    if ue8m0:
        require(0 <= word <= 254, "reserved UE8M0 scale")
        return math.ldexp(1.0, word - 127)
    require(0x400 <= word <= 0x7bff, "non-normal FP16 scale")
    return half(word)


def encode_groups(values, ue8m0=False):
    codes, scales = bytearray(), bytearray()
    for start in range(0, len(values), 64):
        group = list(map(finite, values[start:start + 64]))
        amax = max(map(abs, group))
        word = (ue8m0_scale if ue8m0 else fp16_scale)(amax)
        scales.extend(word.to_bytes(1 if ue8m0 else 2, "little"))
        scale = scale_value(word, ue8m0)
        codes.extend(e4m3fn_encode(f32(x / scale)) for x in group)
    return bytes(codes), bytes(scales)


def decode_groups(codes, scales, ue8m0=False):
    width = 1 if ue8m0 else 2
    require(len(scales) == (len(codes) + 63) // 64 * width, "scale count")
    out = []
    for start in range(0, len(codes), 64):
        i = start // 64 * width
        scale = scale_value(int.from_bytes(scales[i:i + width], "little"), ue8m0)
        out.extend(finite(scale * e4m3fn_decode(c)) for c in codes[start:start + 64])
    return out


@dataclass(frozen=True)
class MlaFp8Split:
    nope_dim: int
    rope_dim: int

    def __post_init__(self):
        require(type(self.nope_dim) is int and type(self.rope_dim) is int
                and min(self.nope_dim, self.rope_dim) >= 0
                and self.nope_dim + self.rope_dim == 512, "MLA dimensions")

    @property
    def groups(self):
        return (self.nope_dim + 63) // 64

    @property
    def vector_bytes(self):
        return self.nope_dim + (self.groups + 7) // 8 * 8 + 2 * self.rope_dim

    def encode(self, values):
        require(len(values) == 512, "MLA vector width")
        codes, scales = encode_groups(values[:self.nope_dim], True)
        tail = [bf16_bits(finite(x)) for x in values[self.nope_dim:]]
        require(all((t & 0x7f80) != 0x7f80 for t in tail), "BF16 overflow")
        return codes + scales + bytes(-len(scales) % 8) + struct.pack(f"<{self.rope_dim}H", *tail)

    def decode(self, blob):
        n = self.nope_dim
        end = self.vector_bytes - 2 * self.rope_dim
        require(len(blob) == self.vector_bytes and not any(blob[n + self.groups:end]),
                "MLA length or padding")
        values = decode_groups(blob[:n], blob[n:n + self.groups], True)
        values.extend(finite(as_float(w << 16)) for w, in struct.iter_unpack("<H", blob[end:]))
        return values


def qsa_bytes_per_token(mtp=False):
    # K and V each have two 256-wide heads. One FP32 pooled key per four tokens.
    return (12 + int(mtp)) * (2 * (512 + 8 * 2) + 128 * 4 // 4)


class QsaPage:
    """One 64-token source page. Inputs are post-RoPE K and finalized pooled keys."""
    def __init__(self):
        self.tokens = []
        self.pooled = []

    def append(self, key, value, pooled=None):
        require(len(self.tokens) < 64 and len(key) == len(value) == 512, "QSA shape/capacity")
        require((pooled is not None) == (len(self.tokens) % 4 == 3), "pool phase")
        if pooled is not None:
            require(len(pooled) == 128, "pooled key width")
            pooled = tuple(map(finite, pooled))
        k, ks = encode_groups(key)
        v, vs = encode_groups(value)
        self.tokens.append((k, v, ks, vs))
        if pooled is not None:
            self.pooled.append(pooled)

    def serialize(self):
        planes = b"".join(b"".join(plane) for plane in zip(*self.tokens))
        return planes + b"".join(struct.pack("<128f", *p) for p in self.pooled)

    @classmethod
    def restore(cls, blob, count):
        require(0 <= count <= 64 and len(blob) == count * 1056 + count // 4 * 512, "page size")
        page = cls()
        planes = []
        for stride in (512, 512, 16, 16):
            planes.append([blob[i * stride:(i + 1) * stride] for i in range(count)])
            blob = blob[count * stride:]
        page.tokens = list(zip(*planes))
        page.pooled = [tuple(map(finite, row)) for row in struct.iter_unpack("<128f", blob)]
        page.gather(range(count))
        return page

    def gather(self, indices):
        result = []
        for i in indices:
            require(0 <= i < len(self.tokens), "invalid token")
            k, v, ks, vs = self.tokens[i]
            result.append((decode_groups(k, ks), decode_groups(v, vs)))
        return result

    def select(self, index_queries, keep):
        require(keep >= 0 and index_queries and all(len(q) == 128 for q in index_queries),
                "invalid index query")
        scores = [sum(max(0., math.fsum(x*y for x, y in zip(q, p))) for q in index_queries)
                  / math.sqrt(128) for p in self.pooled]
        pools = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:keep]
        return ([4*p + j for p in sorted(pools) for j in range(4)]
                + list(range(4 * len(scores), len(self.tokens))))

    def attention(self, query, head, indices):
        require(len(query) == 256 and head in (0, 1) and indices, "invalid attention inputs")
        query = list(map(finite, query))
        rows = self.gather(indices)
        sl = slice(head * 256, (head + 1) * 256)
        scores = [math.fsum(a*b for a, b in zip(query, k[sl])) / 16 for k, _ in rows]
        peak = max(scores)
        weights = [math.exp(s - peak) for s in scores]
        z = math.fsum(weights)
        return [f32(math.fsum(w * v[sl.start + j] for w, (_, v) in zip(weights, rows)) / z)
                for j in range(256)]


def self_test(directory=None):
    assert _MAG[1] == 2**-9 and _MAG[8] == 2**-6 and _MAG[-1] == 448
    for sign in (1, -1):
        for i, x in enumerate(_MAG):
            code = i | (128 if sign < 0 and i else 0)
            assert e4m3fn_encode(sign*x) == code and e4m3fn_decode(code) == sign*x
            if i:
                mid = (x + _MAG[i-1]) / 2
                for step, want in ((-1, i-1), (0, i - i % 2), (1, i)):
                    assert e4m3fn_encode(sign * as_float(bits(mid) + step)) == (
                        want | (128 if sign < 0 and want else 0))
    assert e4m3fn_encode(-0.) == 0 and e4m3fn_encode(-1e20) == 254
    assert fp16_scale(2**-149) == 0x400 and fp16_scale(448*65504) == 0x7bff
    for word in range(0x400, 0x7bff):
        bound = 448 * half(word)
        assert fp16_scale(bound) == word and fp16_scale(as_float(bits(bound) + 1)) == word + 1
    for power in range(-127, 119):
        bound = math.ldexp(448, power)
        assert ue8m0_scale(bound) == power + 127
        assert ue8m0_scale(as_float(bits(bound) + 1)) == power + 128
    for bad in (math.inf, -math.inf, math.nan):
        rejects(encode_groups, [bad])
        rejects(encode_groups, [bad], True)
    rejects(fp16_scale, 448 * 65504 + 2)
    rejects(ue8m0_scale, 2**-149)
    rejects(decode_groups, b"\0", b"\xff", True)
    rejects(decode_groups, b"\xff", b"\x7f", True)
    assert encode_groups([0] * 64) == (bytes(64), b"\0\x3c")
    assert encode_groups([0] * 64, True) == (bytes(64), b"\x7f")
    edge = [448., 2**-9, -2**-9, -2**-10, -0., 432., -448.] + [0.] * 57
    assert encode_groups(edge)[0][:7] == bytes([126, 1, 129, 0, 0, 126, 254])
    values = edge + [0.] * 64 + [f32((i - 176) / 13) for i in range(384)]
    vectors = {}
    for dims, size in [((512, 0), 520), ((448, 64), 584), ((447, 65), 585), ((0, 512), 1024)]:
        split = MlaFp8Split(*dims)
        blob = split.encode(values)
        got = split.decode(blob)
        assert len(blob) == split.vector_bytes == size and len(got) == 512
        assert got[dims[0]:] == [as_float(bf16_bits(x) << 16) for x in values[dims[0]:]]
        if dims == (448, 64):
            assert blob[455] == 0
            rejects(split.decode, blob[:455] + b"\1" + blob[456:])
        vectors[str(dims[0])] = dict(split=dims, encoded=blob.hex(), decoded=got)
    rejects(MlaFp8Split, 512, 64)
    rejects(MlaFp8Split, -1, 513)
    assert (qsa_bytes_per_token(), qsa_bytes_per_token(True)) == (14208, 15392)
    page = QsaPage()
    page.append(values, [0]*512)
    first = page.tokens[0]
    page.append([-x for x in values], [1]*512)
    assert page.tokens[0] == first and first[2] != first[3]
    assert page.gather([1, 0, 1])[1] == page.gather([0])[0]
    actual = page.attention([0.]*256, 1, [0, 1])
    assert actual == [v/2 for v in page.gather([1])[0][1][256:]]
    for t in range(2, 64):
        page.append([t]*512, [-2*t]*512, [t]*128 if t % 4 == 3 else None)
        if t == 8:
            assert page.select([[1]*128], 1) == [4, 5, 6, 7, 8]
            assert page.select([[0]*128], 1) == [0, 1, 2, 3, 8]
            branch = QsaPage.restore(page.serialize(), 9)
            branch.append(values, values)
            assert len(page.tokens) == 9 and page.tokens == branch.tokens[:9]
            page = QsaPage.restore(page.serialize(), 9)
    blob = page.serialize()
    assert len(blob) == 64 * 1184 and QsaPage.restore(blob, 64).serialize() == blob
    rejects(page.append, values, values)
    rejects(page.gather, [-1])
    rejects(QsaPage.restore, blob[:-1], 64)
    indices = page.select([[1]*128], 2)
    query = [f32((i % 7 - 3)/17) for i in range(256)]
    if directory:
        (directory / "qsa_page.bin").write_bytes(blob)
    write_json(directory, "fp8_kv.json", dict(input=values, mla=vectors, qsa=dict(
        rows=indices, query=query, head=0, gathered=page.gather(indices),
        result=page.attention(query, 0, indices), second_step=actual)))
    print("FP8 KV PASS (E4M3FN ties, FP16/UE8M0 coverage, QSA 14208/15392, MLA 520/584)")


if __name__ == "__main__":
    self_test(emit_dir(__doc__))
