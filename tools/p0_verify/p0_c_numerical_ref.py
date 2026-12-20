#!/usr/bin/env python3
"""Independent scalar P0-C math, exact comparisons and teacher-forced logit gates."""
import argparse
from bisect import bisect_left
import math
from pathlib import Path
import random
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p0_common import LIMITS, integer, loads, number, rejects, require, show
from p0_verify.fitq import DICTIONARY, GEOMETRY

NUM = LIMITS["numerical"]
EXACT = LIMITS["exact"]


def f32(x):
    require(math.isfinite(x) and abs(x) <= 3.4028234663852886e38, "nonfinite FP32")
    return struct.unpack("<f", struct.pack("<f", x))[0]


def window(words, end, length, bits):
    require(len(words) == (bits+31)//32 and bits > 0, "ring size")
    require(not (words[-1] & ((1 << (-bits % 32))-1)), "nonzero ring padding")
    state = 0
    for pos in range(end-length, end):
        bit = pos % bits
        state = 2 * state + ((words[bit//32] >> (31-bit%32)) & 1)
    return state


def decode_ring(code, words, steps, fine=()):
    """Decode one logical ring after separating coarse and four lane-wise fine fields."""
    g = GEOMETRY[code]
    coarse = g.get("kS_c", g["kS"])
    require(len(fine) == (steps*4 if "f_bits" in g else 0), "wrong fine count")
    for w in words:
        integer(w, 0, 2**32-1)
    values = []
    for j in range(integer(steps, 1, 64)):
        x = window(words, (j+1)*coarse, g["L"], steps*coarse)
        phase = j % 4
        if not fine:
            s = DICTIONARY["shared_syav_multipliers"]
            a = x * int(s["K_hex"][phase], 16) & 0xffffffff
            q = (a + (a & int(s["M1_hex"], 16)) * int(s["C_mul_hex"], 16)) & 0xffffffff
            values.extend(q.to_bytes(4, "little"))
        else:
            s = DICTIONARY["shared_multipliers"]
            a = x * int(s["K0_hex"][phase], 16)
            b = x * int(s["K1_hex"][phase], 16)
            for lane in range(4):
                c = (a >> (8*lane) & 15) + (a >> (8*lane+4) & 15)
                if g["coarse"] == "Q3":
                    c += (b >> (8*lane)) & 15
                v = integer(fine[4*j+lane], 0, (1 << g["f_bits"])-1)
                values.append(g["sc"] * c + g["delta"] * v)
    return values


def decode_piece(code, data, n):
    """One 16x16 tile or one row piece. Reset the phase at every piece."""
    require(0 < n <= 256 and n % 32 == 0, "ring length")
    g = GEOMETRY[code]
    steps = n // 4
    coarse = (steps*g.get("kS_c", g["kS"])+31)//32
    require(len(data) == ((steps*g["kS"]+31)//32)*4, "piece length")
    words = struct.unpack_from(f"<{coarse}I", data)
    fine = []
    if "f_bits" in g:
        bits = g["f_bits"]
        planes = data[coarse*4:]
        # Each byte contains bits for one of four lanes. For t5 each
        # three-word group has six 3-bit fields followed by six high bits.
        for j in range(steps):
            for lane in range(4):
                if bits == 3:
                    group_id, step = divmod(j, 8)
                    a, b, c = planes[group_id*12+lane:group_id*12+12:4]
                    packed = ((a & 63) | ((b & 63) << 6) | ((c & 63) << 12) |
                              ((a >> 6) << 18) | ((b >> 6) << 20) | ((c >> 6) << 22))
                    value = (packed >> (3*step)) & 7
                else:
                    word, shift = divmod(bits*j, 8)
                    value = (planes[4*word+lane] >> shift) & ((1 << bits)-1)
                fine.append(value)
    return decode_ring(code, words, steps, fine)


def unrotate(matrix, in_bits, out_bits, rin, rout):
    # H is symmetric. Both sign diagonals apply after their respective H transforms.
    def transform(row, block, signs):
        require(block > 0 and not block & (block-1) and len(row) % block == 0, "Hadamard block")
        result = []
        for i in range(len(row)):
            base = i // block * block
            v = math.fsum(row[base+j] * (-1 if (i & j).bit_count() % 2 else 1)
                          for j in range(block))
            result.append((-v if (signs >> i) & 1 else v) / math.sqrt(block))
        return result
    rows = [transform(row, rin, in_bits) for row in matrix]
    columns = [transform(col, rout, out_bits) for col in zip(*rows, strict=True)]
    return [[f32(x) for x in row] for row in zip(*columns, strict=True)]


def dequant(q, code, unit, scale):
    require(unit > 0 and unit == f32(unit) and math.isfinite(scale) and
            scale != 0 and struct.unpack("<e", struct.pack("<e", scale))[0] == scale, "scale/unit")
    return f32(f32(f32(q-GEOMETRY[code]["centre"]) * unit) * scale)


def e4_value(b):
    integer(b, 0, 255)
    exp, mant = divmod(b & 127, 8)
    require((b & 127) != 127, "E4M3FN NaN")
    value = (8+mant)*2.0**(exp-10) if exp else mant*2.0**-9
    return -value if b & 128 else value


E4 = [e4_value(i) for i in range(127)]


def e4_code(x):
    mag = abs(f32(x))
    hi = min(126, bisect_left(E4, mag))
    code = min((max(0, hi-1), hi), key=lambda i: (abs(E4[i]-mag), i % 2))
    return code | (128 if x < 0 and code else 0)


def group(values, mla=False):
    require(len(values) == 64, "group size")
    xs = [f32(x) for x in values]
    amax = max(map(abs, xs))
    target = amax / 448 if amax else 1
    if mla:
        exponent = math.ceil(math.log2(target))
        require(-127 <= exponent <= 127, "UE8M0 range")
        scale = 2.0**exponent
        raw = bytes([127+exponent])
    else:
        require(target <= 65504, "FP16 scale overflow")
        raw = struct.pack("<e", max(2**-14, target))
        scale = struct.unpack("<e", raw)[0]
        if f32(448*scale) < amax:
            raw = (int.from_bytes(raw, "little")+1).to_bytes(2, "little")
            scale = struct.unpack("<e", raw)[0]
    require(scale*448 >= amax, "insufficient coverage")
    return bytes(e4_code(f32(x/scale)) for x in xs), raw


def bf16(x):
    bits = int.from_bytes(struct.pack("<f", f32(x)), "little")
    word = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    require((word & 0x7f80) != 0x7f80, "BF16 overflow")
    return word.to_bytes(2, "little")


def mla(values, split):
    nope, rope = split
    require((nope, rope) in ((512, 0), (448, 64)) and len(values) == 512, "MLA split")
    parts = [group(values[i:i+64], True) for i in range(0, nope, 64)]
    return (b"".join(x for x, _ in parts) + b"".join(s for _, s in parts).ljust(8, b"\0")
            + b"".join(bf16(x) for x in values[nope:]))


def gather(blocks, ids):
    row = []
    for index in ids:
        data, raw = blocks[integer(index, 0, len(blocks)-1)]
        scale = struct.unpack("<e", raw)[0]
        row.extend(f32(scale*e4_value(b)) for b in data)
    return row


def router(logits, k, bias=None):
    scores = [f32(x) for x in logits]
    integer(k, 1, len(scores))
    if bias is None:
        m = max(scores)
        weights = [f32(math.exp(x-m)) for x in scores]
        scale = 1
        rank = weights
    else:
        weights = [f32(math.exp(min(x, 0))/(1+math.exp(-abs(x)))) for x in scores]
        rank = [f32(x+f32(b)) for x, b in zip(weights, bias, strict=True)]
        scale = 2.5
    ids = sorted(range(len(rank)), key=lambda i: (-rank[i], i))[:k]
    denom = f32(sum(weights[i] for i in ids))
    require(denom > 0, "invalid normalization")
    return ids, [f32(f32(weights[i]/denom)*scale) for i in ids]


def gdn_drift(length=129):
    """Two-key, one-value head. Compose gated delta updates in FP32 chunks of 64."""
    rng = random.Random(31)
    def dot(a, b):
        return f32(f32(a[0]*b[0]) + f32(a[1]*b[1]))

    def apply(a, x, b):
        return [f32(dot(row, x)+v) for row, v in zip(a, b)]

    seq = [0., 0.]
    chunk = seq[:]
    errors = []
    for start in range(0, length, 64):
        a, b = [[1., 0.], [0., 1.]], [0., 0.]
        for _ in range(min(length-start, 64)):
            k = [f32(rng.uniform(-.6, .6)) for _ in range(2)]
            v, beta, decay = f32(rng.uniform(-1, 1)), f32(rng.random()), f32(.98)
            old = [f32(x*decay) for x in seq]
            delta = f32(beta*f32(v-dot(k, old)))
            seq = [f32(x+f32(ki*delta)) for x, ki in zip(old, k)]
            # Equivalent affine recurrence (I - beta*k*k^T)*decay, beta*k*v.
            op = [[f32(decay*f32((i == j)-f32(beta*f32(k[i]*k[j]))))
                   for j in range(2)] for i in range(2)]
            b = apply(op, b, [f32(f32(beta*ki)*v) for ki in k])
            a = [[dot(row, col) for col in zip(*a)] for row in op]
            errors.extend(abs(x-y) for x, y in zip(seq, apply(a, chunk, b)))
        chunk = apply(a, chunk, b)
    return max(errors)


def exact(key, a, b):
    require(len(a) == len(b), key + " length")
    diff = sum(x != y or type(x) is not type(y) for x, y in zip(a, b))
    require(diff <= EXACT[key] == 0, key)
    return diff


def compare(reference, actual, model, limits):
    """One row per teacher-forced position. Limits come only from the locked control."""
    require(reference and model in ("qwen", "glm"), "empty or unsupported comparison")
    require({"max_abs", "mean_kl", "top1"} <= limits.keys(), "missing per-shape limits")
    agreement, kl, worst = 0, [], 0
    for a, b in zip(reference, actual, strict=True):
        require(len(a) == len(b) == len(reference[0]) and a, "tensor shape")
        for row in (a, b):
            for x in row:
                number(x, -math.inf)
        agreement += max(range(len(a)), key=a.__getitem__) == max(range(len(b)), key=b.__getitem__)
        worst = max(worst, max(abs(x-y) for x, y in zip(a, b)))
        def logp(row):
            m = max(row)
            norm = math.log(math.fsum(math.exp(x-m) for x in row))
            return [x-m-norm for x in row]
        kl.append(math.fsum(math.exp(x)*(x-y) for x, y in zip(logp(a), logp(b))))
    require(all(math.isfinite(x) for x in kl), "nonfinite KL")
    rate, mean = agreement / len(reference), max(0., math.fsum(kl)/len(kl))
    require(rate >= max(NUM[model+"_top1_floor"], number(limits["top1"])) and
            mean <= number(limits["mean_kl"]) and worst <= number(limits["max_abs"]),
            "teacher-forced tolerance exceeded")
    return dict(top1=rate, mean_kl=mean, max_abs=worst)


def audit(control, actual):
    require(control["id"] == actual["id"] and control["id"], "unmatched fixtures")
    require(control["exact"].keys() == actual["exact"].keys() == EXACT.keys(), "exact inventory")
    for name, expected in control["exact"].items():
        require(expected, "missing reference " + name)
        exact(name, expected, actual["exact"][name])
    require(control["tensors"] and control["tensors"].keys() == actual["tensors"].keys(), "shape set")
    return {name: compare(r["logits"], actual["tensors"][name], r["model"], r["limits"])
            for name, r in control["tensors"].items()}


def self_test():
    require(all(v == 0 for v in EXACT.values()) and
            all(NUM[k] == 0 for k in ("nonfinite_count", "wrong_discrete_ids", "out_of_tolerance_tensors")),
            "unlocked numerical gates")
    for code, g in GEOMETRY.items():
        # All-ones cyclic windows exercise every phase. Fine lanes are independent.
        split = "f_bits" in g
        fine = list(range(4))*64 if split else []
        q = decode_ring(code, [0xffffffff]*g.get("W_c", g["W"]), 64, fine)
        require(q[:16] == q[16:32] and max(q) <= g["q_max"], code)
        # Zero coarse state leaves just delta * fine for split codes.
        for n in (32, 160, 256):
            steps = n//4
            if split:
                width = (steps*g["kS_c"]+31)//32
                packed = bytes(4*width) + bytes([255])*(n*g["f_bits"]//8)
                expected = [g["delta"]*((1 << g["f_bits"])-1)] * n
            else:
                packed = bytes(4*((steps*g["kS"]+31)//32))
                expected = [0]*n
            exact("discrete_codec_vector_diff", expected, decode_piece(code, packed, n))
        # A single low bit in phase zero gives multiplier K[0] directly.
        first = {"t3p5": [16, 10, 11, 14], "t4": [25, 11, 17, 24],
                 "t5": [100, 44, 68, 96], "t6": [100, 44, 68, 96]}
        ring = [1 << (32-g.get("kS_c", g["kS"]))] + [0]*(g["W"]-1)
        decoded = decode_piece(code, struct.pack(f"<{len(ring)}I", *ring), 256)
        exact("discrete_codec_vector_diff", first.get(code, [174, 17, 96, 77]), decoded[:4])
        for x in q:
            dequant(x, code, .125, 1)
    require(window([0x12340000], 4, 8, 16) == 0x41, "circular MSB stream")
    require(unrotate([[1, 2], [3, 4]], 1, 2, 2, 2) == [[-5., -1.], [-2., 0.]], "rotation")
    for code in range(256):
        if code & 127 == 127:
            rejects(e4_value, code)
        else:
            require(e4_code(e4_value(code)) == (0 if code == 128 else code), "E4M3FN")
    for i in range(126):
        require(e4_code((E4[i]+E4[i+1])/2) == i+i%2, "nearest even")
    require(e4_code(-999) == 254 and e4_code(-2**-10) == 0, "saturation and zero")
    zeros = group([0]*64)
    require(zeros == (bytes(64), b"\0<"), "zero group")
    require(group([2**-25]*64)[1] == b"\0\x04", "normal FP16 floor")
    require(group([448.01]*64)[1] == b"\x01<", "ceil scale")
    rejects(group, [math.nan]*64)
    rejects(group, [1e9]*64)
    page = [group([448, 2**-9, -1, 0]*16)]
    saved = gather(page, [0])
    page.append(group([-896]*64))
    require(gather(page, [1, 0, 0]) == [-896]*64 + saved*2 and saved[:4] == [448, 2**-9, -1, 0],
            "append and sparse gather")
    rejects(gather, page, [-1])
    require(mla([0]*512, (512, 0)) == bytes(512)+bytes([127])*8, "GLM MLA")
    ds = mla([449]*448+[1]*64, (448, 64))
    require(len(ds) == 584 and ds[448:] == bytes([128])*7+b"\0"+b"\x80?"*64, "DeepSeek MLA")
    rejects(mla, [0]*512, (448, 0))
    for rows in (409, 410):
        routes = [router([0]*512, 10)[0] for _ in range(rows)]
        require(all(ids == list(range(10)) for ids in routes), "tie order")
    ids, weights = router([0, 1, 2], 2, [1, 0, 0])
    require(ids == [0, 2] and weights[0] < weights[1], "biased selection, unbiased weights")
    for length in LIMITS["phase_b"]["boundary_lengths"]:
        state = bytearray((page[0][0]+page[0][1])*length + ds + struct.pack("<Q", length))
        saved = bytes(state)
        exact("same_format_serialization_diff_bytes", saved, bytes(bytearray(saved)))
        journal = state[-16:]
        state[-16:] = bytes(16)
        state.extend(page[1][0])
        del state[len(saved):]
        state[-16:] = journal
        exact("rollback_diff_bytes", saved, state)
    for key in EXACT:
        rejects(exact, key, [0], [1])
    limits = dict(max_abs=0, mean_kl=0, top1=1)
    logits = [[1., 1., 0.]]
    compare(logits, logits, "qwen", limits)
    rejects(compare, logits, logits, "glm", {})
    rejects(compare, logits, [[0, 2, 0]], "glm", dict(max_abs=3, mean_kl=2, top1=0))
    rejects(compare, logits, [[math.nan, 1, 0]], "qwen", limits)
    drift = gdn_drift()
    require(0 < drift < 1e-5, "synthetic GDN sanity")
    return dict(p0_c="PASS", mode="synthetic", codes=list(GEOMETRY), mla_bytes=[520,584],
                gdn_chunk64_max_abs_drift=drift, exact_gates=len(EXACT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--control", type=Path)
    p.add_argument("--actual", type=Path)
    args = p.parse_args()
    if args.self_test:
        show(self_test())
    elif args.control and args.actual:
        show(audit(loads(args.control.read_bytes()), loads(args.actual.read_bytes())))
    else:
        p.error("use --self-test or --control and --actual")
