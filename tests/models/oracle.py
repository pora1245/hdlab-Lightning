"""Independent scalar Qwen oracle. Read the serialized checkpoint, never the SM80 repack."""
from functools import lru_cache
from math import sqrt
from ctypes import CDLL, c_float
from operator import mul
from pathlib import Path
from struct import pack, unpack, unpack_from
import json
import sys
import os

# Use the platform's single-precision transcendentals. Converting a
# double-precision exp result afterwards changes some quantizer ties.
libm = CDLL("libm.so.6")
def scalar(name, arity=1):
    fn = getattr(libm, name)
    fn.argtypes, fn.restype = [c_float]*arity, c_float
    return fn


exp, log1p, sin, cos = map(scalar, ("expf", "log1pf", "sinf", "cosf"))
power = scalar("powf", 2)
root = Path(sys.argv[1])
base = "model.language_model."
tensors = {}
for directory in ("full", "tables"):
    for file in (root/directory).glob("*.fitq"):
        blob = file.read_bytes()
        offset = 16+unpack_from("<Q", blob, 8)[0]
        for name, t in json.loads(blob[16:offset])["tensors"].items():
            tensors[name] = (t, {k: blob[offset+i:offset+i+n] for k, (i, n) in t["parts"].items()})


def f(x):
    return unpack("<f", pack("<f", x))[0]


def bf16(x):
    i = unpack("<I", pack("<f", x))[0]
    return unpack("<f", pack("<I", (i+32767+((i >> 16) & 1)) & 0xffff0000))[0]


@lru_cache(None)
def exact(name):
    t, data = tensors[name]
    raw = data["data"]
    if t["dtype"] == "BF16":
        raw = b"".join(b"\0\0"+raw[j:j+2] for j in range(0, len(raw), 2))
    return unpack(f"<{len(raw)//4}f", raw)


def embed(name, i):
    t, data = tensors[name]
    width = t["shape"][1]
    scale = unpack_from("<e", data["scale"], 2*i)[0]
    return [(x-128)*scale for x in data["u8"][width*i:width*(i+1)]]


@lru_cache(None)
def decode(tile):
    # T4: circular 32-bit state over 64 coarse symbols, plus two fine bits.
    a = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423]
    b = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37]
    coarse = [tile[i ^ 3] for i in range(64)]
    out = []
    for i in range(64):
        state = sum(coarse[i-j] << (8*j) for j in range(4))
        for col in range(4):
            x = state*a[i % 4] >> (8*col)
            y = state*b[i % 4] >> (8*col)
            fine = (tile[64+(i//4)*4+col] >> (2*(i % 4))) & 3
            out.append((x & 15)+((x >> 4) & 15)+(y & 15)+4*fine)
    return out


@lru_cache(None)
def weights(name):
    t, data = tensors[name]
    n, k = t["shape"]
    if t["kind"] == "exact":
        w = exact(name)
        if os.getenv("HDLAB_HC_PLAIN8") == "1" and "input_mix_weight_" in name:
            def quantized(row):
                scale = f(max(map(abs, row))/127) or 1.
                return [f(round(f(x/scale))*scale) for x in row]
            return [quantized(w[i:i+k]) for i in range(0, len(w), k)]
        return [w[i:i+k] for i in range(0, len(w), k)]
    if t["kind"] == "plain8" and "input_mix_weight_" in name:
        scales = unpack(f"<{n}f", data["s_row"])
        q = unpack(f"<{n*k}b", data["i8"]) if "i8" in data else [x-128 for x in data["u8"]]
        return [[f(x*scales[r]) for x in q[r*k:(r+1)*k]] for r in range(n)]
    if t["kind"] == "plain8":
        return [data["u8"][i:i+k] for i in range(0, n*k, k)]
    raw = data["streams"]
    result = [[] for _ in range(n)]
    for offset in range(0, len(raw), 128):
        block = decode(raw[offset:offset+128])
        start = (offset//128)//(k//16)*16
        for i in range(16):
            result[start+i].extend(block[16*i:16*i+16])
    return result


def dot(x, w):
    return sum(map(mul, x, w))


def inner(a, b):
    # IEEE single precision accumulation for the decision-critical FMA path.
    s = 0.
    for x, y in zip(a, b):
        s = f(s+x*y)
    return s


def signed(x, bits):
    return [-v if bits[i//8] >> (i & 7) & 1 else v for i, v in enumerate(x)]


def hadamard(x, block):
    step = 1
    while step < block:
        for start in range(0, len(x), 2*step):
            for i in range(start, start+step):
                a, b = x[i], x[i+step]
                x[i], x[i+step] = f(a+b), f(a-b)
        step *= 2
    return x


def project(name, x):
    t, data = tensors[name]
    w = weights(name)
    if t["kind"] == "exact" or (t["kind"] == "plain8" and "input_mix_weight_" in name):
        return [inner(x, row) for row in w]
    if t["rot_in"] > 1:
        signs = tensors[t["sign_in"]][1]["bits"]
        x = hadamard(signed(x, signs), t["rot_in"])
    peak = max(map(abs, x))
    q = [round(f(f(127*v)/peak)) if peak else 0 for v in x]
    factor = f(t.get("unit", 1.)/(127*sqrt(t["rot_in"])*sqrt(t["rot_out"])))
    bias = t.get("centre", 128)*sum(q)
    scales = unpack(f"<{len(w)}e", data["s_row"])
    y = [f((dot(q, row)-bias)*f(f(peak*factor)*scale)) for row, scale in zip(w, scales)]
    if t["rot_out"] > 1:
        y = signed(hadamard(y, t["rot_out"]), data["out_signs"])
    return y


def sigmoid(x):
    return f(1/f(1+f(exp(-x))))


def silu(x):
    return f(x*sigmoid(x))


def rms(x, name, group=64, direct=False):
    w = exact(name+".weight")
    out = []
    for j in range(0, len(x), group):
        y = x[j:j+group]
        scale = f(1/f(sqrt(f(inner(y, y)/group+f(1e-6)))))
        out.extend(f(f(v*scale)*(w[(i+j) % len(w)]+(0 if direct else 1))) for i, v in enumerate(y))
    return out


def rope(x, pos, width):
    y = x.copy()
    for j in range(32):
        a = f(pos*power(1e7, -j/32))
        for i in range(j, len(x), width):
            y[i] = f(f(x[i]*f(cos(a)))-f(x[i+32]*f(sin(a))))
            y[i+32] = f(f(x[i+32]*f(cos(a)))+f(x[i]*f(sin(a))))
    return y


def hc(pre, x, norm, final=False):
    z = rms(x, pre+".hc_norm")
    t = [f(silu(v/4)) for v in project(pre+".input_mix_weight_down.weight", z)]
    gates = project(pre+".input_mix_weight_up.weight", t)
    mixed = [0.]*64
    for j, v in enumerate(z):
        mixed[j % 64] = f(mixed[j % 64]+f(v*sigmoid(gates[j]))/4)
    inj = [] if final else [2*sigmoid(v/4) for v in project(pre+".block_inject_weight.weight", z)]
    return (rms(mixed, norm) if norm+".weight" in tensors else mixed), inj


def inject(x, y, inj):
    return [f(v+f(inj[i//64]*y[i % 64])) for i, v in enumerate(x)]


def ple(pre, x, ids, history):
    a, b, c = (ids[::-1]+[62, 62])[:3]
    emb = []
    for i in range(16):
        key = a*17 ^ b*31 ^ (c*37 if i >= 8 else 0)
        emb.extend(embed(pre+f"ple_embedding.ngram_embedding.shard_{i//8}.weight", 64*(i % 8)+key % 64))
    k = rms(project(pre+"key_proj.weight", emb), pre+"norm_key")
    q = rms(x, pre+"norm_query")
    value = project(pre+"value_proj.weight", emb)
    gv = []
    for i in range(0, 256, 64):
        g = inner(k[i:i+64], q[i:i+64])/8
        g = (1 if g > 0 else -1 if g < 0 else 0)*f(sqrt(max(abs(g), 1e-6)))
        gv.extend(f(sigmoid(g)*v) for v in value)
    history.append(rms(gv, pre+"norm_conv"))
    w = exact(pre+"conv1d.weight")
    out = []
    for j, v in enumerate(x):
        acc = f(w[j*4+3]*history[-1][j])
        for i in (3, 2, 1):
            if len(history) > 3*i:
                acc = f(acc+f(w[j*4+3-i]*history[-1-3*i][j]))
        out.append(f(v+f(gv[j]+silu(acc))))
    return out


def gdn(pre, x, state):
    conv, memory = state
    conv.append(project(pre+"in_proj_qkv.weight", x))
    w = exact(pre+"conv1d.weight")
    c = []
    for j in range(64):
        acc = 0.
        for i in reversed(range(min(4, len(conv)))):
            acc = f(acc+f(conv[-1-i][j]*w[4*j+3-i]))
        c.append(silu(acc))
    q, k, v = c[:16], c[16:32], c[32:]
    for vec, mul in ((q, .25), (k, 1.)):
        scale = f(mul/f(sqrt(f(inner(vec, vec)+f(1e-6)))))
        vec[:] = [f(u*scale) for u in vec]
    z = project(pre+"in_proj_z.weight", x)
    a = project(pre+"in_proj_a.weight", x)
    beta = [sigmoid(u) for u in project(pre+"in_proj_b.weight", x)]
    decay = []
    for t, u, b in zip(exact(pre+"A_log"), a, exact(pre+"dt_bias")):
        dt = f(u+b)
        softplus = f(max(dt, 0)+f(log1p(f(exp(-abs(dt))))))
        decay.append(f(exp(f(-f(exp(t))*softplus))))
    def product(x, y):
        acc = 0.
        for a, b in zip(x, y):
            acc = f(acc+f(a*b))
        return acc
    out = []
    for j in range(32):
        h = j//16
        prev = [f(u*decay[h]) for u in memory[j]]
        delta = f(f(v[j]-product(k, prev))*beta[h])
        memory[j] = [f(u+f(delta*key)) for u, key in zip(prev, k)]
        out.append(product(q, memory[j]))
    y = [f(u*sigmoid(g)) for u, g in zip(rms(out, pre+"norm", 16, True), z)]
    return project(pre+"out_proj.weight", y), q+k+v+decay+beta+y


mask = [0x10ce55b3, 0xda6395bb, 0x25cfd28e, 0x8d14ceca, 0xb960fd22, 0x580eb395,
        0xf7d76443, 0x043cd355, 0x36fdb1ad, 0x2fc69024, 0x5f4dda6b, 0xf2440cca,
        0xc8342ac1, 0x4307c563, 0x0909ddb4, 0xf53b7747]
sign = [1-2*((mask[i % 16] >> (i//16)) & 1) for i in range(256)]


def rotate(x, inverse=False):
    a = x.copy() if inverse else list(map(mul, sign, x))
    for power in range(8):
        d = 1 << power
        for i in range(256):
            if not i & d:
                a[i], a[i+d] = f(a[i]+a[i+d]), f(a[i]-a[i+d])
    return [v/16*(sign[i] if inverse else 1) for i, v in enumerate(a)]


def quant(x):
    scale = f(max(map(abs, x))/127) or 1.
    return [f(round(f(v/scale))*scale) for v in x]


def qsa(pre, x, history, mode):
    pos = len(history)
    qg = project(pre+"q_proj.weight", x)
    q = rope(rms(qg[:256]+qg[512:768], pre+"q_norm", 256), pos, 256)
    gate = qg[256:512]+qg[768:]
    k = rope(rms(project(pre+"k_proj.weight", x), pre+"k_norm", 256), pos, 256)
    v = project(pre+"v_proj.weight", x)
    ix = project(pre+"indexer.index_qk_proj.weight", x)
    iq = rope(rms(ix[:512], pre+"indexer.q_layernorm", 128), pos, 128)
    raw = ix[512:]
    keys, values = [], []
    for j in (0, 256):
        key, val = k[j:j+256], v[j:j+256]
        keys.append(quant(rotate(key)) if mode else list(map(bf16, key)))
        values.append(quant(rotate(val) if mode == 2 else val) if mode else list(map(bf16, val)))
    history.append((keys, values, raw))
    pooled = [0.]*128
    if pos % 4 == 3:
        mean = [0.]*128
        for t in history[-4:]:
            mean = [f(a+b/4) for a, b in zip(mean, t[2])]
        pooled = rope(rms(mean, pre+"indexer.k_layernorm", 128), pos-3, 128)
    # Our prefix fits the top-2048 budget, so every complete group and
    # the entire unpooled tail are visible in chronological order.
    y = []
    for h in range(2):
        query = q[h*256:(h+1)*256]
        if mode:
            query = rotate(query)
        # Streaming FP32 softmax. A one-ulp change at a quantizer boundary
        # can change subsequent expert choices in the 48-layer trajectory.
        peak, mass, z = -float("inf"), 0., [0.]*256
        for keys, values, _ in history:
            score = 0.
            for u, v in zip(query, keys[h]):
                score = f(score+f(u*v))
            score /= sqrt(256)
            next_peak = max(peak, score)
            a, b = f(exp(f(peak-next_peak))), f(exp(f(score-next_peak)))
            peak, mass = next_peak, f(f(mass*a)+b)
            z = [f(f(a*u)+f(b*v)) for u, v in zip(z, values[h])]
        z = [f(u/mass) for u in z]
        if mode == 2:
            z = rotate(z, True)
        y.extend(f(v*sigmoid(gate[h*256+i])) for i, v in enumerate(z))
    return project(pre+"o_proj.weight", y), q+k+iq+raw+pooled+y


def moe(pre, x):
    scores = project(pre+"gate.weight", x)
    chosen = sorted(range(512), key=lambda i: -scores[i])[:10]
    peak = max(scores)
    values = [f(exp(f(s-peak))) for s in scores]
    mass = 0.
    for v in values:
        mass = f(mass+v)
    weight = [f(values[i]/mass) for i in chosen]
    top = 0.
    for v in weight:
        top = f(top+v)
    weight = [f(v/top) for v in weight]
    routed = [0.]*64
    for e, w in zip(chosen, weight):
        expert = pre+f"experts.{e}."
        up = project(expert+"gate_up", x)
        h = [f(f(v/f(1+f(exp(-v))))*u) for v, u in zip(up[:16], up[16:])]
        routed = [f(v+f(w*d)) for v, d in zip(routed, project(expert+"down", h))]
    scale = sigmoid(project(pre+"shared_expert_gate.weight", x)[0])
    shared = pre+"shared_expert."
    gate, up = (project(shared+p+"_proj.weight", x) for p in ("gate", "up"))
    y = project(shared+"down_proj.weight", [f(silu(v)*u) for v, u in zip(gate, up)])
    return [f(v+f(scale*u)) for v, u in zip(routed, y)], routed, y, chosen+weight


def oracle(mode, file):
    states = [[] if i % 4 == 3 else ([], [[0.]*16 for _ in range(32)]) for i in range(48)]
    history, ids = [], []
    mixed_route = False
    for token in [1, 2, 3, 4, 2, 6, 7, 8, 9, 10]:
        ids.append(token)
        x = embed(base+"embed_tokens.weight", token)*4
        step = x+[0.]*256
        for i, state in enumerate(states):
            pre = base+f"layers.{i}."
            if i == 1:
                x = ple(pre+"ple.", x, ids, history)
                step[256:512] = x
            a, gates = hc(pre+"attn_hyper_connection", x, pre+"input_layernorm")
            if i % 4 == 3:
                attn, cache = qsa(pre+"self_attn.", a, state, mode)
                detail = [0.]*100+cache
            else:
                attn, rec = gdn(pre+"linear_attn.", a, state)
                detail = rec+[0.]*(512+512+640+128+512)
            after = inject(x, attn, gates)
            b, gates = hc(pre+"mlp_hyper_connection", after, pre+"post_attention_layernorm")
            y, routed, shared, routes = moe(pre+"mlp.", b)
            if i == 4:
                kinds = {tensors[pre+f"mlp.experts.{e}.gate_up"][0]["kind"] for e in routes[:10]}
                mixed_route |= kinds == {"packed", "plain8"}
            x = inject(after, y, gates)
            step.extend(a+attn+after+b+routed+shared+x+routes+detail)
        y, _ = hc(base+"hyper_connection_mixer", x, base+"norm", True)
        step.extend(y+project("lm_head.weight", y))
        file.write(pack(f"<{len(step)}f", *step))
    assert mixed_route, "layer 4 must route a token to both packed and plain8 experts"


for mode in ([int(sys.argv[2])] if len(sys.argv) > 2 else range(3)):
    with (root/f"oracle{mode}").open("wb") as out:
        oracle(mode, out)
