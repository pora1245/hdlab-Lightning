"""Second-stage GLM-5.3-Flash synthetic math and glm_index_emulate cases."""
import ctypes
import math

if __package__:
    from .scalar import (add, bf16, bits, dot, emit_dir, f32, finite, mul, normalized,
                         rejects, require, sigmoid, softmax, total, write_json)
else:
    from scalar import (add, bf16, bits, dot, emit_dir, f32, finite, mul, normalized,
                        rejects, require, sigmoid, softmax, total, write_json)


def router(logits, e_score_correction_bias, n_group=1, topk_group=1, normalize=True):
    require(len(logits) == len(e_score_correction_bias) == 288 and
            1 <= topk_group <= n_group <= 144 and 288 % n_group == 0, "router dimensions")
    width = 288 // n_group
    require(width * topk_group >= 8, "insufficient eligible experts")
    raw = [sigmoid(finite(x)) for x in logits]
    rank = [add(p, finite(b)) for p, b in zip(raw, e_score_correction_bias)]
    groups = [sorted(range(i, i + width), key=lambda j: (-rank[j], j))
              for i in range(0, 288, width)]
    scores = [add(rank[a], rank[b]) for a, b, *_ in groups]
    keep = sorted(range(n_group), key=lambda i: (-scores[i], i))[:topk_group]
    candidates = [e for i in keep for e in groups[i]]
    ids = sorted(candidates, key=lambda i: (-rank[i], i))[:8]
    z = add(total(raw[i] for i in ids), f32(1e-20)) if normalize else 1.
    return ids, [mul(2.5, f32(raw[i] / z)) for i in ids]


def swiglu(gate, up):
    g = min(10., finite(gate))
    return mul(mul(g, sigmoid(g)), max(-10., min(10., finite(up))))


def sinkhorn(logits, iterations=20, eps=1e-6):
    require(len(logits) == 16 and iterations > 0, "Sinkhorn dimensions")
    eps = f32(eps)
    matrix = [[add(x, eps) for x in softmax(logits[i:i+4])] for i in range(0, 16, 4)]

    def scale(row):
        z = add(total(row), eps)
        return [f32(x / z) for x in row]

    for step in range(iterations):
        if step:
            matrix = [scale(row) for row in matrix]
        columns = [scale(col) for col in zip(*matrix)]
        matrix = list(map(list, zip(*columns)))
    return matrix


def mhc(streams, fn, base, scale, block_output):
    """Flattened RMS projection. The combination matrix indexes [source,destination]."""
    require(len(streams) == 4 and len(fn) == len(base) == 24 and len(scale) == 3
            and all(len(row) == len(block_output) for row in streams), "mHC shape")
    x = normalized([v for row in streams for v in row], rms=True, eps=1e-5)
    mix = [add(mul(scale[min(i // 4, 2)], dot(w, x)), base[i]) for i, w in enumerate(fn)]
    pre = [add(sigmoid(a), f32(1e-6)) for a in mix[:4]]
    post = [mul(2., sigmoid(a)) for a in mix[4:8]]
    comb = sinkhorn(mix[8:])
    collapsed = [dot(pre, col) for col in zip(*streams)]
    out = [[add(dot(weights, col), mul(gate, y)) for col, y in zip(zip(*streams), block_output)]
           for gate, weights in zip(post, zip(*comb))]
    return dict(pre=pre, post=post, comb=comb, collapsed=collapsed, output=out)


def conv4(qkv, history, kernels):
    """Causal depthwise SiLU on concatenated Q, K, V. Keep the last three raw rows."""
    require(len(history) <= 3 and len(qkv) == len(kernels) and len(qkv) % 3 == 0
            and all(len(r) == len(qkv) for r in history), "conv shape")
    rows = [[0.] * len(qkv)] * (3 - len(history)) + history + [qkv]
    logits = [dot(w, col) for w, col in zip(kernels, zip(*rows))]
    return [mul(x, sigmoid(x)) for x in logits], rows[-3:]


def kda_step(state, q, k, v, forget, dt_bias, a_log, beta_logit):
    """One head. forget is the second forget projection before adding dt_bias."""
    d = len(k)
    require(d > 0 and d == len(q) == len(state) == len(dt_bias) == len(forget)
            and all(len(row) == len(v) for row in state), "KDA dimensions")
    q = [mul(x, f32(d**-0.5)) for x in normalized(q)]
    k = normalized(k)
    rate, beta = f32(math.exp(a_log)), sigmoid(beta_logit)
    log_gate = [mul(-5., sigmoid(mul(rate, add(x, b)))) for x, b in zip(forget, dt_bias)]
    old = [[mul(f32(math.exp(g)), x) for x in row] for g, row in zip(log_gate, state)]
    change = [mul(beta, add(y, -dot(k, col))) for y, col in zip(v, zip(*old))]
    state = [[add(x, mul(ki, delta)) for x, delta in zip(row, change)] for ki, row in zip(k, old)]
    return [dot(q, col) for col in zip(*state)], state, log_gate


def kpool(keys, gates, compress_ape):
    """One complete group of four normalized keys and projected gate logits."""
    require(len(keys) == len(gates) == len(compress_ape) == 4
            and all(len(row) == 128 for rows in (keys, gates, compress_ape) for row in rows),
            "KPool dimensions")
    out = []
    for d in range(128):
        weights = softmax([add(g[d], a[d]) for g, a in zip(gates, compress_ape)])
        out.append(bf16(dot(weights, [key[d] for key in keys])))
    return out


# The emulator explicitly fuses only the three indicated head reductions.
# Request a single IEEE binary32 rounding even on Python versions without math.fma.
_fma = ctypes.CDLL(None).fmaf
_fma.restype = ctypes.c_float
_fma.argtypes = [ctypes.c_float] * 3


def model_score(query, weights, key, scale=0.0883883461, wscale=0.176776692, keep_nan=False):
    """BF16 operands, double inner sums of length 16, FP32 accumulator after each."""
    require(1 <= len(query) <= 32 and len(weights) >= len(query) and len(key) == 128
            and all(len(q) == 128 for q in query), "index score dimensions")
    key = list(map(bf16, key))
    x, w = [0.] * 32, [0.] * 32
    for h, q in enumerate(query):
        acc = 0.
        for start in range(0, 128, 16):
            inner = 0.
            for j in range(start, start + 16):
                inner += bf16(q[j]) * key[j]
            acc = f32(acc + inner)
        scaled = mul(acc, f32(scale))
        if keep_nan and math.isnan(scaled):
            return math.nan
        x[h] = scaled if scaled > 0 else 0.
        w[h] = mul(bf16(weights[h]), f32(wscale))
    lanes = []
    for lane in range(8):
        val = mul(w[lane+8], x[lane+8])
        for h in (lane, lane+16, lane+24):
            val = _fma(w[h], x[h], val)
        lanes.append(val)
    for distance in (4, 2, 1):
        lanes = [add(lanes[i], lanes[i + distance]) for i in range(distance)]
    return lanes[0]


def select_pools(scores, pos, k=512, pool=4):
    """Match stable order keys, signed-zero ties, then return ascending pool IDs."""
    require(0 < k <= len(scores) and pos >= 0 and pool in (1, 4), "pool selection")
    limit = min(len(scores), max(k, (pos + 1) // pool))

    def order(i):
        x = f32(scores[i])
        return (0, 0., i) if math.isnan(x) else (1, -x, i)
    return sorted(sorted(range(limit), key=order)[:k])


def token_row(pools, pos, pool=4, page_table=None, page_rows=512):
    """Emulator physical token mapping. Its logical pages span 512 tokens."""
    def at(t):
        if page_table is None:
            return t
        return page_table[t // 512] * page_rows + t % 512

    visible, tail = divmod(pos + 1, pool)
    tokens = [at(p * pool + i) for p in pools for i in range(pool)]
    count = len(tokens) + tail if visible > len(pools) else 0
    tokens += [at(visible * pool + j) if j < tail else -1 for j in range(pool - 1)]
    return tokens, count


def index_rows(queries, weights, keys, pos, columns, k, page_table=None, page_rows=512):
    """Score complete Flash pools only. Preserve the untouched 0x7fc0dead sentinel."""
    written = min(columns, (min(columns, max(512, (pos + len(queries)) // 4)) + 63) // 64 * 64)
    result = []
    for i, (query, w) in enumerate(zip(queries, weights, strict=True)):
        scores = [-math.inf] * written
        for p in range(min(written, (pos + i + 1) // 4)):
            row = p if page_table is None else page_table[p // 128] * 128 + p % 128
            scores[p] = model_score(query, w, keys[row])
        picks = select_pools(scores, pos + i, k)
        tokens, count = token_row(picks, pos + i, 4, page_table, page_rows)
        result.append(dict(scores_u32=list(map(bits, scores)) + [0x7fc0dead] * (columns-written),
                           pools=picks, tokens=tokens, count=count))
    return result


def pattern(n, seed):
    return [f32(((i * (37 + seed) + seed * 3 + i*i) % 127 - 63) / 39) for i in range(n)]


def index_vectors():
    queries = [[pattern(128, i * 35 + h) for h in range(32)] for i in range(3)]
    weights = [pattern(40, i) for i in range(3)]
    keys = [pattern(128, 41 + i) for i in range(5)]
    pos, columns, k = 17, 1024, 3
    normal = index_rows(queries, weights, keys, pos, columns, k)
    # Independently evaluated by the host model_score and token_rows in
    # glm_index_emulate/emulate.cpp, SHA-256 89ddd1113150e2eb9b413b121a01a73339af262ce61289c191e15009aabd6fbe.
    expected = [
        [3194488553, 1043515567, 3204699754, 1061688332],
        [3219657316, 3192338348, 1075828796, 3204174578],
        [1058284583, 3199219944, 1028160348, 1059713330, 1066714058],
    ]
    expected20 = [
        [3209456326, 3180821678, 3203418306, 1060665523],
        [3221390180, 1045831188, 1077067623, 3206674996],
        [1056794911, 3193010661, 3197202354, 3178211372, 1050782647],
    ]
    partial = index_rows([q[:20] for q in queries], weights, keys, pos, columns, k)
    for rows, known in ((normal, expected), (partial, expected20)):
        for row, prefix in zip(rows, known):
            assert row["scores_u32"][:len(prefix)] == prefix
            assert row["scores_u32"][len(prefix)] == 0xff800000
    split = (index_rows(queries[:2], weights[:2], keys, pos, columns, k)
             + index_rows(queries[2:], weights[2:], keys, pos+2, columns, k))
    assert normal == split
    paged = index_rows(queries, weights, [None]*128 + keys, pos, columns, k, [1, 0], 16384)
    assert [r["pools"] for r in normal] == [[0, 1, 3], [1, 2, 3], [0, 3, 4]]
    assert [r["tokens"] for r in paged] == [
        list(range(16384, 16392)) + list(range(16396, 16402)) + [-1],
        list(range(16388, 16403)),
        list(range(16384, 16388)) + list(range(16396, 16404)) + [-1]*3,
    ]
    for i, row in enumerate(normal):
        assert row["scores_u32"] == paged[i]["scores_u32"]
        assert row["pools"] == paged[i]["pools"]
        assert row["count"] == [14, 15, 12][i]
        assert paged[i]["tokens"] == [t + 16384 if t >= 0 else -1 for t in row["tokens"]]
        assert row["scores_u32"][5:512] == [0xff800000] * 507
        assert row["scores_u32"][512:] == [0x7fc0dead] * 512
    # Validate the dense fallback, ties, stale columns and cross-page mapping.
    assert token_row([0, 1], 9) == (list(range(10)) + [-1], 0)
    assert token_row([127, 128], 520, 4, [1, 0])[0] == [1020,1021,1022,1023,0,1,2,3,8,-1,-1]
    assert select_pools([-0., 0., math.inf, math.nan], 15, 3) == [0, 2, 3]
    large = []
    for n in (1024, 4097, 12289, 32769, 70001):
        visible = n - 2
        scores = [0.] * visible + [1e9, 1e9]
        scores[visible-1] = 1.
        picks = select_pools(scores, 4 * visible + 1)
        assert picks == list(range(511)) + [visible-1]
        tokens, count = token_row(picks, 4 * visible + 1)
        assert count == 2050 and tokens[-3:] == [4*visible, 4*visible + 1, -1]
        large.append(dict(columns=n, visible=visible, picks=picks, count=count))
    q = [[1.]*128 for _ in range(32)]
    ones = [1.] * 128
    assert model_score(q, ones, ones, 1, 1) == 4096
    q[0][0] = math.nan
    assert model_score(q, ones, ones, 1, 1) == 3968
    assert math.isnan(model_score(q, ones, ones, 1, 1, True))
    return dict(queries=queries, weights=weights, keys=keys, pos=pos, columns=columns, k=k,
                rows=normal, rows20=partial, paged=paged, page_table=[1, 0], page_rows=16384,
                large=large)


def self_test(directory=None):
    raw = [0.] * 288
    bias = [0.] * 288
    assert router(raw, bias) == (list(range(8)), [.3125]*8)
    raw[287], bias[287] = -2., 2.
    ids, weights = router(raw, bias)
    assert ids == [287] + list(range(7)) and weights[0] < weights[1]
    assert abs(sum(weights) - 2.5) < 1e-6
    assert router(raw, bias, normalize=False)[1][1] == 1.25
    route = dict(logits=raw, bias=bias, ids=ids, weights=weights)
    grouped = [0.]*288
    grouped[0], grouped[96], grouped[97] = 1.5, 1., 1.
    assert router([0.]*288, grouped, 3, 1)[0] == list(range(96, 104))
    rejects(router, raw, bias, 7, 1)
    assert swiglu(11., -100.) == swiglu(10., -10.) == -swiglu(10., 10.)
    assert swiglu(-20., 3.) != swiglu(-10., 3.)

    hc = dict(streams=[pattern(4, i) for i in range(4)], fn=[pattern(16, i) for i in range(24)],
              base=pattern(24, 11), scale=[.25, .375, .125], block_output=pattern(4, 6))
    hc["expected"] = mhc(**hc)
    comb = hc["expected"]["comb"]
    assert all(abs(sum(row)-1.) < 2e-6 for row in comb + list(zip(*comb)))
    assert all(.24999 < x < .25001 for row in sinkhorn([0.]*16) for x in row)

    d = 128
    kernels = [[.125, -.25, .5, 1.]] * (3*d)
    history, state, samples = [], [[0.] * d for _ in range(d)], []
    for t in range(5):
        raw_qkv = pattern(d*3, 5 + t)
        post, history = conv4(raw_qkv, history, kernels)
        q, k, v = post[:d], post[d:2*d], post[2*d:]
        params = dict(forget=pattern(d, t+7), dt_bias=pattern(d, 23), a_log=-.5, beta_logit=.25)
        y, state, g = kda_step(state, q, k, v, **params)
        assert min(g) >= -5. and max(g) <= 0. and len(set(g)) > 1
        assert all(map(math.isfinite, y))
        samples.append(dict(raw_qkv=raw_qkv, **params, log_gate=g, output=y))
    _, s, g = kda_step([[1.], [1.]], [0., 0.], [0., 0.], [0.], [-1000., 1000.], [0., 0.], 0., 0.)
    assert g == [-0., -5.] and s == [[1.], [f32(math.exp(-5.))]]
    keys = [[float(i)]*128 for i in range(4)]
    zeros = [[0.]*128 for _ in keys]
    assert kpool(keys, zeros, zeros) == [1.5]*128
    ape = [[1000. if i == j % 4 else 0. for j in range(128)] for i in range(4)]
    pooled = kpool(keys, zeros, ape)
    assert pooled == [0., 1., 2., 3.] * 32
    write_json(directory, "glm.json", dict(router=route, mhc=hc,
        swiglu=[[x, y, swiglu(x, y)] for x, y in [(11., 12.), (-20., 3.), (3., -20.)]],
        kda=dict(kernels=kernels, samples=samples, final_state=state),
        kpool=dict(keys=keys, gates=zeros, compress_ape=ape, expected=pooled), index=index_vectors()))
    print("GLM PASS (top-8, SwiGLU, mHC, KDA, KPool, sparse scores, picks and tokens)")


if __name__ == "__main__":
    self_test(emit_dir(__doc__))
