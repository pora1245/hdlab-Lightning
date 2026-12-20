"""Qwen3.8-FN scalar FP32 math, including a synthetic cut/replay model."""
from dataclasses import dataclass, replace
import hashlib
import math
import struct

if __package__:
    from .fp8_kv_oracle import encode_groups
    from .scalar import (add, dot, emit_dir, f32, mul, normalized, rejects, require, sigmoid,
                         softmax, total, write_json)
else:
    from fp8_kv_oracle import encode_groups
    from scalar import (add, dot, emit_dir, f32, mul, normalized, rejects, require, sigmoid,
                        softmax, total, write_json)


def router(logits):
    """FP32 softmax over *all* 512 experts, including underflow-induced ties."""
    require(len(logits) == 512, "expert count")
    p = softmax(logits)
    ids = sorted(range(512), key=lambda i: (-p[i], i))[:10]
    norm = total(p[i] for i in ids)
    return ids, [f32(p[i] / norm) for i in ids]


def group_rows(batch):
    """Stable Route order. Each row carries its original output_order."""
    routes = []
    for row, logits in enumerate(batch):
        ids, weights = router(logits)
        for slot, (expert, weight) in enumerate(zip(ids, weights)):
            routes.append((row, expert, weight, row * 10 + slot))
    return sorted(routes, key=lambda route: route[1])


def hc_mix(streams, norm, down, up, inject=None, eps=1e-6):
    """Weight rows are outputs. norm holds the checkpoint's zero-centered RMS weights."""
    require(len(streams) == 4 and len(streams[0]) > 0, "HC streams")
    width = len(streams[0])
    require(all(len(s) == width for s in streams) and len(up) == len(norm) == 4 * width,
            "HC dimensions")
    flat = [x for s in streams for x in normalized(s, rms=True, eps=eps)]
    x = [mul(v, add(1., w)) for v, w in zip(flat, norm)]
    low = [mul(dot(w, x), .25) for w in down]
    hidden = [mul(v, sigmoid(v)) for v in low]
    gated = [mul(sigmoid(dot(w, hidden)), v) for w, v in zip(up, x)]
    mixed = [mul(total(gated[i::width]), .25) for i in range(width)]
    if inject is None:
        return mixed, None
    require(len(inject) == 4, "injection rows")
    return mixed, [mul(2, sigmoid(mul(.25, dot(w, x)))) for w in inject]


def hc_inject(streams, gates, output):
    return [[add(v, mul(gate, y)) for v, y in zip(row, output, strict=True)]
            for row, gate in zip(streams, gates, strict=True)]


def ple_ids(token, previous, eos, multipliers, sizes, offsets):
    """Chronological tail. Eight heads per order, bigrams then trigrams."""
    require(len(multipliers) == 3 and len(sizes) == len(offsets) == 16 and
            min(sizes) > 0 and min(offsets) >= 0, "PLE metadata")
    shifted = [token]
    for t in reversed(previous[-2:]):
        if t == eos:
            break
        shifted.append(t)
    shifted.extend([eos] * (3 - len(shifted)))
    mixed, ids = 0, []
    for pos, (t, multiplier) in enumerate(zip(shifted, multipliers)):
        mixed ^= (t * multiplier) & ((1 << 64) - 1)
        if pos:
            signed = mixed if mixed < 1 << 63 else mixed - (1 << 64)
            for h in range(8 * (pos - 1), 8 * pos):
                ids.append(offsets[h] + signed % sizes[h])
    return ids


def gdn_inputs(q, k, v, a, b, a_log, dt_bias):
    """From post-convolution vectors to one normalized and scaled GDN head."""
    require(len(q) == len(k) > 0 and v, "GDN dimensions")
    x = add(a, dt_bias)
    softplus = f32(max(0., x) + math.log1p(math.exp(-abs(x))))
    g = mul(-f32(math.exp(a_log)), softplus)
    scale = f32(len(q) ** -0.5)
    return ([mul(r, scale) for r in normalized(q)], normalized(k), list(map(f32, v)),
            g, sigmoid(b))


def read_state(x, state):
    return [dot(x, col) for col in zip(*state)]


def gdn_sequential(rows, state):
    """Sequential FP32 rank-one updates on S[key,value]. Never mutate the caller."""
    result = []
    for q, k, v, g, beta in rows:
        decay = f32(math.exp(g))
        old = [[mul(decay, x) for x in row] for row in state]
        residual = [mul(beta, add(y, -p)) for y, p in zip(v, read_state(k, old), strict=True)]
        state = [[add(s, mul(ki, d)) for s, d in zip(row, residual)]
                 for ki, row in zip(k, old)]
        result.append(read_state(q, state))
    return result, state


def _chunk(rows, state):
    """One 64-token lower triangular solve, independent of the sequential updates.

    Solve simultaneously for the transformed values and initial-state
    coefficients. No per-token recurrent matrices occur in this path.
    """
    sums, solved, deltas, outputs = [], [], [], []
    acc = 0.
    for i, (q, k, v, g, beta) in enumerate(rows):
        acc = add(acc, g)
        sums.append(acc)
        decay = f32(math.exp(acc))
        relative = [f32(math.exp(add(acc, -s))) for s in sums]
        bk = [mul(beta, ki) for ki in k]
        lower = [mul(dot(bk, rows[j][1]), relative[j]) for j in range(i)]
        rhs = [mul(beta, y) for y in v] + [mul(decay, x) for x in bk]
        terms = [add(x, -dot(lower, (z[d] for z in solved))) for d, x in enumerate(rhs)]
        solved.append(terms)
        pred = read_state(terms[len(v):], state)
        deltas.append([add(x, -p) for x, p in zip(terms[:len(v)], pred)])
        weights = [mul(dot(q, rows[j][1]), relative[j]) for j in range(i + 1)]
        initial = read_state([mul(decay, qi) for qi in q], state)
        outputs.append([add(x, dot(weights, d)) for x, d in zip(initial, zip(*deltas))])

    end = []
    for d, row in enumerate(state):
        keys = [mul(step[1][d], scale) for step, scale in zip(rows, relative)]
        end.append([add(mul(decay, s), dot(keys, col)) for s, col in zip(row, zip(*deltas))])
    return outputs, end


def gdn_chunked(rows, state, start=0):
    """Only complete, absolutely aligned blocks use the chunk equation."""
    outputs = []
    i = 0
    while i < len(rows):
        count = min(len(rows) - i, 64 - (start + i) % 64)
        run = _chunk if count == 64 else gdn_sequential
        chunk, state = run(rows[i:i + count], state)
        outputs.extend(chunk)
        i += count
    return outputs, state


def stimulus(t):
    def sample(j):
        return f32(((t * (13 + j) + j*j + 7) % 97 - 48) / 53)
    return gdn_inputs([sample(i) for i in range(4)], [sample(i) for i in range(4, 8)],
                      [sample(i) for i in range(8, 11)], sample(11), sample(12), -1.75, -.25)


EOS = 2
PLE = dict(multipliers=[0x1234567, 0x7f45, 0x8111],
           sizes=[31 + 2*i for i in range(16)], offsets=[i*100 for i in range(16)])
NO_POS = (1 << 64) - 1
NONE = (1 << 32) - 1
HEADER = struct.Struct("<QQQQiIII")


@dataclass(frozen=True)
class Cut:
    """Tiny one-head simulation with immutable prefix bytes, not an ABI bundle."""
    t: int = 0
    state: tuple = ((0., 0., 0.),) * 4
    conv: tuple = ()
    history: tuple = ()
    tail: tuple = ()
    last_eos: int = NO_POS
    raw: tuple = ()
    kv: bytes = b""
    pooled: bytes = b""
    logits: tuple = ()
    pending: int = -1
    rng: int = 0

    def snapshot(self):
        header = HEADER.pack(self.t, self.last_eos, self.rng, len(self.kv),
                             self.pending, self.t % 64, self.t % 9, self.t % 4)
        data = header + self.kv + self.pooled
        for fmt, row in [("f", sum(self.state, ())), ("f", self.conv), ("q", self.history),
                         ("i", self.tail), ("f", self.raw), ("f", self.logits)]:
            data += struct.pack(f"<I{len(row)}{fmt}", len(row), *row)
        return data

    @classmethod
    def restore(cls, data):
        require(len(data) >= HEADER.size, "short snapshot")
        t, eos, rng, size, pending, phase, history_pos, raw_pos = HEADER.unpack_from(data)
        require((phase, history_pos, raw_pos) == (t % 64, t % 9, t % 4)
                and size == t * 132 and (eos == NO_POS or eos < t), "stale cursor")
        start = HEADER.size
        i = start + size + (t // 4) * 4
        kv, pooled = data[start:start + size], data[start + size:i]
        rows = []
        for fmt, count in zip("ffqiff", (12, min(3, t), min(9, t), min(2, t), raw_pos, 3 if t else 0)):
            field = struct.Struct(f"<I{count}{fmt}")
            require(i + field.size <= len(data), "short section")
            n, *values = field.unpack_from(data, i)
            require(n == count, "companion size")
            rows.append(tuple(values))
            i += field.size
        require(i == len(data), "trailing snapshot data")
        flat, conv, history, tail, raw, logits = rows
        state = tuple(flat[j:j+3] for j in range(0, 12, 3))
        return cls(t, state, conv, history, tail, eos, raw, kv, pooled, logits, pending, rng)

    def draw(self):
        require(self.logits and self.pending < 0, "invalid draw")
        return replace(self, pending=max(range(len(self.logits)), key=self.logits.__getitem__),
                       rng=self.rng + 1)

    def step(self, token):
        require(self.pending in (-1, token), "wrong pending input")
        ids = ple_ids(token, self.tail, EOS, **PLE)
        value = f32((token + ids[9]) / 4096)
        conv = (*self.conv, value)
        seed = int(dot(conv, [1., 3., 7., 13.][-len(conv):]) * 1000)
        out, state = gdn_sequential([stimulus(seed + self.t)], self.state)
        raw = (*self.raw, out[0][0])
        pools = self.pooled
        if len(raw) == 4:
            pools += struct.pack("<f", mul(total(raw), .25))
            raw = ()
        # One group per K and V in this reduced-width rollback fixture.
        k, ks = encode_groups([v for row in state for v in row] + [0.] * 52)
        v, vs = encode_groups(out[0] + [0.] * 61)
        return Cut(self.t + 1, tuple(map(tuple, state)), conv[-3:], (*self.history, ids[9])[-9:],
                   (*self.tail, token)[-2:], self.t if token == EOS else self.last_eos,
                   raw, self.kv + k + v + ks + vs, pools, tuple(out[0]), -1, self.rng)

    def resume(self, suffix):
        cut = self
        for token in suffix:
            cut = cut.step(token)
        return cut


def verify(cut, rows):
    """Rows are (token, parent, absolute position, LE visibility words), slot-local."""
    require(rows and rows[0][0] == cut.pending >= 0, "missing pending root")
    masks, children = [], {}
    for i, (token, parent, position, words) in enumerate(rows):
        require((i == 0 and parent == NONE) or (i > 0 and 0 <= parent < i), "parent")
        mask = (masks[parent] if i else 0) | (1 << i)
        require(position == cut.t + mask.bit_count() - 1, "depth")
        require(len(words) == (len(rows) + 31) // 32 and
                all(w == ((mask >> (32*j)) & NONE) for j, w in enumerate(words)), "visibility")
        require((parent, token) not in children, "duplicate sibling")
        masks.append(mask)
        children[parent, token] = i
    # Evaluate every branch against its own parent. A hypothetical child may
    # disagree with that parent's draw. The commit walk below resolves this.
    versions = []
    for i, (token, parent, _, _) in enumerate(rows):
        source = replace(versions[parent], pending=-1) if i else cut
        versions.append(source.step(token).draw())
    node, accepted = 0, 0
    while (node, versions[node].pending) in children:
        node = children[node, versions[node].pending]
        accepted += 1
    return versions[node], accepted


def verify_cases(drawn):
    baseline = drawn.step(drawn.pending).draw()
    rows = [(drawn.pending, NONE, drawn.t, [1])]
    parent = 0
    for depth in range(5):
        # A wrong sibling appears before the chosen child at each depth.
        wrong = (baseline.pending + 1) % 3
        mask = rows[parent][3][0] | 1 << len(rows)
        rows.append((wrong, parent, baseline.t, [mask]))
        kept, accepted = verify(drawn, rows)
        assert kept.snapshot() == baseline.snapshot() and accepted == depth
        assert kept.t == drawn.t + 1 + accepted
        assert kept.step(kept.pending).snapshot() == baseline.step(baseline.pending).snapshot()
        if depth == 1:
            rejects(verify, drawn, rows[:-1] + [(wrong, parent, baseline.t, [mask | 2])])
            rejects(verify, drawn, rows[:-1] + [(wrong, parent, baseline.t, [mask | (1 << 31)])])
            rejects(verify, drawn, rows[:-1] + [(wrong, parent, baseline.t + 1, [mask])])
            rejects(verify, drawn, rows[:-1] + [(wrong, len(rows)-1, baseline.t, [mask])])
            duplicate = (wrong, parent, baseline.t, [rows[parent][3][0] | (1 << len(rows))])
            rejects(verify, drawn, rows + [duplicate])
        chosen_mask = rows[parent][3][0] | 1 << len(rows)
        rows.append((baseline.pending, parent, baseline.t, [chosen_mask]))
        parent = len(rows) - 1
        baseline = baseline.step(baseline.pending).draw()
    kept, accepted = verify(drawn, rows)
    assert accepted == 5 and kept.snapshot() == baseline.snapshot()


def check_replay():
    tokens = [7 + i % 19 if i % 31 else EOS for i in range(133)]
    cut, saved = Cut(), {}
    for t in range(len(tokens)):
        if t in (0, 1, 3, 4, 5, 31, 32, 33, 63, 64, 65, 127, 128, 129):
            before = cut.snapshot()
            restored = Cut.restore(before)
            assert restored.resume([]).snapshot() == before
            assert restored.resume(tokens[t:t+1]).snapshot() == Cut().resume(tokens[:t+1]).snapshot()
            rejects(Cut.restore, before[:-1])
            if t:
                drawn = cut.draw()
                assert restored.draw().snapshot() == drawn.snapshot()
                same = Cut.restore(drawn.snapshot()).resume([])
                assert same.snapshot() == drawn.snapshot()
                assert same.step(same.pending).snapshot() == replace(
                    cut.step(same.pending), rng=cut.rng + 1).snapshot()
                rejects(same.draw)
                verify_cases(same)
            assert before == cut.snapshot()
            saved[t] = hashlib.sha256(before).hexdigest()
        cut = cut.step(tokens[t])
    return saved


def long_cuts():
    """Ordered FP32 control through 32K. Each saved row includes the next logits."""
    cuts = {4095, 4096, 4097, 8191, 8192, 8193, 16384, 32768}
    cycle = [stimulus(t) for t in range(97)]
    rows = [cycle[i % 97] for i in range(32769)]
    record = struct.Struct("<15f")

    def pack(state, logits):
        return record.pack(*(x for row in state for x in row), *logits)

    state = [[0.]*3 for _ in range(4)]
    saved, resumed = {}, {}
    for t, row in enumerate(rows, 1):
        (out,), state = gdn_sequential([row], state)
        if t - 1 in resumed:
            assert resumed[t - 1] == pack(state, out)
        if t in cuts:
            data = pack(state, out)
            saved[t] = data.hex()
            values = record.unpack(data)
            restored = [values[i:i+3] for i in range(0, 12, 3)]
            assert pack(restored, values[-3:]) == data
            (next_out,), next_state = gdn_sequential([rows[t]], restored)
            resumed[t] = pack(next_state, next_out)
            if t == 16384:
                suffix, end = gdn_sequential(rows[t:32768], restored)
                end_from_midpoint = pack(end, suffix[-1])
    assert saved[32768] == end_from_midpoint.hex()
    return saved


def self_test(directory=None):
    logits = [[0.] * 512, [-10000.] * 510 + [10000., 10000.],
              [f32((i * 13 % 91)/13) for i in range(512)], [-1e38]*511 + [1e38]]
    cases = [dict(logits=x, ids=ids, weights=w) for x in logits for ids, w in [router(x)]]
    assert cases[0]["ids"] == list(range(10)) and cases[0]["weights"] == [f32(.1)] * 10
    assert cases[1]["ids"] == [510, 511] + list(range(8))
    assert cases[1]["weights"] == [.5, .5] + [0.] * 8
    assert cases[3]["ids"] == [511] + list(range(9))
    rejects(router, [0] * 511 + [math.nan])
    for n in (409, 410):
        routes = group_rows(logits[i % len(logits)] for i in range(n))
        assert sorted(r[3] for r in routes) == list(range(n * 10))
        assert routes == sorted(routes, key=lambda r: (r[1], r[3]))
        for row, expert, weight, order in routes:
            expected = cases[row % len(cases)]
            assert expert == expected["ids"][order % 10] and weight == expected["weights"][order % 10]

    streams = [[1., -1.], [1., 1.], [-1., 1.], [1., 1.]]
    down = [[0.]*8, [0.]*8]
    up = [[1., -.25]] * 8
    mix, gates = hc_mix(streams, [0.]*8, down, up, down * 2, eps=0.)
    assert mix == [.25, .25] and gates == [1.] * 4
    assert hc_inject(streams, gates, [1., 2.])[0] == [2., 1.]
    hc = dict(streams=streams, norm=[.125, -.25]*4, down=[[.5]*8, [-.5]*8], up=up,
              inject=[[i*.25]*8 for i in range(4)])
    mix, gates = hc_mix(**hc)
    assert gates[3] > gates[2] > gates[1] > gates[0] == 1.
    assert hc_mix(**{**hc, "inject": None}) == (mix, None)
    hc.update(mixed=mix, gates=gates, result=hc_inject(streams, gates, mix))

    tail = [9, 5, EOS, 8, 3]
    hashes = [ple_ids(t, tail[:i], EOS, **PLE) for i, t in enumerate(tail)]
    assert hashes[3] == ple_ids(8, [], EOS, **PLE)
    assert hashes[4] == ple_ids(3, [8], EOS, **PLE)
    assert hashes[2] != ple_ids(EOS, [], EOS, **PLE)
    assert ple_ids(1, [3, 4], 2, [1, 2, 4], [13]*16, [0]*16) == [9]*8 + [5]*8
    assert ple_ids(1, [], 0, [-1, 0, 0], [13]*16, [0]*16) == [12]*16

    rows = [stimulus(t) for t in range(131)]
    initial = [[0.]*3 for _ in range(4)]
    seq, seq_end = gdn_sequential(rows, initial)
    chunk, end = gdn_chunked(rows, initial)
    first, base = gdn_chunked(rows[:64], initial)
    second, resumed = gdn_chunked(rows[64:], base, 64)
    assert chunk == first + second and end == resumed
    assert gdn_chunked(rows[:63], initial) == gdn_sequential(rows[:63], initial)
    assert gdn_sequential([([1.], [1.], [3.], 0., .5)], [[1.]]) == ([[2.]], [[2.]])
    def drift(a, b):
        return max(abs(x-y) for u, v in zip(a, b) for x, y in zip(u, v))
    error = [drift(seq, chunk), drift(seq_end, end)]
    assert 0 < max(error) < 1e-5 and all(math.isfinite(x) for row in chunk + end for x in row)
    saved = check_replay()
    anchors = long_cuts()
    write_json(directory, "qwen.json", dict(router=cases, hc=hc, ple=dict(**PLE, tokens=tail,
        eos=EOS, ids=hashes), gdn=dict(rows=rows, initial=initial, sequential=seq,
        chunk64=chunk, seq_end=seq_end, end=end, max_abs=error, ordered_cuts=anchors),
        cut_sha256=saved))
    print(f"Qwen PASS (409/410 rows, HC, PLE, replay, rollback, max GDN drift {max(error):.3g})")


if __name__ == "__main__":
    self_test(emit_dir(__doc__))
