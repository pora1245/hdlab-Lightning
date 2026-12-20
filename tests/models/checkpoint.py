"""Deterministic 48-layer FITQ 1.0 checkpoint with 512 distinct experts per layer."""
from pathlib import Path
import hashlib
import math
import random
import runpy
import struct
import sys
import os

row8 = os.getenv("HDLAB_HC_PLAIN8") == "1"
native_hc = os.getenv("HDLAB_TEST_HC_NATIVE") == "1"

root = Path(sys.argv[1])
root.mkdir(exist_ok=True)
writer = runpy.run_path("tests/quant/fixtures.py")
write = writer["write"]
write.__globals__["dst"] = root
base = "model.language_model."
records = {}
layer = -1
prefix = base
rng = random.Random(380)
H = 64
# Reuse a bank of independent random codewords to keep the pure Python
# oracle fast. Each matrix has its own tile selection and FP16 row scales.
tiles = [rng.randbytes(128) for _ in range(512)]


def add(name, kind, shape, parts, **kw):
    records[prefix + name] = (dict(kind=kind, shape=shape, layer=layer, role=name, **kw), parts)


def exact(name, shape, std, mean=0, fp32=False):
    n = math.prod(shape)
    data = struct.pack(f"<{n}f", *(rng.gauss(mean, std) for _ in range(n)))
    if not fp32:
        data = b"".join(data[i:i+2] for i in range(2, len(data), 4))
    add(name, "exact", shape, {"data": data}, dtype="F32" if fp32 else "BF16")


def packed(name, n, k, gain=.42):
    # Mix protected and plain8 projections with packed segments in one live step.
    if layer == 3 and name.startswith(("self_attn.k_", "self_attn.v_", "self_attn.indexer.",
                                       "mlp.shared_expert.", "attn_hyper_connection.input_mix")):
        exact(name, [n, k], gain/math.sqrt(k))
        return
    if layer == 2 and name.startswith(("linear_attn.in_proj_z.", "mlp.experts.")):
        add(name, "plain8", [n, k], {"s_row": writer["halves"](n, gain/(74*math.sqrt(k))),
            "u8": rng.randbytes(n*k)}, rot_in=1, rot_out=1, sign_in=None)
        return
    scales = struct.pack(f"<{n}e", *(gain*rng.uniform(.65, 1.35)/math.sqrt(k) for _ in range(n)))
    data = b"".join(rng.choices(tiles, k=n*k//256))
    add(name, "packed", [n, k], {"streams": data, "s_row": scales}, rot_in=1,
        rot_out=1, sign_in=None, **writer["trellis"]("t4", 16, 28.5, .125))


def mixer(name, final=False):
    exact(name+".hc_norm.weight", [4, H], .3)
    down, up = name+".input_mix_weight_down.weight", name+".input_mix_weight_up.weight"
    if final or native_hc or os.getenv("HDLAB_TEST_HC_BF16") == "1":
        exact(down, [16, 256], .11)
        exact(up, [256, 16], .31)
        if native_hc:
            for key, part in ((down, "i8"), (up, "u8")):
                t, parts = records[prefix+key]
                rows, cols = t["shape"]
                raw = parts["data"]
                scales, q = [], bytearray()
                for r in range(rows):
                    start = 2*r*cols
                    v = [struct.unpack("<f", b"\0\0"+raw[j:j+2])[0]
                         for j in range(start, start+2*cols, 2)]
                    scale = struct.unpack("<f", struct.pack("<f", max(map(abs, v))/127))[0] or 1.
                    scales.append(scale)
                    for x in v:
                        code = round(struct.unpack("<f", struct.pack("<f", x/scale))[0])
                        q.append((code+(128 if part == "u8" else 0))%256)
                add(key, "plain8", [rows, cols], {"s_row": struct.pack(f"<{rows}f", *scales),
                    part: bytes(q)}, rot_in=1, rot_out=1, sign_in=None)
        if not final:
            exact(name+".block_inject_weight.weight", [4, 256], .1)
    else:
        packed(down, 16, 256, 1.8)
        packed(up, 256, 16, 1.2)
        exact(name+".block_inject_weight.weight", [4, 256], .1)


def embedding(name, rows, width):
    add(name, "int8row", [rows, width], {
        "scale": struct.pack(f"<{rows}e", *(rng.uniform(.007, .016) for _ in range(rows))),
        "u8": rng.randbytes(rows*width)})


embedding("embed_tokens.weight", H, H)
exact("norm.weight", [H], .3)
mixer("hyper_connection_mixer", True)
prefix = ""
add("HEAD.in.lm_head", "signs", [H], {"bits": rng.randbytes(8)}, n=H, block=4)
add("lm_head.weight", "plain8", [H, H], {"s_row": writer["halves"](H, 1/1024),
    "u8": rng.randbytes(H*H)}, rot_in=4, rot_out=1, sign_in="HEAD.in.lm_head")
for layer in range(48):
    prefix = base+f"layers.{layer}."
    mixer("attn_hyper_connection")
    mixer("mlp_hyper_connection")
    exact("input_layernorm.weight", [H], .3)
    exact("post_attention_layernorm.weight", [H], .3)
    if layer == 1:
        packed("ple.key_proj.weight", 256, H)
        packed("ple.value_proj.weight", H, H)
        for name in ("key", "query", "conv"):
            exact(f"ple.norm_{name}.weight", [4, H], .3)
        exact("ple.conv1d.weight", [256, 1, 4], .18)
        for name, items in [("layer_multipliers", [17, 31, 37]), ("ngram_heads_offsets", range(0, 1024, 64)),
                            ("ngram_heads_vocab_sizes", [64]*16)]:
            add("ple.ple_embedding."+name, "exact", [len(items)],
                {"data": struct.pack(f"<{len(items)}q", *items)}, dtype="I64")
        for i in range(2):
            embedding(f"ple.ple_embedding.ngram_embedding.shard_{i}.weight", 512, 4)
    if layer % 4 == 3:
        for name, n, k in [("q", 1024, H), ("k", 512, H), ("v", 512, H), ("o", H, 512)]:
            packed(f"self_attn.{name}_proj.weight", n, k, .12 if name == "o" else .45)
        packed("self_attn.indexer.index_qk_proj.weight", 640, H)
        for name in ("q", "k"):
            exact(f"self_attn.{name}_norm.weight", [256], .3)
            exact(f"self_attn.indexer.{name}_layernorm.weight", [128], .3)
    else:
        packed("linear_attn.in_proj_qkv.weight", H, H)
        packed("linear_attn.in_proj_z.weight", 32, H)
        packed("linear_attn.out_proj.weight", H, 32, .085)
        for name in ("a", "b"):
            exact(f"linear_attn.in_proj_{name}.weight", [2, H], .1)
        exact("linear_attn.conv1d.weight", [H, 1, 4], .3)
        exact("linear_attn.A_log", [2], .8)
        exact("linear_attn.dt_bias", [2], .5, -.25)
        exact("linear_attn.norm.weight", [16], .05, 1.)
    exact("mlp.gate.weight", [512, H], .08, fp32=layer != 3)
    exact("mlp.shared_expert_gate.weight", [1, H], .08, fp32=layer != 3)
    for name, n, k in [("gate", 16, H), ("up", 16, H), ("down", H, 16)]:
        packed(f"mlp.shared_expert.{name}_proj.weight", n, k, .22)
    for e in range(512):
        packed(f"mlp.experts.{e}.gate_up", 32, H, .32)
        packed(f"mlp.experts.{e}.down", H, 16, .24)


def mixed_rotations():
    # Keep the original random stream for all unrelated layers and the MTP sidecar.
    random_bits = random.Random(4)

    def bits(n):
        return random_bits.getrandbits(n).to_bytes(4*((n+31)//32), "little")

    def rotate(name, group, plain=False):
        key = base+"layers.4."+name
        t, parts = records[key]
        n, k = t["shape"]
        signs = "L4.in."+group
        if signs not in records:
            records[signs] = (dict(kind="signs", shape=[k], layer=4, role=signs, n=k, block=16),
                              {"bits": bits(k)})
        if plain:
            scales = struct.unpack(f"<{n}e", parts["s_row"])
            parts = {"s_row": struct.pack(f"<{n}e", *(s/74 for s in scales)),
                     "u8": random_bits.randbytes(n*k)}
            t = dict(kind="plain8", shape=[n, k], layer=4, role=name)
            records[key] = t, parts
        t.update(rot_in=16, rot_out=16, sign_in=signs)
        parts["out_signs"] = bits(n)

    rotate("linear_attn.in_proj_qkv.weight", "dense")
    rotate("linear_attn.in_proj_z.weight", "dense", plain=True)
    for e in range(512):
        rotate(f"mlp.experts.{e}.gate_up", "experts", plain=e % 2 == 1)
        rotate(f"mlp.experts.{e}.down", "down", plain=e % 2 == 1)


mixed_rotations()
# Exercise Qwen4Exp optional gains while retaining weighted coverage in earlier layers.
del records[base+"layers.47.input_layernorm.weight"]
del records[base+"layers.47.post_attention_layernorm.weight"]
del records[base+"norm.weight"]


def ledger(fast=False):
    total = 0
    for t, parts in records.values():
        if t["kind"] in ("signs", "int8row") and t["role"] != "embed_tokens.weight":
            continue
        if t.get("dtype") == "I64":
            continue
        if "input_mix_weight_" in t["role"] and (native_hc or (row8 and t.get("dtype") == "BF16")):
            rows, cols = t["shape"]
            size = rows*(cols+4)
        elif t["kind"] in ("packed", "plain8"):
            rows, cols = t["shape"]
            size = rows * (((cols+63)//64)*(32 if t["kind"] == "packed" else 64)+2)
            if fast and t["kind"] == "packed":
                size += 4 * rows  # Fast T4 stores an int32 sum per row.
            if t["rot_in"] > 1:
                size += ((cols+31)//32)*4
            if t["rot_out"] > 1:
                size += ((rows+31)//32)*4
        else:
            size = sum(map(len, parts.values()))
        total += (size+15) & ~15
    return (total+255) & ~255


def names(tensors, meta):
    meta["names"] = dict(layers=base+"layers.", experts="mlp.experts")


trunk_bytes = ledger()
fast_trunk_bytes = ledger(True)
for directory in ("full", "missing", "corrupt", "tables"):
    (root/directory).mkdir()
shards = hashlib.sha256(b"HDLAB_HC_PLAIN8=1" if row8 else b"")
for i in range(4):
    part = {k: v for k, v in records.items() if max(v[0]["layer"], 0)//12 == i and ".shard_" not in k}
    content, digest, _ = write(f"full/part{i}", part, edit=names)
    shards.update(digest.encode("ascii"))
    (root/"full"/f"part{i}.fitq.weights_sha256").write_text(digest)
    if i == 0:
        (root/"missing/part.fitq").write_bytes(content)
        (root/"corrupt/part.fitq").write_bytes(content[:-1]+bytes([content[-1] ^ 1]))
table = {k: v for k, v in records.items() if ".shard_" in k}
_, table_hash, _ = write("tables/ple", table, edit=names)
block = base + "layers.3."
records = {"mtp.layers.0."+name[len(block):]: (dict(t, layer=-1), data)
           for name, (t, data) in records.items() if name.startswith(block)}
prefix = "mtp."
layer = -1
packed("fc_hidden.weight", H, H)
packed("fc_embedding.weight", H, H)
for key in ("pre_fc_norm_hidden", "pre_fc_norm_embedding", "norm"):
    exact(key+".weight", [H], .3)
mixer("hyper_connection_mixer")
del records["mtp.hyper_connection_mixer.block_inject_weight.weight"]
_, digest, _ = write("mtp", records, edit=names)
trunk = shards.copy()
trunk.update(table_hash.encode())
(root/"trunk.digest").write_bytes(trunk.digest())
shards.update(digest.encode())
shards.update(table_hash.encode())
(root/"mtp.digest").write_bytes(shards.digest())
(root/"ledger").write_text(f"{trunk_bytes} {ledger()}\n")
(root/"ledger.fast").write_text(f"{fast_trunk_bytes} {ledger(True)}\n")

# Exact powers of two make both scale encodings bit-identical after expansion.
codes = [0 if r == 0 else (127 if j == 0 else (r*37+j*11)%255-127)
         for r in range(16) for j in range(256)]
scales = [1.] + [2.**(-r) for r in range(1, 16)]
values = [v*scales[i//256] for i, v in enumerate(codes)]
bf = b"".join(struct.pack("<f", v)[2:] for v in values)
meta = dict(shape=[16, 256], layer=0, role="input_mix_weight_down.weight")
native = dict(meta, kind="plain8", rot_in=1, rot_out=1, sign_in=None)
write("rows8", {
    "bf": (dict(meta, kind="exact", dtype="BF16"), {"data": bf}),
    "biased": (native, {"s_row": struct.pack("<16e", *scales), "u8": bytes(v+128 for v in codes)}),
    "signed": (native.copy(), {"s_row": struct.pack("<16f", *scales), "i8": bytes(v%256 for v in codes)}),
})
