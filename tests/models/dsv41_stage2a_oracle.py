"""Generate the binary FP32 references consumed by test_dsv41_stage2a.

Use Python with NumPy, pointing ENGRAM at the hash assets and shards 47/48
and CHECKPOINT at the hybrid checkpoint with official shards 5 and 23.
Run from the repository root with BUILD set to the configured build directory.

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3 CUDA_MODULE_LOADING=EAGER
    python3 tests/models/dsv41_stage2a_oracle.py "$ENGRAM" "$BUILD/oracle.bin" "$CHECKPOINT"
    cmake --build "$BUILD" -j6 --target test_dsv41_stage2a
    "$BUILD/cuda/models/deepseek_v41_flash/test_dsv41_stage2a" "$ENGRAM" "$BUILD/oracle.bin" "$CHECKPOINT"

The oracle uses the forward formulas from inference/model.py. It reads untiled
weight and scale planes independently of the GPU loader and Marlin repacker.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np


def bf(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 32767 + ((u >> 16) & 1)) & 0xffff0000).view(np.float32)


prefix = "layers.1.engram."
base = Path(sys.argv[1])
gold = json.loads((base / "engram_hash_golden.json").read_text())
ids = np.array(gold["hashes_masked"], dtype=np.int32)
m = len(ids)
mask = np.ones(m, dtype=np.uint8)
mask[slice(*gold["mask_false_range"])] = 0
path = base / "model-00047-of-00048.safetensors"
with path.open("rb") as f:
    size, = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(size))


def read(name):
    t = header[prefix + name]
    dtype = "<u2" if t["dtype"] == "BF16" else "u1"
    return np.memmap(path, dtype, "r", offset=8+size+t["data_offsets"][0], shape=tuple(t["shape"]))


def weight(name):
    return (read(name).astype(np.uint32) << 16).view(np.float32)


v = np.arange(256)
e4 = ((-1.)**(v >> 7) * np.ldexp((v & 7)/8 + ((v & 127) >= 8),
                                  np.maximum((v >> 3) & 15, 1)-7)).astype(np.float32)


def e4_round(x):
    hi = np.searchsorted(e4[:127], abs(x)).clip(1, 126)
    lo = hi-1
    delta = abs(x) - (e4[lo]+e4[hi])/2
    idx = np.where((delta > 0) | ((delta == 0) & (hi % 2 == 0)), hi, lo)
    return np.copysign(e4[idx], x)


x = e4[read("embed.weight")[ids[:, 0]]].reshape(m, -1, 32)
x = bf(np.ldexp(x, read("embed.scale")[ids[:, 0]].reshape(m, -1, 1).astype(int)-127))
step = 2 ** np.ceil(np.log2(np.maximum(abs(x).max(-1, keepdims=True), 1e-4)/448))
x = e4_round(x/step)*step
w = read("wkv.weight")
scale = read("wkv.scale").astype(int)-127
kv = np.empty((m, 25600), np.float32)
for i in range(0, len(w), 512):
    part = np.ldexp(e4[w[i:i+512]].reshape(16, 32, 192, 32),
                    scale[i//32:i//32+16, None, :, None])
    kv[:, i:i+512] = bf(x.reshape(m, -1) @ part.reshape(512, -1).T)
key, value = kv[:, :20480].reshape(m, 4, 5120), kv[:, 20480:]
h = bf(np.random.default_rng(41).standard_normal(key.shape, dtype=np.float32))
rstd = lambda a: 1 / np.sqrt((a*a).mean(-1)+1e-20)
dot = (h * (weight("q_weight") * weight("k_weight")) * key).sum(-1)
dot *= (rstd(h) * rstd(key)) * (5120 ** -0.5)
gate = 1 / (1 + np.exp(-np.copysign(np.sqrt(np.maximum(abs(dot), 1e-6)), dot)))
gate[mask == 0] = 0
result = bf(h + gate[..., None] * value[:, None, :])
with open(sys.argv[2], "wb") as f:
    for a in (np.array(gold["token_ids"], np.int32), mask,
              np.array(gold["hashes_plain"], np.int32), ids, h, result):
        a.tofile(f)


def rotary(x, positions, yarn=True):
    base = 160000 if yarn else 10000
    i = np.arange(32, dtype=np.float32)
    freq = 1 / np.power(np.float32(base), i/32)
    if yarn:
        corr = lambda r: 32 * np.log(65536 / (2 * np.pi * r)) / np.log(base)
        lo, hi = int(np.floor(corr(32))), int(np.ceil(corr(1)))
        smooth = 1 - np.clip((i-lo)/(hi-lo), 0, 1)
        freq = freq/16 * (1-smooth) + freq*smooth
    angle = np.outer(np.float32(positions), freq)
    v = x.copy().reshape(len(positions), -1, x.shape[-1])
    z = v[..., -64:].copy().view(np.complex64)
    v[..., -64:] = bf((z * np.exp(1j * angle[:, None, :])).view(np.float32))
    return v.reshape(x.shape)


def fp4(x, compressed=False):
    y = x.reshape(-1, 16 if compressed else 32)
    peak = abs(y).max(1, keepdims=True)
    if compressed:
        scale = e4_round(np.maximum(peak, 6/512)/6)
    else:
        scale = 2 ** np.ceil(np.log2(np.maximum(peak, 6*2.**-126)/6))
    a = abs(y)/scale
    code = sum(op(a, mid).astype(int) for mid, op in zip(
        [.25, .75, 1.25, 1.75, 2.5, 3.5, 5], [np.greater, np.greater_equal]*4))
    return (np.copysign(np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)[code], y)*scale).reshape(x.shape)


def norm(x, name):
    return bf(x * (1 / np.sqrt((x*x).mean(-1, keepdims=True)+1e-20)) * weight(name))


# Keep the inputs periodic so the entire long-context projection has an
# independent FP32 oracle without materializing a dense L by L score matrix.
rng = np.random.default_rng(128)
hidden = rng.integers(-8, 9, size=(256, 5120)).astype(np.float32)/8
qr = rng.integers(-8, 9, size=(256, 1280)).astype(np.float32)/8
with open(sys.argv[2], "ab") as out:
    hidden.tofile(out)
    qr.tofile(out)
    for length in (64, 1536, 20480, 70000):
        v = hidden.reshape(-1, 512)[[(length-1) % 2560]]
        v = bf(v / np.sqrt((v*v).mean(-1, keepdims=True)+1e-20))
        v = rotary(v, [length-1], length != 64).reshape(-1, 32)
        step = 2 ** np.ceil(np.log2(np.maximum(abs(v).max(1, keepdims=True), 1e-4)/448))
        (e4_round(v/step)*step).tofile(out)
    for layer, shard, ratio in [(2, 5, 2), (20, 23, 1)]:
        path = Path(sys.argv[3]) / f"official-model-{shard:05}-of-00048.safetensors"
        with path.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        prefix = f"layers.{layer}.attn."
        latent = hidden @ weight("compressor.wkv.weight").T
        if ratio == 2:
            score = (hidden @ weight("compressor.wgate.weight").T).reshape(-1, 2, 512)
            prob = np.exp(score - score.max(1, keepdims=True))
            latent = (latent.reshape(-1, 2, 512) * (prob/prob.sum(1, keepdims=True))).sum(1)
        latent = norm(bf(latent), "compressor.norm.weight")
        latent.tofile(out)
        key = norm(bf(latent @ weight("indexer.wk.weight").T), "indexer.k_norm.weight")
        w = read("indexer.wq_b.weight")
        scale = read("indexer.wq_b.scale").astype(int)-127
        mat = np.ldexp(e4[w].reshape(128, 32, 40, 32), scale[:, None, :, None])
        query = bf(qr @ mat.reshape(4096, 1280).T).reshape(256, 32, 128)
        bf(hidden @ weight("indexer.weights_proj.weight").T / 64).tofile(out)
        for length in (1536, 20480, 70000):
            p = length-1
            j = (length//ratio-1) % len(key)
            k = fp4(rotary(key[[j]], [length-ratio]))
            kv = fp4(rotary(latent[[j]], [length-ratio]), compressed=True)
            kv.tofile(out)
            q = fp4(rotary(query[[p % 256]], [p]))[0]
            k[-1].tofile(out)
            q.tofile(out)
