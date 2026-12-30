"""Create sparse host-only safetensors with the production MTP schema."""
import json
import math
import random
from pathlib import Path
import struct
import sys

root = Path(sys.argv[1])
root.mkdir(exist_ok=True)
text = dict(num_hidden_layers=40, n_routed_experts=384, hidden_size=5120,
            num_attention_heads=64, moe_intermediate_size=2304, vocab_size=129280,
            dspark_target_layer_ids=[37, 38, 39], dspark_block_size=5,
            dspark_noise_token_id=128799, dspark_markov_rank=256,
            dspark_n_routed_experts=128, dspark_num_experts_per_tok=3,
            num_nextn_predict_layers=3, engram_layer_ids=[1, 14],
            compress_ratios=[0]*2 + [2]*18 + [1]*20,
            rope_theta=10000, compress_rope_theta=160000, swiglu_limit=10,
            rms_norm_eps=1e-20, candidate_source_layer_id=20, candidate_block_size=8,
            candidate_topk_blocks=2048, routed_scaling_factor=1.5, index_topk=512,
            sliding_window=128, hc_sinkhorn_iters=20, hc_eps=1e-6,
            rope_scaling=dict(rope_type="yarn", factor=16, beta_fast=32, beta_slow=1,
                              original_max_position_embeddings=65536))
(root / "config.json").write_text(json.dumps(dict(text_config=text,
    quantization_config=dict(source_expert_layers=list(range(40))))))
index = {}
for layer in range(3):
    name = f"layer{layer}.safetensors"
    header = {}
    size = 0

    def add(key, shape, dtype="BF16"):
        global size
        end = size + math.prod(shape) * {"BF16": 2, "F32": 4}.get(dtype, 1)
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[size, end])
        size = end
        index[key] = name

    def proj(key, n, k, fp4=False):
        add(key+".weight", [n, k//2 if fp4 else k], "I8" if fp4 else "F8_E4M3")
        add(key+".scale", [n if fp4 else n//32, k//32], "F8_E8M0")

    p = f"mtp.{layer}."
    if layer == 0:
        # Populate one full-size expert so the INT8 accuracy oracle exercises
        # the mapped loader, both projection orientations and the clamp.
        for projection in ("w1", "w3", "w2"):
            n, k = (5120, 2304) if projection == "w2" else (2304, 5120)
            proj("layers.9.ffn.experts.0." + projection, n, k, True)
        add("embed.weight", [129280, 5120])
        proj(p+"main_proj", 5120, 15360)
        add(p+"main_norm.weight", [5120])
    for sub in ["attn", "ffn"]:
        add(p+"hc_"+sub+"_base", [24], "F32")
        add(p+"hc_"+sub+"_scale", [3], "F32")
        add(p+"hc_"+sub+"_fn", [24, 20480], "F32")
        add(p+sub+"_norm.weight", [5120])
    for key, n, k in [("wq_a",1280,5120), ("wq_b",32768,1280), ("wkv",512,5120),
                      ("wo_a",8192,4096), ("wo_b",5120,8192)]:
        proj(p+"attn."+key,n,k)
    add(p+"attn.q_norm.weight", [1280])
    add(p+"attn.kv_norm.weight", [512])
    add(p+"attn.attn_sink", [64], "F32")
    add(p+"ffn.gate.weight", [128,5120])
    for key in ["bias", "bias_vl"]:
        add(p+"ffn.gate."+key, [128], "F32")
    for i in range(129):
        f = p+"ffn."+("shared_experts." if i == 128 else f"experts.{i}.")
        proj(f+"w1",2304,5120,i<128)
        proj(f+"w2",5120,2304,i<128)
        proj(f+"w3",2304,5120,i<128)
    if layer == 2:
        add(p+"norm.weight", [5120])
        for key in ["embed","head"]:
            add(p+"markov_head."+key+".weight", [129280,256])
        add(p+"confidence_head.proj.weight", [1,5376])
    with (root/name).open("wb") as shard:
        data = json.dumps(header).encode()
        data += b" " * (-len(data) % 8)
        shard.write(struct.pack("<Q",len(data))+data)
        base = shard.tell()
        shard.truncate(base + size)
        if layer == 0:
            rng = random.Random(42)
            for key, tensor in header.items():
                if not key.startswith("layers.9."):
                    continue
                start, end = tensor["data_offsets"]
                shard.seek(base + start)
                count = end - start
                shard.write(rng.randbytes(count) if key.endswith(".weight") else bytes([121]) * count)
        if layer == 2:
            shard.seek(-2,2)
            shard.write(b"\x80\x3f")
(root/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))

# Small decoders with real target dimensions and a shared target head.
for name, layers in (("en", 3), ("ko", 3), ("batch", 1)):
    folder = root / name
    folder.mkdir(exist_ok=True)
    (folder/"config.json").write_text(json.dumps(dict(
        num_layers=layers, hidden_size=5120, draft_hidden_size=16,
        vocab_size=129280, shares_target_lm_head=True)))
    header = {}
    size = 0
    add("fc.weight", [16, 3 * 5120])
    add("output_proj.weight", [5120, 16])
    add("norm.weight", [16])
    for i in range(layers):
        for key in ("input_layernorm", "post_attention_layernorm"):
            add(f"layers.{i}.{key}.weight", [16])
        for key in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                    "mlp.gate", "mlp.up", "mlp.down"):
            add(f"layers.{i}.{key}_proj.weight", [16, 16])
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    (folder/"model.safetensors").write_bytes(struct.pack("<Q", len(data)) + data + bytes(size))
