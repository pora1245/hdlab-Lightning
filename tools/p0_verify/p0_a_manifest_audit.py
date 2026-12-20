#!/usr/bin/env python3
"""Audit complete primary FITQ and interim VX-P6 files. Emit integer-byte §4 ledgers."""
import argparse
from collections import defaultdict
from decimal import Decimal
from io import BytesIO
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p0_common import (GIB, MIB, REFS, KV_LAYER, KV_TOK, QWEN_TABLE, S_SLOT, integer,
                       loads, rejects, require, sha, show)
from p0_verify import fitq, vx_inventory as vx
from p0_verify.host_budget import Sample, placement

SCHEMAS = {
    "qwen4_exp": ("qwen4_exp-tf517.json", 48, .107, 13 * (2048 + 256 + 64), False),
    "glm5_next": ("glm5_next-tf517.json", 45, .27, 12 * (512*2 + 128*2//4), True),
    "deepseek_v41": ("deepseek_v41.json", 40, 0, 4 * (512+128), True),
}


def gib(value):
    return int((Decimal(str(value)) * GIB).to_integral_value(rounding="ROUND_CEILING"))


def schemas():
    result = {}
    for name, (file, layers, state, kv, replicated) in SCHEMAS.items():
        raw = (REFS / "fitq10" / file).read_bytes()
        doc = loads(raw)
        m = doc["memory"]
        require(doc["format"] == "fitq-model/1" and doc["name"] == name and
                m["state_gib_per_seq"] == state and m["kv_bytes_per_token_check"]["bytes"] == kv
                and m["kv_replicated"] is replicated, "schema mismatch " + name)
        require(doc["architecture"]["moe"] and doc["architecture"]["routers"] and doc["tp_sharding"],
                "incomplete architecture")
        result[name] = dict(sha256=sha(raw), prefix=doc["prefix"], layers=layers, schema_kv_bytes=kv,
                            state_hint_gib=state, kv_replicated=replicated, roles=doc["roles"],
                            experts=doc["architecture"]["experts"], tp=doc["tp_sharding"])
    return result


def bind(audit, name):
    schema = schemas()[name]
    allowed = {(r["role"], r["kind"]) for r in schema["roles"]}
    if name == "qwen4_exp":
        allowed.add(("table", "int8row"))
    roles = audit["role_bytes"]
    require({"head", "embedding", "experts", "router", "norms", "attn"} <= roles.keys(),
            "incomplete trunk")
    names = audit["names"]
    require(isinstance(names, dict) and names, "missing expert name mapping")
    prefix = names.get("layers", schema["prefix"]+"layers.")
    module = names.get("experts", schema["experts"]["module"])
    expert = re.compile(re.escape(prefix) + r"(\d+)\." + re.escape(module) +
                        r"\.(\d+)\.(gate_up|gate|up|down|w1|w2|w3)(?:_proj)?(?:\.weight)?$")
    count = {"qwen4_exp":512, "glm5_next":288, "deepseek_v41":384}[name]
    projections = defaultdict(set)
    attention = defaultdict(set)
    start = 3 if name == "glm5_next" else 0
    layers = set()
    for key, record in audit["tensors"].items():
        role = record["role"]
        if record["kind"] == "signs":
            continue
        require((role, record["kind"]) in allowed, "role/kind mismatch " + key)
        if role == "experts":
            match = expert.fullmatch(key)
            require(match, "unresolved expert " + key)
            layer, idx, projection = match.groups()
            require(int(layer) == record["layer"] and start <= int(layer) < schema["layers"]
                    and int(idx) < count, "expert index")
            projected = projections[int(layer), int(idx)]
            require(projection not in projected, "duplicate projection")
            projected.add(projection)
        if role == "router" and key.endswith(schema["experts"]["router"] + ".weight"):
            layers.add(record["layer"])
        if role in ("attn", "linear_attn"):
            attention[role].add(record["layer"])
        if role in ("head", "embedding"):
            require(record["shape"][0] == {"qwen4_exp":248320, "glm5_next":154880,
                                           "deepseek_v41":129280}[name], "vocabulary width")
        if role == "table" and name == "qwen4_exp":
            require(record["kind"] == "int8row" and record["shape"][1] == 160, "PLE recipe")
    require(layers == set(range(start, schema["layers"])), "missing layer routers")
    require(len(projections) == len(layers)*count and all(
        parts in ({"gate_up", "down"}, {"gate", "up", "down"}, {"w1", "w2", "w3"})
        for parts in projections.values()), "incomplete routed projections")
    require(len(attention["attn"]) == {"qwen4_exp":12, "glm5_next":11, "deepseek_v41":40}[name]
            and not attention["attn"] & attention["linear_attn"]
            and attention["attn"] | attention["linear_attn"] == set(range(schema["layers"])),
            "attention layer coverage")
    if name == "qwen4_exp":
        require(roles["table"] == QWEN_TABLE, "PLE size")
    return dict(model=name, schema_sha256=schema["sha256"], table_bytes=roles["table"],
                routed_experts=len(projections))


def rank_limit(config, rank):
    """ArenaConfigC and RankCapsC field names. One verification shadow per simultaneous verifier."""
    c = integer(config["n_active"], 1)
    slots = c + integer(config["n_pm"]) + integer(config["n_transit"], 1)
    shadows = min(c, integer(config["n_verify_cap"]))
    state = integer((slots + shadows) * integer(rank["S_slot"], 1))
    fixed = integer(state + sum(integer(rank[k]) for k in ("W", "F", "C", "T", "G")))
    residual = integer(rank["usable_bytes"]) - fixed
    draft = integer(config["draft_kv_bytes"])
    page = integer(rank["page_bytes"], 1)
    require(page >= 64 * integer(rank["kv_bytes_per_token"], 1), "page too short")
    pages = (residual - draft) // page if residual >= draft else None
    return dict(S=state, N_tot=slots, N_verify=shadows, P_max=residual, page_limit=pages,
                gross_tokens=None if pages is None else (residual-draft)//rank["kv_bytes_per_token"])


def caps_ledger(data):
    """Check measured per-rank caps with shared page count and independent pool accounting."""
    cfg = data["config"]
    ranks = data["ranks"]
    require(len(ranks) in (1, 2, 4), "rank count")
    charged = []
    for i, r in enumerate(ranks):
        require(r["rank"] == i and r["page_tokens"] == 64, "rank order or page size")
        require(len(ranks) > 1 or r["C"] == 0, "collective workspace on TP1")
        for prefix, stride in (("page", "page_bytes"), ("state", "S_slot")):
            align = integer(r[prefix+"_align"], 1)
            require(not (align & (align-1)) and r[stride] % align == 0, "unaligned allocation")
        limit = rank_limit(cfg, r)
        require(limit["page_limit"] is not None and limit["S"] == r["S"], "infeasible rank or missing state")
        pages = integer(r["page_count"], 1, limit["page_limit"])
        pool = integer(pages*r["page_bytes"] + cfg["draft_kv_bytes"])
        require(pool == r["P"] and integer(cfg["pages"], 1) == pages, "KV charge")
        require(max(integer(r["init_peak_bytes"]), integer(r["serve_peak_bytes"])) + r["G"]
                <= r["usable_bytes"], "peak over capacity")
        charged.append(dict(r, **limit, residual=limit["P_max"]-pool))
    return dict(ranks=charged, group_pages=min(r["page_limit"] for r in charged))


def ledger():
    models = schemas()
    for model in models.values():
        del model["roles"]
    profiles = []
    for base in ("65.50", "66.0"):
        for profile, extra in (("P1", "0"), ("P2", "1.760"), ("P3", "2.210"), ("P3b", "2.5962")):
            for c in (1, 8, 16, 24, 32):
                for cap in ([0] if profile == "P1" else [4, c] if c > 4 else [c]):
                    kv = KV_TOK + (KV_LAYER if cap else 0)
                    w = gib(Decimal(base) + Decimal(extra))
                    cfg = dict(n_active=c, n_pm=1, n_transit=1, n_verify_cap=cap, draft_kv_bytes=0)
                    # Only a combined allowance is known for O and companion state.
                    estimate = dict(S_slot=S_SLOT, W=w, F=0, C=0, T=0, G=gib("1.4"),
                                    kv_bytes_per_token=kv, page_bytes=64*kv, usable_bytes=80*GIB)
                    profiles.append(dict(profile=profile, base_gib=base, c=c, W=w, KV_tok=kv,
                                         **rank_limit(cfg, estimate)))
    models["qwen4_exp"].update(S_slot=S_SLOT, KV_tok=KV_TOK, joint_KV_tok=KV_TOK+KV_LAYER,
                               host_table_bytes=QWEN_TABLE, gross_profiles=profiles)
    plan = loads((REFS / "fitq10/dryrun-160.json").read_bytes())["auto_width_map"]["serving_vram"]
    vis = plan["replicated_weights_per_card_gib"] + plan["sharded_weights_per_card_gib"]
    text = vis - plan["vision_vram_gib"]
    require(plan["cards"] == 2 and plan["state_replicated"] and plan["kv_replicated"] and
            vis == plan["weights_per_card_gib"] and round(text, 3) == 72.974 and
            round(plan["total_per_card_gib"], 5) == 82.51011, "TP2 replication")
    kda = 34 * 32 * 128 * (128 * 4 + 3 * 3 * 2)
    models["glm5_next"].update(host_table_bytes=0, MLA_source_bytes=512+8, KDA_bytes=kda,
        dryrun_per_rank_gib=plan["total_per_card_gib"], gross_profiles=[
            dict(c=c, W=gib(w), S_slot=slot, P_max=80*GIB-gib(w)-(c+2)*slot-gib("1.5"))
            for w in (66.92, 72, text, vis) for slot in (int(70.5*MIB), gib(".27")) for c in (8, 12, 16)])
    models["deepseek_v41"].update(MLA_source_bytes=448+8+2*64, S_slot=None, P_max=None,
        host_table_gib=189.1265, hybrid_gib=97.276+16+.293, tp4_requires_measured_caps=True)
    sample = Sample(304*GIB, 158*GIB, 314*GIB, 10*GIB, 8*GIB)
    manifest = loads((REFS / "vx_p6_manifest.json").read_bytes())
    require(manifest["core_bytes"] == sum(vx.CORE.values()) == 72660712960 and
            sum(vx.DRAFT.values()) == 1889257472 and manifest["shards"][4]["bytes"] == vx.PLE + 192,
            "interim ledger mismatch")
    return dict(models=models, scope="planning only, gross 80 GiB before reservations",
                qwen_tmpfs=placement(sample, QWEN_TABLE, "tmpfs").budget(),
                interim_vx_p6=dict(core_bytes=manifest["core_bytes"], host_bytes=vx.PLE,
                                   vxd_data_bytes=sum(vx.DRAFT.values()), binding=vx.BINDING))


def self_test():
    image = fitq.fixture()
    good = fitq.verify(BytesIO(image))
    require(len(good["kind_bytes"]) == 6 and len(good["tensors"]) == 12, "fixture coverage")
    fitq.verify(BytesIO(image), good["weights_sha256"])
    rejects(fitq.verify, BytesIO(image), "0"*64)
    for bad in (image[:-1], image+b"x", image[:-1]+b"x", image.replace(b'"FITQ"', b'"FITT"'),
                image[:7]+b"x"+image[8:]):
        rejects(fitq.verify, BytesIO(bad))
    for mutate in (lambda r, m: m.update(partial={}), lambda r, m: m.update(stats={}),
                   lambda r, m: r["table"].update(kind="int6row"),
                   lambda r, m: r["matrix.t3"].update(kS=8),
                   lambda r, m: r["rows"]["parts"]["streams"].__setitem__(0, 0),
                   lambda r, m: r["input"].update(block=8)):
        rejects(fitq.verify, BytesIO(fitq.fixture(mutate)))
    gguf = struct.pack("<4sIQQQ1sIQIQ", b"GGUF", 3, 1, 0, 1, b"x", 1, 128, 62, 0)
    gguf = gguf.ljust(64, b"\0") + bytes(66)
    require(vx.parse(BytesIO(gguf))["payload_bytes"] == 66, "GGUF T4")
    rejects(vx.parse, BytesIO(gguf), True)
    rejects(vx.parse, BytesIO(gguf[:-1]))
    models = ledger()["models"]
    q = models["qwen4_exp"]
    require(S_SLOT == 112.59375*MIB and KV_TOK == 14208 and KV_TOK+KV_LAYER == 15392
            and QWEN_TABLE == 51840248832, "Qwen layout")
    for p, c, cap, expected in (("P1", 24, 0, 10.24117431640625), ("P2", 32, 32, 4.08298095703125)):
        row = next(x for x in q["gross_profiles"] if x["profile"] == p and x["c"] == c and x["N_verify"] == cap)
        require(abs(row["P_max"]-expected*GIB) < 2, "gross page residual")
    glm = models["glm5_next"]
    require(glm["KDA_bytes"] == 70.390625*MIB and glm["gross_profiles"][-1]["P_max"] < 0,
            "KDA split or overcommit")
    return dict(p0_a="PASS", synthetic_kinds=6, codes=7, real_schemas=list(models), S_slot=S_SLOT,
                KV_tok=KV_TOK, host_table_bytes=QWEN_TABLE, real_checkpoint_verified=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--ledger", action="store_true")
    p.add_argument("--fitq", type=Path)
    p.add_argument("--weights-sha256", help="trusted target weights digest")
    p.add_argument("--model", choices=SCHEMAS, help="also enforce trunk role and layer coverage")
    p.add_argument("--vx-dir", "--model-dir", type=Path, help="five VX-P6 GGUF shards plus mtp.vxd")
    p.add_argument("--gguf", type=Path)
    p.add_argument("--vxd", type=Path)
    p.add_argument("--caps", type=Path, help="JSON {config,ranks} with ABI byte fields")
    args = p.parse_args()
    if args.self_test:
        show(self_test())
        return
    if (args.model or args.weights_sha256) and not args.fitq:
        p.error("binding requires --fitq")
    result = {}
    if args.fitq:
        with args.fitq.open("rb") as f:
            result["primary"] = fitq.verify(f, args.weights_sha256)
        if args.model:
            result["binding"] = bind(result["primary"], args.model)
    if args.vx_dir:
        result["interim"] = vx.audit_vx(args.vx_dir, loads((REFS / "vx_p6_manifest.json").read_bytes()))
    for name in ("gguf", "vxd"):
        if path := getattr(args, name):
            with path.open("rb") as f:
                result[name] = vx.parse(f, name == "vxd")
    if args.caps:
        result.update(caps_ledger(loads(args.caps.read_bytes())))
    if args.ledger or not result:
        result["ledger"] = ledger()
    show(result)


if __name__ == "__main__":
    main()
