"""Offline negative controls spanning artifact, adapter, and promotion boundaries."""
from copy import deepcopy
from io import BytesIO
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from p0_common import GIB, KV_TOK, LIMITS, S_SLOT
from p0_verify import fitq, vx_inventory as vx
from p0_verify.p0_a_manifest_audit import caps_ledger, rank_limit
from p0_verify.p0_c_numerical_ref import audit, compare
from p0_bench import phase_c_ab_runner as ab
from p0_bench.phase_c_evidence import eligibility, evidence, prefill, attribution
from p0_bench.p0e_amperexceed_c1 import parse_sse, shutdown


def vxd_header():
    """Real byte and block counts in a sparse file. No model data."""
    def string(s):
        return struct.pack("<Q", len(s))+s.encode()
    header = struct.pack("<4sIQQ", b"GGUF", 3, 34, 6)
    header += string("general.alignment")+struct.pack("<II", 4, 256)
    for k, v in vx.BINDING.items():
        header += string("vx.drafter."+k)
        header += struct.pack("<I", 8)+string(v) if isinstance(v, str) else struct.pack("<II", 4, v)
    offset = 0
    for kind, count in ((20, 3), (12, 1), (8, 11), (30, 10), (0, 9)):
        width, block = vx.BLOCKS[kind]
        unit = math.lcm(block, 256)
        for i in range(count):
            size = unit if i else vx.DRAFT[kind] - (count-1)*unit
            header += string(f"tensor-{kind}-{i}".ljust(24, "_"))
            header += struct.pack("<IQIQ", 1, size//block*width, kind, offset)
            offset += size
    return header


class Inventory(unittest.TestCase):
    def test_vxd(self):
        with tempfile.TemporaryFile(dir="/tmp") as f:
            data = vxd_header()
            self.assertEqual((len(data)+255)//256, 9)
            f.write(data)
            f.truncate(1889259776)
            f.seek(0)
            self.assertEqual(vx.parse(f, True)["payload_bytes"], 1889257472)
            f.seek(0)
            f.write(data.replace(vx.BINDING["tok_tag"].encode(), b"0"*16))
            f.seek(0)
            self.assertRaises(ValueError, vx.parse, f, True)

    def test_fitq_bounds(self):
        fixture = fitq.fixture()
        base = 16 + struct.unpack_from("<Q", fixture, 8)[0]
        report = fitq.verify(BytesIO(fixture))
        for key, part, offset in (("exact", "data", 4), ("input", "bits", 3),
                                  ("rows", "streams", 88), ("head", "s_row", 1)):
            pos = base + report["tensors"][key]["parts"][part][0] + offset
            bad = bytearray(fixture)
            bad[pos] = 1 if not bad[pos] else 0
            self.assertRaises(ValueError, fitq.verify, BytesIO(bad))

    def test_separate_draft_floor(self):
        cfg = dict(n_active=2, n_pm=1, n_transit=1, n_verify_cap=4, draft_kv_bytes=GIB)
        rank = dict(S_slot=S_SLOT, W=0, F=0, C=0, T=0, G=0, page_bytes=64*KV_TOK,
                    kv_bytes_per_token=KV_TOK, usable_bytes=GIB+6*S_SLOT-1)
        self.assertIsNone(rank_limit(cfg, rank)["page_limit"])
        rank["usable_bytes"] += 2*64*KV_TOK
        self.assertEqual(rank_limit(cfg, rank)["page_limit"], 1)
        self.assertRaises(ValueError, rank_limit, cfg, dict(rank, S_slot=2**63))
        cfg["pages"] = 1
        rank.update(rank=0, page_tokens=64, page_count=1, P=GIB+64*KV_TOK, S=6*S_SLOT,
                    state_align=64, page_align=64, init_peak_bytes=GIB, serve_peak_bytes=GIB)
        ranks = [dict(rank, usable_bytes=3*GIB), dict(rank, rank=1)]
        self.assertEqual(caps_ledger(dict(config=cfg, ranks=ranks))["group_pages"], 1)
        ranks[1]["init_peak_bytes"] = 4*GIB
        self.assertRaises(ValueError, caps_ledger, dict(config=cfg, ranks=ranks))

    def test_locked_tolerances(self):
        ref = [[1, 0]]*100
        limits = dict(max_abs=1, mean_kl=1, top1=.90)
        actual = ref[:95]+[[0,1]]*5
        self.assertEqual(compare(ref, actual, "glm", limits)["top1"], .95)
        self.assertRaises(ValueError, compare, ref, actual, "qwen", limits)
        self.assertRaises(ValueError, compare, ref, actual, "glm", dict(limits, mean_kl=0))
        checks = {k: [1,2] for k in LIMITS["exact"]}
        locked = dict(id="case", exact=checks, tensors={"shape":dict(logits=ref, model="glm", limits=limits)})
        result = dict(id="case", exact=deepcopy(checks), tensors={"shape":actual})
        audit(locked, result)
        result["exact"]["rollback_diff_bytes"].append(0)
        self.assertRaises(ValueError, audit, locked, result)


class Benchmark(unittest.TestCase):
    def setUp(self):
        self.plan = ab.fixture_plan("0"*64)
        self.control = self.plan["control"]
        self.work = self.plan["workloads"][0]
        self.payload = dict(workload=self.work, conditions=self.plan["conditions"], config=self.control,
                            binary_sha256=self.plan["binary_sha256"][0], arm="ctl",
                            variable="fitq_tile", temperature="cold", warmup=2)
        self.receipt = ab.mock(self.payload)

    def test_shutdown_on_error(self):
        events = []
        def fail(op):
            events.append(op)
            if op == "abort":
                raise ValueError("abort failed")
        self.assertRaises(ValueError, shutdown, fail, lambda: events.append("clients"), lambda: events.append("stop"))
        self.assertEqual(events, ["abort", "drain", "clients", "stop"])
        self.assertRaises(ValueError, parse_sse, [b'data: {"choices":[{"text":"partial"}]}'])

    def test_bad_trace(self):
        rows = self.receipt["prefill"]
        n = rows[1]["rows"]
        for change in (dict(start_token=1), dict(restored_tokens=1), dict(event_status="pending"),
                       dict(graph_mode="replay"), dict(dropped_stages=1)):
            self.assertRaises(ValueError, prefill, [rows[0], dict(rows[1], **change)], n, False)
        r = self.receipt["rounds"][0]
        self.assertRaises(ValueError, attribution, [r, r])
        self.assertRaises(ValueError, attribution, [dict(r, device_ns=5)])

    def test_slowest_rank(self):
        self.payload["conditions"]["ranks"] = 2
        r = ab.mock(self.payload)
        r["ranks"].append(dict(ttft_ms=[12], itl_ms=[3]*10))
        output = ab.summarize(self.payload, r, lambda s: list(s.encode()))
        self.assertEqual((output["ttft_p99"], output["itl_p99"]), (12, 3))

    def test_capabilities(self):
        jobs = self.plan["workloads"]
        for key, value in (("vision", "bf16"), ("draft", "mtp.fitq"), ("graphs", [8,32])):
            eligibility(key, self.control, dict(self.control, **{key:value}), jobs, [value])
            self.assertRaises(KeyError, evidence, key, dict(self.control, **{key:value}),
                              self.work, self.receipt, True)
        self.assertRaises(ValueError, eligibility, "graphs", self.control,
                          dict(self.control, graphs=[1,8,32]), jobs, [[1,8,32]])
        draft = dict(self.control, draft="mtp.fitq", draft_vocab=248320)
        eligibility("draft_vocab", draft, dict(draft, draft_vocab=65536), jobs[:2], [65536])
        self.assertRaises(ValueError, eligibility, "draft_vocab", draft, dict(draft, draft_vocab=65536),
                          jobs, [65536])
        self.assertRaises(ValueError, eligibility, "draft", self.control, dict(self.control, draft="on"), jobs, ["on"])

    def test_promotion(self):
        base = dict(throughput=10, ttft_p99=10, itl_p99=10, errors=0, rejections=0,
                    output_sha256=["same"], resident_bytes=48*GIB)
        for change in (dict(errors=1), dict(rejections=1), dict(output_sha256=["different"])):
            self.assertFalse(ab.bracket("draft", [base,dict(base, **change),base])["safe"])
        self.assertFalse(ab.bracket("table_mode", [base]*3)["safe"])
        self.assertTrue(ab.bracket("table_mode", [base,dict(base, resident_bytes=17*GIB),base])["safe"])
        self.assertFalse(ab.bracket("dma", [base,dict(base, itl_p99=12.1),base])["safe"])
        ratios = dict(throughput=1.1, ttft_p99=1., itl_p99=1.)
        self.assertEqual(ab.decision("graphs", "itl_p99", ratios, True, False), "retain baseline")
        self.assertEqual(ab.decision("graphs", "itl_p99", dict(ratios,itl_p99=.9), True, False), "candidate")


if __name__ == "__main__":
    unittest.main()
