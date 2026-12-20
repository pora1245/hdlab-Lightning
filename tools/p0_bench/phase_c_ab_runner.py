#!/usr/bin/env python3
"""Single-variable Phase C campaigns. JSON stdin/stdout adapter, append-only JSONL evidence."""
import argparse
from io import BytesIO
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p0_common import (LIMITS, ROOT, canonical, integer, loads, number, percentiles, rejects,
                       require, sha, show)
from p0_bench.bench_common import invoke, sanity, tokenizer, verified_ids
from p0_bench.phase_c_evidence import (C, CONCURRENCY, DRAFT, KERNELS, attribution, eligibility,
                                       evidence, prefill)
from p0_verify import fitq
from p0_verify.p0_a_manifest_audit import bind

METRICS = ("throughput", "ttft_p99", "itl_p99")
ORDER = ("ctl", "NEW", "ctl")


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "missing SHA-256")
    return value


def ceiling(hardware, inventory):
    """Optimistic minimum traffic. Each active tensor is fetched once per decode round.
    Active routed expert row counts must come from the frozen trace, not total model size.
    """
    require(hardware["gpu"] == "CMP 170HX", "wrong hardware calibration")
    d2d = number(hardware["d2d_GB_s"])
    gemm = number(hardware["gemm_TFLOPS"])
    require(d2d and gemm, "need measured D2D and GEMM")
    digest(hardware["calibration_sha256"])
    tensors = inventory["tensors"]
    points = []
    for c in CONCURRENCY:
        traffic = flops = 0
        accesses = hardware["active_rows"][str(c)]
        for name, rows in accesses.items():
            record = tensors[name]
            integer(rows, 1, c)
            require(record["role"] != "table", "host table in device ceiling")
            traffic += record["bytes"]
            if len(record["shape"]) == 2 and record["kind"] not in ("packedrow", "int8row"):
                n, k = record["shape"]
                flops += 2*n*k*rows
        require(traffic and flops, "empty hardware workload")
        memory_s, compute_s = traffic/(d2d*1e9), flops/(gemm*1e12)
        points.append(dict(c=c, tensor_bytes=traffic, gemm_flops=flops, memory_ms=memory_s*1e3,
                           compute_ms=compute_s*1e3, tokens_s_ceiling=c/max(memory_s, compute_s),
                           limiting="memory" if memory_s >= compute_s else "compute"))
    return points


def summarize(payload, r, encode):
    require(r["request_sha256"] == sha(canonical(payload)), "unmatched trial receipt")
    config, work = payload["config"], payload["workload"]
    require(config == r["executed_config"] and r["binary_sha256"] == payload["binary_sha256"],
            "unexpected executable or flags")
    require(r["conditions"] == payload["conditions"] and r["warmup"] == payload["warmup"] and
            r["temperature"] == payload["temperature"], "unmatched frozen inputs or warmup")
    extra = evidence(payload["variable"], config, work, r, payload["arm"] == "NEW")
    cold = payload["temperature"] == "cold"
    n = len(encode(work["prompt"]))
    count = 0
    require(len(r["outputs"]) == work["c"], "missing committed outputs")
    fingerprint = []
    for out in r["outputs"]:
        ids = verified_ids(encode, out["text"], out["ids"], out["completion_tokens"])
        require(len(ids) == work["output_tokens"], "completion length differs")
        sanity(out["text"], ids, work["needle"])
        fingerprint.append(sha(canonical(ids)))
        count += len(ids)
    require(len(r["ranks"]) == payload["conditions"]["ranks"], "rank coverage")
    metrics = {}
    for key, size in (("ttft_ms", work["c"]), ("itl_ms", count-work["c"])):
        series = [rank[key] for rank in r["ranks"]]
        require(all(len(samples) == size for samples in series), "unmatched rank samples")
        # Latencies are aligned by request and committed token, including the slowest rank.
        metrics[key] = percentiles(max(number(v) for v in sample) for sample in zip(*series, strict=True))
        require(metrics[key]["p99"] > 0, "zero latency")
    wall_ns = integer(r["wall_ns"], 1)
    return dict(throughput=count*1e9/wall_ns, committed_tokens=count, wall_ns=wall_ns,
                ttft_p99=metrics["ttft_ms"]["p99"], itl_p99=metrics["itl_ms"]["p99"],
                latency=metrics, errors=integer(r["errors"]), rejections=integer(r["rejections"]),
                output_sha256=fingerprint, max_admission=r["max_admission"],
                resident_bytes=r.get("resident_bytes"), rounds=attribution(r["rounds"]),
                cold_prefill=prefill(r["prefill"], n, config["draft"] != "off") if cold else [],
                **extra)


def gates(ratios):
    return (ratios["throughput"] >= C["throughput_ratio_min"] and
            ratios["ttft_p99"] <= C["ttft_p99_ratio_max"] and ratios["itl_p99"] <= C["itl_p99_ratio_max"])


def bracket(variable, runs):
    left, new, right = runs
    controls = (left, right)
    paired = [{m: new[m]/ctl[m] for m in METRICS} for ctl in controls]
    ratios = {m: statistics.median(p[m] for p in paired) for m in METRICS}
    safe = all(new[k] <= min(left[k], right[k]) for k in ("errors", "rejections"))
    if variable in DRAFT | {"graphs", "dma", "vision", "table_mode"}:
        safe &= left["output_sha256"] == new["output_sha256"] == right["output_sha256"]
    if variable == "table_mode":
        safe &= new["resident_bytes"] < min(ctl["resident_bytes"] for ctl in controls)
    if variable == "dma":
        safe &= all(p["itl_p99"] <= 1 + C["transfer_itl_p99_increase_pct_max"]/100 for p in paired)
    return dict(paired_ratios=paired, ratios=ratios, safe=safe,
                decision="pass" if safe and gates(ratios) else "retain baseline")


def median_ratios(trials):
    return {key: statistics.median(pair[key] for t in trials for pair in t["paired_ratios"])
            for key in METRICS}


def decision(variable, metric, ratios, safe, plateau):
    require(metric in METRICS + ("memory", "capability"), "unknown nominated metric")
    if variable in DRAFT:
        require(metric == "throughput", "draft speed requires throughput")
    if variable in KERNELS:
        require(metric in METRICS, "kernel requires a strict gain")
    if variable == "graphs":
        require(metric == "itl_p99", "graphs require lower net ITL")
    if metric == "memory":
        require(variable == "table_mode", "memory claim requires residency measurements")
    if metric == "capability":
        require(variable in ("vision", "dma"), "unqualified capability")
    strict = (metric not in METRICS or
              (ratios[metric] > 1 if metric == "throughput" else ratios[metric] < 1))
    passed = safe and gates(ratios) and strict and not (plateau and metric in METRICS)
    return "candidate" if passed else "retain baseline"


def experiment(plan, inventory, encode, execute, emit):
    variable = plan["variable"]
    ctl = plan["control"]
    variants = plan["variants"]
    conditions = plan["conditions"]
    require(conditions["weights_sha256"] == inventory["weights_sha256"], "wrong target")
    for key in ("weights_sha256", "tokenizer_sha256", "prompt_set_sha256", "phase_b_sha256",
                "tolerances_sha256"):
        digest(conditions[key])
    require(conditions["prompt_set_sha256"] == sha(canonical(plan["workloads"])) and
            conditions["tolerances_sha256"] == sha((ROOT/"tests/tolerances.toml").read_bytes()),
            "locked workload or threshold mismatch")
    require(conditions["topology"] and conditions["power_policy"] and conditions["window"]
            and conditions["hardware_id"], "missing frozen conditions")
    if variable == "transport":
        require(conditions["ranks"] == 2 and conditions["topology"] == "TP2", "physical TP2 only")
    elif variable != "dma":
        require(conditions["ranks"] == 1 and conditions["topology"] == "C1", "C1 baseline")
    integer(conditions["ranks"], 1, 4)
    if variable == "transport":
        require(len(set(conditions["physical_pair"])) == 2, "pin the link pair")
    require(variants and len(set(map(canonical, variants))) == len(variants), "duplicate variants")
    trials = integer(plan["trials"], 6)
    runs = integer(plan["runs"], 1)
    noise = number(plan["noise_fraction"])
    require(noise < 1, "invalid noise band")
    integer(plan["warmup"], 1)
    require(len(plan["binary_sha256"]) == len(variants)+1, "binary inventory")
    for value in plan["binary_sha256"]:
        digest(value)
    for v in variants:
        eligibility(variable, ctl, dict(ctl, **{variable:v}), plan["workloads"], variants)
    decision(variable, plan["metric"], dict.fromkeys(METRICS, 1.), True, False)
    roofs = ceiling(plan["hardware"], inventory)
    emit(dict(event="ceiling", points=roofs, plan_sha256=sha(canonical(plan))))
    summaries = []
    for index, variant in enumerate(variants, 1):
        new = dict(ctl, **{variable: variant})
        points = []
        for work in plan["workloads"]:
            prompt_length = len(encode(work["prompt"]))
            require(prompt_length >= 8192 and prompt_length+work["output_tokens"] <= work["context"],
                    "needle workload or guaranteed context too short")
            for temperature in ("cold", "warm"):
                tag = dict(workload=work["name"], temperature=temperature, variant=variant)
                consecutive = 0
                plateau = False
                all_trials = []
                admissions = []
                for run_id in range(runs):
                    series = []
                    for trial in range(trials):
                        values = []
                        for leg, arm in enumerate(ORDER):
                            payload = dict(arm=arm, leg=leg, trial=trial, run=run_id, variable=variable,
                                           temperature=temperature, warmup=plan["warmup"], workload=work,
                                           conditions=conditions, config=ctl if arm == "ctl" else new,
                                           binary_sha256=plan["binary_sha256"][0 if arm == "ctl" else index])
                            emit(dict(event="begin", **tag, run=run_id, trial=trial, leg=leg,
                                      request_sha256=sha(canonical(payload))))
                            receipt = execute(payload)
                            emit(dict(event="receipt", request=payload, raw=receipt))
                            value = summarize(payload, receipt, encode)
                            emit(dict(event="ledger", **tag, trial=trial, run=run_id, leg=leg, metrics=value))
                            values.append(value)
                        admissions.append([v["max_admission"] for v in values])
                        pair = bracket(variable, values)
                        series.append(pair)
                        emit(dict(event="trial", **tag, trial=trial, run=run_id, **pair))
                    ratios = median_ratios(series)
                    consecutive = consecutive+1 if all(abs(x-1) <= noise for x in ratios.values()) else 0
                    plateau |= consecutive >= 3
                    emit(dict(event="run", **tag, run=run_id, ratios=ratios, plateau=plateau))
                    all_trials.extend(series)
                ratios = median_ratios(all_trials)
                status = decision(variable, plan["metric"], ratios, all(t["safe"] for t in all_trials), plateau)
                point = dict(**tag, ratios=ratios, plateau=plateau, decision=status,
                             max_admission_ctl=min(min(a[0], a[2]) for a in admissions),
                             max_admission_new=min(a[1] for a in admissions))
                points.append(point)
                emit(dict(event="point", **point))
        summaries.append(dict(variant=variant, points=points,
                              candidate=all(p["decision"] == "candidate" for p in points)))
    if variable == "transport":
        # No preselection. A tradeoff between tail and throughput requires retaining the control.
        for item in summaries:
            for other in summaries:
                for a, b in zip(item["points"], other["points"], strict=True):
                    if (a["ratios"]["throughput"] < b["ratios"]["throughput"] or
                            a["ratios"]["itl_p99"] > b["ratios"]["itl_p99"] or
                            a["ratios"]["ttft_p99"] > b["ratios"]["ttft_p99"]):
                        item["candidate"] = False
    result = dict(event="comparison", variable=variable, variants=summaries,
                  decision="candidate" if any(s["candidate"] for s in summaries) else "retain baseline",
                  release_approved=False, maximum_concurrency_draft="off",
                  combined_candidate_requires_full_rerun=True)
    emit(result)
    return result


def fixture_plan(weights):
    prompt = "rainfall " * 1024 + "Needle = cedar. Repeat the needle."
    jobs = [dict(c=c, name=f"needle-{c}", seed=17, context=16384, output_tokens=11,
                 arrival_trace=[0]*c, prompt=prompt, needle="cedar") for c in CONCURRENCY]
    conditions = dict(topology="C1", power_policy="locked", window="complete", ranks=1,
                      hardware_id="mock", weights_sha256=weights, tokenizer_sha256=sha(b"mock"),
                      phase_b_sha256=sha(b"phase b"), prompt_set_sha256=sha(canonical(jobs)),
                      tolerances_sha256=sha((ROOT/"tests/tolerances.toml").read_bytes()))
    return dict(variable="fitq_tile", metric="throughput", workloads=jobs, conditions=conditions,
                control=dict(vision="off", draft="off", table_mode="ram", graphs=[], fitq_tile=16),
                variants=[32], trials=6, runs=3, noise_fraction=.005, warmup=2,
                binary_sha256=[sha(b"ctl"), sha(b"NEW")],
                hardware=dict(gpu="CMP 170HX", d2d_GB_s=1000, gemm_TFLOPS=100,
                              calibration_sha256=sha(b"synthetic calibration"),
                              active_rows={str(c): {"matrix.t4":c} for c in CONCURRENCY}))


def mock(payload):
    job = payload["workload"]
    output = "cedar found"
    text = dict(text=output, ids=list(output.encode()), completion_tokens=len(output))
    event = dict(begin_ns=0, end_ns=6, stage="forward")
    stage = dict(fresh=True, restored_tokens=0, graph_mode="eager", complete=True, dropped_stages=0,
                 rss_bytes=100, physical_peak_bytes=200)
    n = job["c"]
    return dict(request_sha256=sha(canonical(payload)), executed_config=payload["config"],
                conditions=payload["conditions"], binary_sha256=payload["binary_sha256"],
                warmup=payload["warmup"], temperature=payload["temperature"],
                wall_ns=90000000 if payload["arm"] == "NEW" else 100000000, errors=0, rejections=0,
                ranks=[dict(ttft_ms=[2]*n, itl_ms=[1]*(n*10))], outputs=[text]*n,
                active=n, max_admission=32, refills=2, pages=10, init_peak=100, serve_peak=120,
                guard=10, usable=140, context=job["context"], inventory_pass=True, phase_b_pass=True,
                main_vocab=248320, sampling="gpu_staged_topk", verify_attention="decode",
                shutdown=["abort", "drain", "stop"], exact=dict(LIMITS["exact"]), unresolved_p0=0,
                rounds=[dict(round=1, complete=True, wall_ns=14, device_ns=10, functional_ns=12,
                             host=[event], device=[event, dict(event, begin_ns=4, end_ns=9, stage="proposal")])],
                prefill=[dict(stage, stage="restore", sequence=0, event_status="not_launched"),
                         dict(stage, stage="target_chunk", sequence=1, start_token=0,
                              rows=len(job["prompt"]), event_status="complete", cuda_event_ns=50)],
                **{k:0 for k, v in LIMITS["phase_b"].items() if v == 0})


def self_test():
    inv = fitq.verify(BytesIO(fitq.fixture()))
    plan = fixture_plan(inv["weights_sha256"])
    encode = lambda s: list(s.encode())
    arms, events = [], []
    def record(row):
        events.append(row["event"])
        if row["event"] == "receipt":
            arms.append(row["request"]["arm"])
        if row["event"] == "ledger":
            require(row["metrics"]["rounds"][0]["device_union_ns"] == 9, "overlap counted twice")
    out = experiment(plan, inv, encode, mock, record)
    require(out["decision"] == "candidate" and arms == list(ORDER)*180 and events[0] == "ceiling",
            "positive campaign")
    def noisy(payload):
        return dict(mock(payload), wall_ns=100000000)
    flat = experiment(plan, inv, encode, noisy, lambda _: None)
    require(flat["decision"] == "retain baseline" and all(p["plateau"] for p in flat["variants"][0]["points"]),
            "noise plateau")
    rejects(experiment, dict(plan, trials=5), inv, encode, mock, record)
    rejects(eligibility, "fitq_tile", plan["control"], dict(plan["control"], fitq_tile=32, vision="bf16"),
            plan["workloads"], [32])
    for change in (dict(main_vocab=65536), dict(spill_load_bytes=1), dict(phase_b_pass=False),
                   dict(shutdown=["stop"]), dict(verify_attention="prefill"), dict(outputs=[])):
        rejects(experiment, plan, inv, encode, lambda p: dict(mock(p), **change), lambda _: None)
    rejects(sanity, "cedar "*10, [1,2]*10, "cedar")
    rejects(sanity, "ash", [1], "cedar")
    rejects(verified_ids, encode, "cedar", [1])
    rejects(prefill, [], 8, False)
    require(percentiles(range(1,101)) == {"p50":50, "p95":95, "p99":99}, "nearest rank")
    bad = dict(throughput=1.2, itl_p99=1.01, ttft_p99=1)
    require(not gates(bad) and not gates(dict(bad, itl_p99=1, throughput=.99)), "regression")
    return dict(phase_c="PASS", mode="synthetic", legs=len(arms), plateau=True, gpu_run=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--example-plan", action="store_true")
    p.add_argument("--plan", type=Path)
    p.add_argument("--fitq", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--ceiling-only", action="store_true")
    p.add_argument("--adapter", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.self_test:
        show(self_test())
        return
    if args.example_plan:
        show(fixture_plan(sha(b"synthetic weights")))
        return
    if not (args.fitq and args.plan):
        p.error("need --plan and --fitq")
    plan = loads(args.plan.read_bytes())
    with args.fitq.open("rb") as f:
        inventory = fitq.verify(f, digest(plan["conditions"]["weights_sha256"]))
    if args.ceiling_only:
        show(ceiling(plan["hardware"], inventory))
        return
    if not (args.output and args.tokenizer and args.adapter):
        p.error("need --output, --tokenizer and --adapter")
    bind(inventory, "glm5_next" if plan["variable"] == "transport" else "qwen4_exp")
    encode, actual = tokenizer(args.tokenizer)
    require(actual == plan["conditions"]["tokenizer_sha256"], "wrong tokenizer")
    with args.output.open("xb") as log:
        def emit(row):
            log.write(canonical(row)+b"\n")
            log.flush()
        try:
            result = experiment(plan, inventory, encode, lambda x: invoke(args.adapter, x, args.timeout), emit)
        except BaseException as error:
            emit(dict(event="failure", decision="retain baseline", reason=str(error)))
            raise
    show(result)
    if result["decision"] != "candidate":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
