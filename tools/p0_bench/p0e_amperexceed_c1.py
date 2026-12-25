#!/usr/bin/env python3
"""P0-E. Run an instrumented VX-P6 AmpereXceed on C1. Dry runs never start a server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p0_common import canonical, integer, loads, number, percentiles, rejects, require, sha, show
from p0_bench.bench_common import tokenizer, verified_ids

CLOCK = time.monotonic_ns
POINTS = (1, 8, 16, 24, 32, 48, 33)


def plan(c, mixed):
    slots = c
    bucket = c if c != 33 else 40
    return dict(offered=c, workload="mixed" if mixed else "short", pm=c == 33,
                server_flags=["--draft", "0", "--no-drafter", "--slots", str(slots),
                              "--max-active", str(slots), "--rows", str(bucket)])


def requests(point, encode, model, tokens):
    unit = "The observatory log records the temperature and wind at sunrise.\n"
    context = unit * (8192 // len(encode(unit)) + 2)
    while len(encode(context)) < 8192:
        context += unit
    rows = []
    for i in range(point["offered"]):
        pm = point["pm"] and i == 32
        long = point["workload"] == "mixed" and (i % 2 == 0 and not pm)
        prompt = f"Log {i}. " + (context if long else "") + "Describe how to read a weather log."
        rows.append(dict(id=uuid4().hex, prompt_tokens=len(encode(prompt)), pm=pm,
                         body=dict(model=model, prompt=prompt, priority=10 if pm else 0,
                                   max_tokens=tokens, temperature=0, stream=True)))
    return rows


def parse_sse(lines, clock=CLOCK):
    pieces, first, finish, usage, done = [], None, None, None, False
    for raw in lines:
        line = raw.decode("utf8").strip()
        if not line or line.startswith(":"):
            continue
        require(line.startswith("data:") and not done, "invalid SSE")
        value = line[5:].strip()
        if value == "[DONE]":
            done = True
            break
        data = loads(value)
        require("error" not in data, "server stream failure")
        if data.get("usage"):
            usage = data["usage"]["completion_tokens"]
        for choice in data["choices"]:
            require(finish is None and choice.get("index", 0) == 0, "duplicate terminal")
            piece = choice.get("text", "")
            if piece:
                if first is None:
                    first = clock()
                pieces.append(piece)
            finish = choice.get("finish_reason")
    require(done and first and finish in ("stop", "length"), "incomplete stream")
    return dict(text="".join(pieces), first_ns=first, usage=usage, finish=finish)


def summarize(point, rows, results, trace, encode):
    """One scheduler record per tick, one commit record per request. Never infer active IDs."""
    ids = {r["id"] for r in rows}
    require(len(ids) == len(rows) == point["offered"] and ids == results.keys(), "lost requests")
    commits = {}
    seen, samples = set(), []
    refill = 0
    for record in trace:
        if record["event"] == "commit":
            rid = record["id"]
            require(rid not in commits and rid in ids, "unmatched commit")
            commits[rid] = record
            continue
        require(record["event"] == "tick", "unknown telemetry")
        live, waiting = set(record["active_ids"]), set(record["queued_ids"])
        require(live.isdisjoint(waiting) and live | waiting <= ids and
                len(live) == len(record["active_ids"]), "invalid slot telemetry")
        integer(record["gpu_rows"])
        integer(record["vram_bytes"], 1)
        integer(record["fixed_bytes"], 1, record["vram_bytes"])
        number(record["kernel_tokens_s"])
        if samples:
            refill += len(live - seen)
        seen |= live
        samples.append(record)
    require(samples and seen == ids and commits.keys() == ids and
            any(x["gpu_rows"] > 0 and x["kernel_tokens_s"] > 0 for x in samples),
            "missing scheduler/commit evidence")
    ttft, itl, queue, details = [], [], [], []
    for r in rows:
        rid = r["id"]
        res, commit = results[rid], commits[rid]
        tokens = verified_ids(encode, res["text"], commit["ids"], res["usage"])
        times = [integer(t) for t in commit["token_ns"]]
        require(len(times) == len(tokens) and times == sorted(times), "invalid token clock")
        times_ms = [(b-a)/1e6 for a, b in zip(times, times[1:])]
        itl.extend(times_ms)
        queue.append(integer(commit["queue_ns"])/1e6)
        ttft.append(number(res["first_ns"] - res["sent_ns"])/1e6)
        details.append(dict(id=rid, pm=r["pm"], prompt_tokens=r["prompt_tokens"],
                            output_tokens=len(tokens), token_sha256=sha(canonical(tokens)),
                            queue_ms=queue[-1], ttft_ms=ttft[-1], itl_ms=times_ms,
                            sent_ns=res["sent_ns"], end_ns=res["end_ns"], finish=res["finish"]))
    if point["pm"]:
        pm = details[-1]
        require(pm["sent_ns"] > max(x["sent_ns"] for x in details[:-1]) and
                pm["sent_ns"] < min(x["end_ns"] for x in details[:-1]), "PM missed the live cohort")
    elapsed = max(x["end_ns"] for x in details) - min(x["sent_ns"] for x in details)
    count = sum(x["output_tokens"] for x in details)
    return dict(**point, requests=details, ticks=samples, refill=refill, committed_tokens=count,
                useful_tokens_s=count*1e9/integer(elapsed, 1),
                peak_active=max(len(x["active_ids"]) for x in samples),
                peak_queued=max(len(x["queued_ids"]) for x in samples),
                peak_gpu_rows=max(x["gpu_rows"] for x in samples),
                peak_vram_bytes=max(x["vram_bytes"] for x in samples),
                ttft_ms=percentiles(ttft), itl_ms=percentiles(itl), queue_ms=percentiles(queue))


def shutdown(control, wait_clients, stop):
    # Always try to drain even if abort returns an error. No clean result on any failure.
    try:
        try:
            control("abort")
        finally:
            control("drain")
    finally:
        try:
            wait_clients()
        finally:
            stop()


def live(args, point, encode):
    rows = requests(point, encode, args.model, args.tokens)
    base = args.base_url.rstrip("/")
    def http(route, body=None, headers=None, timeout=30):
        req = urllib.request.Request(base+route, None if body is None else canonical(body),
                                     {"Content-Type": "application/json", **(headers or {})})
        return urllib.request.urlopen(req, timeout=timeout)

    def send(row):
        start = CLOCK()
        with http("/v1/completions", row["body"], {"X-Request-ID": row["id"]}, args.timeout) as response:
            return dict(parse_sse(response), sent_ns=start, end_ns=CLOCK())

    def control(op):
        # Adapter must acknowledge a completed drain. No assumption about server admin routes.
        with http(getattr(args, op+"_path"), {"ids": [r["id"] for r in rows]}, timeout=args.timeout) as resp:
            body = loads(resp.read())
            require(body["ok"] is True and (op != "drain" or body["in_flight"] == 0), op+" failed")

    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        path = Path(d)/"ticks.jsonl"
        path.touch()
        command = args.server + point["server_flags"]
        proc = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES="3",
                                                  HDLAB_P0_TRACE=str(path)), stdout=sys.stderr)
        pool = ThreadPoolExecutor(max_workers=len(rows))
        def stop():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
        try:
            deadline = time.monotonic()+args.timeout
            while True:
                require(proc.poll() is None and time.monotonic() < deadline, "server readiness")
                try:
                    with http(args.health_path, timeout=2):
                        break
                except OSError:
                    time.sleep(.1)
            futures = {}
            for r in rows:
                if r["pm"]:
                    # Require all ordinary requests in the scheduler before injecting PM.
                    deadline = time.monotonic() + args.timeout
                    while True:
                        require(time.monotonic() < deadline and not any(f.done() for f in futures.values()),
                                "no 32-request backlog before priority arrival")
                        lines = path.read_bytes().split(b"\n")[:-1]
                        if any(t["event"] == "tick" and set(t["active_ids"]+t["queued_ids"]) == futures.keys()
                               for t in map(loads, lines)):
                            break
                        time.sleep(.002)
                futures[r["id"]] = pool.submit(send, r)
            results = {k: f.result(timeout=args.timeout) for k, f in futures.items()}
        finally:
            shutdown(control, lambda: pool.shutdown(wait=True, cancel_futures=True), stop)
        trace = [loads(line) for line in path.read_bytes().splitlines()]
        return summarize(point, rows, results, trace, encode)


def dry_run():
    encode = lambda s: list(s.encode())
    summaries = []
    for mixed in (False, True):
        for c in POINTS:
            point = plan(c, mixed)
            rows = requests(point, encode, "synthetic", 5)
            ids = [r["id"] for r in rows]
            trace, results = [], {}
            for start in range(0, c, 8):
                trace.append(dict(event="tick", active_ids=ids[start:start+8], queued_ids=ids[start+8:],
                                  gpu_rows=min(8, c-start), vram_bytes=200, fixed_bytes=100, kernel_tokens_s=1))
            for i, rid in enumerate(ids):
                stream = [b'data: {"choices":[{"text":"ab"}]}', b'data: {"choices":[{"text":"cde","finish_reason":"length"}]}',
                          b'data: [DONE]']
                results[rid] = dict(parse_sse(stream, lambda: 1000+i), sent_ns=1+i, end_ns=2000+i)
                trace.append(dict(event="commit", id=rid, ids=encode("abcde"),
                                  token_ns=[500, 600, 700, 800, 900], queue_ns=i))
            out = summarize(point, rows, results, trace, encode)
            require(out["committed_tokens"] == c*5 and out["peak_queued"] == max(0, c-8), "mock batching")
            summaries.append({k: v for k, v in out.items() if k not in ("requests", "ticks")})
    order = []
    shutdown(order.append, lambda: order.append("clients"), lambda: order.append("stop"))
    require(order == ["abort", "drain", "clients", "stop"], "shutdown order")
    rejects(parse_sse, [b"data: [DONE]"])
    rejects(verified_ids, encode, "abcde", [1, 2])
    return dict(mode="synthetic", gpu=3, shutdown=order, points=summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", "--self-test", action="store_true")
    p.add_argument("--model", default="VX-P6-Uncensored-FITQ-4.5bpw")
    p.add_argument("--base-url", default="http://127.0.0.1:8080")
    p.add_argument("--health-path", default="/health")
    p.add_argument("--abort-path")
    p.add_argument("--drain-path")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--server", nargs=argparse.REMAINDER, help="instrumented launch command, must come last")
    args = p.parse_args()
    if args.dry_run:
        show(dry_run())
    else:
        if not all((args.server, args.tokenizer, args.abort_path, args.drain_path)):
            p.error("live mode requires --tokenizer, --abort-path, --drain-path and --server")
        require(not any(arg.split("=")[0] in plan(1, False)["server_flags"] for arg in args.server
                        if arg.startswith("--")), "conflicting server configuration")
        encode, digest = tokenizer(args.tokenizer)
        for mixed in (False, True):
            for c in POINTS:
                show(dict(mode="interim VX-P6", gpu=3, tokenizer_sha256=digest,
                          result=live(args, plan(c, mixed), encode)))
