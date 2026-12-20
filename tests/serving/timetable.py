"""CPU-only smoke test for a mock gateway and its worker in an isolated container."""
import csv
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

directory = Path(os.environ["HDLAB_TIMETABLE_DIR"])
trigger = Path("/ram/tmp/timetable_dump_now")
header = "lane start_ns end_ns phase span step_id req_id n_rows detail".split()
assert os.environ["HDLAB_TIMETABLE"] == "1"
assert not trigger.exists() and not list(directory.glob("*.tsv"))


def now():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def request(stream):
    conn = http.client.HTTPConnection("127.0.0.1", 18283, timeout=5)
    payload = dict(model="hdlab-mock", prompt="test", max_tokens=8, stream=stream)
    conn.request("POST", "/v1/completions", json.dumps(payload),
                 {"Authorization": "Bearer test", "Content-Type": "application/json"})
    response = conn.getresponse()
    body = response.read()
    assert response.status == 200, body
    assert not stream or b"[DONE]" in body
    conn.close()


def rows(component):
    with (directory / (component + ".tsv")).open() as f:
        reader = csv.reader(f, delimiter="\t")
        assert next(reader) == header
        return list(reader)


begin = now()
proc = subprocess.Popen([sys.argv[1], "--mock", "--api-key", "test",
                         "--listen", "127.0.0.1:18283"])
try:
    for _ in range(250):
        assert proc.poll() is None
        try:
            request(True)
            break
        except ConnectionRefusedError:
            time.sleep(.02)
    else:
        raise AssertionError("gateway failed to start")
    trigger.touch(exist_ok=False)
    try:
        for _ in range(100):
            if rows("serve") and rows("worker") and rows("driver"):
                break
            time.sleep(.02)
        else:
            raise AssertionError("dump trigger failed")
    finally:
        trigger.unlink()
    request(False)
    proc.send_signal(getattr(signal, sys.argv[2]))
    assert proc.wait(timeout=10) == 0
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait()

end = now()
for component, lane, names in (
    ("serve", "GATEWAY", "gw_req_recv gw_prefill_wait gw_token_e2e gw_grammar_mask "
                         "gw_ipc_send gw_ipc_wait gw_detok_stop gw_sse_emit gw_sse_write"),
    ("worker", "WORKER", "wk_ipc_recv wk_collect_wait wk_plan_build wk_cpp_run_step "
                         "wk_ipc_reply wk_idle_wait"),
    ("driver", "COLDBOOT", "cb_total cb_worker_init cb_arena_seal"),
):
    data = rows(component)
    for row in data:
        assert len(row) == 9 and row[0] == lane, row
        assert begin <= int(row[1]) <= int(row[2]) <= end, row
        assert all(v.isdecimal() for v in row[5:8])
        assert row[3] == {"GATEWAY": "req", "WORKER": "step", "COLDBOOT": "coldboot"}[lane]
        assert "=" in row[8]
        if row[4] == "wk_collect_wait":
            assert row[8] in {f"width={row[7]},timed_out={t}" for t in (0, 1)}
    missing = set(names.split()) - {r[4] for r in data}
    assert not missing, missing
    if component == "worker":
        assert any(r[4] == "wk_ipc_reply" and r[8] == "op=TOKEN" for r in data)
        plans = {r[5]: r for r in data if r[4] == "wk_plan_build"}
        calls = [r for r in data if r[4] == "wk_cpp_run_step"]
        assert len(plans) == len(calls)
        for call in calls:
            plan = plans[call[5]]
            assert int(plan[2]) <= int(call[1]) and call[7] == plan[7]
    if component == "serve":
        deferred = [r for r in data if r[4] == "gw_detok_stop" and r[8] == "kind=deferred"]
        assert deferred
        for r in deferred:
            sends = [s for s in data if s[4] == "gw_ipc_send" and s[6] == r[6]
                     and s[8] == "op=TOKEN" and int(s[2]) <= int(r[1])]
            assert len(sends) == int(r[5]) + 1, r
        assert any(r[4] == "gw_sse_write" and r[8] == "kind=reserved" for r in data)
        requests = [r for r in data if r[4] == "gw_req_recv"]
        assert len(requests) == 2
        for req in requests:
            tokens = [r for r in data if r[4] == "gw_token_e2e" and r[6] == req[6]]
            assert tokens and tokens[0][1] == req[2]
            assert all(a[2] == b[1] for a, b in zip(tokens, tokens[1:]))
    print(component, len(data), "events validated")
