# End-to-end timetable

Set `HDLAB_TIMETABLE=1` before starting the gateway. Use a fresh
`HDLAB_TIMETABLE_DIR` for each run. The default is `/ram/tmp/tt_run`.
The worker installs the native trace sink before opening the backend.
The gateway writes `serve.tsv`, and each worker writes `worker.tsv` and
`driver.tsv`. Each file has a single tab-separated header.

The six lanes are GATEWAY in `serve.tsv`, WORKER in `worker.tsv`, and
DRIVER, GPU_EVT, COLDBOOT and CPU_SHA in `driver.tsv`. CPU_SHA records
`cb_cpu_sha256` per tensor during cold boot, including gap checks.

Each process reserves 262,144 event slots. The worker and native loader
threads share one queue. A background writer drains it at one quarter
capacity, on shutdown, and every 50 ms while `/ram/tmp/timetable_dump_now`
exists. Leave the marker in place until all three files update and remove
it between snapshots. A full queue drops new events and logs the count on
the next drain. Discard runs with drops when computing coverage.

## Interpreting spans

Use the union of intervals for wall coverage. Parent spans include child
spans, and loading, batching and pipelined token emission can overlap.
Sort by `start_ns` when reconstructing the timeline. All CPU timestamps
use Linux `CLOCK_MONOTONIC_RAW` in nanoseconds.

- `gw_token_e2e` runs from lease acquisition or the last emission through
  the response channel send. Buffered requests end each interval when the
  generation step completes. Tokens sharing one emission have a zero
  inter-emit interval after the first. Gateway token ordinals are local to
  a request. IPC spans carry the same request ID on both sides.
- Deferred `gw_detok_stop` follows publication of the next command.
  `gw_sse_write` times the channel send within `gw_sse_emit`.
- Batched `wk_ipc_reply` rows share one interval through the wake, with
  the batch width in `n_rows`. The 200 µs post-decode spin belongs to
  `wk_idle_wait`.
- `wk_pass_total` includes command handling and scheduler work. A pass can
  contain multiple backend calls. Match `wk_plan_build`, `wk_cpp_run_step`
  and `drv_step_total` by the backend step epoch within a worker generation.
- `gpu_step_busy` reconstructs a main-stream interval from CUDA elapsed time
  and the host timestamp at the completion fence. This can include stream
  dependencies or idle time between launches. A host wakeup delay or result
  download can shift the reconstructed interval. Use `HDLAB_TIMETABLE_CUPTI=1`
  to suppress these timing events when running an external profiler.
- Cold boot includes CPU submission spans and device intervals. The loader
  anchors device timestamps to the raw clock before starting its pipeline.
  A DMA batch includes gaps while the reader supplies slabs.

## CPU checks

In an isolated test container with writable `/ram/tmp`, build the mock
binaries without `HDLAB_BACKEND_LIB_DIR`. Run each signal test with an
empty output directory and no existing dump marker.

```sh
cargo build --workspace --locked --offline
HDLAB_TIMETABLE=1 HDLAB_TIMETABLE_DIR=/tmp/tt_test \
    python3 tests/serving/timetable.py "${CARGO_TARGET_DIR:-target}/debug/hdlab-serve" SIGINT
HDLAB_TIMETABLE=1 HDLAB_TIMETABLE_DIR=/tmp/tt_term \
    python3 tests/serving/timetable.py "${CARGO_TARGET_DIR:-target}/debug/hdlab-serve" SIGTERM
HDLAB_TIMETABLE=1 ./tests/models/run_host.sh
```
