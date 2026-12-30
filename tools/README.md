# P0 verification and measurement

From the checkout root run `bash tests/integration/run_integration.sh`. The offline suite
uses the installed Rust toolchain and prefetched registry, g++, Python 3.10+ and
the read-only reference corpus. Set `HDLAB_REFS` to relocate the corpus.
Python 3.10 uses tomli or pip's vendored tomli. The harness directs temporary
builds to `/tmp`, including the ABI script's hard-coded Cargo output assignment.
Its source, native checks, Rust tests and export inventory remain intact.

Host checks exercise synthetic data and the mock backend. Hardware evidence,
approved independent numerical fixtures, actual checkpoint hashes and the full
release guard in `ci/check_release.sh` are separate prerequisites. These tools
never publish a release. Each executable supports `--help`.

## Inventory and math

- `python3 tools/p0_verify/p0_a_manifest_audit.py --ledger` emits gross planning
  estimates for the three real schemas. Capacity is per rank. The GLM converter
  and sharded state hypotheses are separate. The DeepSeek TP4 residual is null
  until the loader supplies physical caps.
- Use `--fitq FILE --weights-sha256 HEX --model qwen4_exp` to stream a complete
  primary snapshot and check the trunk inventory. Omit the model for a
  container-only inspection. Omitting the digest marks the report untrusted.
  `--vx-dir DIR` checks the five manifest-named shards and `mtp.vxd`.
  `--gguf FILE` and `--vxd FILE` inspect individual files. The VXD identifier
  and token tag still require an independently verified target mapping.
- `--caps FILE` reads a JSON object with `config` and ordered `ranks` using
  `ArenaConfigC` and `RankCapsC` field names. Supply normalized `usable_bytes`
  per rank and committed page counts. W includes all bound assets, F includes
  fixed resources, T includes simultaneous workspaces and G stays untouched.
- `python3 tools/p0_verify/p0_c_numerical_ref.py --control REF --actual RESULT`
  compares JSON with matching nonempty `id`, an `exact` object containing a
  vector per key in the TOML exact section, and `tensors` keyed by shape or case.
  Use unsigned byte arrays for serialized state and raw logit bits. A control
  tensor contains `model` (qwen or glm), `logits` (one array per position) and
  pre-registered `limits` for `max_abs`, `mean_kl` and `top1`. An actual tensor
  is just the array of rows. Missing limits fail. The synthetic GDN comparison
  reports FP32 ordering drift separately.
- `python3 tools/p0_verify/p0_d_abi_isolation_audit.py --self-test` runs native,
  Rust ABI, serving, SHM, worker termination and gateway teardown tests. The
  independent anonymous SHM corruption fixture has its own test record format.

## P0-E on a dedicated C1

`python3 tools/p0_bench/p0e_amperexceed_c1.py --dry-run` exercises both mixes,
client accounting and cleanup without sockets. Live E and Phase C need the
Python `tokenizers` package and the exact deployed tokenizer JSON. They tokenize
the complete output without added specials, padding or truncation and require
matching committed IDs. Use visible text tokens only. Suppressed stops, hidden
tokens and noncanonical tokenizations that cannot be reconciled fail closed.

For live measurements supply `--tokenizer FILE --base-url URL --abort-path PATH
--drain-path PATH --server COMMAND ...` with the server command last. It must
launch the instrumented VX-P6 binary or an adapter accepting the appended
AmpereXceed flags and honoring `CUDA_VISIBLE_DEVICES=3`. The runner sets
`--draft 0 --no-drafter`, the slot and active bounds, and the row bucket.
The PM request has positive priority and follows 32 outstanding ordinary IDs.
The mixed workload includes at least 8K tokenizer tokens in each long prompt.

The adapter exposes health and streaming text completions. It receives
`X-Request-ID` and appends newline-terminated records to the temporary file in
`HDLAB_P0_TRACE`. Flush ticks during execution. The following examples describe
the telemetry interface and use illustrative values.

```json
{"event":"tick","active_ids":["a"],"queued_ids":["b"],"gpu_rows":1,"vram_bytes":4096,"fixed_bytes":1024,"kernel_tokens_s":20}
{"event":"commit","id":"a","ids":[21,57],"token_ns":[11000000,12000000],"queue_ns":1000}
```

Report actual GPU row counts and one monotonic timestamp per committed token.
TTFT uses the first nonempty text delta. ITL uses commit times. The supplied
control paths receive POST requests with `{"ids":[...]}`. Abort must acknowledge
`{"ok":true}` and drain must acknowledge `{"ok":true,"in_flight":0}`. These are
benchmark adapter operations, outside the engine gateway route allowlist.
Keep server logs on stderr. The harness owns and stops only its launched process.

## P0-G

`python3 tools/p0_bench/p0g_run.py --self-test` compiles the host side, validates
the complete copy plan and uses a tiny temporary pressure fixture. `--dry-run`
prints the CUDA build and experiment plan. The local CMake target can be built
standalone with `cmake -S tools/p0_bench -B /tmp/p0g-build` followed by
`cmake --build /tmp/p0g-build`. The Wave 1 CUDA build only enumerates subdirectories
under `cuda/`. It does not automatically include benchmark targets.

For an authorized dedicated card run use `--run --ple TABLE --pressure-mib N
--host-counters FILE --trials 10` under the host reservation lock. Supply every
field of `p0_verify/host_budget.py`'s Sample in bytes, with the effective cgroup
limit and usage and disjoint outstanding claims. The launcher resamples RAM
and mount free space. The live pressure probe touches a temporary tmpfs file
and checks both warmed readers. Reserve sufficient additional space for GPU
staging buffers. The probe requires CUDA 13, nvcc and nvidia-smi. It uses the
CUDA runtime without external GPU math libraries.

The launcher uses the pre-context free memory sample on physical device 3
(MiB resolution), selects the UUID, creates a CUDA context
and reports the measured delta F with zero math workspace. It validates verbose
ptxas evidence for both kernels. The 30,720 KV segments exclude the final
state copy. Each trial checks the entire transferred buffer. Device event
envelopes can include submission gaps. The concurrent decode kernel is an
independent bandwidth proxy. Its p99 interference result cannot certify serving
ITL or a sub-50 ms all-ranks restore. Use the real Phase C stress cohorts for those.

## Phase C campaigns

`python3 tools/p0_bench/phase_c_ab_runner.py --example-plan` emits a synthetic
plan showing the JSON structure. Replace all inputs with the frozen experiment
data. `--plan PLAN --fitq MODEL --ceiling-only` computes the CMP 170HX ceiling.
Supply measured decimal GB/s and TFLOPS, calibration digest and an `active_rows`
map from concurrency to tensor name to actual rows using it. Include scales,
sign vectors and every touched projection through the inventory. Omit host
tables. The optimistic round bound takes the larger of bytes / bandwidth
and GEMM operations / throughput. Physical inventory size alone cannot identify
the active expert set.

For a campaign add `--tokenizer FILE --output NEW.jsonl --adapter COMMAND ...`.
Use an independent measurement adapter. The runner launches it once per leg,
writing a single JSON request to stdin and reading one JSON receipt from stdout.
A nonzero exit, lost evidence or malformed output fails the run. The adapter
owns worker cleanup on errors and must abort and drain before stopping servers.
Use a new log per campaign. Keep artifacts referenced by hashes with the log.
The `mock` function in the runner gives a complete example of the base receipt
shape. It is used only by the offline tests.

- The request includes the exact control or variant config, binary digest,
  frozen conditions and workload, warmup count, temperature, run, trial, leg and
  arm. Match `request_sha256` over compact sorted ASCII-escaped JSON. Use the
  same encoding for `prompt_set_sha256` over the workload list. Report observed
  settings and actual hardware and binary identities. Warm both arms equally.
  For cold trials ensure a fresh sequence with no restored state.
- Collect full-wall timing, aligned TTFT and ITL arrays per rank, outputs in
  request order, active counts, refill, pages, peak allocations, error and
  rejection counts. Measure maximum admission independently. Report observed
  Phase B gates, inventory, exact differences and shutdown order. Record
  overlapping host and device intervals separately. Cold prefill stages must
  cover the prompt in order with no dropped events.
- `phase_c_evidence.py` defines the change-specific fields. Compare RAM against
  both cache sizes, TP2 BF16 against both transports, and DMA off against four
  copy layouts. Validate every direction and stress cohort. Tune a named
  drafter before K or throttle experiments. Draft-vocabulary experiments run at
  1 and 8, fused head and codec comparisons at 16, 24 and 32. Graph experiments
  require pure decode, eager fallbacks, SASS and churn evidence.
- Each workload and temperature has independent control → NEW → control
  brackets. The two pairs alternate A/B and B/A. Report nearest-rank tails
  and medians of paired ratios. Set the noise fraction before the experiment.
  Three consecutive near-unity runs flag a plateau. The output records all
  trial decisions and preserves the baseline on failed comparisons. A candidate
  requires a full combined rerun and independent release review.
