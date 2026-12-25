# Phase B acceptance record

Apply [Engine spec v1 §§6–7](../ENGINE_SPEC_V1.md#6-repository-layout-and-phase-b-astra-worktrees)
to each build preset. Record the revision, worker SHA-256, preset, reviewer,
run ID and immutable evidence location for every item. An unchecked item
blocks the applicable release.

## Review and host checks

- [ ] Verify that `@hdlab/opus` and `@hdlab/w1` in [CODEOWNERS](../../.github/CODEOWNERS)
  resolve to independent teams with write access. Keep w4 out of both teams.
  Require PRs, code-owner approval, **Host gates**, dismissal of stale reviews,
  independent approval of the latest push and no bypass on protected branches.
  Restrict changes to required checks to independent administrators.
  Opus reviews w1 controls. Require independent ABI and numerical review.
- [ ] Match [features.toml](../../features.toml) to Cargo and CMake. Cargo can
  mirror booleans in `workspace.metadata.hdlab_features` or use hyphenated
  `[features]` and `default`. The false Anthropic marker is metadata only.
  Check generated sources, actual CMake cache, registrations, specializations
  and linked symbols against the same preset. Reject extra or disabled targets.
- [ ] Run the host checks below from the repository root on Linux x86-64.
  Use Python 3.11+ or Python 3.10 with tomli, GCC, G++ and binutils.
  On the merged workspace run `cargo test --workspace --locked --offline`
  with the pinned toolchain and prefetched dependencies. Reject warnings,
  ignored tests and unreviewed changes to controls.

```bash
set -euo pipefail
for gate in ci/check_*.py; do python3 -B -Werror "$gate" --self-test; done
python3 ci/check_features_sync.py
python3 ci/check_tier2_isolation.py --objects
bash ci/test_native.sh
```

## Release build evidence

- [ ] Pin the compiler, release flags and `80-real`. Retain a separate verbose
  `-Xptxas=-v` log per compile and device-link job. Use the exact entry names
  from an independently reviewed list of enabled specializations. Save each
  exercised launch shape and its occupancy. Report the minimum observed
  fraction per entry across those shapes. Review coverage against actual
  dispatch traces. Check host-only units by symbols.
- [ ] Save each Tier 2 unit's compiler dependencies, preprocessed text and
  unstripped object as siblings such as `step.cu.o.d`, `step.cu.ii` and
  `step.cu.o` under the build directory. Use absolute prerequisites or paths
  relative to that directory, with the translation unit first. Include
  generated headers. Check all four CUDA trees and `include/hdlab/`.
  Review shape-based family selection separately.
- [ ] On the original build host, run the following with the independently
  recorded digest. The script requires both build manifests, checks Tier 2
  coverage, runs cuobjdump on the worker and verifies the digest again.
  Preserve its output and the original logs with the release evidence.

```bash
bash ci/check_release.sh "$worker" "$sha256" "$build_dir" \
  "$controls/kernels.json" "$run/occupancy.json" "$run"/ptxas/*.log
```

Example schema only. These illustrative numbers have no approval status.

```json
{"_Z4tilev": {"max_regs": 48, "min_occupancy": 0.5}}
```

The corresponding occupancy file would contain `{"_Z4tilev": 0.625}`.
Supply `sass_sha256` in each inventory entry when instruction identity is
required, for example for stripped versus disabled paths. The checker hashes
normalized instruction lines without listing addresses or encoding comments.
For offline inspection, pass `--inventory`, repeated `--log`, `--occupancy`,
`--resources` (cuobjdump `--dump-resource-usage`) and `--sass` (cuobjdump
`--dump-sass`) to [check_spill_and_regs.py](../../ci/check_spill_and_regs.py).
Require exact inventories, zero spill stores and loads, matching register
counts within limits and occupancy at or above the reviewed floors.

- [ ] Build and preload the guard into the worker process. Resolve both
  lifecycle functions before initialization and fail if either is missing.
  Quiesce allocation threads, call `hdlab_alloc_guard_arm()` before serving
  and disarm only after draining and fencing the replica. Capture
  `hdlab_alloc_guard_calls()`, `hdlab_alloc_guard_violations()` and
  `hdlab_alloc_guard_denied_bytes()` as process-lifetime unsigned 64-bit
  counters. A violation prints the API and counters before abort.
  Independently trace driver calls, memory deltas, static or indirect
  calls, host heap growth, events, handles and workspace sizes. Require zero
  growth after seal across all shapes, failures and toggles.

```bash
gcc -std=c11 -shared -fPIC -O2 -Wall -Wextra -Werror \
  ci/preload_alloc_guard.c -ldl -o "$build_dir/guard.so"
LD_PRELOAD="$build_dir/guard.so" "$worker" "${worker_args[@]}"
```

## Eager sign-off on C1

- [ ] **P0-0/A** Verify complete FITQ 1.0 text, PLE and tokenizer assets,
  Vision BF16 and INT8 exports, MTP FITQ, VXD mapping and five-layer Tap
  fixtures. The original text conversion omits Vision and MTP. Verify actual
  byte inventories, all six storage kinds, seven codes and malformed records.
- [ ] **P0-B/C** Reconcile initialization and serving peaks plus guard per
  rank. Exercise pressure, restore, preemption and capability transitions.
  Compare independent teacher-forced BF16, codec, model and routing fixtures
  using [locked limits](../../tests/tolerances.toml) and reviewed per-shape
  bounds. Record top-1, mean KL and maximum tensor error for each change.
- [ ] **P0-D** Compare the C11, C++20 and Rust ABI with mock and real backends.
  Test both 32-slot staging fixtures at the specified lengths, SHM timing,
  generation fencing, replica isolation, failures and gateway restart.
- [ ] **Serving and capabilities** Diff the exact §1.1 route allowlist,
  including authenticated KV controls and 404 on `/v1/messages`. Exercise
  SSE, cancellation, grammar, seeded sampling, Vision, Suffix, both external
  drafts, Tap and rejection at every depth. Compare off-path bytes,
  launches and instructions with the stripped build.
- [ ] **State and tables** Test both triggers, every §7.1 boundary, COW,
  tombstones, namespace isolation, injected delays and failures. Compare
  valid bytes and continuation exactly across HBM and SHM. Verify all four
  table modes, warm faults and reads, pressure and admission limits.
- [ ] **P0-E/F/G** Record VX-P6 as a separate positive control. Verify TP1
  has zero collective work, run isolated TP2/TP4 transport controls and
  restore the exact 32,768-token cut in both transfer directions under load.
- [ ] Archive toolchain and dependency versions, binary and cubin sizes,
  kernel count, changed units, build time, non-weight VRAM, cold TTFT,
  raw traces, hashes and failure logs. Record independent sign-off before
  starting [Phase C](../ENGINE_SPEC_V1.md#72-phase-c--profiling-driven-optimization).
