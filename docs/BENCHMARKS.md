# HDLab Lightning — Benchmarks & Verification History (`v0.87` – `v0.93.2`)

## `v0.93.2` — `fast_fmad=ON` Public Defaults, L2-Aware `FITQ 1.0` Prefill Dispatch, and `glimmer15_fitq10_dflash2_tp1_auto.toml`

Key fixes since `v0.93.1`:
- **`fast_fmad=ON` default across all `profiles/public/*.toml`, standalone packs, and `public/*` CMake builds:** sets `HDLAB_FAST_FMAD_DEFAULT=ON` for `public/*` profiles while keeping `dev/*` defaults unchanged (`OFF` unless `--fast-fmad` / `-DHDLAB_FAST_FMAD=ON` is explicitly passed) (`--no-fast-fmad` / `-DHDLAB_FAST_FMAD=OFF` preserves the legacy `HDLAB_FAST_FMAD=OFF` build path), removes the `--drafter off` trap from `README.md` primary `FITQ 1.0` build instructions, and adds `ci/test_modular_cards.py` regression guards exercising production `tools/build.py:main(argv)` across public/dev cards and CLI opt-out/override flags.
- **L2-aware `FITQ 1.0` wide prefill dispatch (`cuda/quant/fitq10/fitq10_kernels.cu`, `fitq10_sm80.cuh`, `fitq10_linear.cuh`):** gates the 4-panel strip-mined `2x2` `IMMA128` wide prefill kernels (`wide_dense_grid`, `M >= 512`) on `wide_prefill_direct(code)` backed by `sm80::decode_large_l2()` (`>= 24 MiB`, preserving large-L2 GPU behavior) while routing small-L2 GPUs (`< 24 MiB`) to single-pass 256-thread `IMMA128` (`unpack_dense_u8` + `dense_u8s8_imma128_kernel<true, true>` / `dense_fast_kernel<128>`) while keeping `M = 33..511` unchanged across `T2`/`T3`/`T4`, keeping `T2`/`T3` independent of `HDLAB_T4_PREFILL_DIRECT=0`, unifying host/CUDA `fwht_interleave`/`h128_half2` checks, aligning `LinearScratch`/`fitq10_linear.cuh` wide-unpack workspace sizing, and adding `configure(dense_fast_kernel<128, Code::t2, false>)` plus 15-GPU host `inspect_plan` tests in `tests/quant/test_sm80.cpp`.
- **Auto `FITQ 1.0` profile & runtime diagnostics:** adds `configs/glimmer15_fitq10_dflash2_tp1_auto.toml` (`ddtree`, `draft_confidence_threshold = 0.0`, `vision = false`, `n_active = 8`; existing A100 and 24 GB coexist profiles left untouched), emits a stderr warning in `glimmer15_driver.cu` when `FITQ 1.0` is built with `HDLAB_FAST_FMAD=OFF`, prints `quant=<q> draft=<d> n_active=<n>` in the `hdlab-worker` `sealed arena` banner, and logs successful `decode_graph_hits` / `verify_graph_hits` / `eager_steps` / `post_seal_allocs` under `HDLAB_TIMETABLE=1` or `HDLAB_GLIMMER_PROFILE=1`.

### Verified Live RTX 3060 12 GB (`sm_86`, CUDA 13.0, `2.2 MiB` L2, `360 GB/s`), Cross-Model Matrix & Host Gate Results

| Verification Case (`v0.93.2`, Zero Extra Env Flags unless noted) | Std 2K Prefill (`TTFT`) | Std 2K Decode (`T=0.0`) | Hard 16K Cold Prefill | Hard 16K Decode | VRAM (`W` / `F` MiB) | Graph / Allocs / Needles |
|---|---:|---:|---:|---:|---:|---|
| **`t2` + `5l-kor` default (`auto`, `128K` KV, `V1` / `P1`)** | **`1,052.0–1,097.6` tok/s (`1.92–2.01 s`)** | **`190.6–191.3` tok/s (`32.52–32.64 ms/step`, `57.8%` HBM SOL¹)** | **`965.4–967.6` tok/s (`17.49–17.53 s`)** | **`93.3–118.8` tok/s** | **`8,527 MiB` (`6,456` / `630`)** | `decode_graph=8`, `verify_graph=149`, `eager=0`, `post_seal=0`, **3/3 needles** |
| `t2` + `5l-kor` Graph-OFF A/B (`HDLAB_GLIMMER_GRAPH=0`, `V3`) | `1,087.3` tok/s (`1.94 s`) | `186.0` tok/s (`33.44 ms/step`) | — | — | `8,325 MiB` | A/B confirms `+2.8%` decode gain with CUDA Graph ON |
| **`t2` + `5l-kor` tight `--max-vram 9g` (`64K` KV, `P2`)** | `542.1` tok/s (auto `chunk=256`) | **`196.0` tok/s (`32.53 ms/step`)** | — | — | **`7,789 MiB` (`6,456` / `383`)** | `decode_graph=5`, `verify_graph=40`, `eager=0`, `post_seal=0` |
| **`t3` + `3l-kor` default (`auto`, `32K` KV, `V4` / `P3`)** | **`882.2–895.3` tok/s (`2.36–2.39 s`)** | **`101.5–105.4` tok/s (`39.67–39.87 ms/step`, `72.2%` HBM SOL¹)** | — | — | **`11,257 MiB` (`9,833` / `675`)** | `decode_graph=8`, `verify_graph=145`, `eager=0`, `post_seal=0` |

¹ Effective weight-read HBM SOL% on RTX 3060 (`360 GB/s`): `(W_bytes / 360 GB/s) / step_ms` — `t2` `6.770 GB / 360 GB/s = 18.80 ms` vs `32.52 ms` (`57.8%`); `t3` `10.310 GB / 360 GB/s = 28.64 ms` vs `39.67 ms` (`72.2%`).

| Cross-Model & Host Verification Gate | Result | Measured Details |
|---|---|---|
| Real GPU `FITQ 1.0` parity & timing matrix (`RTX 3060 sm_86`) | **1,104 / 1,104 pass** | Single-segment (`T2`/`T3`/`T4` × `M={32,33,64,65,128,129,256,511,512,513,1024}` × `{glimmer_full, glimmer_compact, qwen38, qwen4}` × `{F32, BF16}`) + multi-segment (`count=2`, `152 MiB` fused & `64 MiB` split `T2`/`T3`/`T4` at `M=512, 1024`) × 4 env modes (Default, `DENSE_128T=1`, `DENSE_128T=1 T4_PREFILL_DIRECT=0`, `DENSE_128T=0`; `worst_cos = 0.999998` vs `Mode::Strict`). Measured `M=1024` BF16 kernel speedup over forced 4-panel `2x2` (`DENSE_128T=1`): Glimmer O `1.94×–2.26×` (`3.271–3.799 -> 1.675–1.689 ms`), Glimmer MLP `1.88×–2.20×` (`9.044–10.666 -> 4.800–4.855 ms`), Qwen38 `1.95×–2.11×` (`1.241–1.362 -> 0.635–0.646 ms`), Qwen4 `1.83×–2.06×` (`2.846–3.254 -> 1.551–1.581 ms`). All 39 `M=64, 256` (`T2`/`T3`/`T4`) and compact `N=192` pairs retain identical launcher-derived `kernel_path` schedules (`0.94×–1.02×`) |
| Cross-model `DeepSeek` / `FITQ 2.0` / `Gemma 4` (`FMAD=1`) | **pass** | **Gemma 4:** zero transitive `HDLAB_FAST_FMAD` references; `sm_86` `.nv_fatbin` (`681,072 B`) is bit-for-bit identical between `FMAD=0` and `FMAD=1` (`sha256=6ec2de45...b5cc`). **DeepSeek v4.1 Flash:** `test_dsv41_router_panel` `12/12` GPU pass on RTX 3060 (`top6=exact ties=exact bit_diff=0`), plus host `test_dsv41_topk` & `test_dsv41_kv_batch_host` pass under `FMAD=1`. **FITQ 2.0 grouped MoE/dense:** `test_fitq20_grouped_moe` `83/83` GPU comparisons pass (`failures=0`) on RTX 3060 + host `test_fitq20` pass under `FMAD=1` |
| Modular zero-leak & `cuobjdump` resource-usage builds | **pass** | `public/muse_glimmer15_fitq10` (`sm_86` `--verify`): `160` files, `15` TUs, `9.05 MB`, `0` leaks, `0` cuBLAS, `497` kernels verified via both `ptxas.log` (`bad_spill=0`, `gt128_reg=0`) and `cuobjdump --dump-resource-usage` (`max_reg=128`, `STACK:0`, `LOCAL:0`), `--self-test` pass; multi-arch (`80-real;86-real;120-real`) `1,491` kernels (`0` spills), standalone exported `public/muse_glimmer15_fitq20` (`143` files, `0` leaks, `--self-test` + `--audit-dir` pass), and `dev/all` (`80` TUs, `2,831` kernels, `0` spills) |
| Host CI, 6-env `test_sm80` (`FMAD=1`) & timetable gates | **pass** | `RUSTFLAGS=-Dwarnings cargo test --workspace --locked` (`0` warnings), `ci/test_native.sh`, `tests/quant/run_host.sh` (`FMAD=0`), `test_sm80` (`FMAD=1`, 15 GPU profiles + `inspect_plan` + 24-case `t4_prefill_direct_policy` truth table across 6 live env overrides), Python CI 6/6 (`test_modular_cards` testing production `tools/build.py:main(argv)`), and flushed timetables (`P1` `driver=956`/`worker=2,061`/`serve=2,501`, `wk_cpp_run_step/wk_pass_total = 95.7%`; `P2` `97.5%`; `P3` `97.3%`) |

---

## `v0.93.1` — Glimmer 1.5 `--vision` CLI/Path, Best-Effort RAM Prefix-Cache `SAVE`, Windows `--no-vision`, and Issue #9 ATEM Tool-Call Recovery

Key fixes since `v0.93.0`:
- **Muse Glimmer 1.5 `--vision` CLI & TOML `vision_path` support:** enables `--vision <dir> --vision-mode streaming|resident` and profile `vision_path` directly on Muse Glimmer 1.5 (previously rejected in `planner.rs` for non-Gemma4 models and unforwarded in `hdlab-serve`/`glimmer15_driver.cu`), while preserving fail-closed rejection when compiled with `--no-vision`; adds `configs/glimmer15_fitq20_dflash2_8gb_vision.toml` (auto-excluded on `--no-vision`).
- **Best-effort RAM prefix-cache `SAVE` on 128K+ `--prefix-cache vram+ram`:** clean worker `SAVE` rejection (`u64::MAX`) now skips caching gracefully instead of returning HTTP 503 during long-context prefill, and exports `hdlab_checkpoint_save_rejected_total` in `/metrics` (malformed/empty IPC replies still fail cleanly).
- **Windows `--no-vision` modular compile fix:** guards Win32 `MappedRegion` / `FILE_MAP_READ` / `OpenFileMappingW` in `crates/hdlab-worker/src/win32.rs` with `// @card capability_vision` matching `wire.rs` stripping; extends `ci/test_modular_cards.py` across all 4 `(vision, drafter)` combinations.
- **Issue #9 (`tool_choice: auto` + `reasoning_effort` ATEM tool-call recovery):** restores official `chat_template.jinja` `Valid recipients` guidance for auto tools and adds exact streaming/single-shot symmetric standalone `to=user` ATEM recovery (`GlimmerUserAtem` 3-state machine preserving Markdown code-fence examples, isolating `to=commentary`, and handling split delimiters / 64 KiB cap).

### Verified Host CI, Modular CUDA 13.0 Slim Packs (`sm_80`), and `Muse-Glimmer-1.5-30B-Uncensored` `FITQ 2.0` Suite

| Verification Target | Result | Measured Details |
|---|---|---|
| Full workspace host CI & blind audit | **pass** | `RUSTFLAGS=-Dwarnings cargo test --workspace --locked --offline` (`0` failed, `0` ignored), `ci/test_native.sh`, 6 Python CI gates (incl. 4-combo `test_modular_cards`), 4-round cross-model blind audit (`0` P0 / `0` P1) |
| Slim HF `engine/` (`public/muse_glimmer15_fitq20` & `fitq10`) | **pass** | FITQ 2.0 Vis ON: `143` files (`2.77 MB`, `0` leaks, `0` `fractional_q4`/`fp8`/MoE/`bf16`/`int4`), `15` TUs, `libhdlab_backend.so` **`16.02 MB`** (`ctest 3/3`, `0` cuBLAS, `0` spills, `symbols=[]`, `strings=[]`); FITQ 2.0 Vis OFF: `139` files (`2.66 MB`, `image_codecs=0`), **`15.91 MB`**; FITQ 1.0 Vis ON: `159` files (`3.17 MB`), **`8.51 MB`** (`0` leaks, `0` spills); Dev `deepseek_v41_fitq20` MoE=ON: `245` files, `29.54 MB` (`0` spills) |
| `Muse-Glimmer-1.5-30B-Uncensored` `FITQ 2.0` (`t4`/`t3`/`t2` + 4 drafters + `vision_fq4`) | **pass** | Win11 Strict VRAM-cap live measurements (`v0.93.0`): 16 GB `t4+5l` `320K` ctx (`152.3` tok/s, `98.7%` STD24 / `99.9%` KO16), 12 GB `t3+5l`/`3l` `185K`/`250K` ctx (`172.0`/`131.3` tok/s), 8 GB `t2+3l` `105K` ctx (`161.8` tok/s); `88K`–`262K` NIAH PASS & streaming vision E2E PASS |

---

## `v0.93.0` — Modular Model-Card Builds, HF Model-Scoped Engine Packs, Forced Tool-Call Fix & Admission/Windows Hardening

Key upgrades since `v0.92.2`:
- **Modular model-card build system (`tools/build.py` + `profiles/`):** compiles only the selected model, quantization format, vision, and drafter capabilities (`--profile public/muse_glimmer15_fitq10`, `public/muse_glimmer15_fitq20`, or `dev/*`; optional `--no-vision` drops all 14 Rust image codec crates and `--drafter off` drops speculative decoding), shrinking `libhdlab_backend.so` from `60.7 MB` (`dev/all`) down to `8.3–9.4 MB` (`FITQ 1.0`) or `15.5–18.1 MB` (`FITQ 2.0`) with `0` excluded symbols/strings, `0` `cuBLAS` imports, and `0` register spills (details in [`MODULAR_BUILD_GUIDE.md`](MODULAR_BUILD_GUIDE.md) and [`MODULAR_BUILD_MATRIX.md`](MODULAR_BUILD_MATRIX.md)).
- **Unpacked Hugging Face `engine/` packs:** both `Muse-Glimmer-1.5-30B` checkpoint repositories now bundle an unpacked, model-scoped `engine/` folder exported via `--export-sources` (`171` files / `3.29 MB` for `FITQ 1.0`; `188` files / `3.17 MB` for `FITQ 2.0`, `0` unrelated models/formats) so users and AI assistants can build locally without cloning the full multi-model repository.
- **Muse Glimmer 1.5 forced `tool_choice` fix (#5):** single-function forced `tool_choice` (`{"type":"function",...}` or single-tool `"required"`) now constrains generation strictly to the function JSON arguments object, and multi-tool `"required"` uses a grammar-constrained `{"name", "arguments"}` schema instead of leaking the function name into argument values.
- **Windows `quant_fitq20` DLL link & adaptive `DFlash-2` CUDA graph priority (#6):** fixes missing `quant_fitq20` linkage in native Windows `hdlab_backend.dll` builds and prioritizes adaptive `DFlash-2` CUDA graph capture cleanly.
- **`--queue-timeout` admission wait & `HDLAB_MAX_TOOLS` (#7):** bounds queue and blocking-pool start waits with a two-way synchronous `Handoff<T>` and cancellation/shutdown-safe slot reclamation (without aborting in-flight prefill after slot reservation), and adds configurable `HDLAB_MAX_TOOLS` (`1..=2048`, default `256`).
- **DeepSeek V4.1 pure-engine baseline:** integrates Wave 21 `deepseek_v41_flash` engine improvements (`DP M16`, `BF16` mHC, weighted decode slots, modular compile guards for DCP/drafter/MXFP/FITQ20).

### Verified Host CI & Standalone Hugging Face `engine/` Pack Builds (`sm_80`, CUDA 13.0, CPU-only Container)

| Verification Target | Result | Measured Details |
|---|---|---|
| Full workspace host CI (`.github/workflows/ci.yml`) | **pass** | `check_features_sync` (`--self-test` + sync), `test_modular_cards` (`5/5`), `check_tier2_isolation` (`51` files), `check_spill_and_regs` (`11` pass / `67` reject), `ci/test_native.sh`, `cargo test --workspace --locked` (**`464 / 464` pass**, `0` ignored, `0` warnings) |
| HF `FITQ 1.0` standalone `engine/` (`public/muse_glimmer15_fitq10`) | **pass** | `171` files (`3.29 MB`, `0` leaks, `manifest=ok`), `15` TUs, `libhdlab_backend.so` **`9.38 MB`** (`cuBLAS=0`, `symbols=[]`, `strings=[]`), `hdlab-serve`/`hdlab-worker --self-test` & `--audit-dir` pass |
| HF `FITQ 2.0` standalone `engine/` (`public/muse_glimmer15_fitq20`) | **pass** | `188` files (`3.17 MB`, `0` leaks, `manifest=ok`), `16` TUs, `libhdlab_backend.so` **`18.11 MB`** (`cuBLAS=0`, `symbols=[]`, `strings=[]`), `hdlab-serve`/`hdlab-worker --self-test` & `--audit-dir` pass |

---

## `v0.92.2` — 8 GB Planner Diagnostics, Windows State-Slot Recycling, and Muse Glimmer 1.5 Reasoning & Effort Fixes

Key fixes since `v0.92.1`:
- **8 GB planner shortfall diagnostics & `n_pm` auto-fit sync (#1):** enriches `"minimum context and concurrency do not fit"` errors with limiting-rank `min_context`, resident slot breakdown (`active+pm+transit`), required vs. available KV pages/tokens, estimated max `min_context`, fixed/guard MiB, and backend error detail; shrinks unpinned `n_pm` to `0` under `<= 9 GiB` auto-fit and propagates effective `pm_slots` over the 72-byte worker `READY` handshake so gateway admission and semaphore sizing stay synchronized.
- **Windows 11 NTFS `punch_hole` error 87 cache-starvation fix (#2):** decouples logical state-slot reuse from physical hole-punching in `VramPrefixCache` so dead slots whose reclaim fails are recycled safely on subsequent `SAVE`s without violating the host RAM budget (plus bounded live-eviction fallback when over budget and rate-limited `Puncher` error/recovery logging).
- **Muse Glimmer 1.5 channel-level `reasoning_tokens` & output hardening (#3):** replaces `</think>`-only counting with a token-level `GlimmerPhase` state machine (`Header`/`SelfReasoning`/`User`/`Commentary`/`Tool`) executed across both `consume_draw` and deferred `finish_text`, aligns streaming/buffered `logprobs` byte spans across suppressed special delimiters and malformed ATEM markup, isolates `LangGuard` to `User`/`Commentary`, fixes exact `to=` recipient parsing, and restricts Glimmer framing to chat requests (`/v1/completions` streaming fixed).
- **Muse Glimmer 1.5 `reasoning_effort` normalization & direct-answer prefill (#4):** fixes `"off"`/`"none"`/`"minimal"` falling through to strength `512` (`minimal` -> `low(8)`; `"off"`/`"none"` and top-level/nested `enable_thinking=false` disable thinking consistently across Glimmer and ChatML; unknown strings fall back to server defaults), escapes tool names/keys and rejects duplicate `tool_call_id`s, and prefills `<|start|>assistant to=user<|message|>` on plain chat / `json_schema` requests when thinking is disabled (keeping `Reasoning strength: 8.` in-distribution and skipping prefill when `auto_tools` are present).

### Verified Live RTX 3060 (`sm_86`, `FITQ 2.0 t2` + `3L`) & Host Gate Results

| Verification Check | Result | Measured Details |
|---|---|---|
| Host & workspace unit tests | **226 / 226 pass** | `cargo test --workspace --lib --bins`, `0` warnings (`hdlab-core` 32, `hdlab-serve` 93+4+2, `hdlab-worker` 95) |
| #1 8 GB shortfall diagnostics & auto-fit | **pass** | Shortfall reports exact `min_context`, `slots=1+0+1=2`, required/available pages & MiB; `<= 9 GiB` auto-fit adjusts `n_active 8->2`, `n_pm 1->0`, `chunk 1024->256`, `guard 512->320` and serves priority `-10` requests `HTTP 200` |
| #3 SSE vs. buffered `reasoning_tokens` parity | **pass** | Exact match (`completion_tokens=18`, `reasoning_tokens=7`); `/v1/completions` streaming clean; `lang_guard=hangul` preserves headers; prefix cache hits (`cached_tokens=320`) |
| #4 Direct-answer prefill A/B (`T=0.0`) | **pass** | `off`/`none`/`enable_thinking=false` -> `rt=0`; code trace `[6, 2, 10, 3]` in `13 tok (rt=0)` vs. `low 142 tok (rt=120)` / `medium 211 tok (rt=189)`; Korean QA in `29 tok (rt=0)` vs. `low 123 tok (rt=72)` / `medium 350 tok (rt=301)`; `auto_tools` + `off` invokes tool cleanly (`finish=tool_calls`); `json_schema` streams valid JSON (`rt=0`) |

---

## `v0.92.1` — 8 GB Auto-Fit, Compact `FITQ 2.0` Profiles & Windows 11 Stability Hardening

Key upgrades since `v0.92.0`:
- **Dedicated 8 GB profiles & `<= 9 GiB` auto-fit:** adds `configs/glimmer15_fitq20_dflash2_tp1_8gb.toml` (`n_active=2, n_pm=0, chunk_tokens=256, draft_verify_row_budget=32, guard_bytes=320 MiB`), tightens `configs/glimmer15_fitq20_tp1_8gb.toml` (`guard_bytes=256 MiB`), and unlocks automatic `n_active` / `chunk_tokens` / `guard_bytes` shrink synced over the worker `READY` handshake so even 12 GB+ `auto` profiles boot cleanly on 8 GB GPUs with zero `fit` errors.
- **Windows 11 WDDM / TDR hardening:** gates both `prepare_decode_graphs` and `draft.prepare_graphs` against DXGI local VRAM headroom (`available_memory`), extends `graph_guard` to NoDraft Glimmer (`256 MiB`), skips CUDA graph capture when Windows `--guard-bytes < 128 MiB`, and yields periodically during 52-layer Win32 long-context prefill to prevent 2-second WDDM TDR resets.
- **Solo-slot watermark relief & `FITQ 2.0` scratch reduction:** removes multi-tenant 20% KV watermark lockup on single-slot (`n_active=1`) live workers, wires `--long-context-tokens` into `KvAdmission`, and eliminates `5x` `draft_input` over-allocation in `FITQ 2.0` `LinearScratch` (`-76.4 MiB` at `chunk=1024`, `-19.1 MiB` at `chunk=256`).

### Verified Windows 8 GB VRAM-Cap Simulation on Physical RTX 3060 (`sm_86`, `FITQ 2.0 t2`)

| Case | Usable Cap | Sealed `W / S / F / P` (MiB) | Sealed KV (`max_model_len`) | `max_concurrency` | Verification |
|---|---:|---|---:|---:|---|
| `glimmer15_fitq20_dflash2_tp1_8gb.toml` + `3L`, `--slots 1` | `7,587 MiB` | `6,268.1 / 90.5 / 137.4 / 768.8` | **`117,440 tok`** (`114.7K`) | `1` | `95%` single-req reserve (`111,440` tok) `HTTP 200` |
| `glimmer15_fitq20_dflash2_tp1_8gb.toml` + `3L`, `--slots 2` | `7,700 MiB` | `6,268.1 / 135.7 / 166.3 / 807.3` | **`123,328 tok`** (`120.4K`) | `2` | `HTTP 200`, `0` spills |
| `glimmer15_fitq20_dflash2_tp1_auto.toml` + `3L` *(zero flags)* | `7,587 MiB` | `6,268.1 / 181.0 / 195.3 / 619.6` | **`94,656 tok`** (`92.4K`) | `2` *(auto `8->2`)* | Auto-fit `chunk 1024->256`, `guard 512->320`, `HTTP 200` |
| `glimmer15_fitq20_tp1_8gb.toml` *(NoDraft)*, `--slots 1` | `7,500 MiB` | `5,931.6 / 90.5 / 56.8 / 1,164.7` | **`177,920 tok`** (`173.8K`) | `1` | `95%` single-req reserve (`168,896` tok) `HTTP 200` |
| `glimmer15_fitq20_tp1_8gb.toml` *(NoDraft)*, `--slots 2` | `7,600 MiB` | `5,931.6 / 135.7 / 58.0 / 1,218.3` | **`186,112 tok`** (`181.8K`) | `2` | `256 MiB` graph guard, `HTTP 200` |

---

## `v0.92.0` — Adaptive `DFlash-2` (`k=15/7/3` + `ddtree`), `FITQ 2.0` `M<=16` Speedup & Streaming `vision_fq4`

Key upgrades since `v0.91.0`:
- **Adaptive tile-aligned `DFlash-2` depth tuning (`k=15/7/3` + `ddtree`):** `AdaptiveDraftController` measures live per-depth `tok/s` (`(1 + accept) / cost`) and automatically promotes up to `k=15` or steps down to `k=7`/`3`/plain per GPU, drafter, concurrency, and request without hardcoded low ceilings.
- **`FITQ 2.0` `DFlash-2` `k=15` acceleration:** SM80 `M<=16` 64-register streaming path, drafter weight repack, `plain8` Tensor Core GEMM, and fused drafter SwiGLU bring `FITQ 2.0` `k=15` verify latency within `~11%` of `FITQ 1.0`.
- **Full CLI runtime flags & `1M` context cap:** lifts the `131K` per-request cap to `1M` (`--max-model-len` auto-scales to `min(native, KV pool)`) and exposes `--drafter`, `--draft-k`, `--draft-tree`, `--vision`, `--vision-mode`, prefix-cache, and sampling flags directly on `hdlab-serve`.

### Verified Same-Engine RTX 3060 Comparison (`FITQ 1.0 t2` vs. `FITQ 2.0 t2`, `ddtree`, `k=15` Adaptive)

Same 6 bilingual KO/EN prompts (`960` generated tokens, `HDLAB_GLIMMER_GRAPH=1`, `slots=2`, `64K` KV pool):

| Target + Drafter (`ddtree`) | Temp | Live Accept (`tok/step`) | `k=15` Step Time | All (`tok/s`) | KO (`tok/s`) | EN (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| `FITQ 1.0 t2` + `t2-only-3l-kor` | `0.0` | `2.30` (`3.30`) | `31.3 ms` | `116.7` | `110.1` | `124.0` |
| **`FITQ 2.0 t2` + `drafters/3l`** | `0.0` | **`2.31` (`3.31`)** | `34.8 ms` | **`107.8`** | `104.2` | `111.7` |
| `FITQ 1.0 t2` + `t2-only-3l-kor` | `0.6` | `2.04` (`3.04`) | `31.3 ms` | `104.6` | `102.5` | `106.7` |
| **`FITQ 2.0 t2` + `drafters/3l`** | `0.6` | **`1.94` (`2.94`)** | `34.8 ms` | **`96.9`** | `97.9` | `96.0` |
| `FITQ 1.0 t2` + `t2-only-5l-kor` | `0.0` | `3.32` (`4.32`) | `33.2 ms` | `146.2` | `139.9` | `153.2` |
| **`FITQ 2.0 t2` + `drafters/5l`** | `0.0` | **`3.71` (`4.71`, `+11.7%`)** | `36.8 ms` | **`143.5`** | **`141.0`** | `146.0` |
| `FITQ 1.0 t2` + `t2-only-5l-kor` | `0.6` | `2.62` (`3.62`) | `33.2 ms` | `123.4` | `123.6` | `123.2` |
| **`FITQ 2.0 t2` + `drafters/5l`** | `0.6` | **`3.12` (`4.12`, `+19.0%`)** | `36.8 ms` | **`123.5`** | **`130.0`** | `117.7` |

- **8 GB VRAM cap + Streaming `vision_fq4` (RTX 3060, `--max-vram 8g --context 64k --slots 2`, `3l`):** `vision_w = 0 MiB` (permanent GPU), `scratch = 89.5 MiB` (`214` transient KV tail pages), `serve_peak = 6,999.7 MiB`, total process VRAM `7,283 MiB` before and after multi-image Korean inference (`1.09–1.18 s`).

---

## Verification summary

| Check | Result | Notes |
|---|---|---|
| External GPU math libraries | pass (`0`) | `ldd libhdlab_backend.so` links `libcudart` only; `dumpbin /dependents hdlab_backend.dll` links `KERNEL32.dll` + MSVC CRT only (`0` `cuBLAS`/`cuBLASLt`) |
| CUDA build & spill gate (`sm_80;sm_86;sm_120`) | pass | `nvcc 13.0` (`sm_80;sm_86`, 2,106 kernels) and `nvcc 13.1` (`sm_120` native Windows, incl. 40/40 `Code::t2` fastpath kernels): `0` warnings, `STACK:0 LOCAL:0`, `ODD_DESC_UR_COUNT = 0` |
| Custom BF16/INT8 TC parity | pass | `test_bf16_tc_gemm` + 14,208-config adversarial sweep (`sm_80` + `sm_86`, `202048x6656` `lm_head`, NaN/canary guards): `0` failures; `hc_down_i8_tc_kernel` 9-shape bit-exact INT32 parity |
| Arena & post-seal guard | pass | `post_seal_alloc_calls = 0` across all `Qwen 3.8` (`F_mib = 78.3 MiB <= 96 MiB`) and `Muse-Glimmer 1.5` runs (`0 B` WDDM paging on Windows 11, DXGI `NonLocal` flat after init) |
| GPU parallel sampling differential test | pass | `1,670 / 1,670` core cases + `16` full-202K-vocab cases (incl. `temperature = 1e-38`, grammar masks, logprobs, DFlash-2 verify RNG offsets) across `Qwen 3.8` and `Muse-Glimmer 1.5` |
| `Qwen 3.8` GPU parity (`gdn32`, `prod`, `graph`) | pass | `cosine_sim = 1.000000000`, 48-layer FITQ + MTP max KL `6.3e-6` (`top-1 10/10`), CUDA Graph decode / VerifyChain / DSpark replay `0-diff` |
| `Muse-Glimmer 1.5` GPU parity (`RhtInt8Kv`) | pass | `BF16` `cos = 0.99997509` (`Greedy8 8/8`, 0 `cuBLASLt`); `t4` `cos = 0.99960271` (`8/8`); `W4A8` `cos = 0.99732650` (`8/8`); `t3` `cos = 0.99800855` (`4/8`) |
| Host & workspace tests | pass | Linux & Windows 11 `cargo test --workspace --locked` (`173/173`, `0` warnings, incl. batched single-pass `DFlash-2` and adaptive recovery tests), CTest (`11/11` Linux, `9/9` Windows), Tier-2 isolation (`40/40`) |
| Quality & serving stress gate (`Qwen 3.8`) | pass | `8/8` coding/math/reasoning/Korean/JSON match, `16K`/`64K` needle JSON, `/health` max `1.31 ms`, mid-prefill cancel reclaim `614 ms`, `0` failures in 487 probes |

## Muse-Glimmer 1.5 (30B, text-only)

Hardware and setup:
- RTX 5080 16 GB (Windows 11 native, `sm_120`, 84 SMs, `15.92 GiB` VRAM, `960 GB/s` GDDR7, `DXGI Local Budget = 15,947.8 MB`, `0 B` WDDM paging; WSL2 WDDM results also included below for comparison).
- RTX 3060 12 GB (Linux, `sm_86`, 28 SMs, `11.68 GiB` reported VRAM, `360 GB/s` GDDR6, `100 KB` shared mem/SM).
- Ampere 80 GB (Linux, `sm_80`, 128 SMs, `79.30 GiB` HBM, `2,211.8 GB/s`).
- Common flags: `RhtInt8Kv` default (`S_slot = 50.27 MiB`, or `42.73-45.25 MiB` in `DFlash-2` draft mode), `HDLAB_GLIMMER_HOST_EMBED=1` (auto on `<= 20 GiB` GPUs; keeps `2.505 GiB` BF16 `embed_tokens` in host RAM), `HDLAB_DFLASH2_HOST_CODEBOOK=1` (`cb1`, moves `100.20 MiB` `DFlash-2` codebooks to pinned zero-copy host RAM, freeing `+15,296` global KV tokens), `HDLAB_GLIMMER_GRAPH=1`, `post_seal_alloc_calls = 0`.
- Target checkpoints: `t3` (`3.053 bpw` active, `9.424 GiB` GPU weights), `t4` (`4.205 bpw` active, `12.980 GiB` GPU weights), `W4A8` (`fractional_q4`, `13.38 GiB` target / `15.01 GiB` with drafter), `BF16` (`57.05 GiB` with drafter).
- `DFlash-2` companion drafters (`0` 2D BF16 matmuls): `t4` (`1,426.8 MiB` / `1.393 GiB`), `t3` (`1,122.1 MiB` / `1.096 GiB`), `t2.5` (`969.7 MiB` / `0.947 GiB`), `t2` (`817.4 MiB` / `0.798 GiB`), `t2-ldlq` (`817.4 MiB` / `0.798 GiB`, LDLQ-calibrated default for 12/16 GB GPUs), `t2-ldlq-fc4` (`870.2 MiB` / `0.850 GiB`).
- NoDraft decode uses `P=16` prompt + steady-state decode; `P=512`/`P=1024` prefill reports TTFT; greedy `DFlash-2` sweeps run 64 generated tokens/user at draft depth up to 15 with 100% lossless exact-match verification.

### RTX 5080 16 GB (native Windows 11, `sm_120`, zero WSL2, `0 B` WDDM paging)

Native Windows 11 build (MSVC 14.44 + Ninja + CUDA 13.1, zero external NVIDIA DLLs). Cold NVMe `Init+Seal` drops from `71-97 s` (WSL2) to `9.5-14.6 s` (`6-7x` faster). `DXGI NonLocal` rises only by the intentional `100.20 MiB` pinned host-mapped codebooks (`W_draft`) + `~2 MiB` embed staging (`F`), then remains flat (`+0 B`) across `C -> S -> P -> seal -> bench`.

#### `t4` target (`12.98 GiB`) + `DFlash-2` drafter comparison (`CUDA_MODULE_LOADING=LAZY`, `chunk=128`, `cb1`)

| Drafter (`cb1` host-RAM CB) | Cold load | Total GPU `W` | Shared KV (`C=4`) | `C=1` (`tok/s` / `acc`) | `C=2` (`tok/s`, `per_u` / `acc`) | `C=3` (`tok/s`, `per_u` / `acc`) | `C=4` (`tok/s`, `per_u` / `acc`) |
|---|---:|---:|---:|---|---|---|---|
| `t2` (no LDLQ, pre-fastpath) | 14.2 s | 14,022 MiB | 81,088 tok | 257.67 / 6.000 | 425.91 (213.0/u) / 5.632 | 457.30 (152.4/u) / 6.000 | 555.55 (138.9/u) / 6.000 |
| `t3` (`1,122 MiB`) | 14.3 s | 14,326 MiB | 35,840 tok | 339.58 / 8.000 | 613.69 (306.8/u) / 8.000 | 638.81 (212.9/u) / 7.591 | 782.50 (195.6/u) / 7.690 |
| `t4` (`cb0` ref, `1,428 MiB`) | 14.9 s | 14,733 MiB | 1,920 tok (`C=1`) | 336.51 / 8.000 | OOM | OOM | OOM |
| `t2-ldlq` (`817 MiB`, fastpath) | 14.3 s | 14,022 MiB | 82,304 tok | 403.75 / 9.500 | 755.91 (378.0/u) / 9.500 | 725.95 (242.0/u) / 8.947 | 880.39 (220.1/u) / 8.692 |
| `t2-ldlq-fc4` (`+52.8 MiB`) | 14.1 s | 14,075 MiB | 72,832 tok | 389.09 / 9.500 | 709.24 (354.6/u) / 9.500 | 685.54 (228.5/u) / 8.947 | 824.40 (206.1/u) / 8.692 |

On the unified zero-`cuBLASLt` build (`n_active=4`, `69,184` KV tokens, `Init=14.63 s`, `cos=0.99960271`, `Greedy8 8/8`, `DXGI NonLocal=76 MiB`): `t4 + t2-ldlq` measures `C=1` `397.44 tok/s` (`9.500`), `C=2` `749.10 tok/s`, and `C=4` `982.30 tok/s` (`245.6/u`, `256/256` lossless).

#### `t4` target + `DFlash-2 t2-ldlq` (`cb1`, fastpath) high-concurrency sweep (`C=1..10`, 100% lossless greedy)

| Concurrency | Arena config (`chunk` / `logits_rows`) | Shared KV capacity | Total (`tok/s`) | Per-user (`tok/s`) | `mean_accepted` | `tokens/step` | Greedy match |
|---|---|---:|---:|---:|---:|---:|---|
| `C=1` | `n_active=4, chunk=128, logits=64` | 82,304 tok | 403.75 | 403.75 | 9.500 | 10.500 | 64/64 |
| `C=2` | `n_active=4, chunk=128, logits=64` | 82,304 tok | 755.91 | 377.95 | 9.500 | 10.500 | 128/128 |
| `C=4` | `n_active=4, chunk=128, logits=64` | 82,304 tok | 880.39 | 220.10 | 8.692 | 9.692 | 256/256 |
| `C=6` | `n_active=8, chunk=128, logits=128` | 57K+ (`C=6`) / 34,304 (`C=8`) | 952.90 | 158.82 | 8.000 | 9.000 | 384/384 |
| `C=8` (16 GB peak) | `n_active=8, chunk=128, logits=128` | 34,304 tok | 1,215.38 | 151.92 | 7.690 | 8.690 | 512/512 |
| `C=10` (`128+32` tail split) | `n_active=10, chunk=160, logits=160` | 7,168 tok | 1,089.16 | 108.92 | 7.630 | 8.630 | 640/640 |

With `Code::t2` fastpath kernels active, pure `t2-ldlq` (`817.4 MiB`) outperforms `t2-ldlq-fc4` even at `C=8` (`1,215.38` vs `1,207.21 tok/s`) while preserving `+8,192` more KV tokens (`34,304` vs `26,112`, `+31%`). Because `t4` tracks the BF16 teacher more closely than `t3`, `t2-ldlq` reaches `mean_acc = 9.500 (C=1) / 8.692 (C=4)` on `t4` vs `6.875 / 6.000` on `t3`.

#### `t3` target (`9.42 GiB`) + `DFlash-2` drafter comparison (`CUDA_MODULE_LOADING=EAGER`, `chunk=128`, `n_active=4`, `cb1`)

| Drafter (`cb1` host-RAM CB) | Cold load | Total GPU `W` | Shared KV (`C=4`) | `C=1` (`tok/s` / `acc`) | `C=2` (`tok/s`, `per_u` / `acc`) | `C=3` (`tok/s`, `per_u` / `acc`) | `C=4` (`tok/s`, `per_u` / `acc`) |
|---|---:|---:|---:|---|---|---|---|
| `t2` (no LDLQ, pre-fastpath) | 9.9 s | 10,369 MiB | 545,792 tok | 283.18 / 5.300 | 452.62 (226.3/u) / 5.000 | 465.74 (155.3/u) / 4.906 | 559.07 (139.8/u) / 4.727 |
| `t3` | 9.8 s | 10,674 MiB | 500,544 tok | 326.71 / 6.000 | 557.22 (278.6/u) / 5.632 | 558.39 (186.1/u) / 5.750 | 651.86 (163.0/u) / 5.632 |
| `t2-ldlq` (fastpath) | 9.5 s | 10,369 MiB | 547,328 tok | 373.28 / 6.875 | 615.02 (307.5/u) / 6.412 | 601.51 (200.5/u) / 6.269 | 700.63 (175.2/u) / 6.000 |
| `t2-ldlq-fc4` (`+52.8 MiB`) | 10.1 s | 10,422 MiB | 537,536 tok | 355.62 / 6.875 | 570.37 (285.2/u) / 6.412 | 563.82 (187.9/u) / 6.269 | 661.52 (165.4/u) / 6.000 |

Live native Windows HTTP server (`hdlab-serve.exe`, `t4 + t2-ldlq`, `n_active=4`, `host_codebooks=1`, single-pass batched `DFlash-2` verify): `15,168 / 16,303 MiB` VRAM (`810 MiB` free), `56,704` KV tokens, `165.4 tok/s` greedy chat; on 1.7K-2.1K unique Korean prose (`temperature=0.75`, `0%` prefix cache): `92.7-109.6 tok/s` (`C=1`, `ITL p99 38 ms`), `71.0 tok/s/u` (`C=2`, `104.2` agg, `+68%` over NoDraft), `50.5 tok/s/u` (`C=3`, `114.0` agg, `+51%`), and `44.9 tok/s/u` (`C=4`, `136.8` agg, `+38%` over NoDraft / `+47%` over serial verify, `ITL p99 108 ms`, `81.8%` KV free).

### RTX 3060 12 GB (`t3`, Linux, `sm_86`)

#### `t3` + `DFlash-2` drafter quantization & host-RAM codebook offload (`chunk=128`, `guard=256 MiB`)

| Drafter + mode | Total GPU `W` | `C=1` (`tok/s` / `acc` / KV) | `C=2` (`tok/s` / `acc` / KV) | `C=3` (`tok/s` / `acc` / KV) | `C=4` (`tok/s` / `acc` / KV) |
|---|---:|---|---|---|---|
| `t4` (`cb0`, VRAM CB) | 11,080 MiB | 159.55 / 6.875 / 16,704 | 211.75 (105.9/u) / 6.412 / 16,704 | 217.96 (72.7/u) / 6.269 / 5,376 | OOM |
| `t4` (`cb1`, RAM CB) | 10,980 MiB | 159.13 / 6.875 / 43,264 | 211.44 (105.7/u) / 6.412 / 32,000 | 217.56 (72.5/u) / 6.269 / 20,672 | 252.94 (63.2/u) / 6.000 / 8,448 |
| `t3` (`cb1`, RAM CB) | 10,674 MiB | 149.98 / 6.000 / 90,048 | 206.10 (103.1/u) / 6.000 / 78,720 | 215.08 (71.7/u) / 6.000 / 67,392 | 252.60 (63.2/u) / 5.811 / 55,168 |
| `t2.5` (`cb1`, RAM CB) | 10,522 MiB | 116.67 / 5.300 / - | 166.29 (83.1/u) / 5.300 / - | 170.20 (56.7/u) / 5.300 / 89,088 | 200.86 (50.2/u) / 5.146 / 76,864 |
| `t2` (no LDLQ, `cb1`) | 10,369 MiB | 122.30 / 5.300 / - | 158.17 (79.1/u) / 5.000 / - | 170.32 (56.8/u) / 4.906 / 112,640 | 199.82 (50.0/u) / 4.727 / 100,416 |
| `t2-ldlq` (`cb1`, fastpath) | 10,369 MiB | 166.70 / 6.875 / 107,776 | 222.68 (111.3/u) / 6.412 / 107,776 | 228.90 (76.3/u) / 6.269 / 107,776 | 267.63 (66.9/u) / 6.000 / 107,776 |
| `t2-ldlq-fc4` (`cb1`) | 10,422 MiB | 152.89 / 6.875 / 92,160 | 198.57 (99.3/u) / 6.412 / 92,160 | 204.64 (68.2/u) / 6.269 / 92,160 | 239.67 (59.9/u) / 6.000 / 92,160 |

`t2-ldlq` (`cb1`, `0.798 GiB`) matches `t4` acceptance identically (`6.875 / 6.412 / 6.269 / 6.000`) on 100% lossless greedy verification (`64/64` through `256/256`) while outperforming `t4` at every concurrency level and providing `12.8x` more shared KV (`107,776` vs `8,448` tokens at `C=4`).

#### `t3` NoDraft sweep (`W = 9,651.3 MiB`, `F = 186.2 MiB`, `n_active = 30`, `kv_pages = 611` / `39,104 tok`)

| Batch | Step (ms) | Total (`tok/s`) | Per-user (`tok/s`) | Notes |
|---:|---:|---:|---:|---|
| `B=1` | 34.18 | 29.26 | 29.26 | `lm_head` 64-row tail streaming (`2.04 ms` vs `4.43 ms` before) |
| `B=4` | 34.85 | 114.77 | 28.69 | |
| `B=8` | 36.64 | 218.37 | 27.30 | |
| `B=12` | 37.96 | 316.12 | 26.34 | |
| `B=16` | 39.39 | 406.16 | 25.39 | |
| `B=24` | 52.99 | 452.90 | 18.87 | Crosses `M=16` tile boundary |
| `B=30` | 56.14 | 534.40 | 17.81 | 12 GB graph-enabled max (`n_active=32` exceeds budget) |

`P=512` prefill TTFT: `368.97 ms` (`1,387.6 tok/s`).

### Ampere 80 GB (`FITQ 1.0 t4`, `W4A8`, `BF16`, Linux, `sm_80`)

Adaptive `DFlash-2` concurrency sweep (`draft_verify_row_budget = 256` for `t4`, `128` for `W4A8`; `draft_confidence_threshold = 0.30`; all runs `post_seal_alloc_calls = 0`, 100% greedy match):

| Format | `W_mib` / KV tokens | NoDraft `B=1` | `DFlash-2` `C=1` (single / adapt) | `C=4` | `C=16` | `C=32` | `C=64` |
|---|---|---:|---:|---:|---:|---:|---:|
| `FITQ 1.0 t4` + `DFlash-2 t4` | `17,298 MiB` / `8,583,744 tok` | 66.61 | 405.36 / 304.40 | 670.75 | 1,171.63 | 1,625.30 | 1,694.13 |
| `W4A8` (`fractional_q4`) + `DFlash-2` | `15,369 MiB` / `9,206,784 tok` | 84.98 | 486.43 / 296.11 | 573.14 | 894.55 | - | - |
| `BF16` + `DFlash-2` | `58,416 MiB` / `2,992,064 tok` | 33.76 | 217.23 | 460.04 | - | - | - |

NoDraft batch sweeps on Ampere 80 GB (`post_seal_alloc_calls = 0`):

| Format | `B=1` | `B=8` | `B=16` | `B=32` | `B=64` | `B=128` | `P=512` (`tok/s`) | `P=1024` (`tok/s`) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `W4A8` (`fractional_q4`) | 91.31 | 555.65 | 917.47 | 1,311.15 | 1,923.96 | 2,243.34 | 3,783.9 | 3,980.4 | `Init = 3.80 s`, `KV = 8.75M tok` |
| `BF16` (0 `cuBLASLt`, custom `bf16_tc`) | 34.74 | 226.7 | 436.7 | - | - | - | 2,698.0 | 2,885.0 | `Init = 14.34 s` (`2.5x` faster vs `36.39 s` `cuBLASLt`), `F = 230.5 MiB` (`-16 MiB`), `cos = 0.99997509` |
| `BF16` (`DFlash-2` target sweep) | 33.76 | 226.78 | 450.32 | 796.59 | 1,482.29 | - | 4,008.9 | - | `C=8` `DFlash-2`: `573.42 tok/s` (`71.7/u`) |

### RTX 5080 16 GB (WSL2 WDDM reference, `sm_120`)

`t3` NoDraft sweep (`W = 9,651.3 MiB`, `KV = 157,440 tok` at `n_active=48`, `39,104 tok` at `n_active=80`; direct `IMMA128` dispatch for `M >= 65`):

| Batch | Step (ms) | Total (`tok/s`) | Per-user (`tok/s`) | Notes |
|---:|---:|---:|---:|---|
| `B=1` | 14.49 | 69.02 | 69.02 | |
| `B=4` | 14.90 | 268.47 | 67.12 | |
| `B=8` | 15.11 | 529.57 | 66.20 | |
| `B=16` | 15.79 | 1,013.23 | 63.33 | |
| `B=24` | 18.96 | 1,265.83 | 52.74 | |
| `B=32` | 18.91 | 1,691.97 | 52.87 | |
| `B=48` | 30.51 | 1,573.01 | 32.77 | |
| `B=64` | 32.54 | 1,966.69 | 30.73 | Last batch `>= 30 tok/s/user` |
| `B=72` | 40.67 | 1,770.52 | 24.59 | Crosses `< 30 tok/s/user` |
| `B=80` | 39.76 | 2,011.90 | 25.15 | Exceeds `2,000 tok/s` (`+16.4%` with direct `IMMA128`) |

`P=512` prefill TTFT: `98.30 ms` (`5,208.8 tok/s`).

`t3` + `DFlash-2` drafter comparison on WSL2 (`chunk=128`, `n_active=4`, `guard=512 MiB`, `post_seal_alloc_calls=0`):

| Drafter + mode | Total GPU `W` | Shared KV (`C=4`) | `C=1` (`tok/s` / `acc`) | `C=2` (`tok/s`, `per_u` / `acc`) | `C=4` (`tok/s`, `per_u` / `acc`) |
|---|---:|---:|---|---|---|
| `t4` (`cb0`, VRAM CB) | 11,080 MiB | 427,840 tok | 354.96 / 6.875 | 540.39 (270.2/u) / 6.412 | 661.21 (165.3/u) / 6.000 |
| `t4` (`cb1`, RAM CB) | 10,980 MiB | 443,136 tok | 314.47 / 6.875 | 548.30 (274.2/u) / 6.412 | 648.49 (162.1/u) / 6.000 |
| `t3` (`cb1`, RAM CB) | 10,674 MiB | 489,856 tok | 268.40 / 6.000 | 444.28 (222.1/u) / 5.632 | 607.29 (151.8/u) / 5.632 |
| `t2.5` (`cb1`, RAM CB) | 10,522 MiB | 511,552 tok | 262.71 / 5.300 | 475.53 (237.8/u) / 5.300 | 555.83 (139.0/u) / 5.146 |
| `t2` (no LDLQ, `cb1`) | 10,369 MiB | 535,104 tok | 231.21 / 5.300 | 440.55 (220.3/u) / 5.000 | 529.12 (132.3/u) / 4.727 |
| `t2-ldlq` (`cb1`, RAM CB) | 10,369 MiB | 535,104 tok | 337.02 / 6.875 | 541.88 (270.9/u) / 6.412 | 648.91 (162.2/u) / 6.000 |
| `t2-ldlq-fc4` (`cb1`) | 10,422 MiB | 526,848 tok | 329.67 / 6.875 | 543.38 (271.7/u) / 6.412 | 621.13 (155.3/u) / 6.000 |

`t4` NoDraft sweep on WSL2 (`W = 13,303.8 MiB`, `F = 186.7 MiB`, `n_active = 32`, `KV = 39,104 tok`):

| Batch | Step (ms) | Total (`tok/s`) | Per-user (`tok/s`) | Notes |
|---:|---:|---:|---:|---|
| `B=1` | 18.87 | 52.98 | 52.98 | `BF16 KV` control: `53.92 tok/s` (`KV = 20,160 tok`) |
| `B=4` | 19.28 | 207.43 | 51.86 | |
| `B=8` | 19.54 | 409.44 | 51.18 | |
| `B=12` | 19.38 | 619.08 | 51.59 | |
| `B=16` | 19.94 | 802.25 | 50.14 | |
| `B=24` | 22.50 | 1,066.70 | 44.45 | |
| `B=32` | 23.35 | 1,370.67 | 42.83 | Peak clean WSL2 throughput (`n_active=40+` hits WDDM paging) |

`P=512` prefill TTFT: `96.88 ms` (`5,285.1 tok/s`; `BF16 KV` control: `96.38 ms`, `5,312.4 tok/s`). Under WSL2 with `CUDA_MODULE_LOADING=LAZY` + `cb1`, `t4 + t2-ldlq` fits up to `C=2` (`C=1` `381.24 tok/s`, `12,352` KV; `C=2` `679.69 tok/s`, `1,024` KV); native Windows 11 removes the WSL2 reservation overhead and scales to `C=8` (`1,215.38 tok/s`, `34,304` KV) and `C=10` (`1,089.16 tok/s`).

### Stochastic sampling (`temperature = 0.75`, `top_p = 0.95`) with GPU parallel sampler

Batched GPU parallel sampling (`launch_sample_parallel`, preallocated before seal: `+2.67 MiB` at 64 logit rows / `+7.18 MiB` at 256 rows, `post_seal_alloc_calls = 0`) removes per-row host logit copies and CPU sorting for stochastic, logprobs, and grammar-masked decoding:

| Hardware / OS | Format | Before (CPU fallback) | After (GPU parallel sampler) | Gain / Notes |
|---|---|---:|---:|---|
| Ampere 80 GB (Linux) | `W4A8` + `DFlash-2` | 19.5 tok/s | 127.0 tok/s | `6.5x` (`temp = 0.75`, 128 tok) |
| Ampere 80 GB (Linux) | `FITQ 1.0 t4` + `DFlash-2` | 18.5 tok/s | 106.3 tok/s | `5.8x` (`temp = 0.75`, 128 tok) |
| Ampere 80 GB (Linux) | `BF16` + `DFlash-2` | 16.4 tok/s | 47.6 tok/s | `2.9x` (`temp = 0.75`, 128 tok) |
| RTX 5080 16 GB (Windows 11) | `FITQ 1.0 t4` + `DFlash-2 t2-ldlq` | ~18 tok/s | 109.6 tok/s (`C=1`) / 106.0 agg (`C=4`) | 1.7K-2.1K unique Korean prose (`ITL p99 38 ms` at `C=1`, `77 ms` at `C=4`, `81.7%` KV free) |
| RTX 3060 12 GB (Linux) | `FITQ 1.0 t3` + `DFlash-2 t2-ldlq` | 15.8 tok/s | 43.0 tok/s (`C=1`) | 1.7K unique Korean prose (`TTFT 1.45 s`, `ITL p99 85 ms`, `97.1%` KV free) |

### Stochastic multi-user serving load test (Korean prose, `temperature = 0.75`, `0%` prefix cache)

End-to-end streaming SSE concurrency load tests using unique `1.6K-3.6K` token Korean prose prompts (`384` output tokens, `temperature = 0.75`, `top_p = 0.95`, `0%` prefix-cache hit) with GPU parallel sampling (`launch_sample_parallel`) and multi-slot batched `DFlash-2` worker scheduling:

| Hardware / Format | `draft_auto_max_active` | `C=1` (`User p50`) | `C=2` (`User p50`) | `C=4` (`User p50`) | `C=8` (`User p50`) | `C=16` (`User p50`) | `>= 30 tok/s/u` locked slots (KV capacity) |
|---|---:|---:|---:|---:|---:|---:|---|
| Ampere 80 GB (`W4A8` + `DFlash-2`, adaptive) | `16` (auto) | 143.3 tok/s | 78.5 tok/s | 63.2 tok/s | 42.6 tok/s | 32.5 tok/s (`213.3` E2E agg) | `16` slots (`9.44M` KV tok) |
| Ampere 80 GB (`FITQ t4` + `DFlash-2 t4`) | `8` | 137.0 tok/s | 82.6 tok/s | 47.8 tok/s | 34.2 tok/s (`274` pure decode) | 24.7 tok/s (`395` pure decode) | `8` slots (`9.40M` KV tok) |
| RTX 5080 16 GB Win11 (`FITQ t4` + `DFlash-2 t2`) | `4` | 92.7-109.6 tok/s | 71.0 tok/s (`104.2` agg) | 44.9 tok/s (`136.8` agg, `+38%` vs NoDraft) | - | - | `4` slots (`56.7K` KV tok, `0 B` paging) |
| Ampere 80 GB (`BF16` + `DFlash-2`) | `3-4` | 171.9 tok/s | 36.9 tok/s | 27.9 tok/s (`C=3`: 32.5) | 20.1 tok/s | 17.8 tok/s | `3` slots (`3.06M` KV tok) |
| RTX 3060 12 GB (`FITQ t3` + `DFlash-2 t2`) | `2` | 44.2 tok/s | 32.3 tok/s (`45.3` agg, `+65%`) | 20.8 tok/s (`C=3`: 25.0) | - | - | `2` slots (`100.5K` KV tok) |

- Wiring Tier-1 GPU parallel sampling (`launch_sample_parallel`) into `glimmer15_driver.cu` eliminated per-row host logit copies and CPU sorting under `temperature > 0`, improving single-user stochastic throughput by `2.9x-6.5x` (`18.5 -> 106-127 tok/s` on Ampere 80 GB, `ITL p99` `686 -> 34 ms`).
- Single-pass batched `DFlash-2` verify (`draft_k == 0` anchor rows merged into the main verify pass) eliminates the second target forward pass when confidence filtering empties a subset of slots, improving RTX 5080 `C=4` stochastic aggregate throughput from `93.0` to `136.8 tok/s` (`+47%`) and RTX 3060 `C=2` from `28.2` to `45.3 tok/s` (`+61%`).
- Cumulative draft confidence trimming (`draft_cumulative_confidence_threshold` / `HDLAB_DRAFT_CONF_CUM=0.15`, lossless verification) cuts low-yield verify tails, lifting RTX 5080 Korean prose (`temperature=0.75`) from `89.0 -> 95.4 tok/s` (`C=1`, `ITL p99 39 -> 35 ms`), `67.5 -> 94.2 tok/s/u` (`C=2`, `85.9 -> 121.2` agg, `+41%`, `ITL p99 56 -> 47 ms`), and `109.3 -> 126.3` agg (`C=3`, `+16%`, `ITL p99 64 -> 56 ms`), and lifting RTX 3060 `C=2` from `41.9 -> 49.7 tok/s/u` (`+19%`, `ITL p99 120 -> 116 ms`).
- Bucketed empirical adaptive gating (`AdaptiveDraftController`, 3 ms `CHAIN` batch collection ceiling, bucket-wide suppression with direct full-cap recovery probes) automatically matches NoDraft on low-acceptance `C=16` stochastic Korean prose (`21.7 -> 32.5 tok/s/u`, `+50%`, `ITL p99` `283 -> 145 ms`, timeouts `60% -> 2%`) and immediately recovers to `1,128.5 tok/s` (`70.5 tok/s/u`, `81.7%` acceptance, `+65%` over plain decode) on the first probe when workload shifts to high-acceptance `C=16` code completion.

### Muse-Glimmer 1.5 quantization accuracy and DFlash-2 notes

Evaluated against original BF16 on 24 docs x 2,048 tokens (`23,893` assistant-masked scored tokens across 6 domains, `activation_route: a8`, BF16 KV reference; teacher BF16 batch-size floor KL = `0.001214`):

| Metric | `t4` (`4.205 bpw`) | `t3` (`3.053 bpw`) |
|---|---:|---:|
| Forward KL mean (macro) | 0.0312 (0.0248) | 0.0817 (0.0652) |
| Reverse KL mean (macro) | 0.0311 (0.0244) | 0.0881 (0.0695) |
| Top-1 match (equal-domain macro) | 95.91% (96.54%) | 92.26% (93.45%) |
| Top-5 match | 99.67% | 99.15% |
| High-confidence flip rate (`p >= 0.90`) | 0.088% (11 / 12,478) | 0.417% (52 / 12,478) |
| PPL (orig -> quant) | 3.252 -> 3.253 (+0.05%) | 3.252 -> 3.379 (+3.90%) |

- `t3` per-domain ΔPPL: `agentic +0.49%` (`0` HC flips), `stem +0.78%` (`0` HC flips), `structured +1.89%`, `code +2.65%`, `chat +4.88%`, `multilingual +8.19%` (33/52 flips).
- `DFlash-2` verification checks exact token-ID match (`t.token_id == b.toks[row + 1]`) between target draws and greedy draft proposals. Under `temperature > 0` stochastic chat, observed acceptance (`1.2-3.5 tok/step`) is lower than greedy benchmark prompts (`6.0-9.5 tok/step`). Adaptive `draft_verify_row_budget` and `draft_confidence_threshold` cap verify overhead under high concurrency (`C=16..64`).
- `lm_head` tail-64 streaming (`N = 202,048`) reduces profiled (`GRAPH=0`) `lm_head` time on RTX 3060 `t3` from `4.427 ms` to `2.040 ms` (`2.17x`), and on RTX 5080 `t4` (`plain8`) from `1.811 ms` to `1.495 ms` (`-17.4%`).

## Qwen 3.8 Flash-Next (`FITQ 1.0 4.50 bpw`, native `HC Plain8`)

Measurements were collected on a single Ampere 80 GB GPU (`sm_80`, 126 SMs @ 975 MHz, 2,211.8 GB/s HBM, 40 MiB L2, 251.6 TFLOPS BF16, 503.2 TOPS INT8).

### Zero-`cuBLASLt` live serving verification (`HDLAB_FAST_FMAD=ON`)

Custom `bf16_tc` + 3-stage `cp.async` INT8 IMMA `hc_down_i8_tc_kernel` (`F_mib = 78.3 MiB`, `kv_tokens = 553,984`, `0` `cuBLASLt` imports):

| Metric | Previous (`cuBLASLt`, Release) | Current (`0 cuBLASLt`, `FMAD=0`) | Current (`0 cuBLASLt`, Release `FMAD=ON`) |
|---|---:|---:|---:|
| Cold boot to `/health/ready` | 72.62 s | 40.58 s (`-44.1%`) | 27.70 s (`-61.9%`, `2.6x` faster) |
| `C=1` decode (128 tok, `temp=0`) | 110.73 tok/s | 113.02 tok/s (`+2.1%`) | 142.0 tok/s (`+28.2%`) |
| Long prefill (`~3.7-4.0K` tok) | 10,808-10,996 tok/s (`355-361 ms`) | 8,382-8,455 tok/s (strict path) | 11,263 tok/s (`355.1 ms`, `+2.4%`) |
| `C=32` concurrent decode | 1,124.1 tok/s (`35.1/u`) | 1,169.3 tok/s (`+4.0%`) | 1,736.7 tok/s (`54.3/u`, `+54.5%`) |

### CUPTI GPU-only scorecard (`HC Plain8`)

Excludes `ENGINE_HOST_GAP`. The 100% theoretical ceiling is derived from HBM bandwidth and tensor-core limits at the measured active experts per layer.

| Workload | Experts/layer | Actual (`tok/s`) | 50% SOL | 100% ceiling | Total SOL | FITQ SOL | Engine SOL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c=1` decode | 10.0 | 105.8 (9.448 ms) | 187.0 | 373.9 | 28.3% | 31.9% (5.409 ms) | 23.5% (4.039 ms, HC 1.908 ms) |
| `16K c=1` decode | 10.0 | 100.7 (9.933 ms) | 187.0 | 373.9 | 26.9% | 31.2% (5.530 ms) | 21.5% (4.403 ms, HC 1.912 ms) |
| `c=16` decode | 29.7 | 998.6 (16.022 ms) | 1,481.7 | 2,963.4 | 33.7% | 32.3% (9.002 ms) | 35.5% (7.021 ms, HC 3.022 ms) |
| `c=32` decode | 36.9 | 1,654.2 (19.344 ms) | 2,139.6 | 4,279.3 | 38.7% | 31.0% (10.757 ms) | 48.2% (8.587 ms, HC 3.335 ms) |
| `16K` prefill (4096) | 417.1 | 10,820.9 (378.526 ms) | 15,084.8 | 30,169.7 | 35.9% | 36.8% (217.112 ms) | 34.6% (161.414 ms, HC 54.17 ms) |
| `16K` prefill (3752) | 417.1 | 10,556.5 (355.420 ms) | 15,083.8 | 30,167.6 | 35.0% | 35.0% (209.326 ms) | 35.0% (146.094 ms, HC 49.39 ms) |

### End-to-end scorecard (clean host)

| Configuration | `c=1` (`tok/s` / `TTFT` / `p99`) | `c=16` (`tok/s` / `TTFT p50` / `p99`) | `c=32` (`tok/s` / `TTFT p50` / `p99`) | `16K` prefill (`tok/s` / `TTFT`) | `64K` prefill (`tok/s` / `TTFT`) | `W_mib` / KV tokens |
|---|---|---|---|---|---|---|
| NoDraft `HC Plain8` | 110.67 / 48.1 ms / 9.59 ms | 850.46 / 189.2 ms / 19.89 ms | 1,361.38 / 276.5 ms / 24.70 ms | 7,626.5 / 3,625 ms | 7,552.9 / 14,634 ms | 68,769.9 MiB / 595,648 (+45,056) |
| NoDraft `BF16` | 106.03 / 50.7 ms / 10.25 ms | 829.06 / 190.6 ms / 19.58 ms | 1,317.71 / 293.8 ms / 23.75 ms | 6,777.4 / 4,079 ms | 6,795.2 / 16,266 ms | 69,372.3 MiB / 550,592 |
| DSpark `HC Plain8` | 128.95 (sweep) / 52.6 ms | 805.42 (sweep) / 193.1 ms | 1,269.83 (sweep) / 275.5 ms | 6,508.3 / 4,248 ms | 6,283.8 / 17,589 ms | 69,333.1 MiB / 484,736 (+45,056) |
| DSpark `BF16` | 131.66 / 50.1 ms / 21.52 ms | 788.63 / 205.1 ms / 20.56 ms | 1,288.34 / 255.8 ms / 34.36 ms | 6,311.5 / 4,380 ms | 6,876.5 / 16,073 ms | 69,935.5 MiB / 439,680 |

Long-context multi-row decode (`c=16` at `14.5K` tokens) improves from `255.8` to `279.8 tok/s` (`+9.4%`) with the 14 short+long decode graphs enabled. DSpark chat sweep (`c=1..32`, `HC Plain8`): `128.95 -> 805.42 -> 1,269.83 tok/s` at `temperature=0.0`, and `109.3 -> 1,158.4 tok/s` at `temperature=0.7`.

### Qwen 3.8 ablation notes

- Hyper-Connection (`HC`) tensors (`2560x10240`, `10240x2560`, 194 tensors): unrotated `Plain8` (`INT8`, `rot_in=1`) keeps cosine similarity at `0.99990-0.99995`, cuts `602.4 MiB` of weight VRAM (`+45,056` KV tokens), and outperforms BF16 across all five E2E benchmarks (`+2.6%` to `+12.5%`). Native repacked checkpoints load directly with `HDLAB_HC_PLAIN8=0`.
- Shared expert (`450 MiB` BF16) tensors: BF16 custom `bf16_tc` fused SwiGLU remains the default (`HDLAB_SHARED_PLAIN8=0`). Optional unrotated `Plain8` (`INT8`, `rot_in=1`) fused SwiGLU + Down kernels (`cuda/core/plain8_tc.cuh`, `HDLAB_SHARED_PLAIN8=1` or offline `fitq_repack --shared-plain8`) pass `66/66` GPU shapes + CUDA graph replay (`cos >= 0.9998`, `0` spills on `sm_80/86/120`), save `-224.3 MiB` weight VRAM (`+16,768` KV tokens, `0 B` extra `F` arena), and pass the `6/6` quality and `16K` needle JSON gate.
- DSpark concurrency threshold: `c=1` DSpark `K=6` beats plain decode (`+40.6%`), while batched plain decode beats serialized DSpark at `c >= 2` (`+24%` to `+47%`). `HDLAB_DRAFT_MAX_ACTIVE=1` reflects this crossover.

## Runtime environment flags

| Variable | Default | Effect |
|---|---:|---|
| `HDLAB_HC_PLAIN8` | `0` | `Qwen 3.8`: convert BF16 HC weights to `Plain8` at load time (`1`). Native repacked checkpoints use `Plain8` at `0`. |
| `HDLAB_SHARED_PLAIN8` | `0` | `Qwen 3.8`: convert BF16 shared expert weights to unrotated `Plain8` at load time (`1`, `-224.3 MiB` VRAM). Native repacked checkpoints (`--shared-plain8`) load directly at `0`. |
| `HDLAB_DRAFT_CONF_CUM` | `0.0` | Cumulative draft confidence threshold (`0.0..=1.0`, overrides `draft_cumulative_confidence_threshold`) for lossless prefix tail trimming. |
| `HDLAB_LONG_CTX_MULTI_GRAPH` | `1` | `Qwen 3.8`: capture multi-row long-context (`>2K`) decode graphs (`0` captures single-row long graph only). |
| `HDLAB_PREFILL_GRAPH` | `1` | `Qwen 3.8`: capture 4,096-token sparse prefill CUDA graph. |
| `HDLAB_DECODE_GRAPH_PAD` | `1` | `Qwen 3.8`: allow padded decode graph bucket lookup across `{1,2,4,8,16,24,32}`. |
| `HDLAB_DRAFT_AUTO_GATE` | `1` | Enable empirical break-even speculative decoding gate. |
| `HDLAB_DRAFT_MAX_ACTIVE` | `1` | Max concurrent active slots eligible for speculative proposals (overridden by profile `draft_auto_max_active`). |
| `HDLAB_T4_PREFILL_DIRECT` | `1` | `FITQ 1.0 t4`: enable direct fused prefill fast path (`0` disables). |
| `HDLAB_GLIMMER_HOST_EMBED` | auto | `Muse-Glimmer 1.5`: keep BF16 `embed_tokens` (`2.505 GiB`) in host RAM (`1` by default when GPU VRAM `<= 20 GiB`, `0` otherwise). |
| `HDLAB_DFLASH2_HOST_CODEBOOK` | auto | `Muse-Glimmer 1.5`: map `DFlash-2` codebooks (`100.20 MiB`) in pinned zero-copy host RAM to free VRAM (`1` by default on `<= 20 GiB` GPUs). |
| `HDLAB_GLIMMER_GRAPH` | `1` | `Muse-Glimmer 1.5`: capture decode and bucketed verify CUDA graphs, including with `DFlash-2` loaded (`0` disables). |
| `HDLAB_GLIMMER_DRAFT_GRAPH` | `1` | `Muse-Glimmer 1.5`: capture `DFlash-2` drafter proposal CUDA graph (`0` disables). |
| `HDLAB_GLIMMER_KV_BF16` | `0` | `Muse-Glimmer 1.5`: force BF16 KV cache instead of default `RhtInt8Kv` (`1`). |
| `HDLAB_GLIMMER_DRAFT_DIR` | unset | `Muse-Glimmer 1.5`: path to directory containing `drafter.fitq` (or raw DFlash-2 checkpoint). |
| `HDLAB_GLIMMER_TREE` | auto | `Muse-Glimmer 1.5`: override `DFlash-2` verification tree layout (e.g. `"ddtree"` for 16-node GPU-native dynamic tree in `v0.90.0+`, `"11,2,1,1"` for fixed `k=15`, `"7,2,1,1"` for fixed `k=11`, `"0"`/`"linear"` for linear chain). |
| `HDLAB_GLIMMER_VISION_DIR` | `../vision_t4` | `Muse-Glimmer 1.5`: explicit path to `vision_t4.fitq` (or parent folder); defaults to `../vision_t4` relative to `--checkpoint`. |
| `HDLAB_GLIMMER_VISION_MODE` | `auto` | `Muse-Glimmer 1.5`: vision weight residency (`auto`, `streaming` = `0 MiB` permanent GPU weights, or `resident`). |
| `HDLAB_AVAILABLE_BYTES` / `HDLAB_MAX_VRAM_MIB` | unset | Cap GPU VRAM budget in bytes or MiB (overridden by CLI `--max-vram`). |
| `HDLAB_MAX_KV_TOKENS` | unset | Cap total paged KV pool tokens (e.g. `128k`, `0`/`max` = uncapped; overridden by CLI `--context`). |
| `HDLAB_BOOT_TIMEOUT_SECS` | `900` | Worker startup and checkpoint load timeout in seconds. |

## v0.88.0 serving profile updates (`DFlash-2` CUDA graphs, flexible prefix cache, fast checksum)

Summary of live serving measurements across four GPUs with `boundary = 1024`, `draft_cumulative_confidence_threshold = 0.15`, `HDLAB_GLIMMER_GRAPH=1`, and 4-lane 64-bit bulk checkpoint checksums (`glimmer15_driver.cu`, `qwen38_driver.cpp`).

### Prefix cache (`boundary = 1024`)

Repeat prompt TTFT on ~1.6K-token prompts (`P=1,617-1,674`, previously `0` hits at `boundary = 4096`):

| Engine | Cold TTFT | Repeat TTFT | Speedup | Notes |
|---|---:|---:|---:|---|
| 80 GB `sm_80` (`Qwen 3.8`, `HC Plain8`, no draft) | 356.3 ms | 133.9 ms | 2.66x (`-62%`) | 4-lane checksum cut `SAVE/RESTORE` by `20-41%` and `C=16` TTFT p50 from `4,950` to `3,374 ms` (`-31.8%`) |
| 80 GB `sm_80` (`Muse-Glimmer 1.5 W4A8 + DFlash-2`) | 599.4 ms | 225.7 ms | 2.66x (`-62%`) | `P=2,197` (`2,048` hit) dropped `847.0 -> 139.7 ms` (`6.06x`, exact output match) |
| RTX 3060 12 GB (`sm_86`, `t3 + DFlash-2`) | 1,461.4 ms | 596.8 ms | 2.45x (`-59%`) | Exact target SWA + 10-plane DFlash-2 ring copy, `122 MiB` VRAM free |
| RTX 5080 16 GB Win11 (`sm_120`, `t4 + DFlash-2`) | 488.5 ms | 220.8 ms | 2.21x (`-55%`) | `chunk_tokens = 256`, `48,128` KV tokens, `760 MiB` free, `0` external NVIDIA DLLs |

### `DFlash-2` CUDA graphs and chunk tuning

| Engine | Metric | Before | After (`v0.88.0`) | Delta |
|---|---|---:|---:|---|
| RTX 5080 16 GB Win11 (`t4 + DFlash-2`, `chunk 128->256`) | `P=3,185` prefill (marginal) | 2,821 (3,296) tok/s | 3,438.7 (5,000.4) tok/s | `+21.9%` (`+51.7%`) |
| RTX 5080 16 GB Win11 (`t4 + DFlash-2`) | `C=1` greedy / Korean decode | 164.6 / 138.1 tok/s | 184.4 / 169.4 tok/s | `+12.0%` / `+22.7%` |
| RTX 5080 16 GB Win11 (`t4 + DFlash-2`) | `C=2` / `C=4` Korean aggregate | 167.5 / 208.1 tok/s | 178.2 / 227.4 tok/s | `+6.4%` / `+9.3%` |
| RTX 3060 12 GB (`t3 + DFlash-2`) | `C=1` greedy decode | 101.0 tok/s | 119.9 tok/s | `+18.7%` |
| RTX 3060 12 GB (`t3 + DFlash-2`) | `C=2` Korean step / `ITL p99` | 69.95 ms / 158.5 ms | 65.05 ms / 104.2 ms | `-7.0%` / `-34.3%` |
| 80 GB `sm_80` (`W4A8 + DFlash-2`, vs pre-`v0.87.0`) | `C=1` greedy / Korean `ITL p99` | 159.7 tok/s / 49.0 ms | 284.3 tok/s / 33.1 ms | `+78.0%` / `-32.4%` |
| 80 GB `sm_80` (`Qwen 3.8`, fast bulk checksum) | `C=16` Korean aggregate | 460.0 tok/s | 550.5 tok/s | `+19.7%` |

### Parity and verification notes

- `Muse-Glimmer 1.5` `W4A8` graph parity (`HDLAB_GLIMMER_GRAPH=0` vs `1`): `4/4` sequential prompts matched identically; async `C=4` repeats matched `4/4` with graphs enabled (vs `2/4` with eager dynamic batch sizing).
- Prefix cache suffix isolation and `presence_penalty` (`SEED`) passed exact match checks across interleaved distinct prefixes and suffixes.
- Linux `sm_80;sm_86` build reported `0` register spills across `2,106` kernel reports and `0` external GPU math library dependencies.
- Windows `sm_120` `hdlab_backend.dll` reported `0` external NVIDIA DLL dependencies under `dumpbin /dependents` and added `~48 MiB` VRAM for CUDA graphs on RTX 5080.

## v0.89.0 serving profile updates (pinned SAVE/RESTORE, GPU penalties, batched DFlash-2 ingest, Qwen4-35B-A3B BF16 & FITQ)

Summary of live serving measurements after adding 8 MiB double-buffered pinned `SAVE/RESTORE` with active-ring-only state copy (`version 3`), GPU-side `presence`/`frequency`/`repetition_penalty` in `sampling_parallel.cuh` (`0 B` extra VRAM), batched multi-slot async `DFlash-2` ingest, `rot_in = 8192` windowed RHT (`H_2 x H_4096`), and `Qwen4-35B-A3B` (`qwen4_moe`) direct original BF16 safetensors and `FITQ 1.0` drivers.

### Universal engine optimization delta (`v0.88.0` -> `v0.89.0`)

| Engine | Metric | `v0.88.0` | `v0.89.0` | Delta |
|---|---|---:|---:|---|
| 80 GB `sm_80` (`Muse-Glimmer 1.5 W4A8 + DFlash-2`) | Isolated `SAVE(1K)` / `RESTORE(1K)` | 97.7 / 19.6 ms | 45.0 / 7.8 ms | `-53.9%` / `-60.2%` |
| 80 GB `sm_80` (`Muse-Glimmer 1.5 W4A8 + DFlash-2`) | `C=16` `TTFT p50` / step | 9,253 ms / 45.85 ms | 7,938 ms / 36.75 ms | `-14.2%` / `-19.8%` |
| 80 GB `sm_80` (`Muse-Glimmer 1.5 W4A8 + DFlash-2`) | `C=16` user / aggregate | 40.2 / 250.8 tok/s | 44.1 / 288.2 tok/s | `+9.7%` / `+14.9%` |
| 80 GB `sm_80` (`Muse-Glimmer 1.5 W4A8 + DFlash-2`) | `C=4` `TTFT p50` / `C=1` Korean `ITL p99` | 2,221 ms / 33.1 ms | 1,907 ms / 29.4 ms | `-14.1%` / `-11.2%` |
| RTX 5080 16 GB Win11 (`sm_120`, `t4 + DFlash-2`) | `C=4` step / user / aggregate | 39.19 ms / 89.5 / 227.4 tok/s | 36.11 ms / 105.8 / 252.7 tok/s | `-7.9%` / `+18.2%` / `+11.1%` |
| RTX 5080 16 GB Win11 (`sm_120`, `t4 + DFlash-2`) | `SAVE(1K)` / `RESTORE(1K)` / free VRAM | - / - / 760 MiB | 15.5 / 14.3 ms / 760 MiB | `0 MiB` VRAM delta |
| RTX 3060 12 GB (`sm_86`, `t3 + DFlash-2`) | `RESTORE(1K)` / `C=2` `TTFT p50` | 44.0 ms / 2,713 ms | 31.2 ms / 2,260 ms | `-29.1%` / `-16.7%` |
| RTX 3060 12 GB (`sm_86`, `t3 + DFlash-2`) | `C=2` user / aggregate | 57.1 / 54.2 tok/s | 61.7 / 68.7 tok/s | `+8.1%` / `+26.8%` |
| 80 GB `sm_80` (`Qwen 3.8`, `HC Plain8`, no draft) | `P=1,674` cold / repeat / `P=3,312` cold | 356.3 / 133.9 / 619.7 ms | 324.0 / 127.9 / 565.9 ms | `-9.1%` / `-4.5%` / `-8.7%` |

GPU-side penalty sampling (`presence_penalty = 0.3`, `frequency_penalty = 0.2`, `temperature = 0`, deterministic `seed = 42`) passed exact repeatability across all five tested setups (`214.3 tok/s` on 80 GB `W4A8 + DF2`, `142.8 tok/s` on 80 GB `Qwen 3.8`, `138.8 tok/s` on RTX 5080 Win11, `90.6 tok/s` on RTX 3060, `94.7 tok/s` on 80 GB `Qwen4-35B` BF16).

### `Qwen4-35B-A3B` (`qwen4_moe`, 80 GB `sm_80`, TP=1, no draft)

Head-to-head live comparison on a single 80 GB Ampere card (`boundary = 1024`, `RhtInt8Kv`, `HDLAB_HC_PLAIN8=1` on FITQ, zero offline conversion on BF16):

| Metric | Direct Original BF16 (safetensors) | `FITQ 1.0` (`4.50bpw`) | Notes |
|---|---:|---:|---|
| Cold boot & seal | 22 s | 23 s | Zero offline conversion for BF16; 32,024 SHA-256 verified tensors for FITQ |
| GPU weight arena (`W`) | 66.8 GiB (`+38.15 GiB` mmap host PLE) | 19.5 GiB (`-70.8%`) | Both seal cleanly inside 80 GB (`post_seal_alloc_calls = 0`) |
| Paged KV pool (`P`) | 11.7 GiB (`1,049,280` tokens) | 57.4 GiB (`5,156,160` tokens) | `4.91x` KV capacity with FITQ |
| `P=1,688` cold / repeat TTFT | 857.5 ms (`1,968.6 tok/s`) / 248.0 ms (`3.46x`) | 537.0 ms (`3,143.6 tok/s`) / 211.2 ms (`2.54x`) | `boundary = 1024` prefix cache |
| `P=3,340` cold / repeat TTFT | 982.3 ms (`3,400.2 tok/s`) / 163.9 ms (`5.99x`) | 908.0 ms (`3,678.3 tok/s`) / 160.1 ms (`5.67x`) | `boundary = 1024` prefix cache |
| `C=1` decode (`user` / `ITL p50` / `p99`) | 96.7 tok/s / 10.15 ms / 21.18 ms | 63.5 tok/s / 15.13 ms / 30.29 ms | BF16 uses fused 2-kernel decode MoE |
| `C=4` Korean (`user` / `agg` / `ITL p50`) | 41.5 / 157.0 tok/s / 23.97 ms | 60.4 / 227.2 tok/s / 15.97 ms | `1.45x` aggregate with FITQ |
| `C=16` Korean (`user` / `agg` / `ITL p50`) | 22.6 / 340.8 tok/s / 43.98 ms | 50.2 / 733.9 tok/s / 19.21 ms | `2.15x` aggregate with FITQ |
| `C=32` Korean (`user` / `agg` / `TTFT p50` / `ITL p50`) | - (`max_slots = 16`) | 45.3 / 1,312.5 tok/s / 267.6 ms / 21.50 ms | Single 80 GB card |

### Verification summary (`v0.89.0`)

- Linux `sm_80;sm_86` build: `3,116` kernel reports, `0` register spills (`STACK:0 LOCAL:0`), `0` compiler warnings, `0` external GPU math library dependencies.
- Windows `sm_120` native build (`-DHDLAB_ENABLE_MODEL_QWEN38=OFF -DHDLAB_ENABLE_MODEL_QWEN4_35B=OFF`): passed all tests with `0` external NVIDIA DLLs and `0 MiB` VRAM delta on RTX 5080.
- GPU unit tests: `test_qwen4_bf16_moe` (`n=1,4,16` decode `cos = 1.000000000`, `max_abs_err <= 1.35e-8`; `n=64,128` TC prefill `cos >= 0.9999986`, `max_abs_err <= 4.45e-5`), `test_sampling_parallel_gpu` (`1,670/1,670`), `test_glimmer15_ingest_gpu` (`PASS`), host quant suite including `wide8192` positive parity and `too_wide` (`16384`) negative rejection (`PASS`), and Rust workspace (`198/198` under `RUSTFLAGS=-Dwarnings`).
## Glimmer Engine Patch `v5.2` *(post-`v0.89.0`)* — Tree Verification, Mixed-Precision `t3p5/t5`, RAM-Streaming Vision & `sm_120` Wide RHT

*(Note: in the unified Hugging Face repository [`pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning), `t2-max`/`t3-max`/`t4-max` are published as `t2`/`t3`/`t4`, and the KO/EN re-distilled `3L`/`5L` drafters are published as `3l-kor`/`5l-kor` and `t2-only-3l-kor`/`t2-only-5l-kor`.)*

Key additions since `v0.89.0`:
- **Mixed-precision FITQ 1.0 tiers (`t3p5`, `t5`)** and fused Split-K / 4-way QKVG kernels for `t2`, `t3`, and `t4`.
- **Tree Verification v5 / v5.1 / v5.2:** exact stochastic Top-4 tree acceptance for `T > 0`, single-pass Top-16 fast GPU sampler, zero-clone host tokenizer (`detokenize` `-92%`), and **`sm_120` wide RHT 2D grid + unsplit Glimmer `O` projection (`0 B` extra VRAM)**.
- **Multimodal Vision (`vision_t4` + 14 pure-Rust image formats):** resident and virtual-slot RAM-streaming (`HDLAB_GLIMMER_VISION_MODE=streaming`, `0 MiB` permanent GPU weights, borrows `214` tail KV pages = `13,696` tokens during image encode).

### RTX 5080 16 GB (Native Windows 11, `sm_120`, Engine v5.2 vs v5.1)

Measured on 8 unseen Korean + English prompts (`192` tokens/prompt, `32`-token warmup, `HDLAB_GLIMMER_HOST_EMBED=1`, `HDLAB_GLIMMER_VISION_MODE=streaming`, `0 B` VRAM delta). **12 / 12** conditions improved in `ms/round`:

| Tier & Model | `T` | v5.1 ms/r | v5.2 ms/r | `Δ%` | Mean tok/s (`v5.1 → v5.2`) | Peak VRAM | Total KV (Vision Eff KV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `8G Strict t2-max + 3L (k=11)` | 0.0 / 0.6 | 12.78 / 13.09 | 12.10 / 12.42 | **-5.26% / -5.07%** | **232.4 / 222.6** | 6,552 MiB | 28.6K (**14.9K**) |
| `12G Strict t3-max + 3L (k=11)` | 0.0 / 0.6 | 17.53 / 17.91 | 16.82 / 17.23 | **-4.03% / -3.83%** | **167.6 / 165.3** | 10,648 MiB | 53.6K (**39.9K**) |
| `16G Full t2-max + 5L (k=15)` | 0.0 / 0.6 | 13.93 / 14.32 | 13.25 / 13.66 | **-4.83% / -4.65%** | **271.4 / 252.6** | 14,663 MiB | 1,199.6K (**1,185.9K**) |
| `16G Full t3-max + 5L (k=15)` | 0.0 / 0.6 | 18.81 / 19.19 | 18.10 / 18.46 | **-3.75% / -3.85%** | **223.8 / 216.0** | 14,663 MiB | 598.9K (**585.2K**) |
| `16G Full t4-max + 3L (k=11)` | 0.0 / 0.6 | 21.45 / 21.90 | 21.15 / 21.59 | **-1.39% / -1.40%** | **136.0 / 130.7** | 14,663 MiB | 163.8K (**150.1K**) |
| `16G Full t4-max + 5L (k=15)` | 0.0 / 0.6 | 23.00 / 23.42 | 22.67 / 23.12 | **-1.46% / -1.29%** | **194.0 / 167.0** | 14,663 MiB | 95.7K (**82.0K**) |

### RTX 3060 12 GB (Linux `sm_86` + Windows 11 Arena Budgets, Engine v5.1+)

Measured serially on a physical RTX 3060 12 GB with Golden `3L` / `5L` drafters (`k=15`, tree `11,2,1,1`) and RAM-streaming `vision_t4`, including live single-request max-context verification (HTTP `200` + `+1` token rejection):

| Budget Tier | Model + Drafter | Peak VRAM | KV Pool | Live Verified Max Ctx | `T=0.0` tok/s | `T=0.6` tok/s | Vision E2E |
|---|---|---:|---:|---:|---:|---:|:---:|
| `8 GB Linux` (`7,434M`) | `t2-max` + NoDraft / **3L** / **5L** | 7,433 MiB | 227K / 161K / 95K | **131,072** / **131,072** / **90,432** | 44.9 / 97.7 / **115.0** *(115.7\*)* | 44.2 / 97.3 / **111.2** *(114.2\*)* | PASS |
| `8 GB Win11 Clean` (`7,190M`) | `t2-max` + **3L** / **5L** | 7,189 MiB | 124.1K / 57.9K | **117,888** / **54,976** | 97.7 / **115.0** | 97.3 / **111.2** | PASS |
| `8 GB Win11 Strict` (`6,554M`) | `t2-max` + NoDraft / **3L** | 6,553 MiB | 92.7K / 26.9K | **88,064** / **21,504** | 44.9 / **97.7** | 44.2 / **97.3** | PASS |
| `12 GB Linux` (`11,530M`) | `t3-max` + NoDraft / **3L** / **5L** | 11,527 MiB | 252K / 186K / 120K | **131,072** / **131,072** / **113,920** | 29.4 / 69.9 / **89.8** *(91.5\*)* | 29.1 / 65.0 / **93.1** *(91.8\*)* | PASS |
| `12 GB Win11 Clean` (`11,286M`) | `t3-max` + **3L** / **5L** | 11,285 MiB | 149.1K / 82.9K | **131,072** / **78,784** | 69.9 / **89.8** | 65.0 / **93.1** | PASS |
| `12 GB Win11 Strict` (`10,650M`) | `t3-max` + NoDraft / **3L** | 10,649 MiB | 117.8K / 51.9K | **111,872** / **49,280** | 29.4 / **69.9** | 29.1 / **65.0** | PASS |

*(\* With cumulative draft confidence threshold `0.05` enabled. Full unified checkpoint suite and raw logs: [`pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning).)*

## Glimmer Engine Patch `v5.3` *(post-`v0.89.0`)* — Universal NVIDIA GPU Compatibility & Hardware-Agnostic Auto-Tuning

Key upgrades over `v5.2` (strictly `0 MiB` additional VRAM):
- **Universal SM 8.0+ architecture & fatbin support:** unlocks all INT8 Tensor Core-capable NVIDIA GPUs — Ampere (`sm_80`, `sm_86`, `sm_87`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100`, `sm_103`, `sm_120`, `sm_121`) + `compute_80` PTX forward compatibility via single-command `cmake --preset universal` (`STACK:0 LOCAL:0` across all 11,892 compiled kernels, verified with native SASS and forced `compute_80` PTX JIT), with runtime `cudaFuncGetAttributes` image validation and clean pre-Ampere (`sm_75`) rejection.
- **Hardware-agnostic auto-tuning (zero single-card overrides):** replaces `v5.2`'s `sm_120`/`84 SM` special cases with a physical Split-K wave + join-cost model, generalized 2D-grid wide RHT, **52-layer 2D-tiled SwiGLU+RHT** (zero register spills across all 5 SASS targets), dynamic L2 prefill band sizing (`1..16`), `< 75%` SM prefill retiling, `sm_86/87/89/120+` launch bounds, DFlash-2 fused QKV SM-fill guard, and `attention_splits` scaling up to `16` within existing verify scratch.
- **OS & memory robustness:** wires Windows DXGI local VRAM budget clamping (`Budget - CurrentUsage`) directly into Glimmer initialization, removes the hardcoded `80 GiB` ceiling for `96 GB+` cards, switches host `embed_tokens` to 64B-aligned pageable memory with pinned DMA staging (Docker `RLIMIT_MEMLOCK`-safe), adds graceful VRAM fallback if host-mapped DFlash-2 codebooks are unavailable, and eliminates the GeForce FP64 `exp()` cliff when `min_p > 0`.

### Head-to-Head `v5.2 → v5.3` Verification (`0.0 MiB` VRAM Delta, `100%` Strict Parity)

- **RTX 5080 16 GB (Windows 11, `sm_120`, 8 prompts × 192 tok):** faster `ms/round` in **11/12** conditions with zero card-specific hardcoding, **6/6** `Mode::Strict` SHA-256 identical, **5/5** arena peaks identical (`0.0 MiB` delta):
  - `16G t4-max + 5L`: `T=0` `22.66 → 22.29 ms/r` (**`-1.62%`**), `T=0.6` `23.13 → 22.76 ms/r` (**`-1.60%`**, tiled SwiGLU+RHT alone saves `-0.41 ms/r`).
  - `16G t3-max + 5L`: `T=0` `18.13 → 17.90 ms/r` (`-1.25%`, `226.4 tok/s`), `T=0.6` `18.52 → 18.36 ms/r` (`-0.89%`, `232.7 tok/s`), `T=0.6 + min_p=0.05` `18.85 → 18.48 ms/r` (**`-1.99%`**, `240.2 tok/s`).
  - `16G t2-max + 5L`: `T=0` `13.26 → 13.15 ms/r` (`-0.79%`, `273.7 tok/s`), `T=0.6 + min_p=0.05` `13.92 → 13.72 ms/r` (**`-1.45%`**).
- **RTX 3060 12 GB (Linux, `sm_86`, 3 prompts × 128 tok):** **6/6** Fast conditions improved (`18/18` identical text), **4/4** `Mode::Strict` identical, `0.0 MiB` VRAM delta:
  - `8G sim t2-max + 5L`: `T=0/0.6` `+0.51%`, `T=0.6 + min_p=0.05` `103.1 → 105.5 tok/s` (**`+2.32%`**).
  - `12G t3-max + 5L`: `T=0/0.6` `+0.23% / +0.14%`, `T=0.6 + min_p=0.05` `86.9 → 88.3 tok/s` (**`+1.66%`**).
- **10-GPU host scheduler sweep (`24–170 SMs`, `3–96 MiB L2`, `sm_80/86/89/90/120`):** verified unsplit `O` on RTX 4060/3060/4070/4080/5080, unsplit `Gate+Up` across all 10 cards, multi-split `Down`/`Draft FC` on A100/4090/H100/5090, and L2-bounded prefill bands (`1` on 3–6 MiB L2 → `4` on 24–36 MiB → `8` on 40–72 MiB → `16` on 96 MiB).

## v0.90.0 — 16-Row Verify KV Tiling, 2-Tier RAM Prefix Cache, GPU DDTree & Prefill Fusion

Key upgrades in `v0.90.0` *(building on `v0.89.0` + Glimmer patches `v5.2`/`v5.3`)*:
- **QC & memory control:** strict `--context` / `max_kv_tokens`, `--max-vram`, and `--slots` caps; multi-threaded FITQ10 boot (`-62%`); fail-fast CUDA device checks; unified prefix-cache boundary/headroom planning.
- **Prefill & `C>1` tree batching:** unlocked fused `residual_norm` for FITQ10 prefill, single-prequant mixed `t4+t5` direct-BF16 subgroups (`STACK:0 LOCAL:0`), and `C>1` multi-request tree `batch_ingest`.
- **16-row verify KV tiling:** expanded `rht_verify_tc_kernel` from 4 rows/CTA to `4 / 8 / 16` rows/CTA sharing 1 physical KV pass (`4×` less 32K global KV read traffic), verified on `sm_86` (`worst per-row rel_l2 = 0.00287`, `STACK:0 LOCAL:0`).
- **2-tier lossless prefix cache:** retains zero-copy global KV pages in VRAM while offloading SWA + DFlash-2 state rings (`82.5 MiB` / 197 pages per snapshot) to bounded host RAM `memfd` with LRU eviction and `fallocate(FALLOC_FL_PUNCH_HOLE)` reclamation (`0 MiB` permanent VRAM state per snapshot).
- **GPU-native `DDTree` (`draft_tree = "ddtree"`):** 16-node Best-First dynamic tree constructed inside `dflash2_selector_walk_kernel` (CUDA Graph safe, zero host sync) with `nth_set_bit_32` verify indexing and non-contiguous KV/tap compaction (`branch_kv` bounds-guarded).

### Verified A/B on Physical GeForce RTX 3060 12 GB (`sm_86`, `t2` + `t2-only-5l-kor`, `128K` KV pool, `8.7 GiB` sealed VRAM)

All rows compared on identical deterministic `T=0.0` outputs (plus `T=0.7` for `C=4`) with 100% pass on 16K/32K/20K-cached needle retrieval and Korean smoke prompts:

| Workload | Baseline (`11,2,1,1`) | `v0.90.0` Fixed (`11,2,1,1`) | `v0.90.0` `DDTree` (`ddtree`) | Best Delta vs Baseline |
|---|---:|---:|---:|---|
| 2K Decode (`2,007` tok, `T=0`) | `189.8 tok/s` | `199.3 tok/s` | **`228.6 tok/s`** | **`+20.4%`** |
| 16K Cold Decode (`16,023` tok, `T=0`) | `69.9 tok/s` | `82.1 tok/s` | **`84.3 tok/s`** | **`+20.6%`** |
| 32K Cold Decode (`31,983` tok, `T=0`) | `68.5 tok/s` | `66.7 tok/s` (`-7.5%` ms/step) | **`81.6 tok/s`** | **`+19.1%`** |
| 32K Warm Decode (`30,720` cached, `T=0`) | `68.6 tok/s` | `68.7 tok/s` | **`79.1 tok/s`** | **`+15.3%`** (`TTFT 30.3s → 1.60s`) |
| 20K Partial-Prefix TTFT (`19,705` tok) | `16,881 ms` *(miss)* | `1,408 ms` *(`18K` hit)* | **`1,368 ms`** *(`18K` hit)* | **`12.3× faster TTFT`** |
| 20K Partial-Prefix Decode (`19,705` tok) | `91.3 tok/s` | `86.4 tok/s` | **`98.1 tok/s`** | **`+7.4%`** |
| Concurrent `C=4` Decode (`T=0.7` / `T=0.0`) | `45.0 / 54.7 tok/s` | `36.5 / 55.8 tok/s` | **`75.1 / 59.9 tok/s`** | **`+67% / +9.5%`** |
| 128K Pool Cached Entries / KV Pages / Evictions | `8` / `1,628` / `11` | **`36`** / **`934`** / **`0`** | **`37`** / **`937`** / **`0`** | **`4.6×` entries, `0` evictions, `-43%` pages** |
