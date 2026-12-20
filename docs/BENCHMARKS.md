# Benchmarks and verification (`v0.84`)

## Verification summary

| Check | Result | Notes |
|---|---|---|
| CUDA build & spill gate (`sm_80;sm_86;sm_120`) | pass | `nvcc 13.0`: `0` warnings, `STACK:0 LOCAL:0` on all `sm_80`/`sm_86` kernels and all `muse_glimmer15`/`fitq10`/`fractional_q4`/`rht_kv` kernels on `sm_120` |
| Arena & post-seal guard | pass | `post_seal_alloc_calls = 0` across all `Qwen 3.8` (`F_mib = 78.3 MiB <= 96 MiB`) and `Muse-Glimmer 1.5` runs |
| GPU parallel sampling differential test | pass | `1,670 / 1,670` cases (incl. `temperature = 1e-38`, extreme penalties, greedy full-vocab `log_softmax`) |
| `Qwen 3.8` GPU parity (`gdn32`, `prod`, `graph`) | pass | `cosine_sim = 1.000000000`, CUDA Graph decode / VerifyChain / DSpark replay `0-diff` |
| `Muse-Glimmer 1.5` GPU parity (`RhtInt8Kv`) | pass | `t4` `final_logits cos = 0.99960271` (`Greedy8 8/8`); `t3` `final_logits cos = 0.99800855` (`Greedy8 4/8`) |
| Host & workspace tests | pass | Rust workspace `cargo test --workspace` (`0` warnings), CTest `11/11`, C++ host suites `5/5`, Tier-2 isolation `35/35` |
| Quality & serving stress gate (`Qwen 3.8`) | pass | `8/8` coding/math/reasoning/Korean/JSON match, `16K`/`64K` needle JSON, `/health` max `1.31 ms`, mid-prefill cancel reclaim `614 ms`, `0` failures in 487 probes |

## Muse-Glimmer 1.5 (30B, text-only, `FITQ 1.0`)

Hardware and setup:
- RTX 3060 12 GB (Linux, `sm_86`, 28 SMs, `11.68 GiB` reported VRAM, `360 GB/s` GDDR6, `100 KB` shared mem/SM).
- RTX 5080 16 GB (Windows WSL2 WDDM Docker, `sm_120`, 84 SMs, `15.92 GiB` total / `13.60-14.60 GiB` CUDA-visible VRAM, `960 GB/s` GDDR7, `100 KB` shared mem/SM).
- Common flags: `RhtInt8Kv` default (`S_slot = 50.27 MiB`, or `42.73-45.25 MiB` in slim-draft mode), `HDLAB_GLIMMER_HOST_EMBED=1` (BF16 `embed_tokens` `2.505 GiB` in host RAM), `HDLAB_GLIMMER_GRAPH=1` (except `PROFILE=1` breakdown rows), `post_seal_alloc_calls = 0`.
- Checkpoints: `t3` (`glimmer15-t3-embBF16-head4`, `3.053 bpw` active, `9.424 GiB` GPU weights, decoder `t3` + `lm_head` `t4`), `t4` (`glimmer15-t4-embBF16-head8`, `4.205 bpw` active, `12.980 GiB` GPU weights, decoder `t4` + `lm_head` `plain8`), slim `DFlash-2` drafter (`drafter.fitq`, `1.393 GiB`, 36 `t4` + 13 `plain8` tensors, 0 `cuBLASLt` matmuls).
- Target-only decode uses `P=16` prompt + steady-state decode; `P=512` prefill reports TTFT; `DFlash-2` sweeps run 64 generated tokens/user at draft depth 15 with greedy exact-match verification.

### RTX 3060 12 GB (`t3`, Linux, `sm_86`)

Target-only sweep (`W = 9,651.3 MiB`, `F = 186.2 MiB`, `n_active = 30`, `kv_pages = 611` / `39,104 tok`; `n_active = 32` exceeds 12 GB decode graph budget):

| Batch | Step (ms) | Total (`tok/s`) | Per-user (`tok/s`) | Notes |
|---:|---:|---:|---:|---|
| `B=1` | 34.21 | 29.23 | 29.23 | `lm_head` 64-row tail streaming (`2.04 ms` vs `4.43 ms` before) |
| `B=4` | 34.90 | 114.62 | 28.65 | |
| `B=8` | 36.69 | 218.07 | 27.26 | |
| `B=12` | 37.98 | 315.94 | 26.33 | |
| `B=16` | 39.48 | 405.30 | 25.33 | |
| `B=24` | 53.18 | 451.30 | 18.80 | Crosses `M=16` tile boundary |
| `B=30` | 56.33 | 532.59 | 17.75 | 12 GB graph-enabled max |

`P=512` prefill TTFT: `370.64 ms` (`1,381.4 tok/s`).

`t3` + slim `drafter.fitq` (`W = 11,080.0 MiB`, `S_slot = 42.73 MiB`, `512 MiB` guard):

| Concurrency | Total (`tok/s`) | Per-user (`tok/s`) | `mean_accepted` | `tokens/step` | Greedy match | KV capacity |
|---:|---:|---:|---:|---:|---:|---|
| `C=1` | 159.89 | 159.89 | 6.875 | 7.875 | 64/64 | 13,952 tok (`F = 231.4 MiB`) |
| `C=2` | 193.03 | 96.52 | 6.412 | 7.412 | 128/128 | 13,952 tok (`F = 231.4 MiB`) |
| `C=3` | 195.67 | 65.22 | 6.269 | 7.269 | 192/192 | 2,368 tok (`F = 265.6 MiB`; `C=4` rejected by guard) |

### RTX 5080 16 GB (`t3`, WSL2 WDDM, `sm_120`)

Target-only sweep (`W = 9,651.3 MiB`, `KV = 157,440 tok` at `n_active=48`, `39,104 tok` at `n_active=72..80`):

| Batch | Step (ms) | Total (`tok/s`) | Per-user (`tok/s`) | Notes |
|---:|---:|---:|---:|---|
| `B=1` | 14.49 | 69.02 | 69.02 | |
| `B=4` | 14.85 | 269.31 | 67.33 | |
| `B=8` | 15.13 | 528.80 | 66.10 | |
| `B=12` | 15.22 | 788.21 | 65.68 | |
| `B=16` | 15.81 | 1,012.10 | 63.26 | |
| `B=24` | 18.13 | 1,323.53 | 55.15 | |
| `B=32` | 18.95 | 1,688.67 | 52.77 | |
| `B=48` | 30.50 | 1,573.65 | 32.78 | |
| `B=56` | 31.55 | 1,774.73 | 31.69 | |
| `B=64` | 32.46 | 1,971.59 | 30.81 | Last batch `>= 30 tok/s/user` |
| `B=72` | 45.69 | 1,575.76 | 21.89 | Crosses `< 30 tok/s/user` |
| `B=80` | 46.27 | 1,729.07 | 21.61 | |

`P=512` prefill TTFT: `98.99 ms` (`5,172.1 tok/s`).

`t3` + slim `drafter.fitq` (`W = 11,080.0 MiB`, `F = 760.3 MiB`, `S_slot = 45.25 MiB`, `KV = 269,888 tok`):

| Concurrency | Total (`tok/s`) | Per-user (`tok/s`) | `mean_accepted` | `tokens/step` | Greedy match |
|---:|---:|---:|---:|---:|---:|
| `C=1` | 288.93 | 288.93 | 6.875 | 7.875 | 64/64 |
| `C=2` | 423.32 | 211.66 | 6.412 | 7.412 | 128/128 |
| `C=4` | 466.05 | 116.51 | 6.000 | 7.000 | 256/256 |
| `C=8` | 382.49 | 47.81 | 4.362 | 5.362 | 512/512 |
| `C=12` | 348.21 | 29.02 | 3.527 | 4.527 | 768/768 |

### RTX 5080 16 GB (`t4`, target-only, WSL2 WDDM, `sm_120`)

Target-only sweep (`W = 13,303.8 MiB`, `F = 186.7 MiB`, `n_active = 32`, `KV = 39,104 tok`; `t4` + drafter does not fit in WSL2 CUDA-visible `14.60 GiB` with `512 MiB` guard):

| Batch | Step (ms) | Total (`tok/s`) | Per-user (`tok/s`) | Notes |
|---:|---:|---:|---:|---|
| `B=1` | 18.87 | 52.98 | 52.98 | `BF16 KV` control: `53.92 tok/s` (`KV = 20,160 tok`) |
| `B=4` | 19.28 | 207.43 | 51.86 | |
| `B=8` | 19.54 | 409.44 | 51.18 | |
| `B=12` | 19.38 | 619.08 | 51.59 | |
| `B=16` | 19.94 | 802.25 | 50.14 | |
| `B=24` | 22.50 | 1,066.70 | 44.45 | |
| `B=32` | 23.35 | 1,370.67 | 42.83 | Peak clean WSL2 throughput |
| `B=40` (`n_active=40`) | 77.77 | 514.32 | 12.86 | WDDM host paging onset (`B=16` drops to `317.2`, `B=32` to `511.2`) |

`P=512` prefill TTFT: `96.88 ms` (`5,285.1 tok/s`; `BF16 KV` control: `96.38 ms`, `5,312.4 tok/s`).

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
- `DFlash-2` verification in `glimmer15_driver.cu` currently checks exact token-ID match (`t.token_id == b.toks[row + 1]`) between target draws and greedy draft proposals. Under `temperature > 0` stochastic chat, observed acceptance (`1.2-3.2 tok/step`) is lower than greedy benchmark prompts (`6.0-6.9 tok/step`).
- `lm_head` tail-64 streaming (`N = 202,048`) reduces profiled (`GRAPH=0`) `lm_head` time on RTX 3060 `t3` from `4.427 ms` to `2.040 ms` (`2.17x`), and on RTX 5080 `t4` (`plain8`) from `1.811 ms` to `1.495 ms` (`-17.4%`). Restoring `if constexpr` in `t4` `cp_async16` prefill cuts RTX 5080 `t4` `P=512` TTFT from `102.80 ms` to `96.88 ms`.

## Qwen 3.8 Flash-Next (`FITQ 1.0 4.50 bpw`, native `HC Plain8`)

Measurements were collected on a single Ampere 80 GB GPU (`sm_80`, 126 SMs @ 975 MHz, 2,211.8 GB/s HBM, 40 MiB L2, 251.6 TFLOPS BF16, 503.2 TOPS INT8).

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
- Shared expert (`472 MB`) and QSA `K/V/idx` (`102 MB`) tensors: kept in BF16. Converting them to rotated `Plain8` disables fused BF16 SwiGLU and QSA norm+RoPE kernels, regressing `c=1` by `+1.21 ms` and `c=32` by `-103 tok/s`.
- DSpark concurrency threshold: `c=1` DSpark `K=6` beats plain decode (`+40.6%`), while batched plain decode beats serialized DSpark at `c >= 2` (`+24%` to `+47%`). `HDLAB_DRAFT_MAX_ACTIVE=1` reflects this crossover.

## Runtime environment flags

| Variable | Default | Effect |
|---|---:|---|
| `HDLAB_HC_PLAIN8` | `0` | `Qwen 3.8`: convert BF16 HC weights to `Plain8` at load time (`1`). Native repacked checkpoints use `Plain8` at `0`. |
| `HDLAB_LONG_CTX_MULTI_GRAPH` | `1` | `Qwen 3.8`: capture multi-row long-context (`>2K`) decode graphs (`0` captures single-row long graph only). |
| `HDLAB_PREFILL_GRAPH` | `1` | `Qwen 3.8`: capture 4,096-token sparse prefill CUDA graph. |
| `HDLAB_DECODE_GRAPH_PAD` | `1` | `Qwen 3.8`: allow padded decode graph bucket lookup across `{1,2,4,8,16,24,32}`. |
| `HDLAB_DRAFT_AUTO_GATE` | `1` | Enable empirical break-even speculative decoding gate. |
| `HDLAB_DRAFT_MAX_ACTIVE` | `1` | Max concurrent active slots eligible for speculative proposals. |
| `HDLAB_DECODE_ROUTER_BF16TC_SK` | `0` | `Qwen 3.8`: Split-K decode router (`0` uses `cuBLASLt`, which is faster). |
| `HDLAB_GLIMMER_HOST_EMBED` | auto | `Muse-Glimmer 1.5`: keep BF16 `embed_tokens` (`2.505 GiB`) in host RAM (`1` by default when GPU VRAM `<= 20 GiB`, `0` otherwise). |
| `HDLAB_GLIMMER_GRAPH` | `1` | `Muse-Glimmer 1.5`: capture decode CUDA graphs (`0` disables). |
| `HDLAB_GLIMMER_KV_BF16` | `0` | `Muse-Glimmer 1.5`: force BF16 KV cache instead of default `RhtInt8Kv` (`1`). |
| `HDLAB_GLIMMER_DRAFT_DIR` | unset | `Muse-Glimmer 1.5`: path to directory containing `drafter.fitq` (or raw DFlash-2 checkpoint). |
| `HDLAB_BOOT_TIMEOUT_SECS` | `900` | Worker startup and checkpoint load timeout in seconds. |
