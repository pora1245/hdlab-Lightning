# Benchmarks and verification (`v0.85`)

## Verification summary

| Check | Result | Notes |
|---|---|---|
| External GPU math libraries | pass (`0`) | `ldd libhdlab_backend.so` links `libcudart` only; `dumpbin /dependents hdlab_backend.dll` links `KERNEL32.dll` + MSVC CRT only (`0` `cuBLAS`/`cuBLASLt`) |
| CUDA build & spill gate (`sm_80;sm_86;sm_120`) | pass | `nvcc 13.0` (`sm_80;sm_86`, 2,076 kernels) and `nvcc 13.1` (`sm_120` native Windows): `0` warnings, `STACK:0 LOCAL:0`, `ODD_DESC_UR_COUNT = 0` |
| Custom BF16/INT8 TC parity | pass | `test_bf16_tc_gemm` + 14,208-config adversarial sweep (`sm_80` + `sm_86`, `202048x6656` `lm_head`, NaN/canary guards): `0` failures; `hc_down_i8_tc_kernel` 9-shape bit-exact INT32 parity |
| Arena & post-seal guard | pass | `post_seal_alloc_calls = 0` across all `Qwen 3.8` (`F_mib = 78.3 MiB <= 96 MiB`) and `Muse-Glimmer 1.5` runs (`0 B` WDDM paging on Windows 11) |
| GPU parallel sampling differential test | pass | `1,670 / 1,670` core cases + `16` full-202K-vocab cases (incl. `temperature = 1e-38`, grammar masks, logprobs, DFlash-2 verify RNG offsets) across `Qwen 3.8` and `Muse-Glimmer 1.5` |
| `Qwen 3.8` GPU parity (`gdn32`, `prod`, `graph`) | pass | `cosine_sim = 1.000000000`, 48-layer FITQ + MTP max KL `6.3e-6` (`top-1 10/10`), CUDA Graph decode / VerifyChain / DSpark replay `0-diff` |
| `Muse-Glimmer 1.5` GPU parity (`RhtInt8Kv`) | pass | `BF16` `cos = 0.99997509` (`Greedy8 8/8`, 0 `cuBLASLt`); `t4` `cos = 0.99960271` (`8/8`); `W4A8` `cos = 0.99732650` (`8/8`); `t3` `cos = 0.99800855` (`4/8`) |
| Host & workspace tests | pass | Linux & Windows 11 `cargo test --workspace --locked` (`167/167`, `0` warnings), CTest (`11/11` Linux, `9/9` Windows), Tier-2 isolation (`39/39`) |
| Quality & serving stress gate (`Qwen 3.8`) | pass | `8/8` coding/math/reasoning/Korean/JSON match, `16K`/`64K` needle JSON, `/health` max `1.31 ms`, mid-prefill cancel reclaim `614 ms`, `0` failures in 487 probes |

## Muse-Glimmer 1.5 (30B, text-only)

Hardware and setup:
- RTX 5080 16 GB (Windows 11 native, `sm_120`, 84 SMs, `15.92 GiB` VRAM, `960 GB/s` GDDR7, DXGI budget guard, `0 B` WDDM paging; WSL2 WDDM results also included below for comparison).
- RTX 3060 12 GB (Linux, `sm_86`, 28 SMs, `11.68 GiB` reported VRAM, `360 GB/s` GDDR6, `100 KB` shared mem/SM).
- Ampere 80 GB (Linux, `sm_80`, 128 SMs, `79.30 GiB` HBM, `2,211.8 GB/s`).
- Common flags: `RhtInt8Kv` default, `HDLAB_GLIMMER_HOST_EMBED=1` (auto on `<= 20 GiB` GPUs; keeps `2.505 GiB` BF16 `embed_tokens` in host RAM), `host_codebooks=1` on 12-16 GB GPUs (frees `100.2 MiB` VRAM for `DFlash-2`), `HDLAB_GLIMMER_GRAPH=1`, `post_seal_alloc_calls = 0`.
- Checkpoints: `t3` (`3.053 bpw` active, `9.424 GiB` GPU weights), `t4` (`4.205 bpw` active, `12.980 GiB` GPU weights), `W4A8` (`fractional_q4`, `13.38 GiB` target / `15.01 GiB` with drafter), `BF16` (`57.05 GiB` with drafter), `DFlash-2 t4` (`1.393 GiB`), `DFlash-2 t2-ldlq` (`0.70 GiB` VRAM with host codebooks).
- NoDraft decode uses `P=16` prompt + steady-state decode; `P=512`/`P=1024` prefill reports TTFT; `DFlash-2` sweeps run 64 generated tokens/user at draft depth up to 15 with greedy exact-match verification.

### RTX 5080 16 GB (`t4` + `DFlash-2 t2-ldlq`, native Windows 11, `sm_120`)

Native Windows 11 build (MSVC 14.44 + Ninja + NVCC 13.1, zero WSL2, zero `cuBLASLt`). `Init+Seal = 14.63 s`, `kv_pages = 1,081` (`69,184 tok`), `cos = 0.99960271` (`Greedy8 8/8`), `DXGI NonLocal = 76 MiB` (`0 B` WDDM paging), `post_seal delta = 0`:

| Concurrency | Total (`tok/s`) | Per-user (`tok/s`) | `mean_accepted` | `tokens/step` | Greedy match |
|---:|---:|---:|---:|---:|---:|
| `C=1` | 397.44 | 397.44 | 9.500 | 10.500 | 64/64 |
| `C=2` | 749.10 | 374.55 | - | - | 128/128 |
| `C=4` | 982.30 | 245.58 | - | - | 256/256 |

Live native Windows HTTP server (`hdlab-serve.exe`, `t4 + t2-ldlq`, `host_codebooks = 1`): `15,170 / 16,303 MiB` VRAM (`808 MiB` free), `56,704` KV tokens, `165.4 tok/s` end-to-end chat.

### RTX 3060 12 GB (`t3`, Linux, `sm_86`)

`t3` + `DFlash-2 t2-ldlq` (`W = 10,369.2 MiB`, `F = 240.3 MiB`, `S_slot = 42.73 MiB`, `host_codebooks = 1`, `kv_pages = 1,684` / `107,776 tok`, `post_seal delta = 0`):

| Concurrency | Total (`tok/s`) | Per-user (`tok/s`) | `mean_accepted` | `tokens/step` | Greedy match | KV capacity |
|---:|---:|---:|---:|---:|---:|---|
| `C=1` | 166.70 | 166.70 | 6.875 | 7.875 | 64/64 | 107,776 tok |
| `C=2` | 222.68 | 111.34 | 6.412 | 7.412 | 128/128 | 107,776 tok |
| `C=3` | 228.90 | 76.30 | 6.269 | 7.269 | 192/192 | 107,776 tok |
| `C=4` | 267.63 | 66.91 | 6.000 | 7.000 | 256/256 | 107,776 tok |

`t3` + `DFlash-2 t4` (`W = 11,080.0 MiB`, `S_slot = 42.73 MiB`, `512 MiB` guard):

| Concurrency | Total (`tok/s`) | Per-user (`tok/s`) | `mean_accepted` | `tokens/step` | Greedy match | KV capacity |
|---:|---:|---:|---:|---:|---:|---|
| `C=1` | 159.89 | 159.89 | 6.875 | 7.875 | 64/64 | 13,952 tok (`F = 231.4 MiB`) |
| `C=2` | 193.03 | 96.52 | 6.412 | 7.412 | 128/128 | 13,952 tok (`F = 231.4 MiB`) |
| `C=3` | 195.67 | 65.22 | 6.269 | 7.269 | 192/192 | 2,368 tok (`F = 265.6 MiB`; `C=4` rejected by guard) |

NoDraft sweep (`W = 9,651.3 MiB`, `F = 186.2 MiB`, `n_active = 30`, `kv_pages = 611` / `39,104 tok`; `n_active = 32` exceeds 12 GB decode graph budget):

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

### RTX 5080 16 GB (`t3` and `t4`, WSL2 WDDM reference, `sm_120`)

`t3` NoDraft sweep (`W = 9,651.3 MiB`, `KV = 157,440 tok` at `n_active=48`, `39,104 tok` at `n_active=72..80`):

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

`t3` + `DFlash-2 t4` (`W = 11,080.0 MiB`, `F = 760.3 MiB`, `S_slot = 45.25 MiB`, `KV = 269,888 tok`):

| Concurrency | Total (`tok/s`) | Per-user (`tok/s`) | `mean_accepted` | `tokens/step` | Greedy match |
|---:|---:|---:|---:|---:|---:|
| `C=1` | 288.93 | 288.93 | 6.875 | 7.875 | 64/64 |
| `C=2` | 423.32 | 211.66 | 6.412 | 7.412 | 128/128 |
| `C=4` | 466.05 | 116.51 | 6.000 | 7.000 | 256/256 |
| `C=8` | 382.49 | 47.81 | 4.362 | 5.362 | 512/512 |
| `C=12` | 348.21 | 29.02 | 3.527 | 4.527 | 768/768 |

`t4` NoDraft sweep (`W = 13,303.8 MiB`, `F = 186.7 MiB`, `n_active = 32`, `KV = 39,104 tok`; WSL2 WDDM exposes `14.60 GiB`, whereas native Windows 11 fits `t4 + DFlash-2 t2-ldlq` with `69,184` KV tokens and `0 B` paging):

| Batch | Step (ms) | Total (`tok/s`) | Per-user (`tok/s`) | Notes |
|---:|---:|---:|---:|---|
| `B=1` | 18.87 | 52.98 | 52.98 | `BF16 KV` control: `53.92 tok/s` (`KV = 20,160 tok`) |
| `B=4` | 19.28 | 207.43 | 51.86 | |
| `B=8` | 19.54 | 409.44 | 51.18 | |
| `B=12` | 19.38 | 619.08 | 51.59 | |
| `B=16` | 19.94 | 802.25 | 50.14 | |
| `B=24` | 22.50 | 1,066.70 | 44.45 | |
| `B=32` | 23.35 | 1,370.67 | 42.83 | Peak clean WSL2 throughput |
| `B=40` (`n_active=40`) | 77.77 | 514.32 | 12.86 | WDDM host paging onset in WSL2 |

`P=512` prefill TTFT: `96.88 ms` (`5,285.1 tok/s`; `BF16 KV` control: `96.38 ms`, `5,312.4 tok/s`).

### Stochastic sampling (`temperature = 0.75`, `top_p = 0.95`) with GPU parallel sampler

Batched GPU parallel sampling (`launch_sample_parallel`, preallocated before seal: `+2.67 MiB` at 64 logit rows / `+7.18 MiB` at 256 rows, `post_seal_alloc_calls = 0`) removes per-row host logit copies and CPU sorting for stochastic, logprobs, and grammar-masked decoding:

| Hardware / OS | Format | Before (CPU fallback) | After (GPU parallel sampler) | Gain / Notes |
|---|---|---:|---:|---|
| Ampere 80 GB (Linux) | `W4A8` + `DFlash-2` | 19.5 tok/s | 127.0 tok/s | `6.5x` (`temp = 0.75`, 128 tok) |
| Ampere 80 GB (Linux) | `FITQ 1.0 t4` + `DFlash-2` | 18.5 tok/s | 106.3 tok/s | `5.8x` (`temp = 0.75`, 128 tok) |
| Ampere 80 GB (Linux) | `BF16` + `DFlash-2` | 16.4 tok/s | 47.6 tok/s | `2.9x` (`temp = 0.75`, 128 tok) |
| RTX 5080 16 GB (Windows 11) | `FITQ 1.0 t4` + `DFlash-2 t2-ldlq` | ~18 tok/s | 109.6 tok/s (`C=1`) / 106.0 agg (`C=4`) | 1.7K-2.1K unique Korean prose (`ITL p99 38 ms` at `C=1`, `77 ms` at `C=4`, `81.7%` KV free) |
| RTX 3060 12 GB (Linux) | `FITQ 1.0 t3` + `DFlash-2 t2-ldlq` | 15.8 tok/s | 43.0 tok/s (`C=1`) | 1.7K unique Korean prose (`TTFT 1.45 s`, `ITL p99 85 ms`, `97.1%` KV free) |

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
- `DFlash-2` verification checks exact token-ID match (`t.token_id == b.toks[row + 1]`) between target draws and greedy draft proposals. Adaptive `draft_verify_row_budget` and `draft_confidence_threshold` cap verify overhead under high concurrency (`C=16..64`).
- `lm_head` tail-64 streaming (`N = 202,048`) reduces profiled (`GRAPH=0`) `lm_head` time on RTX 3060 `t3` from `4.427 ms` to `2.040 ms` (`2.17x`), and on RTX 5080 `t4` (`plain8`) from `1.811 ms` to `1.495 ms` (`-17.4%`).

## Qwen 3.8 Flash-Next (`FITQ 1.0 4.50 bpw`, native `HC Plain8`)

Measurements were collected on a single Ampere 80 GB GPU (`sm_80`, 126 SMs @ 975 MHz, 2,211.8 GB/s HBM, 40 MiB L2, 251.6 TFLOPS BF16, 503.2 TOPS INT8).

### Zero-`cuBLASLt` live serving verification (`HDLAB_FAST_FMAD=ON`)

Custom `bf16_tc` + 3-stage `cp.async` INT8 IMMA `hc_down_i8_tc_kernel` (`F_mib = 78.3 MiB`, `kv_tokens = 553,984`, `0` `cuBLASLt` imports):

| Metric | Previous (`cuBLASLt`, Release) | Current (`0 cuBLASLt`, `FMAD=0`) | Current (`0 cuBLASLt`, Release `FMAD=ON`) |
|---|---:|---:|---:|
| Cold boot to `/health/ready` | 72.62 s | 40.58 s (`-44.1%`) | 27.70 s (`-61.9%`, `2.6x` faster) |
| `C=1` decode (128 tok, `temp=0`) | 110.73 tok/s | 113.02 tok/s (`+2.1%`) | 133.22 tok/s |
| Long prefill (`~3.7-3.9K` tok) | 10,808-10,996 tok/s (`355-361 ms`) | 8,382-8,455 tok/s (strict path) | 10,506-10,653 tok/s (`343-348 ms`, parity) |
| `C=32` concurrent decode | 1,124.1 tok/s (`35.1/u`) | 1,169.3 tok/s (`+4.0%`) | 1,619.1 tok/s (`50.6/u`) |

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
- Shared expert (`472 MB`) and QSA `K/V/idx` (`102 MB`) tensors: kept in BF16 and computed via custom `bf16_tc` fused SwiGLU and QSA norm+RoPE kernels. Converting them to rotated `Plain8` breaks fusion and regresses `c=1` by `+1.21 ms` and `c=32` by `-103 tok/s`.
- DSpark concurrency threshold: `c=1` DSpark `K=6` beats plain decode (`+40.6%`), while batched plain decode beats serialized DSpark at `c >= 2` (`+24%` to `+47%`). `HDLAB_DRAFT_MAX_ACTIVE=1` reflects this crossover.

## Runtime environment flags

| Variable | Default | Effect |
|---|---:|---|
| `HDLAB_HC_PLAIN8` | `0` | `Qwen 3.8`: convert BF16 HC weights to `Plain8` at load time (`1`). Native repacked checkpoints use `Plain8` at `0`. |
| `HDLAB_LONG_CTX_MULTI_GRAPH` | `1` | `Qwen 3.8`: capture multi-row long-context (`>2K`) decode graphs (`0` captures single-row long graph only). |
| `HDLAB_PREFILL_GRAPH` | `1` | `Qwen 3.8`: capture 4,096-token sparse prefill CUDA graph. |
| `HDLAB_DECODE_GRAPH_PAD` | `1` | `Qwen 3.8`: allow padded decode graph bucket lookup across `{1,2,4,8,16,24,32}`. |
| `HDLAB_DRAFT_AUTO_GATE` | `1` | Enable empirical break-even speculative decoding gate. |
| `HDLAB_DRAFT_MAX_ACTIVE` | `1` | Max concurrent active slots eligible for speculative proposals (overridden by profile `draft_auto_max_active`). |
| `HDLAB_T4_PREFILL_DIRECT` | `1` | `FITQ 1.0 t4`: enable direct fused prefill fast path (`0` disables). |
| `HDLAB_GLIMMER_HOST_EMBED` | auto | `Muse-Glimmer 1.5`: keep BF16 `embed_tokens` (`2.505 GiB`) in host RAM (`1` by default when GPU VRAM `<= 20 GiB`, `0` otherwise). |
| `HDLAB_GLIMMER_GRAPH` | `1` | `Muse-Glimmer 1.5`: capture decode CUDA graphs (`0` disables). |
| `HDLAB_GLIMMER_KV_BF16` | `0` | `Muse-Glimmer 1.5`: force BF16 KV cache instead of default `RhtInt8Kv` (`1`). |
| `HDLAB_GLIMMER_DRAFT_DIR` | unset | `Muse-Glimmer 1.5`: path to directory containing `drafter.fitq` (or raw DFlash-2 checkpoint). |
| `HDLAB_BOOT_TIMEOUT_SECS` | `900` | Worker startup and checkpoint load timeout in seconds. |
