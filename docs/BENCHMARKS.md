# Benchmarks and verification (`v0.83`)

Measurements were collected on a single Ampere 80 GB GPU (`sm_80`, 126 SMs @ 975 MHz, 2,211.8 GB/s HBM, 40 MiB L2, 251.6 TFLOPS BF16, 503.2 TOPS INT8) running `Qwen 3.8 Flash-Next` (`FITQ 1.0 4.50 bpw`) with native `HC Plain8 (INT8)` weights.

## Verification summary

| Check | Result | Notes |
|---|---|---|
| CUDA build & spill gate (`sm_80;sm_86`) | pass | Release (`1,414` entries) and Strict (`976` entries): `0` warnings, `STACK:0 LOCAL:0` |
| Arena & post-seal guard | pass | `F_mib = 78.3 MiB` (`<= 96 MiB`), `LD_PRELOAD` `post_seal_calls = 0` |
| GPU parallel sampling differential test | pass | `1,670 / 1,670` cases (incl. `temperature = 1e-38`, extreme penalties, greedy full-vocab `log_softmax`) |
| GPU parity (`gdn32`, `prod`, `graph`) | pass | `cosine_sim = 1.000000000`, CUDA Graph decode / VerifyChain / DSpark replay `0-diff` |
| Host & workspace tests | pass | Rust workspace (`0` warnings), CTest `9/9`, C++ host suites `5/5`, Tier-2 isolation `35/35` |
| Quality & long-context gate | pass | `8/8` coding/math/reasoning/Korean/JSON match, `16K` and `64K` needle JSON extraction |
| Serving stress gate | pass | `/health` max `1.31 ms` under load, mid-prefill cancel reclaim `614 ms`, `0` failures in 487 probes |

## CUPTI GPU-only scorecard (`HC Plain8`)

Excludes `ENGINE_HOST_GAP`. The 100% theoretical ceiling is derived from HBM bandwidth and tensor-core limits at the measured active experts per layer.

| Workload | Experts/layer | Actual (`tok/s`) | 50% SOL | 100% ceiling | Total SOL | FITQ SOL | Engine SOL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c=1` decode | 10.0 | 105.8 (9.448 ms) | 187.0 | 373.9 | 28.3% | 31.9% (5.409 ms) | 23.5% (4.039 ms, HC 1.908 ms) |
| `16K c=1` decode | 10.0 | 100.7 (9.933 ms) | 187.0 | 373.9 | 26.9% | 31.2% (5.530 ms) | 21.5% (4.403 ms, HC 1.912 ms) |
| `c=16` decode | 29.7 | 998.6 (16.022 ms) | 1,481.7 | 2,963.4 | 33.7% | 32.3% (9.002 ms) | 35.5% (7.021 ms, HC 3.022 ms) |
| `c=32` decode | 36.9 | 1,654.2 (19.344 ms) | 2,139.6 | 4,279.3 | 38.7% | 31.0% (10.757 ms) | 48.2% (8.587 ms, HC 3.335 ms) |
| `16K` prefill (4096) | 417.1 | 10,820.9 (378.526 ms) | 15,084.8 | 30,169.7 | 35.9% | 36.8% (217.112 ms) | 34.6% (161.414 ms, HC 54.17 ms) |
| `16K` prefill (3752) | 417.1 | 10,556.5 (355.420 ms) | 15,083.8 | 30,167.6 | 35.0% | 35.0% (209.326 ms) | 35.0% (146.094 ms, HC 49.39 ms) |

## End-to-end scorecard (clean host)

| Configuration | `c=1` (`tok/s` / `TTFT` / `p99`) | `c=16` (`tok/s` / `TTFT p50` / `p99`) | `c=32` (`tok/s` / `TTFT p50` / `p99`) | `16K` prefill (`tok/s` / `TTFT`) | `64K` prefill (`tok/s` / `TTFT`) | `W_mib` / KV tokens |
|---|---|---|---|---|---|---|
| NoDraft `HC Plain8` | 110.67 / 48.1 ms / 9.59 ms | 850.46 / 189.2 ms / 19.89 ms | 1,361.38 / 276.5 ms / 24.70 ms | 7,626.5 / 3,625 ms | 7,552.9 / 14,634 ms | 68,769.9 MiB / 595,648 (+45,056) |
| NoDraft `BF16` | 106.03 / 50.7 ms / 10.25 ms | 829.06 / 190.6 ms / 19.58 ms | 1,317.71 / 293.8 ms / 23.75 ms | 6,777.4 / 4,079 ms | 6,795.2 / 16,266 ms | 69,372.3 MiB / 550,592 |
| DSpark `HC Plain8` | 128.95 (sweep) / 52.6 ms | 805.42 (sweep) / 193.1 ms | 1,269.83 (sweep) / 275.5 ms | 6,508.3 / 4,248 ms | 6,283.8 / 17,589 ms | 69,333.1 MiB / 484,736 (+45,056) |
| DSpark `BF16` | 131.66 / 50.1 ms / 21.52 ms | 788.63 / 205.1 ms / 20.56 ms | 1,288.34 / 255.8 ms / 34.36 ms | 6,311.5 / 4,380 ms | 6,876.5 / 16,073 ms | 69,935.5 MiB / 439,680 |

Long-context multi-row decode (`c=16` at `14.5K` tokens) improves from `255.8` to `279.8 tok/s` (`+9.4%`) with the 14 short+long decode graphs enabled. DSpark chat sweep (`c=1..32`, `HC Plain8`): `128.95 -> 805.42 -> 1,269.83 tok/s` at `temperature=0.0`, and `109.3 -> 1,158.4 tok/s` at `temperature=0.7`.

## Ablation notes

- Hyper-Connection (`HC`) tensors (`2560x10240`, `10240x2560`, 194 tensors): unrotated `Plain8` (`INT8`, `rot_in=1`) keeps cosine similarity at `0.99990-0.99995`, cuts `602.4 MiB` of weight VRAM (`+45,056` KV tokens), and outperforms BF16 across all five E2E benchmarks (`+2.6%` to `+12.5%`). Native repacked checkpoints load directly with `HDLAB_HC_PLAIN8=0`.
- Shared expert (`472 MB`) and QSA `K/V/idx` (`102 MB`) tensors: kept in BF16. Converting them to rotated `Plain8` disables fused BF16 SwiGLU and QSA norm+RoPE kernels, regressing `c=1` by `+1.21 ms` and `c=32` by `-103 tok/s`.
- DSpark concurrency threshold: `c=1` DSpark `K=6` beats plain decode (`+40.6%`), while batched plain decode beats serialized DSpark at `c >= 2` (`+24%` to `+47%`). `HDLAB_DRAFT_MAX_ACTIVE=1` reflects this crossover.

## Runtime environment flags

| Variable | Default | Effect |
|---|---:|---|
| `HDLAB_HC_PLAIN8` | `0` | Convert BF16 HC weights to `Plain8` at load time (`1`). Native repacked checkpoints use `Plain8` at `0`. |
| `HDLAB_LONG_CTX_MULTI_GRAPH` | `1` | Capture multi-row long-context (`>2K`) decode graphs (`0` captures single-row long graph only). |
| `HDLAB_PREFILL_GRAPH` | `1` | Capture 4,096-token sparse prefill CUDA graph. |
| `HDLAB_DECODE_GRAPH_PAD` | `1` | Allow padded decode graph bucket lookup across `{1,2,4,8,16,24,32}`. |
| `HDLAB_DRAFT_AUTO_GATE` | `1` | Enable empirical break-even speculative decoding gate. |
| `HDLAB_DRAFT_MAX_ACTIVE` | `1` | Max concurrent active slots eligible for DSpark proposals. |
| `HDLAB_DECODE_ROUTER_BF16TC_SK` | `0` | Split-K decode router (`0` uses `cuBLASLt`, which is faster). |
| `HDLAB_BOOT_TIMEOUT_SECS` | `900` | Worker startup and checkpoint load timeout in seconds. |
