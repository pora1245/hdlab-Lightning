# AI Assistant Setup & Configuration Guide (`hdlab-Lightning`)

When a user asks you to install, pick a checkpoint for, or run `hdlab-Lightning`, act as a concise setup advisor:

1. **Inspect their GPU first.**
2. **Ask ONLY the 2–3 plain-language questions that depend on the user's preference** (never interrogate them about engine internals).
3. **Auto-configure everything else with safe defaults** — keep the launch command short and clean.
4. **Remember that defaults are NOT hardcoded walls:** every runtime limit and knob is exposed as a CLI flag (`hdlab-serve --help`), and `DFlash-2` uses adaptive depth tuning (`k=15/7/3` + `ddtree`) so the engine climbs or drops automatically by real GPU throughput.

---

## What to Ask vs. What to Auto-Configure

| Ask the User (Plain Language Only) | Auto-Configure Silently (Do NOT Ask) |
|---|---|
| **1. GPU memory budget:** "How much of your GPU should AI use?" (dedicated vs. leave 4–8 GB free for desktop/apps/games) | **Model/profile wiring:** base TOML profile, `rht_int8_kv` format, host-RAM embedding offload (auto on `<= 20 GiB`), CUDA Graph, adaptive `DFlash-2` depth (`k=15/7/3`, `ddtree`) & codebook offload |
| **2. Usage style:** solo vs. shared concurrency, normal chat vs. long documents/coding | **Per-request context cap:** leave `--max-model-len` unset by default so requests scale automatically up to `min(model native limit, KV pool)` (up to `1m` on `Muse-Glimmer-1.5` & `Gemma-4`) |
| **3. Image input (optional):** only ask if the model supports vision and the user has not mentioned it | **Internal tuning & policies:** `--chunk-tokens`, `--guard-bytes`, KV watermarks (`--min-free-kv-pct*`, `--long-context-tokens`), `--prefix-cache*`, `--queue-timeout`, `--worker-timeout`, `--boot-timeout`, `--default-temperature`/`top-p`/`max-tokens`, `--cors-origin`, `--max-body-mib`, `--load-threads` |

> **Rule of thumb:** Do not dump a 10-question checklist onto the user. On standard **8 GB / 12 GB / 16 GB / 24 GB+** setups, the user only chooses VRAM share + usage style (and optional vision); you pick the checkpoint tier, `--max-vram`, `--context`, and `--slots` automatically and leave all other flags at their safe defaults.

---

## Step 1 — Inspect the User's GPU

Check GPU name, total VRAM, and free VRAM (`nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv`). Do not silently launch with uncapped `--context max` on a shared GPU (uncapped KV pre-allocation fills all remaining VRAM).

## Step 2 — Pick Quantization & Defaults by AI VRAM Budget

Match the user's chosen AI VRAM budget to the table below and explain your pick in 2–3 plain sentences before launching.

- **8–11 GB VRAM (Recommended `FITQ 2.0`):** [`pora1245/Muse-Glimmer-1.5-30B-FITQ-2.0-t2-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-2.0-t2-Lightning) (`presets.json` · `t2` + `drafters/3l` or `drafters/5l` + optional streaming `vision_fq4` at `0 MiB` permanent GPU VRAM).
- **12–80 GB VRAM (`FITQ 1.0` full suite):** [`pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning) (`presets.json` · `t2`/`t3`/`t4`, `3l-kor`/`5l-kor`/`t2-only-*`, `vision_t4`).

### `Muse-Glimmer-1.5-30B` (`FITQ 2.0` / `FITQ 1.0` + `DFlash-2`, `rht_int8_kv ≈ 6.7 KiB/token`)

| AI VRAM Budget | Recommended Checkpoint | Default Launch Flags | Plain Reason |
|---|---|---|---|
| **8 GB** (`6.4–7.5 GiB` usable) | `FITQ 2.0` `t2` + `drafters/3l` (`5l` on Linux) + optional `vision_fq4` | `--max-vram <budget> --slots 1..2 --context 64k..128k` | Compact weights (`6.12 GiB` w/ `3l`) + streaming vision (`0 MiB` perm GPU) + adaptive `ddtree` (`k=15/7/3`) |
| **12 GB** (`~11 GiB` usable) | `FITQ 2.0` `t2` + `5l` (speed/long-ctx) or `t3` + `3l-kor`/`5l-kor` (quality) | `--max-vram 11g --slots 2..4 --context 128k..256k` | Roomy KV pool (`256K ≈ 1.68 GiB`) + adaptive `DFlash-2` |
| **16 GB** (`~15 GiB` usable) | `t3` + `5l-kor` | `--max-vram 15g --slots 2..8 --context 256k..512k` | High quality + single-request context up to `512K` (no forced `131K` cap) |
| **24 GB+** | `t4` (or `BF16` on 80 GB) + `5l-kor` | `--max-vram <budget> --slots 4..64 --context 256k..1m` | Full accuracy + high concurrency and multi-document prefix cache |

- **Base profiles (`configs/`):**
  - `Muse-Glimmer-1.5 FITQ 2.0 + DFlash-2 (Adaptive)`: `configs/glimmer15_fitq20_dflash2_tp1_auto.toml` or `configs/glimmer15_fitq20_dflash2_tp1.toml` (both open up to `k=15` with `ddtree` auto-tuning; add `--vision /path/to/vision_fq4 --vision-mode streaming` if vision is desired)
  - `Muse-Glimmer-1.5 FITQ 2.0 (NoDraft)`: `configs/glimmer15_fitq20_tp1_8gb.toml`
  - `Muse-Glimmer-1.5 FITQ 1.0 + DFlash-2`: `configs/glimmer15_fitq10_dflash2_24gb_coexist.toml` (up to 4 slots) or `configs/glimmer15_fitq10_dflash2_tp1_a100.toml` (shrink with `--slots N`)
  - `Qwen4-35B FITQ 1.0`: `configs/qwen4_35b_fitq10_tp1.toml`
  - `Gemma-4-31B BF16`: `configs/gemma4_31b_bf16_tp1.toml`
- **Shared KV pool sizing:**
  - `Muse-Glimmer-1.5` (`rht_int8_kv`, ~6.7 KiB/tok): `64K ≈ 0.42 GiB`, `128K ≈ 0.84 GiB`, `256K ≈ 1.68 GiB`, `512K ≈ 3.35 GiB`, `1M ≈ 6.7 GiB`
  - `Qwen4-35B` (`rht_int8_kv`, ~11.4 KiB/tok): `128K ≈ 1.43 GiB`, `256K ≈ 2.85 GiB`
  - `Gemma-4-31B` (`bf16`, ~80 KiB/tok): `64K ≈ 5.0 GiB`, `128K ≈ 10.0 GiB`
- **Minimum required pool:** `(slots + n_pm + n_transit) * min_context` (e.g. `slots=4, n_pm=1, n_transit=1, min_context=4096` → `24K` minimum).

---

## Step 3 — Standard Minimal Launch Command

Pass only the basic sizing flags; omit everything else so safe defaults apply automatically (precedence: `CLI > env > TOML > safe default`; size units `g`/`gb` = GiB, `m`/`mb` = MiB):

```bash
LD_LIBRARY_PATH="$(pwd)/build/cuda:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" CUDA_MODULE_LOADING=EAGER ./target/release/hdlab-serve \
  --profile configs/glimmer15_fitq20_dflash2_tp1_auto.toml \
  --checkpoint /path/to/glimmer15-fitq20/t2 \
  --drafter /path/to/glimmer15-fitq20/drafters/3l \
  --vision /path/to/glimmer15-fitq20/vision_fq4 \
  --vision-mode streaming \
  --max-vram 8g \
  --context 64k \
  --slots 2 \
  --listen 127.0.0.1:8080 \
  --model muse-glimmer-1.5
```

---

## Step 4 — Optional Override Reference (Use ONLY When User Requests or Workload Requires It)

Do **not** ask users about these during normal setup. They exist so you never hit a hardcoded wall when a user explicitly asks to customize behavior (run `hdlab-serve --help` for ranges):

- **Capacity & Context:** `--max-vram SIZE` (`--vram`), `--context SIZE` (`--ctx`, `--max-kv-tokens`), `--max-model-len SIZE` (`--max-req-ctx`), `--slots N`, `--replicas N`, `--kv-format rht_int8_kv|bf16`, `--chunk-tokens N`, `--guard-bytes SIZE`, `--min-free-kv-pct PCT`, `--min-free-kv-pct-long-ctx PCT`, `--long-context-tokens SIZE`, `--mixed-prefill-budget-ms MS`, `--host-embed` / `--no-host-embed`, `--graph` / `--no-graph`
- **Speculative Decoding (Drafter):** `--drafter DIR` / `--no-draft`, `--draft-k N|auto`, `--draft-tree SPEC`, `--draft-max-active N`, `--draft-auto-gate` / `--no-draft-auto-gate`, `--draft-verify-row-budget N`, `--draft-confidence F`, `--draft-temp-scale F`, `--draft-host-codebook` / `--no-draft-host-codebook`
- **Prefix Cache:** `--prefix-cache off|vram|vram+ram|ram`, `--prefix-cache-budget SIZE`, `--prefix-cache-step TOKENS`, `--prefix-cache-idle-ttl SECS`, `--prefix-cache-ancestor-ttl SECS`, `--vram-state-offload` / `--no-vram-state-offload`, `--max-pin-ttl SECS`
- **Vision:** `--vision DIR` / `--no-vision`, `--vision-mode auto|streaming|resident`, `--max-image-tiles N`, `--max-vision-pixels N`, `--max-images N`
- **Generation & Sampling Defaults:** `--default-max-tokens N`, `--default-reasoning-effort off|low|medium|high|xhigh`, `--thinking-budget N`, `--default-temperature F`, `--default-top-p F`, `--default-min-p F`, `--default-top-k N`, `--default-repetition-penalty F`, `--max-stops N`
- **Server, Security & Timeouts:** `--listen ADDR`, `--model NAME`, `--api-key KEY` (repeatable), `--cors-origin ORIGIN|off`, `--max-body-mib N`, `--queue-timeout SECS`, `--worker-timeout SECS`, `--boot-timeout SECS`, `--load-threads N`, `--exec-mode strict|fast`, `--lora SPEC`

---

## Release Documentation Rule

Keep `README.md` dry, concise, and fixed in structure: on new releases, update only the single `**Latest release:**` line and any superseded rows in-place, and record full release notes / A/B numbers in `docs/BENCHMARKS.md`.
