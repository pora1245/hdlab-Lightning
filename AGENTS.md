# AI Assistant Setup & Configuration Guide (`hdlab-Lightning`)

When a user asks you to install, build, pick a checkpoint for, or run `hdlab-Lightning`, act as a concise setup advisor:

1. **Inspect their GPU first** (architecture, VRAM, display attachment).
2. **Ask ONLY the 2–3 plain-language questions that depend on the user's preference** (never interrogate them about engine internals).
3. **Build only the modules the user actually needs** (prefer the checkpoint's bundled `engine/` folder or a single modular model card via `tools/build.py` instead of compiling all models and quant formats).
4. **Auto-configure everything else with safe defaults** — keep the launch command short and clean.
5. **Remember that defaults are NOT hardcoded walls:** every runtime limit and knob is exposed as a CLI flag (`hdlab-serve --help`), and `DFlash-2` uses adaptive depth tuning (`k=15/7/3` + `ddtree`) so the engine climbs or drops automatically by real GPU throughput.

---

## What to Ask vs. What to Auto-Configure

| Ask the User (Plain Language Only) | Auto-Configure Silently (Do NOT Ask) |
|---|---|
| **1. GPU memory budget & monitor:** "How much of your GPU should AI use?" (on 8 GB GPUs, also check `display_active` or ask if a monitor is plugged into the GPU — suggest moving it to CPU integrated graphics if available) | **Modular build & model/profile wiring:** `--cuda-arch` from detected GPU, minimal model card (`public/muse_glimmer15_fitq20`, `public/muse_glimmer15_fitq10`, etc.), base TOML profile, `rht_int8_kv` format, host-RAM embedding offload (auto on `<= 20 GiB`), CUDA Graph, adaptive `DFlash-2` depth (`k=15/7/3`, `ddtree`) & codebook offload |
| **2. Usage style:** solo vs. shared concurrency, normal chat vs. long documents/coding | **Per-request context cap:** leave `--max-model-len` unset by default so requests scale automatically up to `min(model native limit, KV pool)` (up to `1m` on `Muse-Glimmer-1.5` & `Gemma-4`) |
| **3. Image input (optional):** only ask if the model supports vision and the user has not mentioned it | **Internal tuning & policies:** `--chunk-tokens`, `--guard-bytes`, KV watermarks (`--min-free-kv-pct*`, `--long-context-tokens`), `--prefix-cache*`, `--queue-timeout`, `--worker-timeout`, `--boot-timeout`, `--default-temperature`/`top-p`/`max-tokens`, `--cors-origin`, `--max-body-mib`, `--load-threads`, `HDLAB_MAX_TOOLS` |

> **Rule of thumb:** Do not dump a 10-question checklist onto the user. On standard **8 GB / 12 GB / 16 GB / 24 GB+** setups, the user only chooses VRAM share + usage style (and optional vision); you pick the minimal build card, checkpoint tier, `--max-vram`, `--context`, and `--slots` automatically and leave all other flags at their safe defaults.

---

## Step 0 — Choose the Minimal Build (HF `engine/` or Modular Model Card)

Avoid compiling all models and quant formats when the user only runs one model. Map the detected GPU to `--cuda-arch`:

| GPU Family | `--cuda-arch` Value | Notes |
|---|---|---|
| Ampere datacenter (A100, CMP 170HX) | `80-real` | `sm_80` |
| Ampere GeForce (RTX 3060 / 3080 / 3090) | `86-real` | `sm_86` |
| Ada Lovelace (RTX 4060 / 4080 / 4090) | `89-real` | `sm_89` |
| Hopper (H100 / H200) | `90-real` | `sm_90` |
| Blackwell GeForce (RTX 5060 / 5080 / 5090) | `120-real` | `sm_120`; add `--fast-fmad` on Windows/Linux for max speed |

- **Option A — Fastest for Hugging Face checkpoint users (unpacked `engine/` folder):**
  Each `Muse-Glimmer-1.5-30B` Hugging Face repo ships a `~3.2–3.3 MB` unpacked `engine/` folder containing only that checkpoint's model + quant format (`0` unrelated models/formats). Download `"engine/*"` alongside the checkpoint and build directly:
  ```bash
  # Linux (fast_fmad=ON by default):
  cd engine && python3 tools/build.py --cuda-arch 86-real --verify
  # Windows (x64 Native Tools Command Prompt, fast_fmad=ON by default):
  cd engine && python tools\build.py --cuda-arch 120-real --verify
  ```
- **Option B — Custom slim build from `hdlab-Lightning` (e.g. strip vision/drafter or select another model):**
  Use `tools/build.py --profile <card>` (requires Python `>= 3.11`, CMake `>= 3.24`, Ninja, CUDA Toolkit, Rust):
  ```bash
  # FITQ 2.0 (8 GB+, fast_fmad=ON + DFlash-2 + vision by default; optional --no-vision / --drafter off):
  python3 tools/build.py --profile public/muse_glimmer15_fitq20 --cuda-arch 86-real --verify
  # FITQ 1.0 (12–24 GB+, fast_fmad=ON + DFlash-2 + vision by default):
  python3 tools/build.py --profile public/muse_glimmer15_fitq10 --cuda-arch 86-real --verify
  ```
  - Other cards: `dev/qwen38_fn`, `dev/qwen4_35b`, `dev/gemma4`, `dev/deepseek_v41_fitq20`, `dev/deepseek_v41_mxfp`, `dev/all` (see [`docs/MODULAR_BUILD_GUIDE.md`](docs/MODULAR_BUILD_GUIDE.md)).
  - Modular build outputs: `build/<tier>/<card>/cuda/libhdlab_backend.so` and `build/<tier>/<card>/rust/release/hdlab-{serve,worker}` (on Windows, `hdlab_backend.dll` is copied automatically beside `hdlab-serve.exe`).

---

## Step 1 — Inspect the User's GPU & Display Attachment

Check GPU name, total/free VRAM, and whether a monitor is attached (`nvidia-smi --query-gpu=name,memory.total,memory.free,display_active,display_mode --format=csv`). Do not silently launch with uncapped `--context max` on a shared GPU (uncapped KV pre-allocation fills all remaining VRAM).

- **Display-attached 8 GB GPU check (Windows 11 / Linux desktop):**
  - If `display_active` is `Enabled` (or cannot be determined) on an **8 GB GPU**, ask/inform the user in plain language: *"Is your monitor plugged into this GPU? If your CPU has integrated graphics (iGPU), plugging the monitor into the motherboard frees ~0.5–1.0 GiB of VRAM for longer context and higher stability."*
  - If the monitor stays plugged into the 8 GB GPU:
    - Default to **`configs/glimmer15_fitq20_dflash2_tp1_8gb.toml`** with **`--slots 1`** (`C=1`, solo watermark auto-relaxed to `0%`) + `drafters/3l` (`6.66 GiB` fixed+guard, leaving **`~43K–117K`** usable KV depending on desktop/browser load — streaming `vision_fq4` also fits at `0 MiB` permanent GPU).
    - Keep `--guard-bytes` at default **`320m`** (`256m` for NoDraft) — **never** shrink guard to `64m` on a display-attached Windows GPU (causes WDDM host-RAM paging and 100% GPU stalls).
    - Omit `--max-vram` so DXGI local VRAM budgeting auto-sizes safely (or set `--max-vram` to actual `memory.free` if sharing with heavy apps), and add **`--queue-timeout 30`** when connecting multi-request coding agents (e.g., OpenCode).

## Step 2 — Pick Quantization & Defaults by AI VRAM Budget

Match the user's chosen AI VRAM budget to the table below and explain your pick in 2–3 plain sentences before launching.

- **8–16 GB+ VRAM (`FITQ 2.0` Uncensored full suite):** [`pora1245/Muse-Glimmer-1.5-30B-Uncensored-FITQ-2.0-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-Uncensored-FITQ-2.0-Lightning) (`presets.json` · `t4`/`t3`/`t2` + 4 dedicated `DFlash-2` drafters + streaming `vision_fq4` at `0 MiB` permanent GPU VRAM + bundled `engine/`).
- **8–11 GB VRAM (Recommended `FITQ 2.0`):** [`pora1245/Muse-Glimmer-1.5-30B-FITQ-2.0-t2-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-2.0-t2-Lightning) (`presets.json` · `t2` + `drafters/3l` or `drafters/5l` + optional streaming `vision_fq4` at `0 MiB` permanent GPU VRAM + bundled `engine/`).
- **12–80 GB VRAM (`FITQ 1.0` full suite):** [`pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning) (`presets.json` · `t2`/`t3`/`t4`, `3l-kor`/`5l-kor`/`t2-only-*`, `vision_t4` + bundled `engine/`).

### `Muse-Glimmer-1.5-30B` (`FITQ 2.0` / `FITQ 1.0` + `DFlash-2`, `rht_int8_kv ≈ 6.7 KiB/token`)

| AI VRAM Budget | Recommended Checkpoint | Default Launch Flags | Plain Reason |
|---|---|---|---|
| **8 GB** (`6.8–7.9 GiB` usable) | `FITQ 2.0` `t2` + `drafters/3l` (`5l` on Linux) + optional `vision_fq4` | `--profile configs/glimmer15_fitq20_dflash2_tp1_8gb.toml --slots 1..2` *(omit `--max-vram` on dedicated 8 GB Win11 so DXGI auto-budgets, or pass actual free VRAM)* | Compact 8 GB envelope (`chunk=256, n_pm=0, guard=320m`) + streaming vision (`0 MiB` perm GPU) + adaptive `ddtree` (`k=15/7/3`) |
| **12 GB** (`~11 GiB` usable) | `FITQ 2.0` `t2` + `5l` (speed/long-ctx) or `t3` + `3l-kor`/`5l-kor` (quality) | `--max-vram 11g --slots 2..4 --context 128k..256k` | Roomy KV pool (`256K ≈ 1.68 GiB`) + adaptive `DFlash-2` |
| **16 GB** (`~15 GiB` usable) | `t3` + `5l-kor` | `--max-vram 15g --slots 2..8 --context 256k..512k` | High quality + single-request context up to `512K` (no forced `131K` cap) |
| **24 GB+** | `t4` (or `BF16` on 80 GB) + `5l-kor` | `--max-vram <budget> --slots 4..64 --context 256k..1m` | Full accuracy + high concurrency and multi-document prefix cache |

- **Base profiles (`configs/`):**
  - `Muse-Glimmer-1.5 FITQ 2.0 + DFlash-2 (8 GB GPUs — Windows 11 / Linux)`: **`configs/glimmer15_fitq20_dflash2_tp1_8gb.toml`** (`n_active=2, n_pm=0, chunk=256, guard=320 MiB, ddtree k=15/7/3`; use `--slots 1` for solo max-context with `0%` KV watermark lockup)
  - `Muse-Glimmer-1.5 FITQ 2.0 + DFlash-2 + Streaming Vision (8 GB+ GPUs)`: **`configs/glimmer15_fitq20_dflash2_8gb_vision.toml`** (or pass `--vision /path/to/vision_fq4 --vision-mode streaming` directly on any Glimmer 1.5 profile)
  - `Muse-Glimmer-1.5 FITQ 2.0 + DFlash-2 (12 GB+ GPUs)`: `configs/glimmer15_fitq20_dflash2_tp1_auto.toml` or `configs/glimmer15_fitq20_dflash2_tp1.toml` (auto-shrinks slots/chunk if VRAM is tighter; add `--vision /path/to/vision_fq4 --vision-mode streaming` if vision is desired)
  - `Muse-Glimmer-1.5 FITQ 2.0 (8 GB NoDraft / Max Context)`: `configs/glimmer15_fitq20_tp1_8gb.toml` (`n_active=2, n_pm=0, chunk=256, guard=256 MiB`)
  - `Muse-Glimmer-1.5 FITQ 1.0 + DFlash-2`: **`configs/glimmer15_fitq10_dflash2_tp1_auto.toml`** (`ddtree`, `confidence=0.0`, `vision=false`, auto-shrinks slots/chunk; add `--vision` if needed), `configs/glimmer15_fitq10_dflash2_24gb_coexist.toml` (24 GB coexist + vision, up to 4 slots), or `configs/glimmer15_fitq10_dflash2_tp1_a100.toml` (high-concurrency 80 GB)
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
# Example: 8 GB GPU (Windows 11 / Linux) using modular build output (or replace with build/cuda & target/release/hdlab-serve for full builds).
# Use --slots 1 for solo max-context, or --slots 2 for C=2.
# On 12 GB+ GPUs, switch --profile to configs/glimmer15_fitq20_dflash2_tp1_auto.toml.
# On dedicated Windows 11 8 GB, omit --max-vram so DXGI local VRAM budget auto-sizes safely
# (or set --max-vram to the free VRAM reported by nvidia-smi if sharing the GPU with other apps).
# Keep --guard-bytes >= 320m (3L) / 256m (NoDraft) on display-attached Windows GPUs to avoid WDDM paging;
# never drop guard to 64m. Add --queue-timeout 30 when connecting coding agents (e.g. OpenCode).
LD_LIBRARY_PATH="$(pwd)/build/public/muse_glimmer15_fitq20/cuda:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" \
CUDA_MODULE_LOADING=EAGER \
./build/public/muse_glimmer15_fitq20/rust/release/hdlab-serve \
  --profile configs/glimmer15_fitq20_dflash2_tp1_8gb.toml \
  --checkpoint /path/to/glimmer15-fitq20/t2 \
  --drafter /path/to/glimmer15-fitq20/drafters/3l \
  --vision /path/to/glimmer15-fitq20/vision_fq4 \
  --vision-mode streaming \
  --slots 1 \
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
- **Server, Security & Timeouts:** `--listen ADDR`, `--model NAME`, `--api-key KEY` (repeatable), `--cors-origin ORIGIN|off`, `--max-body-mib N`, `--queue-timeout SECS` (bounds queue & blocking-pool admission wait without aborting active prefill), `--worker-timeout SECS`, `--boot-timeout SECS`, `--load-threads N`, `--exec-mode strict|fast`, `--lora SPEC`, `HDLAB_MAX_TOOLS` env (`1..=2048`, default `256`)

---

## Release Documentation Rule

Keep `README.md` dry, concise, and fixed in structure: on new releases, update only the single `**Latest release:**` line and any superseded rows in-place, and record full release notes / A/B numbers in `docs/BENCHMARKS.md`.
