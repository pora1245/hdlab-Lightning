# AI Assistant Setup & Configuration Guide (`hdlab-Lightning`)

When a user asks you to install, choose a model for, or run `hdlab-Lightning`, **do not silently launch with uncapped defaults** (uncapped KV pre-allocation fills all remaining GPU VRAM, which can grab 98% of a 24 GB card for ~1M-2M KV tokens the user does not need).

Keep the engine compact and act as the user's setup advisor: inspect their GPU first, ask plain-language questions, explain your recommendation clearly, and launch with explicit `--max-vram`, `--context`, and `--slots` flags.

---

## Step 1 — Inspect the User's GPU First

Check GPU name, total VRAM, and currently free VRAM (e.g. `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv`).

## Step 2 — Ask the User in Plain Language (Not Raw Config Jargon)

Ask two short, everyday questions before picking a checkpoint or starting `hdlab-serve`:

1. **GPU memory sharing ("How much of your GPU should AI use?")**
   Give concrete choices tailored to their actual GPU. Example on a **24 GB GPU**:
   - **Dedicated to AI (`~24 GB`, `--max-vram max`)** — best quality, speed, and long-context capacity.
   - **Keep ~4 GB free for desktop / browsing (`~20 GB`, `--max-vram 20g`)** — balanced daily setup.
   - **Keep ~8 GB free for image generation / gaming / video (`~16 GB`, `--max-vram 16g`)** — comfortable coexistence.
   - **Custom** — e.g. "leave 6 GB free" → `--max-vram 18g`.
   *(Adjust the concrete numbers naturally for 12 GB, 16 GB, 32 GB, or 80 GB GPUs.)*

2. **Usage style (context length & concurrency)**
   - **Concurrency:** solo use (`--slots 1` or `2`), small shared setup (`--slots 4`), or higher batch serving (`--slots 8`..`64`).
   - **Shared KV pool size (`--context`):** `--context` caps the **shared KV pool across all active slots and prefix cache** (it does not raise a model's native per-request context limit; scale it up if multiple long documents run concurrently):
     - Light chat / single user (`--context 64k`)
     - Long documents / coding + prefix cache (`--context 128k` or `256k`)
     - Heavy multi-document / ultra-long (`--context 512k`, `1m`, or `max`)

## Step 3 — Match the User's Budget to the Right Profile, Checkpoint, and Flags

Match the user's **chosen AI VRAM budget** (not necessarily full GPU size) and usage style to the right profile and KV budget, and explain *why* in 2-3 plain sentences before launching.

- **Choosing & downloading `Muse-Glimmer-1.5-30B` FITQ checkpoints:**
  - **8–11 GB VRAM (Recommended `FITQ 2.0`):** [`pora1245/Muse-Glimmer-1.5-30B-FITQ-2.0-t2-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-2.0-t2-Lightning) (`presets.json` · `t2` + `drafters/3l` or `drafters/5l`; use `configs/glimmer15_fitq20_dflash2_tp1.toml` or `configs/glimmer15_fitq20_tp1_8gb.toml`).
  - **12–80 GB VRAM / Vision (`FITQ 1.0` suite):** [`pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning) ([`presets.json`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning/raw/main/presets.json) · `t2`/`t3`/`t4`, `3l-kor`/`5l-kor`/`t2-only-*`, `vision_t4`).
  - Quick VRAM budget mapping: **8–11 GB** → `t2` + `t2-only-3l/5l-kor` (`--slots 2 --context 64k`) · **12–17 GB** → `t3` + `3l/5l-kor` (`--slots 2..4 --context 64k..128k`) · **18–24 GB** → `t4` + `5l-kor` (`--slots 2..4 --context 128k..256k`) · **25–80 GB+** → `t4` (or `BF16` on 80 GB) + `5l-kor` (`--slots 4..64 --context 256k..512k`).

### Base Profiles & Shared KV Pool Reference

- **Base profiles in `configs/`:**
  - `Muse-Glimmer-1.5 FITQ 2.0 + DFlash-2`: `configs/glimmer15_fitq20_dflash2_tp1.toml` (text-only `vision = false`, `--slots N` / `--max-vram` / `--context` adjustable) or NoDraft `configs/glimmer15_fitq20_tp1_8gb.toml`
  - `Muse-Glimmer-1.5 FITQ 1.0 + DFlash-2`: `configs/glimmer15_fitq10_dflash2_24gb_coexist.toml` (up to 4 slots, vision enabled) or `configs/glimmer15_fitq10_dflash2_tp1_a100.toml` (higher concurrency — shrink cleanly with `--slots N`)
  - `Muse-Glimmer-1.5 FITQ (NoDraft)`: `configs/glimmer15_fitq10_tp1_5080.toml`
  - `Qwen4-35B FITQ`: `configs/qwen4_35b_fitq10_tp1.toml`
  - `Gemma-4-31B BF16`: `configs/gemma4_31b_bf16_tp1.toml`
- **Shared KV pool memory:**
  - `Muse-Glimmer-1.5` (`rht_int8_kv`, ~6.7 KiB/tok): `64K ≈ 0.42 GiB`, `128K ≈ 0.84 GiB`, `256K ≈ 1.68 GiB`, `512K ≈ 3.35 GiB`
  - `Qwen4-35B` (`rht_int8_kv`, ~11.4 KiB/tok): `128K ≈ 1.43 GiB`, `256K ≈ 2.85 GiB`
  - `Gemma-4-31B` (`bf16`, ~80 KiB/tok): `64K ≈ 5.0 GiB`, `128K ≈ 10.0 GiB`
- **Minimum required pool:** `(slots + n_pm + n_transit) * min_context` (e.g. `slots = 4`, `n_pm = 1`, `n_transit = 1`, `min_context = 4096` → `24K` minimum).

## Step 4 — Launch Cleanly with Compact Engine Flags

`hdlab-serve` stays intentionally minimal and accepts explicit budgets directly on the CLI (precedence: `CLI > env > TOML`; size units `g`/`gb` = GiB, `m`/`mb` = MiB):

```bash
LD_LIBRARY_PATH="$(pwd)/build/cuda:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" \
CUDA_MODULE_LOADING=EAGER \
HDLAB_GLIMMER_DRAFT_DIR=/path/to/drafters/5l-kor \
HDLAB_GLIMMER_VISION_MODE=streaming \
./target/release/hdlab-serve \
  --profile configs/glimmer15_fitq10_dflash2_24gb_coexist.toml \
  --checkpoint /path/to/checkpoint-dir \
  --max-vram 20g \
  --context 128k \
  --slots 4 \
  --listen 127.0.0.1:8080 \
  --model muse-glimmer-1.5 \
  --api-key local
```

- `--max-vram <SIZE>` (alias `--vram`): e.g. `16g`, `20g`, `18000m`, or `max` (full GPU)
- `--context <SIZE>` (aliases `--ctx`, `--max-kv-tokens`): e.g. `64k`, `128k`, `256k`, `512k`, `1m`, or `max` (fill remaining VRAM)
- `--slots <N>`: concurrent active request slots (`1..256`; when raising above a profile's original `n_active`, pick a larger-concurrency profile if you also want higher speculative verify concurrency)
- For 3-layer `DFlash-2` drafters (`3l-kor` / `t2-only-3l-kor`), set `HDLAB_GLIMMER_TREE="7,2,1,1"` (`k=11`); for GPU-native dynamic tree verification (`v0.90.0+`), set `HDLAB_GLIMMER_TREE="ddtree"` (or `draft_tree = "ddtree"` in TOML).
- Equivalent TOML fields: `available_bytes`, `max_kv_tokens`, `n_active`, `draft_tree`, `drafter_path`.

---

## Documentation Maintenance Rule (For Agents Pushing Updates)

- **Keep `README.md` dry, concise, and fixed in tone:** do **not** keep appending per-patch kernel details or stacking new benchmark rows on every commit.
- **On a new release:** update only the `Latest release` line in `README.md`, replace outdated numbers in-place in the summary table if superseded, and record detailed release notes / A/B benchmarks in `docs/BENCHMARKS.md` (and GitHub Releases).
- **Keep repository boundaries strict:** GitHub (`hdlab-Lightning`) is engine-first; Hugging Face (`Muse-Glimmer-1.5-30B-FITQ-Lightning`) is checkpoint-first (do not copy engine patch notes, build flags, or internal QA logs onto Hugging Face).
