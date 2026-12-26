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

## Step 3 — Recommend the Best Quantization & Flags (With Plain Reasons)

Match the user's **chosen AI VRAM budget** (not necessarily full GPU size) and usage style to the right quantization and KV budget, and explain *why* in 2-3 plain sentences before launching.

### `Muse-Glimmer-1.5-30B` (`FITQ 1.0` + `DFlash-2`, `rht_int8_kv ≈ 6.7 KiB/token`)

| AI VRAM Budget | Recommended Quantization | Suggested Flags | Expected Usage & Plain Reason |
|---|---|---|---|
| **8–11 GB** (e.g. 12 GB card with headroom, or 8 GB cap) | `t2-max` + `3L/5L` drafter | `--max-vram <budget> --slots 2 --context 64k` | Compact weights + ~0.42 GiB KV; fastest decode with safe margin on tight VRAM |
| **12–17 GB** (e.g. 12–16 GB card, or 24 GB card leaving 8 GB free) | `t3-max` + `5L` drafter | `--max-vram <budget> --slots 2..4 --context 64k..128k` | Strong quality (~12 GB checkpoint, auto host-RAM offload when needed) + ~0.42-0.84 GiB KV |
| **18–24 GB** (e.g. 24 GB card leaving 4–6 GB free, or 24 GB dedicated) | `t4-max` + `5L` drafter | `--max-vram <budget> --slots 2..4 --context 128k..256k` | Full `48/48` accuracy (`t4+t5`) + ~0.84-1.68 GiB KV (~17.3-18.5 GB total) with safe headroom |
| **25–80 GB+** (RTX 5090 / A100 / H100) | `t4-max` (or `BF16` on 80 GB) + `5L` drafter | `--max-vram <budget> --slots 4..64 --context 256k..512k` (or `1m` / `max` if requested) | Scales concurrency and long-context prefix cache cleanly without over-allocating VRAM |

### Starting Profiles & KV Pool Quick Reference

- **Base profiles in `configs/`:**
  - `Muse-Glimmer-1.5 FITQ + DFlash-2`: `configs/glimmer15_fitq10_dflash2_24gb_coexist.toml` (up to 4 slots) or `configs/glimmer15_fitq10_dflash2_tp1_a100.toml` (higher concurrency — shrink cleanly with `--slots N`)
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
LD_LIBRARY_PATH="$(pwd)/build/cuda:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" CUDA_MODULE_LOADING=EAGER ./target/release/hdlab-serve   --profile configs/glimmer15_fitq10_dflash2_24gb_coexist.toml   --checkpoint /path/to/checkpoint-dir   --max-vram 20g   --context 128k   --slots 4   --listen 127.0.0.1:8080   --model muse-glimmer-1.5   --api-key local
```

- `--max-vram <SIZE>` (alias `--vram`): e.g. `16g`, `20g`, `18000m`, or `max` (full GPU)
- `--context <SIZE>` (aliases `--ctx`, `--max-kv-tokens`): e.g. `64k`, `128k`, `256k`, `512k`, `1m`, or `max` (fill remaining VRAM)
- `--slots <N>`: concurrent active request slots (`1..256`; when raising above a profile's original `n_active`, pick a larger-concurrency profile if you also want higher speculative verify concurrency)
- Equivalent TOML fields: `available_bytes`, `max_kv_tokens`, `n_active`, `draft_tree`.
