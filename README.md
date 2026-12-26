# HDLab Lightning

Ultra-lightweight general-purpose INT8 and FITQ Rust/CUDA LLM inference engine for Linux and native Windows 11. Supports `FITQ 1.0` mixed-precision trellis (`t2`, `t3`, `t3p5`, `t4`, `t5`, `plain8`), `W4A8` (`fractional_q4`), and `BF16` weights with `RHT_INT8` KV cache, tree-verified speculative decoding (`DFlash-2` v5.3 with exact stochastic `T>0` Top-4 tree, `DSpark`), RAM-streaming multimodal vision (14 pure-Rust image formats, `0 MiB` permanent GPU weights), hardware-agnostic SM/L2/bandwidth auto-tuning (zero single-card overrides), CUDA Graph decode/prefill execution, and an OpenAI-compatible HTTP/SSE gateway. GPU memory is sealed once at startup (`post_seal_calls = 0`), device kernels enforce zero register spills (`STACK:0 LOCAL:0`), and custom BF16/INT8 Tensor Core kernels remove all external GPU math library dependencies (`0` `cuBLAS`/`cuBLASLt`). Supports all INT8 Tensor Core-capable NVIDIA GPUs from Ampere through Blackwell and beyond (`sm_80`, `sm_86`, `sm_87`, `sm_89`, `sm_90`, `sm_100`, `sm_103`, `sm_120`, `sm_121` + `compute_80` PTX forward compatibility) with zero register spills across all architectures; physically verified on Ampere (`sm_80`, `sm_86`, native SASS and forced `compute_80` PTX JIT) and Blackwell (`sm_120`).

## Footprint

Measured on Release builds:
- Native Windows 11 single-arch (`sm_120`): `hdlab-serve.exe` `9.0 MiB` + `hdlab-worker.exe` `0.95 MiB` + `hdlab_backend.dll` `9.1 MiB` (`19.0 MiB` total).
- Linux dual-arch (`sm_80;sm_86`): `hdlab-serve` `12.6 MiB` + `hdlab-worker` `1.9 MiB` + `libhdlab_backend.so` `40.3 MiB` (`54.8 MiB` total).

| Metric | HDLab Lightning | Typical PyTorch/vLLM stack | Reduction |
|---|---:|---:|---:|
| Runtime install (disk) | 19.0 MiB (Win `sm_120`) / 54.8 MiB (Linux `sm_80;sm_86`) | ~6-8 GB (`pip install vllm` + PyTorch/CUDA) | ~99% smaller |
| Non-weight/KV GPU overhead | 78-240 MiB `F` arena (`post_seal_calls = 0`; `0 B` WDDM paging on Windows) | ~1.0-4.0 GiB (CUDA context, PyTorch allocator, graph/activation buffers) | ~80-92% smaller |
| External ML & GPU math libraries | 0 (`libcudart` only on Linux; zero external NVIDIA DLLs on Windows) | Python, PyTorch, Triton, cuBLAS/cuBLASLt, cuDNN, NCCL | 100% removed |
| Core source code | 84.3K LOC (18.5K Rust, 65.9K CUDA/C++) | - | - |

## Layout

| Path | Role |
|---|---|
| `crates/hdlab-serve` | HTTP/SSE gateway (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/health/ready`, `/metrics`), reasoning/tool parsing, `LangGuard`, prefix-cache eviction, `SIGTERM` drain |
| `crates/hdlab-worker`, `crates/hdlab-core`, `crates/hdlab-sys` | Isolated GPU worker supervisor (Linux POSIX / Windows Win32 Job Object + named shared memory), ring IPC, adaptive draft controller (`draft_verify_row_budget`), grammar masks (`llguidance`), C ABI bindings |
| `cuda/core/`, `cuda/quant/` | Sealed static arena, custom `bf16_tc` Tensor Core GEMM/SwiGLU, GPU-parallel exact sampler, CUDA graph policy, `FITQ 1.0` (`t2`/`t3`/`t3p5`/`t4`/`t5`/`plain8`), `fractional_q4` W4A8, `BF16` linear, `safetensors` loader, `RHT_INT8` KV cache |
| `cuda/models/`, `cuda/capabilities/`, `tools/` | Model drivers, speculative drafters (`DFlash-2`, `DSpark`), vision hooks, offline `fitq_repack` CLI |

## Architecture

The HTTP gateway (`hdlab-serve`) runs in a separate OS process from the GPU worker (`hdlab-worker`) and communicates over a shared-memory ring (POSIX shared memory + futex on Linux; Win32 `CreateFileMappingW` + `WaitOnAddress` + Job Object lifecycle fencing on Windows 11). Per-stream bounded SSE channels isolate slow HTTP clients from the worker loop, and disconnected requests cancel at prefill chunk boundaries with slot and KV rollback.

The CUDA backend pre-allocates and seals all weight, activation, and paged KV arenas during initialization (`post_seal_calls = 0`). On Windows 11, DXGI `QueryVideoMemoryInfo` budgets VRAM against the OS local budget to prevent WDDM host-memory paging. Decode and prefill paths execute via CUDA graphs with custom quantized GEMV/IMMA kernels, custom BF16/INT8 Tensor Core kernels (zero `cuBLASLt`), optional host-RAM embedding and codebook offload for 12-16 GB GPUs, batched GPU-parallel exact sampling across stochastic, logprobs, and grammar-masked requests, rotated INT8 KV compression (`RHT_INT8`), and adaptive speculative decoding (`DFlash-2` / `DSpark`).

## Build

### Linux (x86-64)

Requires Linux x86-64, CUDA Toolkit (12.x/13.x), CMake `>= 3.24`, a C++20 compiler, Python `>= 3.10`, and Rust matching [`rust-toolchain.toml`](rust-toolchain.toml).

```bash
# Universal multi-arch fatbin + compute_80 PTX (Ampere/Ada/Hopper/Blackwell + future SM80+ GPUs):
cmake --preset universal
cmake --build build/universal -j"$(nproc)"
ctest --test-dir build/universal --output-on-failure

# Or build a smaller single/dual-arch target (any subset of 80/86/87/89/90/100/103/120/121 + 80-virtual):
cmake -S . -B build \
  -DHDLAB_WITH_CUDA=ON \
  -DHDLAB_FAST_FMAD=ON \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;80-virtual" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# Verify zero register spills and zero cuBLAS imports
cuobjdump -res-usage build/cuda/libhdlab_backend.so | grep -E "STACK:[1-9]|LOCAL:[1-9]" && exit 1 || echo "0 spills"
ldd build/cuda/libhdlab_backend.so | grep -i cublas && exit 1 || echo "0 cublas"

# Host unit tests (CPU mock, no GPU required)
cargo test --workspace

# Serving binaries linked against libhdlab_backend.so
HDLAB_BACKEND_LIB_DIR="$(pwd)/build/cuda" \
  cargo build --release --bin hdlab-serve --bin hdlab-worker
```

### Windows 11 (native, no WSL2)

Requires Visual Studio 2022 Build Tools (MSVC C++20), Ninja, CMake `>= 3.24`, CUDA Toolkit `>= 13.0`, and Rust (`x86_64-pc-windows-msvc`). Run from an x64 Native Tools Command Prompt:

```bat
cmake -S . -B build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DHDLAB_WITH_CUDA=ON ^
  -DHDLAB_FAST_FMAD=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=120-real
cmake --build build
ctest --test-dir build --output-on-failure

REM Verify zero external NVIDIA DLLs (KERNEL32 + MSVC CRT only)
dumpbin /dependents build\cuda\hdlab_backend.dll

REM Host tests (CPU mock) and serving binaries
set HDLAB_BACKEND_LIB_DIR=
cargo test --workspace --locked
set HDLAB_BACKEND_LIB_DIR=%CD%\build\cuda
cargo build --release --locked --bin hdlab-serve --bin hdlab-worker
```

Without `HDLAB_BACKEND_LIB_DIR`, `hdlab-sys` compiles the CPU mock driver for host tests.

## Usage

```bash
LD_LIBRARY_PATH="$(pwd)/build/cuda:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" \
CUDA_MODULE_LOADING=EAGER \
./target/release/hdlab-serve \
  --profile configs/<profile>.toml \
  --checkpoint /path/to/checkpoint-dir \
  --listen 127.0.0.1:8080 \
  --model <model-name> \
  --api-key local
```

When `max_kv_tokens` is unset, `hdlab-serve` prompts interactively on a terminal with exact per-tier KV VRAM estimates and a GPU-aware recommendation (or applies that recommendation automatically in non-interactive runs instead of pre-allocating 100% of remaining VRAM). Pass `--context <size>` (`32k`, `64k`, `128k`, `256k`, `1m`, `recommended`, `ask`, or `max`), set `HDLAB_MAX_KV_TOKENS`, or set `max_kv_tokens` in TOML to skip the prompt.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer local" \
  -H "Content-Type: application/json" \
  -d '{"model":"<model-name>","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

Optional offline checkpoint repacking (`BF16` tensors to unrotated `Plain8` `INT8` with SHA-256 verification):

```bash
./build/tools/fitq_repack --input src/model.fitq --output dst/model.fitq --hc-plain8 --shared-plain8 --threads 8
```

## Tested hardware and models

All runs verified with `post_seal_calls = 0`, zero register spills (`STACK:0 LOCAL:0`), and zero `cuBLAS`/`cuBLASLt` dependencies:

| Hardware / OS | Arch | Tested model | Format | `B=1` decode | Peak batch / concurrent | Prefill | Speculative (`C=1`) |
|---|---|---|---|---:|---:|---:|---:|
| RTX 5080 16 GB (Windows 11, **v5.3**) | Blackwell (`sm_120`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t4-max` + Golden `5L` + RAM Vision | 55.6 tok/s (NoDraft) | — | — | **189.1 / 176.6 tok/s** (`-1.6% ms/r` vs v5.2, `82.0K` eff KV) |
| RTX 5080 16 GB (Windows 11, **v5.3**) | Blackwell (`sm_120`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t3-max` + Golden `5L` + RAM Vision | 72.4 tok/s (NoDraft) | — | — | **226.4 / 232.7 tok/s** (`-1.3% ms/r`, `min_p`: **240.2**, `585.2K` eff KV) |
| RTX 5080 16 GB (Windows 11, **v5.3**) | Blackwell (`sm_120`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t2-max` + Golden `5L` + RAM Vision | 103.1 tok/s (NoDraft) | — | — | **273.7 / 245.1 tok/s** (`-0.8% ms/r`, `1.19M` eff KV) |
| RTX 3060 12 GB (Linux, **v5.3**) | Ampere (`sm_86`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t3-max` + Golden `5L/3L` + RAM Vision | 29.4 tok/s (NoDraft) | — | — | **91.5 / 91.8 tok/s** (`5L`, `119.9K` KV, `min_p` `+1.7%`) / **69.9** (`3L`, `186K` KV) |
| RTX 3060 12 GB (`8 GB` cap, **v5.3**) | Ampere (`sm_86`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t2-max` + Golden `5L/3L` + RAM Vision | 44.9 tok/s (NoDraft) | — | — | **115.7 / 114.2 tok/s** (`5L`, `95K` KV, `min_p` `+2.3%`) / **97.7** (`3L`, `161K` KV) |
| RTX 5080 16 GB (Windows 11) | Blackwell (`sm_120`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t4` + `DFlash-2 t2-ldlq` | 53.0 tok/s (NoDraft) | 1,215.4 tok/s (`DFlash-2 C=8`, `151.9/u`) | 5,285 tok/s (`P=512`) | 403.8 tok/s (`82.3K` KV, `0 B` paging) |
| RTX 5080 16 GB (Windows 11) | Blackwell (`sm_120`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t3` + `DFlash-2 t2-ldlq` | 69.0 tok/s (NoDraft) | 2,011.9 tok/s (`B=80`) / 700.6 (`DFlash-2 C=4`) | 5,209 tok/s (`P=512`) | 373.3 tok/s (`547.3K` KV) |
| RTX 3060 12 GB (Linux) | Ampere (`sm_86`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t3` + `DFlash-2 t2-ldlq` | 29.3 tok/s (NoDraft) | 534.4 tok/s (`B=30`) / 267.6 (`DFlash-2 C=4`) | 1,388 tok/s (`P=512`) | 166.7 tok/s (`107.8K` KV) |
| Ampere 80 GB (Linux) | Ampere (`sm_80`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t4` + `DFlash-2` | 66.6 tok/s | 1,694.1 tok/s (`DFlash-2 C=64`) | 3,980 tok/s (`W4A8 P=1024`) | 405.4 tok/s (`8.58M` KV) |
| Ampere 80 GB (Linux) | Ampere (`sm_80`) | `Muse-Glimmer 1.5 30B` | `W4A8` (`fractional_q4`) + `DFlash-2` | 91.3 tok/s | 2,243.3 tok/s (`B=128`) | 3,980 tok/s (`P=1024`) | 486.4 tok/s (`9.21M` KV) |
| Ampere 80 GB (Linux) | Ampere (`sm_80`) | `Muse-Glimmer 1.5 30B` | `BF16` + `DFlash-2` | 34.7 tok/s | 1,482.3 tok/s (`B=64`) | 2,885 tok/s (`P=1024`, 0 `cuBLASLt`) | 217.2 tok/s (`2.87M` KV) |
| Ampere 80 GB (Linux) | Ampere (`sm_80`) | `Qwen 3.8 Flash-Next` | `FITQ 1.0 4.50 bpw` | 142.0 tok/s (`FMAD`) / 110.7 | 1,736.7 tok/s (`C=32`) | 11,263 tok/s (`4K`, 0 `cuBLASLt`) | 129.0 tok/s (`DSpark`) |

Unified `Muse-Glimmer 1.5 30B` checkpoints (`t4-max`, `t3-max`, `t2-max`, Golden `3L`/`5L` drafters, `vision_t4`): [`pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning`](https://huggingface.co/pora1245/Muse-Glimmer-1.5-30B-FITQ-Lightning). Full concurrency sweeps, Engine v5.2/v5.3 RTX 5080 and RTX 3060 tables, CUPTI GPU-only numbers, quantization parity, and runtime environment flags are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## Host gates

Same checks run by [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```bash
python3 ci/check_features_sync.py --self-test
python3 ci/check_features_sync.py
python3 ci/check_tier2_isolation.py --self-test
python3 ci/check_tier2_isolation.py --objects
python3 ci/check_spill_and_regs.py --self-test
bash ci/test_native.sh
RUSTFLAGS=-Dwarnings cargo test --workspace --locked
```

## Docs

- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): hardware test results, concurrency sweeps, and runtime flags
- [`docs/ENGINE_SPEC_V1.md`](docs/ENGINE_SPEC_V1.md): C ABI, static arena, process isolation, and acceptance gates
- [`docs/ENGINE_RULES.md`](docs/ENGINE_RULES.md): tier isolation, shared FITQ core, and zero-spill constraints
- [`docs/API_SPEC.md`](docs/API_SPEC.md): OpenAI HTTP/SSE endpoint and gateway boundary contract
- [`docs/DSPARK_E1.md`](docs/DSPARK_E1.md): speculative decoding calibration procedure and cost model
- [`docs/QWEN38_DECODE_GRAPH.md`](docs/QWEN38_DECODE_GRAPH.md): padded decode graph capture and per-kernel audit

## License

[Apache-2.0](LICENSE)
