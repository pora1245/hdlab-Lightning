# HDLab Lightning

Ultra-lightweight general-purpose INT8 and FITQ Rust/CUDA LLM inference engine. Supports `FITQ 1.0` (`t3`, `t4`, `plain8`), `W4A8` (`fractional_q4`), and `BF16` weights with `RHT_INT8` KV cache, speculative decoding (`DSpark`, `DFlash-2`), CUDA Graph decode/prefill execution, and an OpenAI-compatible HTTP/SSE gateway. GPU memory is sealed once at startup (`post_seal_calls = 0`), device kernels enforce zero register spills (`STACK:0 LOCAL:0`), and `libcublasLt.so` is the only external GPU math library linked. Tested on NVIDIA Ampere (`sm_80`, `sm_86`) and Blackwell (`sm_120`).

## Footprint

Measured on the 3-arch (`sm_80;sm_86;sm_120`) Release build (`hdlab-serve` 12.6 MiB + `hdlab-worker` 1.9 MiB + `libhdlab_backend.so` 46.9 MiB):

| Metric | HDLab Lightning | Typical PyTorch/vLLM stack | Relative size |
|---|---:|---:|---:|
| Runtime install (disk) | 61.4 MiB | ~6-8 GB (`pip install vllm` + PyTorch/CUDA) | ~0.8-1.1% (~99% smaller) |
| Non-weight/KV GPU overhead | 78-205 MiB `F` arena (~200-350 MiB incl. CUDA context, `post_seal_calls = 0`) | ~1.0-4.0 GiB (CUDA context, PyTorch allocator, graph/activation buffers) | ~8-20% (~80-92% smaller) |
| External ML framework stack | 0 (`libcudart` and `libcublasLt` only) | Python, PyTorch, Triton, cuDNN, NCCL | 0% |
| Core source code | 82.4K LOC (17.3K Rust, 65.0K CUDA/C++) | - | - |

## Layout

| Path | Role |
|---|---|
| `crates/hdlab-serve` | HTTP/SSE gateway (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/health/ready`, `/metrics`), reasoning/tool parsing, `LangGuard`, prefix-cache eviction, `SIGTERM` drain |
| `crates/hdlab-worker`, `crates/hdlab-core`, `crates/hdlab-sys` | Isolated GPU worker supervisor, shared-memory ring IPC, adaptive draft controller, grammar masks (`llguidance`), C ABI bindings |
| `cuda/core/`, `cuda/quant/` | Sealed static arena, GPU-parallel exact sampler, CUDA graph policy, `FITQ 1.0` (`t3`/`t4`/`plain8`), `fractional_q4` W4A8, `BF16` linear, `safetensors` loader, `RHT_INT8` KV cache |
| `cuda/models/`, `cuda/capabilities/`, `tools/` | Model drivers, speculative drafters, vision hooks, offline `fitq_repack` CLI |

## Architecture

The HTTP gateway (`hdlab-serve`) runs in a separate OS process from the GPU worker (`hdlab-worker`) and communicates over a shared-memory ring. Per-stream bounded SSE channels isolate slow HTTP clients from the worker loop, and disconnected requests cancel at prefill chunk boundaries with slot and KV rollback.

The CUDA backend pre-allocates and seals all weight, activation, and paged KV arenas during initialization (`post_seal_calls = 0`). Decode and prefill paths run via CUDA graphs with custom quantized GEMV/IMMA kernels, optional host-RAM embedding offload for 12-16 GB GPUs, rotated INT8 KV compression (`RHT_INT8`), and gated speculative decoding (`DSpark` / `DFlash-2`).

## Build

Requires Linux x86-64 (or WSL2), CUDA Toolkit (12.x/13.x), CMake `>= 3.24`, a C++20 compiler, Python `>= 3.10`, and Rust matching [`rust-toolchain.toml`](rust-toolchain.toml).

```bash
# CUDA backend and tools (sm_80 + sm_86 + sm_120)
cmake -S . -B build \
  -DHDLAB_WITH_CUDA=ON \
  -DHDLAB_FAST_FMAD=ON \
  -DCMAKE_CUDA_ARCHITECTURES="80-real;86-real;120-real" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# Verify zero register spills
cuobjdump -res-usage build/cuda/libhdlab_backend.so | grep -E "STACK:[1-9]|LOCAL:[1-9]" && exit 1 || echo "0 spills"

# Host unit tests (CPU mock, no GPU required)
cargo test --workspace

# Serving binaries linked against libhdlab_backend.so
HDLAB_BACKEND_LIB_DIR="$(pwd)/build/cuda" \
  cargo build --release --bin hdlab-serve --bin hdlab-worker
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

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer local" \
  -H "Content-Type: application/json" \
  -d '{"model":"<model-name>","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

Optional offline checkpoint repacking (`BF16` tensors to unrotated `Plain8` `INT8` with SHA-256 verification):

```bash
./build/tools/fitq_repack --input src/model.fitq --output dst/model.fitq --hc-plain8 --threads 8
```

## Tested hardware and models

All runs verified with `post_seal_calls = 0` and zero register spills (`STACK:0 LOCAL:0`):

| Hardware / OS | Arch | Tested model | Format | `B=1` decode | Peak batch decode | Prefill | Speculative (`C=1`) |
|---|---|---|---|---:|---:|---:|---:|
| RTX 3060 12 GB (Linux) | Ampere (`sm_86`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t3` + `RhtInt8Kv` | 29.2 tok/s | 532.6 tok/s (`B=30`) | 1,381 tok/s (`P=512`) | 159.9 tok/s (`DFlash-2`) |
| RTX 5080 16 GB (WSL2) | Blackwell (`sm_120`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t3` + `RhtInt8Kv` | 69.0 tok/s | 1,971.6 tok/s (`B=64`) | 5,172 tok/s (`P=512`) | 288.9 tok/s (`DFlash-2`) |
| RTX 5080 16 GB (WSL2) | Blackwell (`sm_120`) | `Muse-Glimmer 1.5 30B` | `FITQ 1.0 t4` + `RhtInt8Kv` | 53.0 tok/s | 1,370.7 tok/s (`B=32`) | 5,285 tok/s (`P=512`) | NoDraft |
| Ampere 80 GB (Linux) | Ampere (`sm_80`) | `Qwen 3.8 Flash-Next` | `FITQ 1.0 4.50 bpw` | 110.7 tok/s | 1,361.4 tok/s (`c=32`) | 7,627 tok/s (`16K`) | 129.0 tok/s (`DSpark`) |

Full concurrency sweeps, CUPTI GPU-only numbers, quantization parity, and runtime environment flags are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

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
