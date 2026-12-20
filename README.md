# HDLab Lightning

Rust and CUDA (`sm_80`, `sm_86`) LLM inference engine for `FITQ 1.0` checkpoints (`Qwen 3.8 Flash-Next`). The backend seals GPU memory once during initialization (`post_seal_calls = 0`, fixed arena `F_mib <= 96 MiB`), enforces zero register spills (`STACK:0 LOCAL:0`), and links only `libcublasLt.so` for external GPU math.

## Layout

| Path | Role |
|---|---|
| `crates/hdlab-serve` | HTTP/SSE gateway (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/health/ready`, `/metrics`), reasoning/tool parsing, `LangGuard`, prefix-cache eviction, `SIGTERM` drain |
| `crates/hdlab-worker`, `crates/hdlab-core`, `crates/hdlab-sys` | Isolated GPU worker supervisor, shared-memory ring IPC, adaptive DSpark controller, grammar masks (`llguidance`), C ABI bindings |
| `cuda/core/`, `cuda/quant/` | Sealed static arena, GPU-parallel exact sampler, decode graph policy, `FITQ 1.0` kernels, `RHT_INT8` KV cache, shared `plain8_rows.hpp` quantizer |
| `cuda/models/`, `cuda/capabilities/`, `tools/` | `qwen38_fn` driver, `DSpark` drafter, vision hooks, offline `fitq_repack` CLI |

## Runtime behavior

The gateway (`hdlab-serve`) spawns an isolated GPU worker (`hdlab-worker`) over a shared-memory ring. Slow SSE clients are buffered on per-stream bounded channels so they do not stall the worker IPC reader. Disconnected requests cancel at prefill chunk boundaries and roll back slot and KV allocations.

During `Live::bind`, the `qwen38_fn` backend captures 14 padded decode CUDA graphs (short and `>2K` long context across `{1, 2, 4, 8, 16, 24, 32}` rows), DSpark verify/proposal graphs, and a 4,096-token sparse prefill graph. All Hyper-Connection (HC) projections support unrotated `Plain8` (`INT8`, `rot_in=1`) directly from repacked `.fitq` checkpoints (`HDLAB_HC_PLAIN8=0`) or via load-time conversion (`HDLAB_HC_PLAIN8=1`), saving `602.4 MiB` VRAM (`+45,056` KV tokens).

Speculative decoding (`DSpark`) is gated by an empirical break-even controller (`HDLAB_DRAFT_AUTO_GATE=1`, `HDLAB_DRAFT_MAX_ACTIVE=1`), activating for single-request decode and bypassing to batched plain decode at `c >= 2`.

## Build

Requires Linux x86-64, CUDA Toolkit (12.x/13.x), CMake `>= 3.24`, a C++20 compiler, Python `>= 3.10`, and Rust matching [`rust-toolchain.toml`](rust-toolchain.toml).

```bash
# CUDA backend and tools (sm_80 + sm_86)
cmake -S . -B build \
  -DHDLAB_WITH_CUDA=ON \
  -DHDLAB_FAST_FMAD=ON \
  -DCMAKE_CUDA_ARCHITECTURES="80-real;86-real" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure

# Verify zero register spills across sm_80 and sm_86
cuobjdump -res-usage build/cuda/libhdlab_backend.so | grep -E "STACK:[1-9]|LOCAL:[1-9]" && exit 1 || echo "0 spills"

# Host unit tests (CPU mock, no GPU required)
cargo test --workspace

# Serving binaries linked against libhdlab_backend.so
HDLAB_BACKEND_LIB_DIR="$(pwd)/build/cuda" \
  cargo build --release --bin hdlab-serve --bin hdlab-worker
```

Without `HDLAB_BACKEND_LIB_DIR`, `hdlab-sys` compiles the CPU mock driver for host tests.

## Usage

Convert BF16 HC tensors in an existing `FITQ 1.0` checkpoint to native unrotated `Plain8` (`INT8`) with streamed SHA-256 verification:

```bash
./build/tools/fitq_repack \
  --input /path/to/src/model.fitq \
  --output /path/to/dst/model.fitq \
  --hc-plain8 \
  --threads 8
```

Start the server against a checkpoint directory:

```bash
LD_LIBRARY_PATH="$(pwd)/build/cuda:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" \
CUDA_MODULE_LOADING=EAGER \
./target/release/hdlab-serve \
  --profile configs/qwen38_fitq10_tp1_c1_dspark.toml \
  --checkpoint /path/to/checkpoint-dir \
  --listen 127.0.0.1:8080 \
  --model qwen3.8-flash-next \
  --api-key local
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer local" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

## Measured numbers

`Qwen 3.8 Flash-Next` (`FITQ 1.0 4.50 bpw`, native `HC Plain8`) on a single Ampere 80 GB GPU (`sm_80`, 126 SMs @ 975 MHz, 2,211.8 GB/s HBM, `F_mib = 78.3 MiB`, `post_seal_calls = 0`, 0 spills):

| Mode | `c=1` (`tok/s` / `TTFT`) | `c=16` (`tok/s` / `TTFT p50`) | `c=32` (`tok/s` / `TTFT p50`) | `16K` prefill (`tok/s` / `TTFT`) | `64K` prefill (`tok/s` / `TTFT`) | Weights / KV tokens |
|---|---:|---:|---:|---:|---:|---|
| NoDraft `HC Plain8` | 110.7 / 48.1 ms | 850.5 / 189.2 ms | 1,361.4 / 276.5 ms | 7,626.5 / 3.62 s | 7,552.9 / 14.63 s | 68,770 MiB / 595,648 |
| DSpark `HC Plain8` | 129.0 / 52.6 ms | 805.4 / 193.1 ms | 1,269.8 / 275.5 ms | 6,508.3 / 4.25 s | 6,283.8 / 17.59 s | 69,333 MiB / 484,736 |

CUPTI GPU-only peak reaches `10,820.9 tok/s` on 4,096-token prefill (`378.5 ms`, `35.9%` SOL) and `1,654.2 tok/s` on `c=32` decode (`19.34 ms`, `38.7%` SOL). Full tables, CUPTI splits, and runtime flags are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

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

- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): Ampere 80 GB E2E and CUPTI measurements, ablations, runtime flags
- [`docs/ENGINE_SPEC_V1.md`](docs/ENGINE_SPEC_V1.md): C ABI, static arena, process isolation, and acceptance gates
- [`docs/ENGINE_RULES.md`](docs/ENGINE_RULES.md): tier isolation, shared FITQ core, and zero-spill constraints
- [`docs/API_SPEC.md`](docs/API_SPEC.md): OpenAI HTTP/SSE endpoint and gateway boundary contract
- [`docs/DSPARK_E1.md`](docs/DSPARK_E1.md): low-concurrency DSpark calibration procedure and cost model
- [`docs/QWEN38_DECODE_GRAPH.md`](docs/QWEN38_DECODE_GRAPH.md): padded decode graph capture and per-kernel audit

## License

[Apache-2.0](LICENSE)
