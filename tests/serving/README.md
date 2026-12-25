# Serving and CPU conformance

## Live text deployment

Build with a manifest-capable `libhdlab_backend.so`. Set its library directory
at build time and make it discoverable by the dynamic loader at runtime.

```sh
export HDLAB_BACKEND_LIB_DIR=/path/to/backend/lib
export LD_LIBRARY_PATH="$HDLAB_BACKEND_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/hdlab-cargo-target"
cargo build --offline --locked -p hdlab-serve
"$CARGO_TARGET_DIR/debug/hdlab-serve" \
  --profile configs/qwen38_fitq10_tp1_p1.toml --checkpoint /path/to/checkpoint \
  --listen 127.0.0.1:8080 --model local --exec-mode strict
```

The checkpoint directory supplies the FITQ assets to the native loader.
The gateway reads `tokenizer.json` and optional `tokenizer_config.json`.
It supports ChatML text turns and an assistant generation prompt. Other
Jinja templates and live image spans are unsupported. The gateway reads
EOS and pad metadata, and counts prompt and generated tokens by ID.
`--model` changes the public model name. The profile selects the backend
model, and `--exec-mode strict|fast` overrides the profile before validation.
Pass `--api-key` or set `HDLAB_API_KEY` for bearer authentication. With
neither set, all live requests share an unauthenticated tenant, including
KV administration.

The worker passes sealed JSON through `OpenC.manifest_fd`. The profile can
override `ple_table` (default `int8row`) and `available_bytes` (default `0`,
meaning use probed device memory). Probed device and rank limits still apply. A build using the
bundled CPU fixture rejects live launches. The native loader must accept
the JSON manifest and verify the checkpoint. Backend errors stop startup.

If the CI allocation guard is preloaded, the worker arms it after the arena
is sealed and disarms it before backend shutdown. The hooks are optional.
The host test builds a probe in the temporary directory and checks both hooks
across a real worker process lifetime.

## Continuous batching

Each replica multiplexes concurrent RPCs over its shared memory rings.
Each stream has one outstanding command. The worker collects ready slots at
step boundaries, with a wait of at most 1 ms for other occupied slots. A lone
slot can run immediately. Decode uses up to `n_active + n_pm` rows. Prefill
runs in separate passes bounded by the sealed chunk size. Priority requests
use the reserved slots and lead their pass. The scheduler can add new work
between prefill chunks and decode steps.

The per-replica metrics `hdlab_max_decode_slots`, `hdlab_max_decode_rows`,
`hdlab_max_prefill_slots` and `hdlab_max_prefill_rows` measure the largest
successful backend submissions in the current worker generation.
`hdlab_max_pm_first_decode_slots` counts the widest decode with a priority
slot first. `hdlab_decode_steps_total` counts successful decode calls.

## CPU fixture

Unset `HDLAB_BACKEND_LIB_DIR` for these tests.

Run from the checkout root with the prefetched Rust dependencies.

```sh
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/hdlab-cargo-target"
cargo test --workspace --offline --locked -- --nocapture
bash tests/abi/abi_parity.sh
cargo run --offline --locked -p hdlab-worker -- --self-test
cargo run --offline --locked -p hdlab-serve -- --self-test
```

The mock server requires an explicit mode and a nonempty local credential.
It listens on 127.0.0.1 port 8080 by default. Set `HDLAB_LISTEN` to
change the socket address.

```sh
export HDLAB_API_KEY="$(openssl rand -hex 32)"
cargo run --offline --locked -p hdlab-serve -- --mock
```

Send the credential in the `Authorization: Bearer <key>` header for model,
inference and KV operations. Health and metrics are public. The fixture
model ID is `hdlab-mock`. Its byte tokenizer and deterministic scores
exercise the request lifecycle without weights. Greedy text repeats
the last message or prompt. For structured output the fixture proposes a
minimal value and checks it against a tokenizer-specific llguidance mask.
It rejects schemas for which it cannot produce a valid example. Vision
accepts inline PNG and JPEG data URIs and uses a bounded mock RGB tile
recipe. The three Qwen configurations are candidate plans for integration
with a native driver and verified assets.

Pass a profile to exercise the Rust control plane in the CPU fixture.

```sh
cargo run --offline --locked -p hdlab-serve -- --mock --profile configs/qwen38_fitq10_tp1_p2_mtp.toml
```

The worker reserves 64-token pages for the full prompt and completion limit.
The default `min_free_kv_pct_new = 20` keeps 20% of the pool free. Requests
of at least 30,000 tokens can use this reserve down to
`min_free_kv_pct_long_ctx = 5`. At that floor, new admissions pause until
the pool returns to 20%. In-flight requests keep decoding. Completion or
disconnect releases the reservation. The per-replica
`hdlab_kv_free_ratio` metric includes these reservations.

With drafting enabled, the mock matches suffixes and recycles trigrams on
the CPU. It estimates confidence from verified acceptance and checks each
candidate against the ordinary target sampler in order. It skips scoring
and proposal work when saturated. The fixture does not load MTP weights.

Profiles default to `exec_mode = "strict"`, `linear_state_dtype = "fp32"`
and `kv_format = "rht_int8_kv"`. Set `linear_state_dtype = "bf16"` to halve
persistent GDN storage. Scans update in FP32 and round at writeback,
so results can depend on prefill chunk boundaries. Long-context quality
is unqualified. The other sm_80 KV choices are
`"rht_int8_k"` and `"bf16"`. Target and draft FP8 require explicit
`hw_fp8 = true`. The drafter defaults to `draft_kv_format = "rht_int8_kv"`,
a 4,096-token cap (range 2,048–4,096), and 16 sinks (0, 4 or 16)
within the cap. Draft KV offload defaults to false. Both KV formats, V
rotation, sign mask version, window, sinks and offload policy contribute
to the cache and bundle fingerprints. The mock retains byte-level arithmetic.

The default KV layout uses `cp_kv_degree = 1` and
`attn_kv_shard_mode = "tp_sharded"`. To exercise split ownership, set
`tp = 2`, `cp_kv_degree = 2` and `attn_kv_shard_mode = "cp_kv_split"`.
The degree can be 1, 2 or 4 and must fit the rank group. The worker passes
both options through the sealed execution manifest. In the Rust view of
the caps, bits 8 and 9 encode log2 of the degree and bit 10 selects split
attention. A driver advertising these bits supplies the compact strides
directly. The original query cookie still goes to arena initialization.

Checkpoints retain the root owner when restored into a new sequence. Each
rank reserves one extra full page for uneven tails in split mode. The CPU
driver checks a replicated image, so the mock worker reuses one full-size
staging region across compact checkpoints. The reported checkpoint bytes
exclude that shared scratch region.

## Gateway KV operations

`cache_salt` selects a separate prefix namespace within a tenant.
Priorities of −10 or lower select a PM slot when enabled.
`GET /v1/admin/kv/stats` accepts an optional `cache_salt` query. POST
accepts the same filter in JSON. A POST to `/v1/admin/kv/reset` with
`{"cache_salt":"example"}` removes pinned and unpinned entries for that
salt and invalidates active streams. An empty JSON object tombstones the tenant.
`/v1/messages` always returns 404.

Use the completion's top-level `id` as the KV entry identifier. Send
`{"id":"...","ttl_seconds":60}` to `POST /v1/admin/kv/pin` or
`{"id":"..."}` to `POST /v1/admin/kv/drop`. Reset applies to the
authenticated namespace. The mock retains reusable SHM state only at
positive multiples of 4,096 input tokens. A hit requires an exact prefix,
the same namespace, worker generation and layout, and a nonempty suffix. The
worker verifies each rank image before restoring. A replacement gateway
creates fresh rings and invalidates its predecessor's bundles.

The two latency assertions cover warmed CPU fixtures. The worker test
times 10,000 synchronous heartbeat round trips across a process boundary.
The staging test times Rust wrapper entry through synchronous C++ return
after preparing the 32 resident slots. All initialization and restore work
is outside the timed decode region. Neither measurement covers GPU work.
