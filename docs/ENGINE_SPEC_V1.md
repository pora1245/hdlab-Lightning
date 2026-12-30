# hdlab-sportscar · Engine specification v1

**Target** — hd-server, Linux x86-64, Rust and CUDA C++20, exclusively `sm_80`.
This is an architecture and acceptance contract. Capacity estimates and tests
below do not certify a GPU run.

## 1. Executive summary, scope and six invariant principles

Deliver all four tiers with Morrowmake/fitq **FITQ 1.0** and **Qwen3.8-FN
on C1, TP1, 1 × 80 GiB**. Include switchable Vision and Drafter plugins.
Build the release profile, prove correctness on real C1, optimize one change
at a time, then submit the binary and evidence for an independent Opus audit.

| Artifact | Role and status at this revision |
|---|---|
| `qwen38-fn-uncensored-4.50bpw.fitq` | Primary, quantization in progress. Estimate 65–66 GiB GPU and about 48.3–50 GiB host `int8row` PLE. The job omits Vision and MTP. Phase B requires the separate assets in §7.1. |
| GLM-5.3-Flash FITQ 1.0 | Stage 2, TP2 attention and non-experts, EP2 routed experts. About 131.8–145 GiB of weights across two cards. Plan and dry run only. |
| DeepSeek-V4.1-Flash | Future TP4 plugin. The host Engram ledger and role schema define compatibility requirements. |
| VX-P6 GGUF | Interim AmpereXceed P0-E control and optional secondary loader only. 67.67 GiB core, 26.82 GiB host `IQ4_NL` PLE, bundled `mtp.vxd`. These trunk bytes never size FITQ 1.0. |

**Evidence.** Paths are relative to read-only `/dev/shm/hdlab-sportscar-ram/refs/`.
Use `p0a_fitq10_primary_ledger.txt` for byte accounting, `fitq10/fitq10_container_spec.txt`
and `fitq10/codes_fitq10.json` for binary semantics and geometry. The three model
schemas and job files in `fitq10/` supply roles, sharding and plan provenance
(§§4–5). Use §5 of `p0a_real_vx_p6_audit.txt` for the source checkpoint
byte counts. Its VX-P6 inventory and `vx_p6_manifest.json` apply only to the
interim path and VXD compatibility. `REVIEW_ASTRA.md`, `REVIEW_OPUS.md` and `REVIEW_CARBON.md`
supply failure cases. OPUS covers group ownership, serving fields and per-rank
budgeting. CARBON covers staging, eviction and DMA. ASTRA covers partial
commit, mixed codecs and independent controls. Sections 2–5 resolve these
risks and §7 specifies their tests. Unknown sizes require a query before admission.
The Wave 2 capability and placement rules follow `wave2_btw_spec_addendum.md`.
`beyond_opt/BEYOND_ORIGINAL_OPT_SPEC.md` **v6** §§3.2, 6 and 7 govern
`sm_80` attention, distributed KV and drafter KV. Its **`RHT_INT8` serving
default** supersedes the Wave 2 item 6 precision hold. BF16 KV remains
the exact reference. Section 3 stays frozen. Section 4 distinguishes
current payloads from the original R2 planning allowances.

| Engineering decision | Section |
|---|---|
| What belongs to the core, a plugin or configuration? | [Scope and tiers](#1-executive-summary-scope-and-six-invariant-principles) |
| Which failures require a restart? | [Processes](#2-process-and-fault-isolation-topology) |
| When can callers reuse buffers? | [ABI](#3-frozen-v1-c-abi--includehdlab_backend_abih) |
| What fits per rank and host? | [Memory](#4-dynamic-vram-and-host-planner--tiered-host-table-store) |
| What must survive a restore or rejection? | [State and math](#5-anchor-offload-state-machine-and-numerical-parity) |
| Who owns each implementation path? | [Worktrees](#6-repository-layout-and-phase-b-astra-worktrees) |
| What blocks release? | [Gates](#7-measurable-passfail-gates) |

### Six invariants

1. **Independent implementation.** Build from scratch. Use AmpereXceed and HDLAB
   for format checks, failure cases and independent comparisons. Ship no legacy
   Python scheduler, PyTorch runtime, process singleton or proxy chain.
2. **Four orthogonal tiers.** Control Plane ⊥ GPU Shared Core ⊥ Quant Plugins
   ⊥ Model & Capability Plugins. Policy selects validated configurations.
   Plugins supply mathematics. The core owns execution and storage mechanisms.
3. **One replica is one failure domain.** A TP group advances together.
   Neighboring replicas can continue serving through its failure.
4. **Prove capacity before admission.** Account for every live byte per rank
   and per host, including transitions. Disabled capabilities cost zero.
   Seal the arena before serving.
5. **Commit only complete state.** One authority publishes each resource.
   A token, all its state and its ownership epoch must agree across ranks.
   Rejected work cannot advance persistent state or the client stream.
6. **Correctness precedes speed.** Complete the enabled model and serving paths
   in eager mode. Optimize only with reproducible, single-change comparisons
   against that baseline.

### 1.1 Tier 1 — Rust control and serving plane

Use four crates. Adopt `tokenizers` and `llguidance` or a mature finite-state JSON
masker. Model plugins define math, quant plugins implement representations,
the core enforces resource and execution rules, and config selects supported
combinations. Rust owns logical policy and C++ owns physical byte layouts.

| Owner | Required behavior |
|---|---|
| `hdlab-sys` | Generate bindings and isolate unsafe calls and mock conformance. |
| `hdlab-serve` (gateway) | Authenticate and isolate namespaces, validate requests, tokenize with the deployed tokenizer/template, select a healthy replica, maintain session affinity, supervise workers and stream committed output. Own no CUDA context. |
| `hdlab-core` | Own manifest identity, resource admission, logical slot and page leases, Radix index, scheduler, session state machine, grammar and stop automata, bundle publication and cancellation. |
| `hdlab-worker` | Run one scheduler per replica, consume gateway commands, drive the group ABI on a dedicated thread and return committed results and metrics. |

Support OpenAI-compatible `POST /v1/chat/completions`, `POST /v1/completions`
and `GET /v1/models`. Allow only these inference routes and minimal admin
routes `GET /v1/admin/kv/stats`, `POST /v1/admin/kv/{pin,drop,reset}`,
`GET /health` and `GET /metrics`. Authenticate KV operations and scope them to
the authorized namespace. **Zero Anthropic API**, aliases or translation
routes. Validate model, context, modalities, tool schema and sampling parameters before admission.
Return structured errors for invalid input (400), unknown model (404),
capacity pressure (429) and unavailable workers (503). List only routable
models. Health reports replica generation, readiness and failure reason.
Export queue depth, admitted rows, token rates, time to first token (TTFT),
inter-token latency (ITL), finish reasons, cache hits, pressure, DMA, draft
acceptance and fault counters without prompt content.

Support nonstreaming responses and ordered SSE text, role and tool-call
deltas, stable call IDs, incremental UTF-8 argument fragments, requested
logprobs, usage, one terminal reason and `[DONE]` on successful completion.
Constrain JSON/schema and tool arguments with a tokenizer-specific CFG token
bitmask. Advance its automaton only along the committed branch. Validate the
finished object before signaling a completed tool call. Buffer ambiguous stop
string suffixes across SSE chunks. Exclude the match and later bytes. Honor
stop token sets, EOS policy, length limits, explicit abort, client disconnect
and slot reset. A midstream failure emits a terminal error if the connection
survives. Never silently regenerate an already streamed prefix.

For a token seen c times in the unpadded token history, divide a positive
logit by `repetition_penalty` and multiply a negative logit by it. Subtract
`presence_penalty + c * frequency_penalty` for seen tokens. Apply grammar and
`lang-guard` exclusions, then `temperature`, `top_k`, `min_p` (relative to the
maximum probability) and `top_p` (smallest prefix reaching that mass),
renormalizing after filtering.
Temperature zero selects greedy argmax. Break ties by lower token ID. Return
the chosen token's logprob and requested top-K under the final distribution.
Use a counter-based RNG keyed by the request seed and absolute draw offset.
Advance once per stochastic output and zero times for greedy selection.
Neither padding nor rejected proposals consume target RNG. The optional `lang-guard` maintains streaming language
state, suppresses disallowed switches under the selected language policy and
exempts schema syntax, code and tool payloads as configured. Fail the slot on
an empty allowed set. Never bypass grammar or rewrite committed bytes.

Continuously refill at step boundaries. Maintain separate decode (D) and
chunked prefill (P) queues. Start with D,D,P when both have work, skip empty
lanes, prioritize a reserved priority (PM) request and shorten the next prefill quantum
when its predicted duration exceeds decode deadline slack. Age queued
prefills against a configured deadline. Serve the oldest overdue quantum
before another ordinary decode. Bound the quantum by sealed scratch.
Use separate passes so prefill and decode scratch lifetimes cannot overlap.

Radix lookup requires a server-scoped `cache_salt` and an exact prefix match
under the identity in §5. Share immutable blocks with reference counts. Copy
on write (COW) before mutation. Use only the two SHM triggers in §5.
Plan `N_active`, `N_pm`, `N_transit`, `N_parked` and KV pages independently
under §4. No hardcoded `32+1` or promise of equal context per request.

**KV admission control.** At each refill, `hdlab-core` checks the percentage of
free KV pages after proposed reservations (§4.1). Use configured thresholds
to throttle or defer new work as the mix shifts from many short requests to
30K–48K+ token contexts. Resume admission as pages become available. Report
the free percentage and admission decisions alongside queue depth.

### 1.2 Tier 2 — GPU Shared Core

**No model-name branching anywhere in Tier 2.** This includes loaders, DMA,
table storage, allocation, launch planning and collectives. Ban
`if (is_qwen)`, `if (is_glm)`, `if (is_deepseek)`, equivalent switches and
string-based dispatch. Ban shape-based family detection and model includes.
A Tier 4 registry resolves the model once and supplies an immutable
`ModelDescriptor`. It contains ordered layer ops, tensor views,
head and pooling dimensions, state sections, page codecs, placement, table
requests, collective schedule, optional hooks and a layout fingerprint.
The core validates sizes, dispatches these ops and enforces ordering and
ownership. Runtime config can select only combinations advertised by the
descriptor and compiled build.

- Own the static `W + F + C + S + P + T + G` ledger, streams, events, fixed
  staging, device-side grouping and the post-init `LD_PRELOAD` seal.
  Dynamic device and pinned allocation after seal must equal **0 B**.
- Own topology-specific communication (§2), per-device `BounceDma` and the
  unified Tiered Host Table Store (§4). Use actual SM counts
  `128/126/110/108` as launch parameters. Select wave size, grid and tile
  using occupancy, shape, precision and rank role. Optimize for the slowest
  rank. Preserve identical reduction order for replicated operations.
- Own shared Verify/Rollback for speculative branches, KV and recurrent state,
  optional intermediate Tap extraction and common Vision embedding injection
  and M-RoPE position handling. Compile the text-only path without hook
  loads, branches, buffers or extra launches. A disabled Tap consumes 0 B.
  Vision off adds 0 B VRAM, 0 B host RAM and 0% decode overhead.

### 1.3 Tier 3 — quantization plugins

Expose `Linear(input, weight_view, output, workspace, epilogue)` and
`MoE(input, routes, weight_views, output, workspace, epilogue)` as unified
fused GEMM/GEMV contracts. Views specify shape, strides, dtype, scales,
alignment, rank partition and storage bounds. Routes carry row, expert,
weight and output order. The primary FITQ 1.0 plugin
implements `packed` 16×16 tiles (`t2` through `t6`), `packedrow`, `plain8`,
`int8row`, `exact` and `signs`. Independent BF16, FP8, MXFP4 and MXFP8
weight targets use the same contracts on `sm_80`. Tier 3 (`cuda/quant/`, w7)
owns **all** quantization and dequantization primitives, including KV, table
and transport codecs. Share the §5.4 signed Hadamard, symmetric INT8 and
FP32 scale primitives across QSA, MLA and block drafters. Keep software
FP8 out of `sm_80` KV paths. Share the `IQ4_NL`, `Q4_K` and `Q8_0` decoders
between VXD and optional GGUF compatibility. Build just the required codec
objects independently of the GGUF container loader. Codec choice cannot
alter routing semantics. Cross-tier fusion is permitted **only** via template
specialization with `__device__ __forceinline__` epilogues. Instantiate only
active deployed combinations ahead of time. Reject unbuilt combinations.
Every kernel must have complete `ptxas` evidence of 0 B spill loads and stores.

Use **one FITQ 1.0 loader and decoder** for the main model, Vision and the
parallel block drafter (`DSpark FITQ`). Apply §5.3 integrity checks to each
artifact and bind sidecars to the target digest. Both sidecars use standard
`.fitq` files without custom container formats. Estimate FITQ Vision weights
at roughly 0.4 GiB for Qwen and 0.5 GiB for GLM. Query actual resident bytes
separately from the §4 converter and BF16 allowances.

### 1.4 Tier 4 — compile-time model and capability plugins

The first binary links shared core, FITQ and Qwen3.8-FN with its enabled
capability adapters and required Tier 3 codecs. Set `-DHDLAB_ENABLE_MODEL_QWEN38=ON`,
`-DHDLAB_ENABLE_MODEL_GLM53=OFF` and `-DHDLAB_ENABLE_MODEL_DEEPSEEK_V41=OFF`.
Keep DeepSeek's routed DSpark MoE and CED inside
`cuda/models/deepseek_v41_flash/`. The shared DSpark-style parallel block
drafter belongs in `cuda/capabilities/drafter/`. No GLM or DeepSeek model
objects in this build.

| Model | Replica | Plugin responsibilities | Vision | Model-specific draft |
|---|---|---|---:|---|
| Qwen3.8-FN | TP1, 1 GPU | GDN, `QSA_RHT_INT8_256`, PLE, routing, positional sections and residual mixing | 0.836 GiB BF16 or ≈0.45 GiB INT8 | ExternalMTP, `.fitq` or `mtp.vxd`, 1.760 GiB allowance |
| GLM-5.3-Flash | TP2 + EP2, 2 GPUs | TP2 attention and non-experts (8.64 GiB), KDA, `MLA_RHT_INT8_512`, KPool and mHC. EP2 owns 144 intact routed experts/GPU, no DP-Attn (§4.3). | INT8 disk 0.5427 GiB, replicated BF16 footprint 1.0498 GiB/card | NativeMTP, 1 layer, 13.84 GiB BF16 or 3.72 GB packed4 on disk |
| DeepSeek-V4.1-Flash | TP4, 4 GPUs | Future `MLA_RHT_INT8_SPLIT{448, 64}` with BF16 RoPE, sparse selection, Engram, routing and residual ops | 0.767 GiB | NativeMTP, 3 layers, 7.388 GiB on disk |

Implement a complete **Vision Pre-Encoder** for each enabled model. The
gateway bounds compressed input bytes and passes image bytes through bounded
IPC. Worker Rust owns host decode and tiling. It executes the enabled plugin's
versioned resize, normalization, grid and placeholder recipe. The C++ plugin
validates tiles, projected length and tokenizer placeholders, runs the encoder
and projector and generates positions (§3.2). Inject before the first text
layer. With Vision on, store the running signed M-RoPE offset in `S_slot`
and snapshot it (§5.2). Reject images when disabled. Text-only requests
require no vision span storage.

Support independent runtime toggles `vision=on|off` and
`draft=off|suffix|native_mtp|ext_mtp|dflash2`. Select at most one draft
strategy per replica using the existing §3.1 bits. Check tokenizer, target
weight binding, hidden width, vocabulary, layers, shape and memory. Reject
missing or incompatible assets.
Legacy VXD requires an explicit verified fingerprint-to-target mapping.
The adapter parses the container and binds Tier 3 views. Enabling VXD
leaves the GGUF trunk loader disabled.

| Strategy | Execution contract |
|---|---|
| Suffix | Use the CPU proposal sources alone. Match prior context suffixes and reuse cached token candidates. Overlap with target work, skip late matches and report CPU time separately. |
| NativeMTP | Invoke the model's own prediction layers with the target's position and state convention. GLM layer 45, if enabled, uses `MLA_RHT_INT8_512` with `CP2-KV` (§5.6). Validate each layer and any quantized replacement. |
| ExternalMTP | Use one full-context Qwen `QSA_RHT_INT8_256` layer. Bind a compatible FITQ sidecar or read VXD with IQ4_NL experts, Q4_K draft head, Q8_0 dense, BF16 and F32 auxiliaries. Validate every tensor and the binding before use. |
| DFlash2 / DMTP | Use the DFlash2/Tap bit for the shared five-layer parallel block drafter with Markov and confidence heads. Charge Tap and workspace separately. Cap the bounded `DRAFT_RHT_INT8_128_KV` rings in `separate_draft_KV` at 4 GiB (§5.4.4). |

**Suffix + Token Recycling (0 VRAM)** is the unconditional proposal floor.
Always combine both CPU sources, including alongside a learned drafter.
They require no extra strategy bit, device storage or model weights. Target
verification still pays for pages, shadows and scratch (§4.1). With drafting
off, bypass proposals and verification entirely.

**Block drafter.** The internal `DrafterAdapterIface` has four lifecycle
hooks. `init` validates the binding and reserves storage before seal.
`tap_hidden` captures only the requested rows and layers in a checked,
generation-bound `TapC` lease. `propose` scores private candidates with the
confidence head and returns up to the requested depth. After target
verification, `update` advances drafter state along the committed path only
and discards rejected candidates.

Configure an arbitrary ordered tap-layer list, attention kind and block size
per binding. The five drafter layers do not constrain the number of taps.
The attention kind describes training. At serving time both block drafters
use bounded KV windows (§5.4.4).

| Target | Tap layers | Attention kind | Block size | Approximate saving with shared target `lm_head` |
|---|---|---|---|---:|
| Qwen | `[1, 12, 23, 34, 45]` | `full_attention` | `block_size=7` | 0.5 GiB |
| GLM | `[20, 28, 32, 36, 40, 44]+45` | `sliding_attention` | `block_size=8` | 0.8 GiB |

Validate every tap against the bound target, including GLM's additional
layer 45. Optionally alias a compatible target `lm_head` read-only and
charge it once in W. Query the actual savings. Bound the proposed K by
the available verify rows, including room for the pending root (§3.3).

NativeMTP and ExternalMTP consume the last committed target hidden state
from `mtp_hidden` in `S_slot`. Use private candidates in T until commit.
Allow a request to opt out. Cap simultaneous verification separately from
proposal depth (§4.1). Rust `hdlab-core` sets a `draft_k` ceiling from batch
size and queue pressure. It limits verification to the confidence-filtered
candidate count returned by `propose`. Reduce K as confidence falls or load
rises, down to automatic shutoff (K=0). Skip drafting when measured
time per accepted output including verification exceeds ordinary decode,
when deadline slack is exhausted or when speculative scratch is unavailable.
Track this per concurrency bucket and probe again when pressure falls.
At K=0 skip all draft, Tap and verify launches. A throttled resident plugin
still counts in the ledger. Global `vision=off` or `draft=off` removes the
disabled capability's weights, state, Tap and extra workspace (0 B incremental
VRAM, zero launches and 0% added decode work). Keep both adapters in the binary.

A global runtime change affecting residency drains the replica, fences its
generation, rebuilds and seals a new plan, then atomically changes routing.
Failure leaves the requested profile unavailable. Never load weights lazily
into a sealed worker. A per-request opt-out on an enabled worker skips the
work but does not claim the global off footprint.

### 1.5 Delivery boundary

**Phase B — Engine Completion** requires full OpenAI serving, the Tiered
Host Table Store, Qwen Vision, Suffix + Token Recycling, ExternalMTP including
`mtp.vxd` and the four DFlash2-compatible block drafter hooks. Prove 0-diff
state round trips with **0 CUDA Graphs** in eager mode.
**Phase C — Profiling-driven optimization** starts
only after B passes. Compare capabilities, PLE residency, kernels and DMA
separately. Only Phase C may add one or two pure decode graph buckets (§7).

## 2. Process and fault-isolation topology

**1 model replica (TP group) = 1 OS worker process.** One lightweight Rust
gateway serves all replicas. TP1, TP2 and TP4 use the same group boundary.

```text
clients ⇄ hdlab-serve (HTTP/SSE, supervisor, namespace epochs)
             ⇅ bounded command and result SHM rings per replica
          hdlab-worker (one group coordinator, scheduler, commit authority)
             ├─ rank r compute OS thread → device r streams and fixed arena
             └─ rank r I/O OS thread    → device r BounceDma and event pool
                repeated for every rank in this group
```

Ring records carry version, generation, sequence, request ID, opcode, offset
and length into bounded shared storage. Use release publication and acquire
consumption, check bounds and sequence before dereference, and backpressure
full rings. Reserve a control lane for cancellation and heartbeat. No process
addresses, device pointers or raw FFI structs cross IPC. Target **<15 µs**
p99 gateway-to-worker command handoff under the §7 test. Avoid Python HTTP
hops and duplicate JSON parsing.

**Gateway restart.** Workers belong to one gateway lifetime. On gateway
death a parent-death signal or expired control heartbeat fences every
worker, stops admission and cancels outstanding requests. The service
supervisor kills and reaps any survivors before releasing leases. Client
streams fail and require fresh requests. Never reattach old rings or replay
commands. The replacement gateway takes exclusive host admission ownership,
reconciles SHM reservations, restores the authenticated epoch registry or
invalidates old bundles, then creates fresh rings, generations and workers.
Route only after seal and a matching ready handshake. Only validated §5
commits can survive this restart. A single worker failure still fences only
its own group.

Pin each rank compute thread to its CPU affinity and GPU rank. Pin each
persistent C++ I/O thread to the appropriate NUMA node. Set and check
`cudaSetDevice` once at each owning thread’s initialization. Never issue CUDA from
migrating Tokio tasks. Probe device identity, SM count, PCIe generation,
width, switch sharing, pairwise reachability and required peer attributes
before placement. Enable `cudaDeviceEnablePeerAccess` in each required
direction and pass direct UVA peer pointers within the process. Never open
the exporting process's handle with `cudaIpcOpenMemHandle`. Re-pair or reject
an unsupported topology before serving.

| Group | Collective and workspace contract |
|---|---|
| TP1 | Local identity. No communication buffers, events or launches, `C = 0 B`. |
| TP2 | **Format-unfixed runtime plugin selector (NO pre-fixed default `BF16` or `INT8`).** One peer per rank, dedicated two-rank layout and deterministic rank order. Tier 2 exposes configurable backends — (a) direct `BF16` P2P, (b) lossless `Reduce-Scatter -> local reduce -> AllGather` split transfer for `>=64`-row prefill (illustrative `5.81 -> 3.43 MiB/tok` 41% RoCE cut in `refs/tensorfold/recipes/flash-next-cuda.md`; re-derive per-token traffic for GLM over PCIe), and (c) symmetric/block `INT8` compression — selected strictly from future `GLM-5.3-Flash` real-GPU A/B measurements. |
| TP4 | Block-64 INT8 copy-engine DMA (CE-DMA). Pack each source once with its scale, transfer, decode all contributions including self and reduce in fixed order on every rank. Size for actual dimensions, mask tails and validate alignment. |

**Stage 2 · GLM-5.3-Flash.** Use the same two ranks for TP2 attention and
non-experts (8.64 GiB) and EP2 routed experts (144 intact experts per GPU,
interleaved even/odd by calibration frequency). No DP-Attn. Preserve an
**EP2 Dispatch/Combine** plugin hook in the internal `comm_iface.hpp`
contract. Tier 4 supplies the expert owner map and ordered routes. Dispatch
sends rows to their owners, then Combine restores row and top-k slot order
for deterministic reduction. Both operations use the group's sequence,
fences and pre-sized C workspace, including for skewed routes. Transport
selection remains subject to P0-F. Stage 1 Qwen TP1 incurs no EP work.

Use a group epoch and a **device-side 64-bit monotonic sequence counter**. Every
collective acquires the next matching sequence on all ranks, uses
`bank = sequence & 1`, waits for prior readers of that bank to acknowledge
completion and publishes ready/done generations with system-scope
release/acquire ordering.
Order CE copies by stream events. A fixed-address CE node may use a fixed
staging region with device-selected pack/unpack banks and explicit fences.
If copy addresses cannot be made replay-safe the group stays eager. A host
mutex toggle, step parity alone and captured variable peer addresses are
forbidden. All ranks compare operation order, shape and sequence. Never sum
a local full-precision value with a quantized remote value asymmetrically.

Bound device waits. On timeout set an error flag, stop dependent work and
notify the supervisor. Never execute `asm volatile("trap;")`. A stalled rank, illegal address,
lost heartbeat or uncertain group completion fences **the whole replica**.
The gateway stops admissions there, suppresses late events, terminates the
worker on watchdog expiry and starts a new process with a fresh generation.
Other replicas retain their queues and streams. Recover only validated,
committed bundles. On normal shutdown stop admission, drain or invalidate
work, join I/O and rank threads after their device cleanup, and release SHM
leases. A failed drain escalates to process termination.

Prefer the faster measured pair for latency-sensitive TP2 subject to link
tests. Size independent grids to local SM count and synchronized work to
the slowest rank. Never assume four equal devices or a fixed hidden width.

Each device owns one `BounceDma` instance with a bounded queue, stream,
event pool, fixed segment storage and pinned double buffers. Serialize
directions unless two complete sets were budgeted. Its persistent C++ I/O
thread waits on the last compute event, overlaps host memcpy with device
copies and retires events. No process-global dispatch lock, per-batch
allocation or synchronous transfer loop on the scheduler thread. Merge
compatible runs adjacent at both source and destination. Preserve segment
checksums. For scattered pages compare a budgeted device staging buffer
plus scatter/gather. Prioritize decode table traffic and PM transfers, then
slice or throttle bulk copies under contention.

These choices address the same-process IPC open, host bank toggle and device
trap in `hdlab_extensions/pcie_ar/pcie.cu` and the static pool, dispatch
mutex and caller-side event waits in `sm80_kernels/kv_burger_sm80.cu`.

## 3. Frozen v1 C ABI — `include/hdlab_backend_abi.h`

The following C blocks, concatenated in order, define the v1 public header.
This is a local process interface. The gateway uses the ring protocol in §2.
One `hdlab_run_step` call covers a whole group. There is no caller-supplied
step rank, rank count or per-layer FFI.

### 3.1 Representation, probing and layout

```c
#ifndef HDLAB_BACKEND_ABI_H
#define HDLAB_BACKEND_ABI_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define HDLAB_ABI_VERSION 1u
#define HDLAB_HEAD uint32_t abi_version, struct_size
#define HDLAB_OK 0u
#define HDLAB_RECOVERABLE_REJECTED 1u
#define HDLAB_FATAL_STICKY_CUDA 2u
#define HDLAB_NONE UINT32_MAX
#define HDLAB_NO_POS UINT64_MAX

typedef struct { HDLAB_HEAD; uint64_t id, generation; } GroupC;
typedef struct {
    HDLAB_HEAD;
    uint32_t status_class, code, rank, slot_id;
    uint64_t generation, step_epoch, op_id;
    int32_t native_code;
    char message[192];
    uint32_t reserved0;
} StatusC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, required_features;
    int32_t manifest_fd, bundle_fd;
    uint64_t manifest_bytes, bundle_bytes;
    uint32_t device_count, reserved0;
    const int32_t *device_ids;
} OpenC;
typedef struct {
    HDLAB_HEAD;
    uint32_t rank, sm_count, pcie_gen, pcie_width, peer_mask, atomic_mask;
    uint64_t device_id, total_bytes, available_bytes;
} DeviceC;
typedef struct {
    HDLAB_HEAD;
    uint64_t feature_bits;
    uint32_t device_capacity, device_count;
    DeviceC *devices;
} ProbeC;
typedef struct {
    HDLAB_HEAD;
    uint32_t n_active, n_pm, n_transit, bucket_rows;
    uint32_t chunk_tokens, max_k, logits_rows, logprobs_k;
    uint32_t vision, draft_mask, table_mode, graph_count;
    uint32_t graph_rows[2];
    uint64_t pages, row_cache_bytes, draft_kv_bytes, guard_bytes;
    uint32_t n_verify_cap, max_vision_pixels, max_image_tiles, reserved0;
} ArenaConfigC;
typedef struct {
    HDLAB_HEAD;
    uint32_t rank, page_tokens;
    uint64_t W, F, C, S_slot, S, P, T, G;
    uint64_t kv_bytes_per_token, page_bytes, page_count;
    uint64_t arena_align, state_align, page_align, io_align;
    uint64_t input_bytes, output_bytes, pinned_bytes;
    uint64_t init_peak_bytes, serve_peak_bytes, usable_bytes;
} RankCapsC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, layout_id, feature_bits;
    uint64_t resident_table_bytes, host_fixed_bytes, host_transit_bytes;
    uint32_t vocab, context_tokens, rank_capacity, rank_count;
    RankCapsC *ranks;
    uint64_t pinned_tables, cache_tables;
    uint64_t bundle_state_bytes[4], bundle_page_bytes[4], bundle_align[4];
} ModelCapsC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, layout_id, collective_seq;
    uint32_t sealed, rank_capacity, rank_count, reserved0;
    RankCapsC *ranks;
} ArenaLayoutC;
```

Use Linux LP64 little-endian C layout with 4-byte alignment for 32-bit
scalars and 8 for 64-bit scalars and pointers. All records align to 8 B
except `LogprobC` (4 B). Require IEEE binary32
`float`, fixed-width unsigned tags and explicit lengths. No packed structs,
C++ containers, bitfields, language booleans, CUDA types or unwinding across
the boundary. Generate Rust `#[repr(C)]` records and `extern "C"` signatures
from the header using bindgen. Restrict unsafe access to one wrapper and
make the owning handle neither `Send` nor `Sync`. Verify every size, alignment,
field offset and exported symbol in C11, C++20 and Rust CI.

Every record starts with `abi_version = 1` and `struct_size = sizeof(record)`
including nested records and caller-provided output elements. Zero-initialize
unused fields. Every alignment gap is an explicit `reserved*` field.
Reject nonzero reserved words. Fail the header build on implicit padding.
Validate hot array headers once during prepare and omit them from internal
device arrays. Require exact v1 sizes and recognized feature bits.
Reject mismatches before any payload access. Incompatible extensions require
a version bump and shared conformance tests. Use checked multiply/add for all
lengths, offsets, alignment and address ranges. Arrays use element counts,
byte buffers use byte lengths. Zero length means null. Nonempty arrays are
aligned, contiguous, bounded and disjoint from writable outputs.
`HDLAB_NONE` denotes an absent index and `HDLAB_NO_POS` an absent position.
The LP64 sizes of `StepPlanC`, `StepResultC`, `SlotStepDescC` and `OffloadC`
are 256, 88, 264 and 112 bytes respectively, with 8-byte alignment.
`SamplerC` is 112 B, `ArenaConfigC` 112 B and `ModelCapsC` 192 B.

`GroupC.generation` identifies a never-reused worker incarnation. The backend owns
an opaque registry keyed by `(id,generation)`. Duplicate valid fds at open.
The read-only deployment manifest supplies descriptor identity, digests,
paths, placement, codec options, feature policy, table slices and bounded
I/O queue sizes. The bundle fd maps the worker's authorized SHM extent.
All ranks use the same manifest hash. The probe returns one record per device
in requested order. Peer masks index that order. Feature bits 0 through 7
mean Vision, suffix, native MTP, external MTP, DFlash2/Tap, tree verify,
device grammar and decode graph support respectively. Require the requested
subset. `vision` is 0/1, draft mask bits 0..3 select the four strategies in
§1.4 order. Require a one-hot draft mask or zero for off. `table_mode` 0/1/2
selects ram/hybrid/nvme-cache and 3 selects the page_cache comparison (§4.5).
Zero graph count disables both bucket entries. `n_verify_cap` bounds live
verify shadows (§4.1). Set it to zero with drafting off. Both image bounds
are positive with Vision on and zero with Vision off.

**C++ is the single source of layout truth.** For each candidate,
`hdlab_query_model_caps()` returns exact rank-local W, F, C, S_slot,
KV_tok (`kv_bytes_per_token`), page stride, alignment, scratch and peaks
using the same layout builder as initialization. Include enabled plugins, staging, pool metadata,
pads and host reservations. Return actual padded pages separately from
logical KV payload. Query with zero pages to size fixed costs, propose counts
and re-query with exact page counts until all dependent buffers fit. Rust
selects counts and logical IDs only. `layout_id` binds descriptor, generation,
placement, configuration and offsets. Init must match the selected query.
If discovery or warm-up changes the plan, reject, tear down and replan before
seal. Never silently shrink an advertised layout.

**Bundle extent.** `ModelCapsC` returns three arrays indexed by group rank
(TP1/2/4, unused entries zero). For each rank, C++ supplies a fixed serialized
state extent including enabled companions, a per-logical-page stride including
KV planes and page metadata, and a power-of-two alignment ≥64 B. Include
checksums, internal padding and the group header/directory (once in rank 0).
Use a full stride for a partial tail. Require
`p = OffloadC.page_count = ceil(anchor_pos/64)` for the logical page
list. For `A = max_r bundle_align[r]`, require `shm_offset % A == 0` and

```text
rank_bytes[r] = align_up(bundle_state_bytes[r] + p * bundle_page_bytes[r], A)
shm_bytes     = sum_r rank_bytes[r]                 (rank order, checked)
```

Rust reserves this extent using only returned sizes. C++ recomputes and
validates it against the selected layout and fd before enqueue. Reserve
variable Rust continuation data and the publication record separately in
the same transaction. Include both in host admission. Never infer serialized
lengths from GPU strides.

### 3.2 Step input

```c
typedef struct {
    HDLAB_HEAD;
    uint32_t space, rank;
    uint64_t lease, bytes;
    const void *ptr;
} BufferC;
typedef struct {
    HDLAB_HEAD;
    float temperature, top_p, min_p, repetition_penalty;
    float presence_penalty, frequency_penalty;
    uint32_t top_k, logprobs_requested, logprobs_k, stop_flags;
    uint32_t stop_start, stop_count, history_start, history_count;
    uint32_t lang_guard_flags, remaining_tokens;
    uint64_t rng_seed, rng_offset, grammar_state, stop_state, lang_guard_state;
} SamplerC;
typedef struct {
    HDLAB_HEAD;
    uint64_t id, generation;
} PageRefC;
typedef struct {
    HDLAB_HEAD;
    uint32_t slot_index, page_index, valid_tokens, reserved;
    PageRefC src, dst;
    uint64_t slot_generation, cache_salt;
} CopyBlockOp;
typedef struct {
    HDLAB_HEAD;
    uint32_t op, slot_id, role, state_slot_id;
    uint64_t seq_id, slot_generation, state_generation, cache_salt;
    uint64_t namespace_epoch, committed_pos, last_eos;
    uint32_t row_start, row_count, token_offset, token_count;
    uint32_t page_start, page_count, valid_tail_tokens, conv_state_slot;
    uint32_t ple_tail_start, ple_tail_count, ple_ring_pos, indexer_ring_pos;
    uint32_t draft_k, verify_kind;
    uint64_t rollback_token_cursor, state_restore_cursor;
    SamplerC sampler;
} SlotStepDescC;
typedef struct {
    HDLAB_HEAD;
    uint32_t slot_index, token_index, write_mask, sample;
    uint32_t stop_after, reserved;
    uint64_t position, slot_generation, cache_salt;
    uint32_t parent_row, verify_word_start, verify_word_count, grammar_index;
} RowC;
typedef struct {
    HDLAB_HEAD;
    uint32_t slot_index, first_row, token_count, hidden;
    uint32_t encoding, grid_t, grid_h, grid_w;
    uint64_t image_id;
    int64_t rope_delta;
    BufferC data, positions;
} VisionSpanC;
typedef struct {
    HDLAB_HEAD;
    uint32_t first_row, row_count, layer_count, rank;
    const uint32_t *layer_ids;
    uint64_t tap_id, offset_bytes, capacity_bytes;
} TapC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, layout_id, group_epoch, step_epoch, collective_seq;
    uint32_t step_kind, active_rows, bucket_rows, draft_strategy;
    uint32_t num_slots, reserved0;
    const SlotStepDescC *slots;
    uint32_t num_rows, reserved1;
    const RowC *rows;
    uint32_t input_tokens_len, reserved2;
    const int32_t *input_token_ids;
    uint32_t flat_page_ids_len, reserved3;
    const PageRefC *flat_page_ids;
    uint32_t num_copies, reserved4;
    const CopyBlockOp *copies;
    uint32_t tail_ids_len, reserved5;
    const int32_t *tail_ids;
    uint32_t history_len, reserved6;
    const int32_t *history;
    uint32_t stop_ids_len, reserved7;
    const int32_t *stop_ids;
    uint32_t num_grammar_masks, reserved8;
    const BufferC *grammar_masks;
    uint32_t verify_words_len, reserved9;
    const uint32_t *verify_words;
    uint32_t num_vision_spans, reserved10;
    const VisionSpanC *vision_spans;
    uint32_t tap_enabled, reserved11;
    const TapC *tap;
} StepPlanC;
```

| Field or tag | v1 meaning and checks |
|---|---|
| Epochs | `group_epoch` identifies the current TP membership within a generation. Start at 1. `step_epoch` is strictly increasing per submission. Initial `collective_seq` comes from the layout, then use the returned next value. Reject stale, repeated or wrapped identities. |
| `step_kind` | 0 control, 1 prefill, 2 decode, 3 draft, 4 verify. `draft_strategy` is zero or one selected draft bit. A draft pass returns candidate tokens without advancing target state. Host suffix proposals may go straight to verify. |
| Slot operations | `op` 0 run, 1 reset/bind, 2 abort, 3 seed restored history. `role` 0 ordinary, 1 PM. Use zero-row control steps for operations 1–3. Bind only a free lease with a fresh generation. Clear all state, auxiliary rings, page links and service history before reuse. Abort invalidates the matching generation and drains outstanding uses. |
| Positions | `committed_pos=t` counts processed inputs. `position` is an absolute token position. Slot row, input, page, PLE tail, history and stop ranges are half-open slices into the corresponding flat arrays. `token_index` indexes the flat token array. `slot_index` indexes `slots`. `slot_id` and `state_slot_id` name separate leased resources. Validate state generation, conv owner, last EOS position, ring positions and n-gram tail at the same t. |
| Pages | Group-logical IDs. Each rank retains the `ceil(t/64)` committed mappings on device. `valid_tail_tokens` is 0 for empty, otherwise `1 + (t-1) % 64`. `page_start,page_count` slice only new `flat_page_ids` for append and private branches. Use `CopyBlockOp` for replacements. |
| Controls | `sample`, `stop_after`, `write_mask`, `logprobs_requested` and `tap_enabled` are 0/1. `top_k=0` disables top-k. `stop_flags` bits 0, 1 and 2 enable EOS, token set and sequence matching. `stop_state` identifies the versioned Rust sequence matcher. `lang_guard_flags` bit 0 enables the versioned guard. Other flag bits are zero. |
| Grammar | `grammar_index` selects a mask or NONE. Each allowed-token mask is `ceil(vocab/32)` little-endian uint32 words, low bit first, unused high bits zero. Include per-node grammar and guard state in speculative masks. `space=0` borrows host data. `space=1` requires a ready, backend-owned device lease on the named rank. Validate range, alignment and lease, stage by D2D and fence the source. |
| Vision | Prefill only. Spans reference nonoverlapping placeholder rows of one slot. Encoding 0 accepts only a trusted, model-bound pre-encoder output or reference fixture with contiguous BF16 projected `[token_count,hidden]` embeddings and signed int32 `[token_count,3]` positions. Encoding 1 carries worker-preprocessed BF16 tiles in descriptor grid order and null positions. C++ derives positions and projected rows. Zero spans means null, 0 B span, image and injection storage for that step. |
| Tap | When enabled, extract the specified layer outputs and row range into the rank-local prebound Tap lease at the checked byte offset. Require capacity for the descriptor dtype and shape. When false the pointer is null, with 0 B extraction and no hook launch. |

**Bounded input.** Before host decode, check dimensions, frame count,
aggregate decoded pixels and predicted tiles against `ArenaConfigC.max_vision_pixels`
and `max_image_tiles` per request and per staged batch. Use checked products,
enforce the same limits during decode and validate actual grid, bytes and
placeholder count before admission. Budget host decoder, pixels and tiles in
host fixed/transit caps, encoder and injection workspace in T. For either
encoding, validate `rope_delta` as the cumulative offset after the span.
Apply it once in row order at commit. Decode reads the persisted value.

Keep generation-tagged page tables in F. Send new pages in logical append
order followed by private branch leases in row order. Validate counts
against the proposed rows and descriptor. Check the base cut, touched
leases and generations on every rank. Resolve reads through a tentative
delta over the resident map and publish only accepted changes. On reset
invalidate the map. Bind shared prefixes by immutable table reference or
rebuild on restore using the separately bounded `OffloadC.pages` list.

Maintain exact per-token penalty counts for the committed prefix on the
sampling rank (budget `4 × vocab` bytes per lease in F for u32 counters).
For prefill, decode, draft and verify, `history_len=0`. Derive increments
from unpadded input IDs already in the step. Score with the current input
and its ancestors included, applying tentative counts in T. Commit only
the surviving path. Count a pending draw when processed, exactly once.
Rust retains the authoritative token log. After restore or prefix reuse,
seed cleared counts from that log with ordered `op=3` history slices of
at most `chunk_tokens` IDs per call. Check slot generation, step order
and restored `committed_pos=t`. Maintain a separate seed cursor from zero
and keep the slot unavailable until the length and prefix digest match.
Discard incomplete seeding on abort. No context-sized decode input.

**Staging and write protection.** Require `num_rows = active_rows <= bucket_rows`
within the approved bucket. The bucket is the quantized launch width or
graph width. Each active row belongs to exactly one slot. At call entry
validate all ranges and sum aligned staged lengths before copying. Bound
slots by leased counts, normal page additions and copies by row count each,
tails by `ngram_size − 1` per slot and masks by one per sampled row. Enforce
the manifest's stop-list limit, image limits, verify bucket and returned
rank `input_bytes` cap. Reject excess before writes. Synchronously copy
only supplied deltas, descriptors and bounded host payloads into fixed
pinned `h_in`. Convert borrowed references to offsets and IDs. Fill table
rows and slot-to-state links, zero padding and transfer only used ranges
of `h_in → d_in` at fixed addresses before compute, then overlay any leased
device inputs under event dependencies. No borrowed input pointer survives staging. Host buffers have rank NONE and lease zero. For device leases validate the registered address and byte extent without CPU dereference.
Graphs may reference only fixed buffers and kernels reading `d_in`. Use a
fixed grid with device-side counts for variable MoE groups. Fence the last
consumer before overwriting either staging area.

A persistent row write requires `r < active_rows`, `write_mask == 1`, matching
slot and state generations, sequence owner, `cache_salt`, namespace epoch and
live page leases. Control operations require independent exclusive leases. Validate these on the device as well as during prepare.
A stale owner fails the step. Valid masked rows cannot mutate persistent state. Rows with `r >= active_rows` are strictly read-only.
Do not dereference their slot IDs. Guard **every** mutator including KV,
scales, page tables, GDN/KDA `S_t`, conv, PLE/KDA ring, `last_eos`, indexer ring,
KPool, penalty counts, M-RoPE offset, `mtp_hidden`, RNG, grammar, Tap and
output writes. Verify branches write only private scratch until accepted.

A `CopyBlockOp` copies the valid prefix of a source block, including all
layer payloads, scales and complete pooled keys, to a distinct reserved
destination. Its `page_index` is the zero-based logical index in the slot's
resident map. The operation itself proposes `dst` there. Reject duplicate
replacements. Validate `src` against the prior immutable
map, check both generations and salt, wait for prior writers, initialize the
invalid tail, then fence copy before use. Publish map, tail, partial pooling
state and reference counts together on commit. A failed copy leaves the
previous mapping live. Partial private copies never create unaligned shared
anchors.

### 3.3 Results, verification and asynchronous transfers

```c
typedef struct { HDLAB_HEAD; int32_t token_id; float logprob; } LogprobC;
typedef struct {
    HDLAB_HEAD;
    int32_t token_id;
    float logprob;
    uint32_t topk_offset, topk_count, source_row, flags;
    uint64_t rng_offset;
} TokenResultC;
typedef struct {
    HDLAB_HEAD;
    uint32_t slot_id, finish_reason, slot_error, accepted_count;
    uint64_t seq_id, slot_generation, cache_salt, new_committed_pos;
    uint64_t rollback_token_cursor, state_restore_cursor, next_rng_offset;
    uint32_t token_start, token_count, pending_index, reserved;
} SlotResultC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, group_epoch, step_epoch, next_collective_seq;
    uint32_t capacity, num_results;
    SlotResultC *results;
    uint32_t token_capacity, num_tokens;
    TokenResultC *tokens;
    uint32_t topk_capacity, num_topk;
    LogprobC *topk;
} StepResultC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, op_id, slot_generation, namespace_epoch;
} TransferIdC;
typedef struct {
    HDLAB_HEAD;
    uint32_t direction, slot_id, state_slot_id, page_count;
    uint64_t slot_generation, state_generation, cache_salt, namespace_epoch;
    uint64_t layout_id, anchor_pos, bundle_id, bundle_generation;
    uint64_t shm_offset, shm_bytes;
    const PageRefC *pages;
} OffloadC;
typedef struct {
    HDLAB_HEAD;
    TransferIdC id;
    uint32_t state, completed_rank_mask;
    uint64_t bundle_id, bundle_generation, bytes_done;
    StatusC result;
} CompletionC;

uint32_t hdlab_abi_version(void);
StatusC hdlab_backend_probe(const OpenC *, GroupC *, ProbeC *);
StatusC hdlab_query_model_caps(const GroupC *, const ArenaConfigC *, ModelCapsC *);
StatusC hdlab_arena_init(const GroupC *, const ArenaConfigC *, uint64_t, ArenaLayoutC *);
StatusC hdlab_arena_seal(const GroupC *);
StatusC hdlab_arena_stats(const GroupC *, ArenaLayoutC *);
StatusC hdlab_run_step(const GroupC *, const StepPlanC *, StepResultC *);
StatusC hdlab_offload_enqueue(const GroupC *, const OffloadC *, TransferIdC *);
StatusC hdlab_offload_poll(const GroupC *, const TransferIdC *, CompletionC *);
StatusC hdlab_offload_cancel(const GroupC *, const TransferIdC *);
StatusC hdlab_backend_shutdown(const GroupC *);
#undef HDLAB_HEAD
#ifdef __cplusplus
}
#endif
#endif
```

The caller owns output arrays and initializes their headers and capacities.
Preflight every worst-case output count, including K accepted tokens plus
one next token per verifying slot and their requested top-K entries. Never
truncate. The backend writes counts and contiguous slices in plan order.
`source_row` names the scoring row, token flag bits 0/1/2 mean accepted
proposal, pending target token and draft-only candidate. `pending_index`
is absolute in the result token array or NONE. A pending token is sampled
but has yet to enter the model. A draft-only candidate cannot be delivered.
`finish_reason` 0..7 denotes continuing, EOS, stop, length, tool calls,
abort, error and guard rejection. `slot_error` uses the status codes below.
Rust resolves sequence and tool finishes before publication. Unrequested
logprobs have zero counts and zeroed scores.

Require finite sampling parameters, `temperature >= 0`,
`repetition_penalty > 0`, `0 < top_p <= 1` and `0 <= min_p <= 1`. Bound
top-k and logprobs by vocabulary and negotiated capacity. Reject lengths
outside ABI widths before narrowing. Sampler state IDs are opaque Rust
identities. The backend sees masks, bounded history increments and stop IDs.

The gateway and scheduler own tokenization, stop strings, tool assembly,
grammar and guard automata. Stage their allowed-token intersection via
`grammar_masks` for each sampled node. Mark a known proposal completing
a stop sequence with `stop_after=1` so traversal ends there. Rust advances
the automata and
history only on committed output. Map stop ID, history and tail slices by
their named start/count pairs. For disabled inputs use null with zero count.
Check `token_start + token_count` against `num_tokens` and
`topk_offset + topk_count` against `num_topk`. A failed call publishes no
output and leaves client buffers unusable except for the returned status.

**Speculative contract.** `verify_kind` 0/1/2 means none/chain/tree.
In a verify slot process the pending target input at the root and K proposal
nodes in parent-before-child order. Each node has an earlier parent row
within the same slot, except the root (NONE). Positions advance by one per
edge. A row's visibility bitset spans the slot's rows with local bit 0 at
`row_start`. Require exactly self and ancestors, plus the implicit committed
prefix. Reject sibling access, cycles, duplicate sibling token IDs, invalid
depth or inconsistent masks. Each visibility range indexes `verify_words`, with `ceil(row_count/32)` low-bit-first words and zero high padding. Use separate branch scratch and branch-specific
history, grammar, penalties and positions.

The designated sampler on rank 0 broadcasts each target decision and next
RNG counter before group commit. Sample from the **target** distribution
at the root. Follow a child only
when its token equals that draw. Repeat until the first mismatch, stop,
length limit or leaf. Return the accepted path and, where applicable, one
pending target draw. This preserves target sampling for arbitrary proposal
sources without requiring proposal probabilities. `accepted_count` excludes
the root and pending draw. A normal one-input decode advances
`new_committed_pos` by one. A completed verification advances it by the
root plus processed accepted inputs. Discard all unchosen nodes.

The input `rollback_token_cursor` and `state_restore_cursor` identify the
saved exclusive KV limit and matching complete state cut at t. Return the
surviving cursors after discarding rejected work. Atomically publish the
rollback cursor pair, branch page map and matching state generation by
swapping one versioned record under the commit lock. Keep a frozen pre-verify
shadow for each verifying slot (§4.1), invalidate rejected suffixes
and restore or replay only the accepted path as in §5. If a Rust-only stop
or guard terminates inside a returned batch, reduce the cut before commit,
invalidate the advanced lease and reconstruct the surviving inputs from
the previous commit before caching. Publish only the visible prefix.

### 3.4 Lifecycle, ownership and error model

1. Check `hdlab_abi_version()`, probe, verify files, query candidates, call
   `hdlab_arena_init` with the selected layout ID as its third argument.
   Init binds weights and host tables, initializes peers and queues, creates
   streams, events, library workspaces and fixed buffers, and warms every
   admitted shape. Optional Phase C capture also finishes before seal.
   Validate peaks through stats, seal once and only then signal readiness.
2. Serialize group submissions on the worker's ABI thread. `hdlab_run_step`
   is **synchronous** for submitted compute and result copies. Internal
   launches may be asynchronous. Unrelated DMA continues independently.
   No result read or input reuse by the caller until return. No retained
   Rust references at return. Associate asynchronous CUDA errors with their
   submitting epoch before returning success.
3. **Prepare** validates all ranks' slot ordering, row and operation hashes,
   collective sequence, capacities, page leases, namespace and COW plan.
   Reserve everything before mutation. **Execute** fences compute, checks
   device status and compares every rank's completion and next sequence.
   **Commit** rechecks cancellation and namespace under the scheduler's
   publication lock. Only then advance ownership, positions, sampler state,
   cache visibility and gateway output. An in-flight abort can suppress
   publication even if device work has finished. Advance `step_epoch` on
   submission and `collective_seq` only on executed collectives. After a
   contained execution failure read the next sequence from arena stats on
   every rank before resubmission. Any disagreement is fatal.
4. A prepare failure leaves committed data untouched. A failure after any
   possible write invalidates affected private pages and state on all
   ranks. Discard tentative outputs. Drain uses and replay from the last
   intact committed anchor or from input zero. **Never retry in place** on
   possibly advanced KDA/GDN state. If the affected set or completion is
   uncertain, discard the replica. Publication alone cannot undo GPU writes.
5. Stop admissions before shutdown. Cancel queued work, drain submitted
   work, consume terminal events, free resources and invalidate the handle.
   Never reuse a generation after shutdown or crash.

**Separate transfer lifecycle.** `hdlab_offload_enqueue` accepts direction
0 D2H or 1 H2D. Validate the registered SHM range, layout, generations, page
list, aligned bundle extent and legal anchor cut (§5). Deep-copy descriptors, reserve all rank queues or none
and return an ID immediately. A full queue returns retryable pressure before
taking ownership. The backend holds exclusive destination and immutable
source leases including staging until terminal completion. The I/O thread
waits on the last compute write. It owns any blocking event waits. Compute waits on a restore-ready event
before reading restored state. No caller-side event synchronization.

`hdlab_offload_poll` never waits. Completion states 0..3 mean pending,
complete, canceled and failed. Return the first terminal result once, with
the matching operation, worker, slot, bundle and namespace generations,
rank mask, payload count and status. Later polls are stale. Cancellation is
idempotent while pending and does not grant early reuse. Wait for all
submitted copies even when publishing a failure. Discard stale completions
without freeing a new owner's resources. Rust owns the session transition
`ACTIVE → QUIESCING → COPYING → PARKED → RESTORING → ACTIVE`. A canceled
lease goes through draining before free. Abort, reset and COW are explicit
step operations so none can race an independent mutating FFI call.

**Exception firewall.** All `extern "C"` entry points are non-throwing in
behavior. The version accessor returns a constant. Every fallible shim
catches standard exceptions and `catch (...)`, fills bounded NUL-terminated
diagnostics without allocating, and returns `StatusC` by value. Catch Rust
panics inside the wrapper. Unknown state after an exception is fatal.
Unused rank and slot are NONE. Include native error and identifying epochs.
Only success makes the indicated result counts publishable.

| `status_class` | `code` assignments | Caller action |
|---|---|---|
| 0 OK | 0 success | Consume validated results. An isolated slot failure returns no tokens for that slot and its own explicit error. |
| 1 RECOVERABLE_REJECTED | 1 ABI/argument, 2 unsupported, 3 capacity, 4 busy, 5 stale lease, 6 canceled, 7 I/O or checksum, 8 numerical or grammar, 9 known contained execution failure | Reject invalid plans, retry pressure after progress, invalidate failed copies. Apply the post-write discard rule before recovery. |
| 2 FATAL_STICKY_CUDA | 10 illegal address or sticky device error, 11 watchdog or rank loss, 12 sequence divergence, 13 unknown completion or uncontained exception, 14 seal violation | Fence all group state, publish nothing, terminate and restart the replica. A hard abort is handled identically by the supervisor. |

## 4. Dynamic VRAM and host planner · Tiered Host Table Store

### 4.1 Admission in integer bytes

For each rank `r` use the smaller of the configured ceiling and available
device capacity at probe, normalized to include engine overhead exactly once.
Measure context deltas relative to a pre-context baseline. Use checked 64-bit
byte counts, round every allocation **up** to its required alignment and
round capacity **down** to whole pages. One GiB is 2^30 B, one MiB is 2^20 B
and one GB is 10^9 B. All 80 GiB (81,920 MiB) tables are **gross upper
bounds**. Use CUDA-probed `DeviceC.total_bytes` and `available_bytes` on
each rank, accounting for external users and the engine context once.
The reported total can be smaller than nominal. At fixed costs subtract
`80 GiB − VRAM_usable` from each nominal residual before page rounding.

```text
N_tot = N_active + N_pm + N_transit                         N_transit >= 1
0 <= N_verify <= N_active              N_verify = min(N_active, N_verify_cap) at seal
S = N_tot * S_slot + N_verify * S_slot
KV_tok = KV_tok,target + KV_tok,draft
P = page_count * page_bytes + separate_draft_KV
O = F + C + T(chunk_tokens) + G
W + S + P + O <= VRAM_usable           P_max = VRAM_usable - W - S - O
group_pages <= min_r floor((P_max[r] - separate_draft_KV[r]) / page_bytes[r])
```

Reserve the peak simultaneous count in `ArenaConfigC.n_verify_cap` up to
`N_active`. Each verifying slot needs **one additional** `S_t` slot with
companions. Keep one of the pair frozen at the pre-verify cut (§5.2).
The throttle can reduce live verification to zero or run
ordinary decode for excess slots. PM runs ordinary decode in these plans.
Idle shadows stay reserved until replan. Charge any further simultaneous
tree copies or journals in T. Never charge the same shadow in both S and T.

Keep **FP32** as the default for GDN and KDA linear recurrent state.
Permit optional FP16 state only after a future long-context drift gate
passes against FP32 (§7.1). Until then reject that profile and assume no
state savings. A precision change requires a new layout and bundle identity.

`RankCapsC.kv_bytes_per_token` reports the combined logical payload for a
joint page. Include all aligned planes in `page_bytes`. One Qwen ExternalMTP
layer adds 1,168 B/token of payload (§4.2). With no draft KV, both
`KV_tok,draft` and `separate_draft_KV` are zero.

For block drafters set `KV_tok,draft = 0` in the joint stride. Reserve
`ArenaConfigC.draft_kv_bytes` as `separate_draft_KV` in P before sizing
target pages. Sum the aligned ring planes over all simultaneously resident
draft slots, including rollback slack (§5.4.4). Enforce **≤4 GiB** even
while throttled. Charge cursors and validity in S and temporary work in T.
Reject `P_max < separate_draft_KV` before subtracting or dividing.

**KV free-page admission control.** Use the sealed group page count as the
denominator. At refill, compute `free_pct = 100 × free_pages / group_pages`
on the projected ledger after admitting the candidate. Count only logical
pages available on every rank, excluding live leases, pending reservations
and protected PM, transit, COW and verify capacity. Keep an independent
draft pool outside this ratio. Gate on zero capacity or insufficient pages
before division. Compare thresholds by checked integer cross-products.
Throttle ordinary starts as free space falls, defer them below the configured
minimum and recheck after releases. This policy supplements the exact byte,
slot and minimum-context checks. It cannot borrow reserved pages.

| Term | Charge per rank |
|---|---|
| W | Bound trunk and enabled sidecars, replicated tensors, resident transforms, sign/scale arrays, packing and padding. Sum actual slices. |
| F | Context, modules, library handles, fixed buffers, descriptors, slot/page maps, router tickets, event resources and any Phase C graph executables. Re-query count-dependent metadata. |
| C | Topology-specific exchange workspace, banks, flags and scales. TP1 costs 0 B. |
| S_slot | Aligned per-lease recurrent, convolution, ring, fixed window and enabled per-sequence state, including M-RoPE and persistent MTP buffers (§5.2). Use the requested layout even when recurrence is absent. |
| P | Physical KV pool including scales, index storage and padding. Reserve distinct live pages for ordinary, PM, transit, partial COW, branch and draft use. Subtract any separate draft pool before sizing target pages. |
| T | Peak live temporary workspace including projections, router, logits, sampler, encoder, verify, rollback, Tap and any concurrent DMA scratch. |
| G | Explicit untouched guard. No borrowing for extra contexts. |

For a chunk of `m = chunk_tokens`, let `v` be vocabulary, `h` local hidden
width, `e` local expert intermediate width, `k` experts per token and `l(m)`
the number of rows actually requiring logits. Use the loaded shape and
activation byte widths `b_*`. The following is a conservative unfused
workspace model. The C++ builder substitutes actual aligned, padded
allocations and verifies their lifetimes for each compiled variant.

```text
A(x)          = align_up(x, workspace_alignment)
Logits(m)     = A(l(m) * v * 4) + A(l(m) * ceil(v/32) * 4) + sample_scratch(l(m))
Routes(m)     = A(m*experts*4) + A(m*k*route_record_bytes) + grouping_scratch(m,k,experts)
MoE(m)        = Routes(m) + A(m*k*h*b_in) + A(2*m*k*e*b_gate)
                + A(m*k*e*b_act) + A(m*k*h*b_out) + shared_expert_scratch(m)
Prefill(m)    = live_peak(hidden(m), attention(m), recurrence(m), MoE(m), Logits(m))
T(m)          = max(Prefill(m), Decode(bucket_rows), Encode(max_image),
                    Draft(max_k), Verify(max_nodes)) + concurrent_io_scratch
```

`live_peak` sums all buffers live at each execution point and takes the
maximum. Include routing tile padding, the worst expert skew, prebound BLAS
workspace and any saved branch state. For expert tile width b, replace m×k by the sum of
per-expert route counts rounded up to b where grouped tiles materialize.
A safe per-bucket bound is `m×k + experts×(b−1)`. Charge overlapping work by sum.
Alias across steps only behind a completion fence. Use final requested
prefill rows and bounded sampling output, with full logits confined to a
separate diagnostic plan. Recompute for verify logits and each graph bucket.

For the `sm_80` plans (§§5.2–5.5), charge the actual repacked weight layout,
scales, signs and any eligible row sums to W. Include the 16–32 MiB repack
staging in `init_peak_bytes`. Charge T for the live activation buffers,
`gu_tasks`, `dn_tasks`, `dbuf`, Split-K workspace and counters, verify
journals, tree scratch and simultaneous DMA. Count buffers in an L2 access
window only once. Include graph workspace in the peak if enabled. Re-query
with these costs before seal. The allowances below are unchanged estimates.

| Plugin | v | Routed k | Schema `state_gib_per_seq` | Schema `kv_bytes_per_token` check | KV placement |
|---|---:|---:|---:|---|---|
| Qwen | 248,320 | 10 | 0.107 | 30,784 B BF16 conversation including MTP | TP1, `kv_replicated=false` |
| GLM | 154,880 | 8 | 0.27 | 13,056 B BF16 MLA including draft and pooled index | replicated |
| DeepSeek | 129,280 | 6 | 0.0 | 2,560 B FP4 compressed sources, fixed sliding window separate | replicated |

The schema checks describe other cache formats and allocation conventions.
Never substitute them for the §5 serving page layout or divide a replicated
cache by TP width. Validate the GLM KDA state split explicitly.

**Search.** Reserve the configured minimum PM service and transit budget
first. Count paused compute slots, outbound leases through D2H completion,
incoming restore destinations and canceled-but-undrained work exactly once.
The 28–46 ms async D2H risk window cannot be treated as free capacity.
When transit is full, queue the transfer. Demand whole pages for every live
prefix, unshared tail, append, copy and concurrently pinned source/destination.
Count immutable shared pages once. Require the minimum context on all ranks.
Re-query candidates for chunk and concurrency, reduce chunk then ordinary
admissions on failure, and reject startup if the minimum fails. Reject a
negative residual before subtraction can wrap. Measure initialization peak
including repack separately. Emit W, F, C, S, P, T, G and residual per rank. Choose the
largest admitted concurrency meeting the configured minimum context and
latency policy. Resize only within sealed limits or drain and replan.

Cluster capacity sums **independent replicas**. If `L(g)` is the admitted
logical capacity of one group after its slowest rank and reservations,
DP2×TP2 gives `L(g1)+L(g2)`. A GLM TP2 plus one or two Qwen workers gives
`L(g)+L(q1)` or `L(g)+L(q1)+L(q2)`. Apply the same rule to admitted rows
and recheck shared host limits. No aggregate throughput follows from slots.

### 4.2 Qwen3.8-FN · C1 TP1

`run-qwen38-uncensored-450bpw-3gpu.sh` describes a three-GPU **conversion**
for `--quality max --bpw 4.5 --cards 1 --reserve 2GiB --kv-dtype q8`
with `--vision omit --mtp omit --table int8row --embedding int8row`. The ≈123.4 GB
preflight is an estimate. Reconcile the final artifact before serving.

Use the ledger midpoint `W_base = 65.50 GiB` and upper bound `W_base = 66.0 GiB`.
Each case has `c = N_active`, one PM and one transit slot, so `N_tot = c + 2`.
Keep the ledger calculation's 0.8362 GiB BF16 Vision allowance. The 1.760 GiB
MTP allowance is provisional for either external format. Verify actual
resident tensors independently of file size.

| Profile | Enabled weights beyond text | Extra GiB | W at 65.50 | W at 66.0 | Joint payload B/token | R2 budget B/token |
|---|---|---:|---:|---:|---:|---:|
| P1 | None | 0 | 65.500 | 66.000 | 14,016 | 14,208 |
| P2 | ExternalMTP | 1.760 | 67.260 | 67.760 | 15,184 | 15,392 |
| P3 | ExternalMTP + INT8 Vision (0.450) | 2.210 | 67.710 | 68.210 | 15,184 | 15,392 |
| P3b | ExternalMTP + BF16 Vision (0.8362) | 2.5962 | 68.0962 | 68.5962 | 15,184 | 15,392 |

The FP32 state common to every slot is
`S_base = 4 × (36×48×128² + 36×3×10240 + 9×10240 + 12×4×128) B = 112.59375 MiB`.
Reserve this again per verifying slot. With `QSA_RHT_INT8_256` (§5.4.2),
`KV_tok,target = 12 × 1,168 = 14,016 B/token`. ExternalMTP adds one
full-context source, `KV_tok,draft = 1,168 B/token`, even when throttled.
The 64-token page payload grows from 897,024 to 971,776 B including pooled
keys. Block drafters use the separate §4.1 reservation instead.

The capacity examples below retain the conservative R2 allowance of
1,184 B/layer/token after alignment (909,312 or 985,088 B/page). Use
the R2 budget column only to reproduce those estimates. For admission
query the actual padded `page_bytes` for the selected format, including BF16.

For comparability the tables hold the ledger's 1.40 GiB allowance for
**all costs outside W, base state and pages**. Specifically, let
`ΔS = S_slot − S_base` include the enabled companions and alignment.
Budget `O + (N_tot + N_verify) × ΔS` within 1.40 GiB. For example, one
2,560-wide BF16 hidden vector plus four FP32 draft index keys of width 128
costs 7,168 B per state before padding. Vision adds an 8 B offset.
For P2 at c=32 with full verification this reserves at least
`66 × 7,168 = 473,088 B` for these payloads alone. Deduct these charges
from the allowance available for F, C, T and G.
If the query exceeds it, reduce the residual by the excess and replan.

```text
S_core = (c + 2 + N_verify) * 112.59375 / 1024                 [GiB]
P_max  = 80 - W - S_core - 1.40                               [GiB]
tokens = floor(P_max * 2^30 / R2_budget_per_token)    mean = floor(tokens / c)
```

Both P columns give gross `P_max` in GiB. K means 1,000 tokens. Calculate
from unrounded values before display, page rounding, COW, branch, PM and
transit reservations, fragmentation and context limits. The mean is an
illustration. No request is guaranteed an equal share. The extra 0.50 GiB
costs about 37.8K text tokens or 34.9K joint tokens.

**Text and throttled verification.** P1 uses zero shadows. For P2–P3b
illustrate `N_verify = min(N_active, N_verify_cap)` with `N_verify_cap = 4`.
This cap is a planning example. Seal the count selected by the planner.

| Profile | c | N_verify | S_core GiB | P (65.50) | Tokens | Mean | P (66.0) | Tokens | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 | 8 | 0 | 1.100 | 12.000 | 906.9K | 113.4K | 11.500 | 869.1K | 108.6K |
| P1 | 16 | 0 | 1.979 | 11.121 | 840.4K | 52.5K | 10.621 | 802.6K | 50.2K |
| P1 | 24 | 0 | 2.859 | 10.241 | 774.0K | 32.2K | 9.741 | 736.2K | 30.7K |
| P1 | 32 | 0 | 3.738 | 9.362 | 707.5K | 22.1K | 8.862 | 669.7K | 20.9K |
| P2 | 8 | 4 | 1.539 | 9.801 | 683.7K | 85.5K | 9.301 | 648.8K | 81.1K |
| P2 | 16 | 4 | 2.419 | 8.921 | 622.3K | 38.9K | 8.421 | 587.4K | 36.7K |
| P2 | 24 | 4 | 3.299 | 8.041 | 561.0K | 23.4K | 7.541 | 526.1K | 21.9K |
| P2 | 32 | 4 | 4.178 | 7.162 | 499.6K | 15.6K | 6.662 | 464.7K | 14.5K |
| P3 | 8 | 4 | 1.539 | 9.351 | 652.3K | 81.5K | 8.851 | 617.4K | 77.2K |
| P3 | 16 | 4 | 2.419 | 8.471 | 590.9K | 36.9K | 7.971 | 556.1K | 34.8K |
| P3 | 24 | 4 | 3.299 | 7.591 | 529.6K | 22.1K | 7.091 | 494.7K | 20.6K |
| P3 | 32 | 4 | 4.178 | 6.712 | 468.2K | 14.6K | 6.212 | 433.3K | 13.5K |
| P3b | 8 | 4 | 1.539 | 8.964 | 625.4K | 78.2K | 8.464 | 590.5K | 73.8K |
| P3b | 16 | 4 | 2.419 | 8.085 | 564.0K | 35.2K | 7.585 | 529.1K | 33.1K |
| P3b | 24 | 4 | 3.299 | 7.205 | 502.6K | 20.9K | 6.705 | 467.7K | 19.5K |
| P3b | 32 | 4 | 4.178 | 6.326 | 441.3K | 13.8K | 5.826 | 406.4K | 12.7K |

**Full verification.** Reserve `N_verify = N_active` for every draft profile.

| Profile | c | N_verify | S_core GiB | P (65.50) | Tokens | Mean | P (66.0) | Tokens | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P2 | 8 | 8 | 1.979 | 9.361 | 653.0K | 81.6K | 8.861 | 618.1K | 77.3K |
| P2 | 16 | 16 | 3.738 | 7.602 | 530.3K | 33.1K | 7.102 | 495.4K | 31.0K |
| P2 | 24 | 24 | 5.498 | 5.842 | 407.6K | 17.0K | 5.342 | 372.7K | 15.5K |
| P2 | 32 | 32 | 7.257 | 4.083 | 284.8K | 8.9K | 3.583 | 249.9K | 7.8K |
| P3 | 8 | 8 | 1.979 | 8.911 | 621.6K | 77.7K | 8.411 | 586.7K | 73.3K |
| P3 | 16 | 16 | 3.738 | 7.152 | 498.9K | 31.2K | 6.652 | 464.0K | 29.0K |
| P3 | 24 | 24 | 5.498 | 5.392 | 376.2K | 15.7K | 4.892 | 341.3K | 14.2K |
| P3 | 32 | 32 | 7.257 | 3.633 | 253.4K | 7.9K | 3.133 | 218.6K | 6.8K |
| P3b | 8 | 8 | 1.979 | 8.525 | 594.7K | 74.3K | 8.025 | 559.8K | 70.0K |
| P3b | 16 | 16 | 3.738 | 6.765 | 471.9K | 29.5K | 6.265 | 437.1K | 27.3K |
| P3b | 24 | 24 | 5.498 | 5.006 | 349.2K | 14.6K | 4.506 | 314.3K | 13.1K |
| P3b | 32 | 32 | 7.257 | 3.247 | 226.5K | 7.1K | 2.747 | 191.6K | 6.0K |

For example P1 at c=24 has `P_max = 10.24117431640625 GiB` at the midpoint.
P2 at c=32 with all 32 shadows has `P_max = 4.08298095703125 GiB` or
284.8K gross tokens, about 8.9K per active slot.

### 4.3 GLM-5.3-Flash · TP2 + EP2, per 80 GiB rank

**Stage 2 baseline.** Use TP2 for attention (34 KDA + 11 MLA, NoPE 512)
and non-experts (8.64 GiB), with the explicit replicated views in §5.4.
Use EP2 for all 288 routed experts in each routed layer. Order by calibration
frequency and assign even and odd positions to opposite ranks, 144 intact
experts/GPU. Keep each expert's gate, up and down together. The shared expert
stays on the TP2 path. No DP-Attn. The baseline replicates MLA KV and KPool.
For the distributed alternative on the same two ranks, see §5.6.
Query actual local expert bytes and §2 Dispatch/Combine workspace
on both ranks. The 8.64 GiB is part of the weight inventory. Do not add it
again to the converter totals or assume equal bytes from equal expert counts.

**R2 planning cases.** The converter and sensitivity figures below retain
their original placement and precision assumptions. They do not establish
the capacity of the TP2 + EP2 plan.

`plan-flash.log` reports 3.55 bpw trunk, 3.60 bpw overall, t3p5 74.4%, t3 17.0%,
t4 6.2% and plain8 2.4%. Disk is 144.71 GB including 0.58 GB INT8 Vision.
The `--tp-safe 2` plan reports 131.81 GiB total weights and 66.92 GiB/card.
Lines 9–16 charge 1.69 GiB replicated q8 KV, 2.16 GiB state, **4.19 GiB
runtime + prompt scratch and 4.00 GiB reserve** at 2,048 prompt rows.
The log reports 78.97 GiB/card (displayed components sum to 78.96 GiB
after rounding). The 144 GiB text target below is a separate hypothetical
72 GiB/rank planning case.

**160 GB conversion.** `dryrun-160.json` targets 3.9455 bpw and predicts
159.9573 GB on disk. Its 144.961 GiB text total includes only one copy
of replicated text. Use `auto_width_map.serving_vram` per card. The
replicated 2.036481559 GiB includes Vision. Subtract 1.049837112 GiB
to isolate the 0.987 GiB replicated text. Calculate at full JSON precision.

```text
text only   = 71.987169862 sharded + 0.986644447 replicated ≈ 72.974 GiB
with Vision = 71.987169862 sharded + 2.036481559 replicated ≈ 74.024 GiB
one user    = 74.023651421 + 0.026458740 q8 KV + 0.27 state + 0 drafter
              + 4.19 scratch + 4.00 reserve ≈ 82.510110 GiB/card
```

Even one user exceeds nominal capacity by 2.51 GiB. INT8 Vision occupies
0.5827 GB (0.5427 GiB) on disk. The converter budgets the full BF16
footprint of 1.0498 GiB on **each** GPU. PLE costs 0 B. Layer 45 NativeMTP
is 14,865,185,408 B (13.84 GiB) BF16 at source, about 3.72 GB packed4 on
disk (`mtp_disk_gb=3.7239`). Despite `mtp_mode=keep`, both estimates charge
**0.00 GiB** for serving the drafter. The rows below disable drafting.
Enabling it requires measured per-rank weights, draft KV, hidden state,
verify shadows and scratch in a new query.

**State hypotheses.** With KDA heads partitioned, each rank stores
`34 × 32 × 128² × 4 B = 68 MiB` of FP32 recurrence. Three prior samples
for each of Q, K and V at BF16 add `34 × 32 × 128 × 3 × 3 × 2 B = 2.390625 MiB`.
Allow 70.5 MiB/slot for this estimate and check ring metadata, dtype,
placement and padding. The converter explicitly sets `state_replicated=true`
and `state_gib_per_card=0.27` per user (276.48 MiB, about 3.92× the
sharded estimate). Replication alone cannot explain this difference.
Keep both hypotheses until the physical KDA layout and peaks are verified.

**Engine sensitivity.** Use the ledger's provisional `O = 1.50 GiB` including
P2P, with `N_tot = 10 / 14 / 18` at c=8/12/16. In GiB,
`P_max = 80 − W − (c + 2) × S_slot − 1.50`. Total state is
0.688 / 0.964 / 1.239 GiB for 70.5 MiB slots or 2.70 / 3.78 / 4.86 GiB
for 0.27 GiB slots. As in §4.2, charge any additional enabled state
against the allowance. W and P are GiB per rank.

| Case | W | State per slot | P at c=8 | P at c=12 | P at c=16 |
|---|---:|---:|---:|---:|---:|
| Plan with Vision | 66.920 | 70.5 MiB | 10.89 | 10.62 | 10.34 |
| Plan with Vision | 66.920 | 0.27 GiB | 8.88 | 7.80 | 6.72 |
| 144 target text | 72.000 | 70.5 MiB | 5.81 | 5.54 | 5.26 |
| 144 target text | 72.000 | 0.27 GiB | 3.80 | 2.72 | 1.64 |
| Dry run text | 72.974 | 70.5 MiB | 4.84 | 4.56 | 4.29 |
| Dry run text | 72.974 | 0.27 GiB | 2.83 | 1.75 | 0.67 |
| Dry run with Vision | 74.024 | 70.5 MiB | 3.79 | 3.51 | 3.24 |
| Dry run with Vision | 74.024 | 0.27 GiB | 1.78 | 0.70 | -0.38 |

The negative residual rejects c=16 with Vision and replicated state even
before KV. Positive entries fit only if the measured engine overhead meets
the allowance and the required pages fit the residual on **both** probed
cards. For example the 3.79 GiB case at c=8 has about 2.79 GiB left if
usable capacity is 79 GiB. Use the actual replicated MLA stride including
KPool and the smaller rank limit. The converter's scratch and reserve alone
would consume 6.69 GiB more than the proposed engine allowance.

### 4.4 DeepSeek-V4.1-Flash · TP4, four 80 GiB ranks

The primary ledger gives 40 layers, hidden 5120, 4-stream Sinkhorn mHC,
384 routed experts top-6 plus one shared, and a routed DSpark MoE path of
128 experts top-3. Host Engram totals **189.1265 GiB** including scales and Wkv. The
reported L1 and L14 table slices are 94.415 and 94.418 GiB respectively.
Those rounded slices alone exclude the Wkv contribution.

| Ledger item | TP4 planning rule |
|---|---|
| Text trunk, per-rank fixed and scratch costs | Query each rank `r = 0..3` for `W_text,r`, `F_r`, `C_r`, `T_r(m)` and `G_r`. Include TP4 CE banks. |
| Vision and NativeMTP | 0.7671 GiB and 7.3881 GiB (three layers) at model level. Charge actual enabled resident slices `V_r` and `D_r`. |
| State | `S_r = (N_tot + N_verify) × S_slot,r` includes fixed 128-token windows and incomplete compressor/indexer state. A zero recurrent hint cannot waive those costs. |
| Per-card KV ceiling, GiB | `P_max,r = 80 − W_text,r − V_r − D_r − S_r − F_r − C_r − T_r(m) − G_r` |
| Group limit | Minimum complete page count across all four ranks, with source-layer sharing and replicated KV counted by the actual descriptor. |

**No numerical TP4 headroom is certified.** The ledger supplies no per-rank
trunk, fixed window stride or measured overhead. Leave capacity unresolved
until the loader and caps query supply them. Do not extrapolate from TP2.

### 4.5 Unified Tiered Host Table Store · `cuda/table_store/`

An immutable `TableDescriptor` identifies the verified artifact and table,
layer/use order, shard row ranges, row count, width, codec and scale layout,
part offsets, lengths and strides, alignment, backing fd lease, residency
mode, cache budget, prefetch deadline and decode callback. The plugin
calculates row IDs from token history and sends lookup requests. The store
validates ranges, deduplicates IDs and returns rows in request order. It
dispatches on the descriptor alone. A packed row can span multiple parts.

| Consumer | Physical accounting |
|---|---|
| Qwen FITQ PLE | 320,001,536 × (160 u8 + 2 B FP16) = **51,840,248,832 B = 48.2800 GiB**. 162 B/row is the sum of data and scale from separate parts. This is about 15.4% of 314 GiB host RAM. |
| DeepSeek Engram | L1 and L14, ≈189.13 GiB with `F8_E4M3` data, E8M0 scales and Wkv. The FITQ role schema also permits a converted `int8row` table. Bind the actual codec and remeasure on conversion. |
| Interim P0-E / GGUF only | VX-P6 GPU shards 1–4 contain 72,660,712,960 B (67.6706 GiB), with FITQ_T4 38.67, FITQ_T5 24.02, Q8_0 4.81 and BF16/F32 about 0.16 GiB. Shard 5 `IQ4_NL` is 90 B/row, 26.8222 GiB. VXD data is 1,889,257,472 B (1.7595 GiB). |

- **`ram`** — Pre-touch and share verified read-only pages by inode/digest.
  Coordinate first touch once across processes and place by NUMA locality.
  Gather directly into bounded pinned staging. Use non-swapping tmpfs,
  hugetlbfs or controlled `mlock` for the promised resident set.
- **`page_cache`** — Comparison mode for a warmed, evictable file mapping.
  Reserve the entire promised working set against reclaim. Validate residency
  and service misses off the decode thread. Fail the residency gate on faults.
- **`hybrid`** — Default Engram placement keeps L1 and scale slices in RAM.
  As soon as IDs are known, prefetch L14 across intervening layers with
  `O_DIRECT + io_uring` into a CLOCK RowCache. Account separately for Wkv.
- **`nvme-cache`** — Warm popular rows, prefetch next-step and cross-chunk
  IDs when available, and vary the hot CLOCK RowCache. Test 16–24 GiB for
  Qwen against full RAM (ledger range 16.0–24.1 GiB). Count scale and index
  storage separately if outside the cache cap.

Both `hybrid` and `nvme-cache` use `O_DIRECT + io_uring` with a table I/O thread
outside the scheduler and rank threads. Submit known future rows before
the current chunk ends and next-step IDs as soon as a pending input is
known. Discard wrong-path completions by generation before delivery.

**Qwen Layer 1 pipeline.** Only `blk.1` consumes PLE
(`ple_layer_ids = [2]`, `layer_id_offset = -1`). Its 16 IDs per token address
the full 48.28 GiB table. Layer 0 and Layers 2–47 have no PLE lookups.

1. In `ram` mode, request 2 MiB hugepages for the shared tmpfs table with
   `madvise(MADV_HUGEPAGE)`, pre-touch it and lock residency with `mlock`. Under
   fragmentation allow smaller locked pages subject to the same host budget
   and fault gates. Keep pinned DMA staging separate.
2. Start Embedding + Layer 0 immediately. Overlap host ID deduplication,
   sorting, gather and H2D with that GPU work. Restore request order and
   wait on the preallocated H2D event before Layer 1 begins. Set
   `ready_step_op_index` to Layer 1 for `ple_mix` (§5.4).
   For chunked prefill, overlap the next chunk's gather and DMA with
   Layers 2–47 of the current chunk using fenced staging buffers.
3. In `nvme-cache`, apply the 16 or 24 GiB CLOCK RowCache across the whole
   table. Prefetch pending and draft IDs when available and defer cold
   misses under the rules below. There is no early-layer partition.

Tier 4 supplies each consumer deadline through
`TablePrefetchHint.ready_step_op_index` alongside `TableDescriptor`. This
lets the same store schedule a later hybrid consumer such as L14 while
Layers 1–13 run. Keep model and table names out of Tier 2.

Use aligned direct-I/O buffers and coalesce adjacent extents at device
alignment, even when a FITQ part starts at a finer boundary. Validate EOF
and slice only verified bytes. Deduplicate in-flight reads. Key the cache
by table digest, codec, shard and row. CLOCK skips pinned or filling entries
and clears reference bits on a sweep. Publish data and scale together after
successful completion. Pin through the last gather event. Defer the affected
step on a miss, retry bounded transient errors and reject failed reads
before execution. Never use placeholder rows or fault a cold file mapping
on a decode thread.

**Anti-eviction guard.** The planning host has 314 GiB RAM and a 158 GiB
`/dev/shm` ceiling. A single host authority reconciles `ModelCapsC` and
actual placement across replicas under the reservation lock. Count each
physical copy once by backing identity and range, including scales and
RowCache. Split `resident_table_bytes = pinned_tables + cache_tables`.

- `pinned_tables` covers populated tmpfs, hugetlbfs and locked memory
  already excluded from Linux `MemAvailable`. Do not subtract it again.
  A tmpfs table on the bundle mount also consumes measured free SHM.
- `cache_tables` covers promised evictable file pages included in
  `MemAvailable`. Subtract them to protect that working set. Count a hot
  cache according to its actual backing.

Re-read available RAM, free space on the actual bundle mount and applicable
cgroup limits and usage before every reservation. From each of `shm_free`
and `cgroup_headroom`, deduct only outstanding claims on that resource
still absent from its counters. For RAM, `unaccounted_pinned` covers promised fixed and
transit memory still absent from the sample, including table prefaults,
catalog, queues, decoder and staging buffers. `pending_reservations` covers
other outstanding RAM leases such as unpublished bundle allocations.
Keep these sets disjoint. Retire a pending charge as its usage becomes
visible in that counter.

Use checked byte conversions to signed i64 and `saturating_sub` at every
deduction, including mount and cgroup limits. Reject out-of-range inputs
or missing required counters. Never subtract in wrapping u64.

```text
host_headroom = max(0_i64, MemAvailable - cache_tables - OS_margin - unaccounted_pinned - pending_reservations)
bundle_budget = max(0_i64, min(shm_free, host_headroom, cgroup_headroom))
```

**Worked host budgets (GiB).** Illustrate a baseline 304 GiB available
(314 less 10 already used), empty 158 GiB mount, 8 GiB OS margin, zero
unaccounted and pending bytes and cgroup headroom ≥158 GiB. Model the
post-touch sample as `304 − pinned_tables`, with evictable pages still
available. Use a 16 GiB locked RowCache off the mount where indicated.
These examples exclude additional metadata. Use measured counters in service.

| Placement | Pinned | Cache | MemAvailable | shm_free | host_headroom | bundle_budget |
|---|---:|---:|---:|---:|---:|---:|
| Qwen ram, tmpfs on /dev/shm | 48.28 | 0 | 255.72 | 109.72 | 247.72 | 109.72 |
| Qwen page_cache | 0 | 48.28 | 304.00 | 158.00 | 247.72 | 158.00 |
| Qwen nvme-cache, 16 GiB | 16.00 | 0 | 288.00 | 158.00 | 280.00 | 158.00 |
| DeepSeek hybrid, locked plus 16 GiB | 113.57 | 0 | 190.43 | 158.00 | 182.43 | 158.00 |
| DeepSeek ram, mlock | 189.13 | 0 | 114.87 | 158.00 | 106.87 | 106.87 |

Qwen tmpfs leaves `shm_free ≤ 158 − 48.28 = 109.72 GiB` at displayed
precision. DeepSeek `ram` at **189.13 GiB cannot fit** on this mount.
Require `mlock` or a separately provisioned hugetlbfs pool, with a deployment
lock budget `RLIMIT_MEMLOCK >= 189.13 GiB` plus other locked allocations.
Check actual aligned sizes, limits and successful residency before seal.
Otherwise default to `hybrid` (using locked/mlock host memory off `/dev/shm`, or `tmpfs` on `/dev/shm` leaving `shm_free ≈ 60.7 GiB` before RowCache). Keep L1 including scales (94.415 GiB) plus
L14 scales (2.861 GiB) resident, about **97.28 GiB**, plus a tunable
RowCache. The example also charges ≈0.293 GiB for Wkv and auxiliaries on
host, giving `97.276 + 16 + 0.293 ≈ 113.57 GiB`. Charge Wkv to W instead
if resident only on device.

For example, 50 GiB available less 48.28 GiB of cache and 8 GiB margin
gives zero budget even on an empty mount. Reserve each new bundle using
§3.1 plus its continuation, catalog and publication bytes. Charge both old
and replacement versions while live and each retained anchor. Bound PIN
by TTL and quota. Derive `N_parked` from actual serialized extents, counting
shared blocks once. On pressure block new parks, reclaim unpinned bundles
and reduce admissions. Never consume protected table memory. Verify **zero
major faults** on the hot path under SHM pressure.

## 5. Anchor offload state machine and numerical parity

### 5.1 Two deterministic triggers

Define `t` as the exclusive count of model-processed inputs. The state at
this cut is `KV[0,t)` plus `S_t` and all auxiliaries. A sampled pending token
is outside that prefix. Only these events may create a v1 anchor.

| Trigger | Cut and lifetime |
|---|---|
| `TurnEnd` | Agent step, tool wait or generation stop. Save the exact committed session boundary, including any private partial page, pending input and decode continuation. Use for parking. Never share an unaligned turn tail. |
| `FixedBoundary64` | Select 4,096 or 8,192 tokens at startup. Trigger at positive absolute multiples of that interval measured from position zero. Require `t % 64 == 0` and a completed canonical chunk. Publish immutable prefix state eligible for same-namespace COW reuse. |

Fix the arithmetic schedule relative to absolute position zero. A prefill
quantum batches whole 64-token chunks, splitting at scheduled anchors. Use
the same ordered recurrence for incomplete edges and resume, including a
turn inside a chunk. Record the execution path, cut, chunk phase, precision
and reduction policy. A different arithmetic schedule gets a different key.
Never turn a convenient scheduler break into an anchor. Coalesce coincident
triggers without sharing session-private metadata. Retain the latest turn
and, subject to quota, the latest fixed cut per session. Replace older cuts
after commit. No accumulating sparse history.

| Transition | Required fence and action |
|---|---|
| ACTIVE → QUIESCING | Scheduler stops new rows for the slot. Finish target verification, resolve any pending rejection, freeze the committed cut and record each rank's last writer. |
| QUIESCING → COPYING | Acquire transit and SHM leases, allocate a distinct unpublished bundle version, pin immutable source pages, snapshot companions and enqueue all ranks. If transfer admission fails, retain the resident state. |
| COPYING → PARKED | After all D2H events, validate every segment and the current namespace, publish one commit record, then retire old private GPU leases. PARKED owns 0 B private HBM. The static arena stays allocated. For a fixed checkpoint on a continuing session return to ACTIVE with its GPU leases intact. |
| PARKED → RESTORING | Validate the committed bundle and identity, reserve distinct state and page destinations, enqueue H2D to every required rank. Do not expose partially restored data. |
| RESTORING → ACTIVE | Wait for all rank events, seed penalty counts (§3.2), recheck identity, epoch, checksums and cut. Install page map, state cursors and generation together. Resume exactly once from t. |
| Abort, timeout or failure | Invalidate unpublished work, drain every in-flight lease before reuse. Preserve the previous valid commit. Quarantine any partially written destination. Unknown completion kills the replica. A tombstoned version cannot be recovered. |

### 5.2 Atomic bundle, COW and rollback

Use a 64-byte-aligned, versioned, little-endian `BundleHeader` and aligned
sections with relative offsets, lengths and checksums. Include the complete
model/weights digest, tokenizer/template and modality identity, position
planes or delta, token-prefix digest and length, `cache_salt`, namespace
epoch and nonce, slot/bundle generations, TP layout fingerprint, codec
identity (§5.4.1), chunk schedule, rank bitmap, page validity and tail.
Bind the ordered MLA pair **`(nope_dim, rope_dim)`**, scale grouping and
padding, pooling, source sharing, enabled sidecar digests, companion shapes,
dtypes and preprocessing recipe into the bundle fingerprint. Reject a
mismatch before restore, even when two serialized strides coincide.
Persist bytes or immutable SHM references for all live target and joint
KV, scale and pooled pages. Handle the private block drafter ring separately
under §5.4.4. No GPU addresses. Keep every enabled section at the same cut.

Salt `exec_mode` (`Strict` or `Fast`), fast-math flags and router precision
into `ModelCapsC.layout_id`, the prefix key and the `BundleHeader`
fingerprint. Derive them from the manifest and selected kernels (§5.5).
Reject cross-mode prefix hits and bundle restores even with identical
offsets. Use the existing layout ID and versioned bundle metadata without
changing any §3 record.

| State | Atomic payload |
|---|---|
| Recurrent base | GDN/KDA FP32 `S_t` for every relevant layer and rank, including sharding convention. |
| Companion 1 | Causal conv histories, ring cursor and valid count. Include all KDA Q/K/V streams. |
| Companion 2 | PLE/KDA ring data, phase and validity, including the Qwen nine-entry PLE history where present. |
| Companion 3 | `last_eos` and the previous `ngram_size − 1` input IDs, including boundary and image-token handling. |
| Companion 4 | Indexer ring with unfinished raw keys, KPool accumulators, validity and cursors. Preserve incomplete compression and sliding windows. |
| Companion 5 · Vision only | Running signed int64 M-RoPE offset in `S_slot`, initially zero. Save the post-span value at t and apply it to subsequent absolute text positions on decode and resume. Charge 8 B plus alignment per enabled state, 0 B when off. |
| Companion 6 · NativeMTP or ExternalMTP | `mtp_hidden` in `S_slot` holds the last committed target hidden vectors, validity and cut. Charge aligned `local_elements × dtype_bytes` plus metadata per enabled state, 0 B otherwise. Keep the unfinished draft indexer ring and cursor in S, draft KV in P and speculative hidden vectors in T. |
| Block drafter | With `draft_kv_offload=true`, save the committed sink and rolling window with scales, cursors, validity and absolute positions. With the default `false`, save the rebuild information and re-warm before use (§5.4.4). |

Keep the target hidden state current on ordinary decode as well as verify.
If throttling skips draft updates, mark the draft cursor stale. Before
publishing an exact draft snapshot, catch up by replaying validated
committed inputs. For rebuildable state, omit the stale draft payload
and serialize a deterministic rebuild recipe.
Finish reconstruction before drafting resumes. Never consume stale draft
KV or a rejected hidden vector.

A private turn also carries RNG seed/counter, pending token or next-logit
continuation, penalty history, stop/grammar/guard state, tool parser and
any remaining live drafter state or deterministic rebuild recipe. A shared
prefix restores model state only. Reinitialize the new request's sampling
and service state, including §3.2 penalty seeding. Validate the actual
prefix on lookup, including media digest and position mapping. Each
rewind can only shorten the valid cut.

**Commit protocol.** One writer reserves a new invalid record, writes the
payload and per-section checksums, validates all ranks, then rechecks the
namespace under the publication lock. Release-publish a single commit word
covering the version and checked directory. Readers acquire, lease and
verify the full payload before use. Keep old data until readers and DMA
drain. On worker restart scan only committed, compatible versions on the
same host and SHM mount. Reap incomplete versions. No durability across
host reboot. Pin leases never override deletion.

The gateway owns the authenticated salt namespace and a non-reusable epoch
with a fresh nonce on recreation. A tombstone invalidates all index entries
logically in **<5 ms**, before asynchronous reclamation. Check the epoch
again on transfer completion, before restore publication and before output.
Reject late work and prevent cross-salt hits, including after restart.
If the epoch registry is lost, invalidate old bundles.

**Exact hit.** With `delta = target_length − t > 0` process only the suffix
starting at `t`. For `delta=0` use saved next logits, or continue a private
session with its already sampled pending token exactly once. Without a
valid continuation choose an earlier committed anchor or replay from zero.
Never run token `t−1` again against `S_t`.

**Causal verification and post-sampler replay.** For `step_kind == 4`,
select by `slot.verify_kind`. A parentless row alone cannot identify verify.
The Qwen path covers `1 + K <= 8` rows per slot. Keep the committed
`S_slot` as the frozen pre-verify shadow through `lm_head` and target
sampling. Use private COW pages and the one additional slot in S for
the tentative result. Reduce K before prepare if scratch is insufficient.

- **Chain (1).** Advance the root and proposals sequentially in registers
  per GDN layer. Write only the end state to the additional slot. Journal
  post-conv `(q, k, v, decay, beta)` and inputs for companion updates in T
  (about 11.36 MiB per verifying slot for the Qwen journal). On full
  acceptance (`accepted_count == K`), select the completed shadow by swap.
- **Tree (2).** Reload each parent's state at forks. Reuse one layer of
  parent scratch in T across the 36 GDN layers
  (`8 × 48 × 128² × 4 B = 24 MiB`). Serialize reuse or charge concurrent
  copies. Journal each node separately. Siblings never see each other's writes.
- **Partial chain or tree.** After sampling, replay only the root and the
  accepted path (`1 + accepted_count` processed inputs) from the frozen cut
  into private state. Replay GDN, convolution histories, PLE and indexer
  rings without GEMMs or inverse floating-point updates. Exclude the pending
  draw. The replay gate is ≤150 µs.

Discard rejected branches. Publish state, companions and page cursors
together under §3.3, including its rule for a shorter Rust stop cut.
Require byte parity with target-only execution on the surviving inputs.

### 5.3 FITQ 1.0 loader and trellis arithmetic

The primary loader validates before binding. Read bytes 0–3 as ASCII
`"FITQ"`, 4–7 as little-endian u32 version 1 and 8–15 as little-endian
u64 header length `H`. Require canonical UTF-8 JSON with code-point-sorted
keys, compact separators, ASCII escapes, no nonfinite numbers, no duplicate
keys and ASCII space padding to `(16 + H) % 64 == 0`. Require exactly
`format`, `version`, `meta`, `tensors` at top level and `meta.partial=null`
for deployment. The snapshot field and container version have separate
meanings. Apply 1.0 snapshot integrity rules to the primary files.

Each tensor has `kind, shape, layer, role, parts` plus its kind's fields.
Resolve expert names via `meta.names`. Sort by tensor name then part name.
Offsets are relative to the payload at `16 + H`. Recompute sizes and place
each part at the first 64-byte boundary after its predecessor. Check zero
gaps, overflow, bounds, order, nonoverlap and exact EOF. Reject retired
`plain6` and `int6row`. Skip an unknown optional record only after layout
and digest verification. Reject unknown required records.

- Verify `meta.tensor_sha256` over each tensor's part bytes concatenated
  in part-name order, excluding padding.
- Compute `meta.weights_sha256` over the exact JSON text
  `{"tensor_sha256":T,"tensors":R}` substituting the stored map texts for
  T and R. Bind FITQ drafters to this target digest.
- Verify `meta.signature` as SHA-256 of the unpadded stored header with its
  unique 64 signature digits replaced by ASCII zeros. Reject inline legacy
  sizes or stats in the 1.0 form. Check the trusted deployment digest too.

| Kind | Payload and decoding contract |
|---|---|
| `packed` | Positive N, K divisible by 16. Row-major 16×16 tiles of `W~ = V W U^T`. Each contains `(256/V) × kS / 32` LE u32 words. FP16 `s_row[N]`, `out_signs` iff `rot_out > 1`. |
| `packedrow` | Unrotated lookup rows, positive d divisible by 32, FP16 `scale[R]`. Each row has `floor(d/256) × words_per_tile + ceil((d mod 256) × kS / (32 V))` words. Each piece, including the tail, has its own ring and step phase. Require zero tail pad bits. |
| `plain8` | Rotated matrix with the same dimension and sign rules. Row-major `u8[N,K]` and FP16 `s_row[N]`. Multiply `u−128` by its scale in FP32. |
| `int8row` | Unrotated lookup, `u8[R,d]` and separate FP16 `scale[R]`, d positive. Value `fp32(scale) × fp32(u−128)`. |
| `exact` | Row-major raw LE data of the declared dtype, checked `numel × itemsize`. Preserve declared precision for protected roles. |
| `signs` | `ceil(n/32)` LE u32 words. LSB first, bit 1 means −1. Unused high bits zero. Hadamard block is a power of two dividing n. |

| Code | bpw | Family | V | L | kS | u32/tile | Centre | Symbol split |
|---|---:|---|---:|---:|---:|---:|---:|---|
| t2 | 2 | syav | 4 | 32 | 8 | 16 | 126.35546875 | SyAv |
| t2p5 | 2.5 | syav | 4 | 32 | 10 | 20 | 126.35546875 | SyAv |
| t3 | 3 | syav | 4 | 32 | 12 | 24 | 126.35546875 | SyAv |
| t3p5 | 3.5 | t3p5_q2 | 4 | 24 | 14 | 28 | 21 | 6 + 4×2 |
| t4 | 4 | t4_q3 | 4 | 32 | 16 | 32 | 28.5 | 8 + 4×2 |
| t5 | 5 | t5_q3 | 4 | 32 | 20 | 40 | 114.5 | 8 + 4×3 |
| t6 | 6 | t6_q3 | 4 | 32 | 24 | 48 | 112.5 | 8 + 4×4 |

Here V in the geometry is vector width. Use the per-code table, including
kS 10 and 12 for t2p5 and t3. The three SyAv codes share `K_T2` and centre
`32347/256`. Split-trellis t3p5 through t6 use `K_FITQ10`, Q2 then Q3
coarse paths, the specified fine bits and **zero dp4a**. Generate constants
from the pinned code dictionary. Never infer a code from average bpw.

Stream bit `x` is bit `31 − (x mod 32)` of word `floor(x/32)`, **MSB first**.
Step `j` has a kS-bit symbol. Its L-bit state is the circular window ending
just before `(j+1) × kS`, newest bits low. Wrap over actual ring bits only.
Decode four consecutive row-major values from the state and step phase.
Validate centre, L, V and kS against the code. Use the **stored** finite
positive exactly representable FP32 unit and finite nonzero row scales.
Round subtraction, unit multiplication and scale multiplication separately
to FP32 to form `w~ = ((q − centre) × unit) × s_row`.

In matrix notation `U = blockdiag(H_in / sqrt(rot_in)) diag(s_in)` and V
is the corresponding output rotation. Blocks divide K and N respectively.
A unit block is identity, with `sign_in=null` iff `rot_in=1`. Validate the
referenced sign vector. Recover **`W = V^T W~ U`**. The independent reference
unrotates in FP64 then casts to FP32. Fusion must preserve signs and
orientation, including the output-side transpose.

**Mixed experts.** Build one checked view per (layer, expert, projection,
rank) with code, shape, shard axis, 64-bit byte extent, scale and sign
references, strides, block count, alignment and padding. Handle fused
gate/up and separate gate, up and down. Validate vector-load bounds and
TP splits at tile and rotation boundaries. Apply
`(moe_ff / tp_world) % 128 == 0` only to kernels or legacy blocks requiring 128-wide splits.
FITQ 1.0 uses its own tile rules. Choose a compatible specialization,
replicate a complete unsplittable tensor with an explicit owner and
re-budget, or reject. Never silently cut a rotation or block.

Stable-group routed rows by projection, codec, shape and expert. Dispatch
one specialized grouped kernel per compatible bucket, restore row order and
reduce in deterministic route order. Avoid uniform expert slabs, per-expert
launches and a hot switch inlining all decoders. Record activation precision
separately. An INT8 activation path needs its own numerical and speed tests.

**Pre-seal repack (`Sm80Chunk128x64`).** Verify all canonical file digests
before transformation. Repack `packed` and `plain8` once into `RankCapsC.W`
using bounded 16–32 MiB staging strips, with no full-tensor duplicate.
Here W denotes u32 words per 16×16 tile. Full chunks use
`[ceil(N/128)][ceil(K/64)][W/4][32 lanes][16 B]`. Store compact N tails
with only active tile rows and mask inactive lanes. Zero-fill missing K
tiles and their activation lanes. Use 64 words per `plain8` tile and centre
128. Maintain 16 B alignment for `cp.async` transfers and fence each stage.
Charge exact padded bytes and verify bitwise inverse repack parity at init,
including both tails and `plain8`. The on-disk format stays canonical.

**Two-sided integer path.** For supported powers of two `rot_in <= 4096`,
apply input signs then the unnormalized Hadamard within each block to get
`y`. Compute one FP32 `xamax` across all K and quantize the row to signed INT8
with `xq = RNE(127 × y / xamax)` (all zeros for a zero row). For packed
codes let `acc = sum(q × xq)` and `xsum = sum(xq)`. Scale each output as
`(acc − centre × xsum) × ((xamax × g) × s_row)`, with
`g = unit / (127 × sqrt(rot_in) × sqrt(rot_out))`. For `plain8` use raw
unsigned bytes and unit 1. Preserve the §5.3 high-precision reference.

For `rot_out > 1`, the CTA owns a 128-row chunk and exchanges scaled
values through shared memory to recover contiguous rotation groups from
strided warp output. Apply the output Hadamard then `out_signs` **before**
SwiGLU, residual addition or BF16 conversion. Reject unsupported geometry
(including `rot_out > 128` for this kernel) before seal.

Share `(xq, xamax, xsum)` only on an exact six-field `SharedRhtGroupSpec`
match across `source_ptr_id`, K, `rot_in`, `sign_in_digest`,
`quant_rounding_policy` and `tp_reduction_domain`. Split on any mismatch.
Never group `hc_down` with `hc_up`. Use a bounded by-value `SegTab` only
for dense siblings with per-segment code and output rotation. Keep kernel
parameters within 4,096 B. Put immutable routed expert descriptors in W/F
and compact task indices in T.

### 5.4 Model-owned math and `sm_80` serving KV layouts

Bind checkpoint role patterns in order and apply explicit TP overrides.
Honor shared-input rotation groups only when widths, signs and activation
routes match. Verify every weight has one disposition. An absent rule for
a required tensor is a load failure. These are plugin contracts.

| Schema | Layer math and placement |
|---|---|
| `qwen4_exp-tf517.json` | 48 layers, 36 GDN and 12 QSA, four gated residual streams. Packed attention, indexer, shared and routed projections. Keep gates, router, injection, norms, conv and final mixer exact. On-card `int8row` embedding, `plain8` head. Honor the conversion's host-table override. TP1 keeps all projections local. Router uses FP32 softmax over 512 experts, top-10 then renormalization. |
| `glm5_next-tf517.json` | 45 layers, 34 KDA (64 heads × 128, conv 4, gate lower bound −5) and 11 NoPE MLA. Four-stream Sinkhorn hyper-connections. Layers 0–2 dense, 3–44 route 288 experts plus one shared. Rank candidates by sigmoid plus `e_score_correction_bias` with configured group constraints. Select top-8, gather unbiased sigmoid weights, normalize per model config and apply scale 2.5. Clamp SwiGLU at 10. Respect Q/K/V conv concatenation, forget-gate aliases and exact KPool gates. Row-shard `.wq_b`, replicate `q_a_proj`, `kv_a_proj_with_mqa`, `eh_proj`, gates and indexer weights projection. MTP is layer 45. Vision has 24 blocks. |
| `deepseek_v41.json` | Sliding and compressed attention, grouped output projections, sqrtsoftplus/noaux_tc routing and clamped SwiGLU. KV sources [2,8,14,20], index sources [2,8,14,20,24,28,32,36]. Row-shard `.wq_b/.wo_a/.w1/.w3` and column-shard `.wo_b/.w2`. Replicate compressor gates/KV, attention `wkv/wq_a`, indexer weights projection and Engram `wkv`. Preserve specified FP32 bias, sinks and mHC parameters. Require explicit native draft binding even when the schema drafting field is null. |

Use lower ID for ties, identical rank reduction order, explicit RN multiply
and add, no global fast math or FTZ. Size top-k merging for all candidates
(e.g. four warps × ten = 40), and group by tiled or multi-pass scans once
`rows × k` exceeds a kernel's capacity. Test the 409/410-row boundary.
A shared grouping kernel cannot substitute one model's scoring function
for another's.

**Qwen `ple_mix`.** At Layer 1, project the 16 gathered rows (width 2,560
after concatenation) into key (4H) and value (H). Per stream, apply signed
square root and sigmoid to `rmsnorm(key) × rmsnorm(hyper)`. Multiply the
value by that gate to get `gv`. Feed `rmsnorm(gv) × norm_conv` to causal
`conv1d` at offsets −9, −6, −3 and 0, then apply
`hyper += gv + silu(acc)`. Advance the nine-entry `ple_hist` on the
committed path only (§5.2). The gather and DMA schedule is in §4.5.

#### 5.4.1 Shared `RHT_INT8` codec and page layout

**Serving policy (v6 §7).** On CMP 170HX (`sm_80`), `RHT_INT8` is the
8-bit KV default for targets and learned drafters. Retain **BF16** as the
exact unquantized KV reference. Exclude software `FP8 E4M3FN` KV from
production builds. This architecture lacks native FP8 operations and would
require emulation inside Flash-Decoding. Defer hardware `FP8 E4M3` KV to
future `Gaudi 2` / `sm_89+` targets. Reject unqualified INT8 variants and
4-bit KV. This policy concerns KV only.

Select the pluggable `KvFormat` through `OpenC.manifest_fd`. Bind
`{kv_format, v_rot_enabled, rht_sign_mask_version, draft_kv_format, draft_window_cap, draft_sink_tokens}`
to `ModelCapsC.layout_id`, the prefix key and `BundleHeader` (§5.2).
Include the offload policy in the serialized layout identity. Reject
incompatible reuse before reading any payload, even for equal strides.
Use the existing caps and bundle extents with zero changes to §3.

**Rotation.** For `d ∈ {128, 256, 512}` let `H_d` be the symmetric Hadamard
matrix normalized by `1/sqrt(d)`. Use a deterministic, versioned Rademacher
mask `s_fixed ∈ {−1,+1}^d` shared by matching query and key transforms.

```text
R_d = H_d @ diag(s_fixed)          R_d^T R_d = I
R_d^T = diag(s_fixed) @ H_d        R_d^-1 = R_d^T
```

Compile the mask into registers. Apply one XOR sign-bit flip per component
before the forward butterfly and after the inverse butterfly. Use a
register-only warp-shuffle butterfly with **0 B SMEM**. The `log2(d)`
stages total 7, 8 and 9 for widths 128, 256 and 512 respectively.
A plain Hadamard concentrates a constant BOS or
attention-sink vector into coordinate zero, with crest `amax/RMS = sqrt(d)`.
The fixed signs spread that energy. Expect crest ≈3.2–3.4 on the constant
and outlier fixtures. Verify the actual mask against §7.1.

**Quantization.** For each rotated vector `y = R_d x` independently, use
symmetric INT8 with round-to-nearest-even (RNE) and one FP32 scale.

```text
amax  = max_i abs(y[i])
scale = (amax > 0) ? (amax / 127.0f) : 1.0f
q[i]  = clip(RNE(y[i] / scale), -127, 127)
y_hat[i] = scale * float(q[i])
```

For `amax == 0` store all-zero codes and `scale = 1.0f`. Reject nonfinite
inputs and unrepresentable scales. Never rescale earlier tokens on append.

**Coalesced planes.** For each vector stream in a 64-token page, place
the **16-B aligned** `int8[64][d]` data plane first, followed by a separate
`float[64]` scale plane (256 B). Load contiguous rows with `LDG.128` and fetch
the scale once per token. Never interleave codes and scales in 260 B or
516 B records. Decode with native INT8-to-float `cvt` or `__dp4a` on
qualified integer paths. Preserve planes together through append, sparse
gather, attention, COW, verification, rollback and serialization. Include
pooled keys and partial compressor state (`compress_ape`, `compress_gate`
where present). Declare index dtype, pooling ratio and source sharing
in the layout.

#### 5.4.2 Qwen QSA · `QSA_RHT_INT8_256`

Use the same format for the 12 target QSA layers and the optional
one-layer ExternalMTP. Each has two KV heads of width 256.

1. Apply **QK-Norm → interleaved M-RoPE(pos) → `R_256`** to Q and K
   (`partial_rotary_factor = 0.25`). The two rotations do not commute.
   Append `k_hat = quant_i8(R_256 k_rope)` with its scale. Compute
   `q_rot = R_256 q_rope` once per query before Flash-Decoding. Orthogonality
   preserves the pre-quantization dot product. Score scaled keys directly
   in rotated space with no per-token inverse.
2. Default to **`v_rot=true`** (`v_rot_enabled` selects
   `QSA_RHT_INT8_256_KV`). Append
   `v_hat = quant_i8(R_256 v)`. Accumulate
   `o_rot += w_j * (scale_v[j] * v_hat[j])` with softmax weights `w_j`.
   Apply **`o = R_256^T o_rot` once before the QSA sigmoid output gate
   and `o_proj`**. Stage 1 may first enable `QSA_RHT_INT8_256_K` (K-only)
   with unrotated INT8 V and no output inverse. The variants have identical
   page geometry and distinct layout IDs.
3. Keep pooled index keys FP32 by default (128 elements per four tokens).
   Store unfinished raw keys in S. The per-layer payload for two heads,
   independent K and V scales and the pooled index is
   `2 × 2 × (256 + 4) + 128 × 4/4 = 1,168 B/layer/tok`, at most 1,184 B
   after alignment (§4.2).

#### 5.4.3 GLM MLA · `MLA_RHT_INT8_512`

All 11 MLA layers use `kv_lora_rank = 512`, `mla_use_nope = true` and
`qk_rope_head_dim = 0`. Rotate the shared K/V latent once on append,
`c_rot = R_512 c_kv`. Store a single INT8 vector and FP32 scale for both
roles, **516 B payload, 520 B/layer/tok aligned** before KPool. Apply
alignment to the page budget while keeping codes and scales separate. Keep
128-wide KPool index keys BF16 by default (64 B/layer/token at pooling
ratio four). Permit `R_128 + INT8` for KPool only after an independent
Phase C test shows top-2048 recall ≥99.9%.

**CP2-KV.** The normalized `lse` merge weights in §5.6 are scalars per head, so
`R_512^T (α₀ O_rot0 + α₁ O_rot1) = α₀ R_512^T O_rot0 + α₁ R_512^T O_rot1`.
Exchange and merge rotated 512-wide partials directly in step 3 of the
default Pre-W_uv path. Preserve the empty-partition rule. Choose one path
for the query and output.

- **Option B (default).** Rotate the absorbed query with
  `q_rot = R_512 q_abs`. Apply `R_512^T` once to the merged output in
  step 4 before the local `W_uv`.
  This works with all FITQ weights, including `plain8`, without changing
  packed tensors.
- **Option A (optional).** Only for unpacked per-head BF16/FP16 matrices,
  fold `W~_uk = W_uk @ R_512^T` and `W~_uv = W_uv @ R_512^T` into
  `kv_b_proj` at load time before seal. The projections then absorb both
  transforms. Skip runtime query and output butterflies. The append
  rotation remains mandatory. The §5.6 linearity gate still applies to
  Post-W_uv.

**Future split MLA.** Reserve `MLA_RHT_INT8_SPLIT{448, 64}` for DeepSeek.
Compress only the 448-wide NoPE prefix (pad to 512 for the supported
butterfly). Keep the 64-wide position-encoded RoPE tail BF16. The schema's
`4 × (512 + 128) = 2,560` checks source count and width only. Fingerprint
both dimensions, padding, pooling and source sharing. Charge all stored
planes and actual index keys per page, with unfinished compression state
and fixed windows in S. Validate the plugin independently before enablement.

#### 5.4.4 Block drafters · `DRAFT_RHT_INT8_128_KV`

Give each resident DSpark-style block drafter slot a bounded ring in
`separate_draft_KV`, independent of target pages and Radix sharing (§4.1).
Apply **absolute `RoPE(pos)` before `R_128`** to Q and K, even after wrap.
The ring index is only a storage address. Rotate V with `R_128` and
quantize K and V independently. Accumulate in rotated space, then apply
`R_128^T` once before drafter `o_proj`. ExternalMTP and NativeMTP retain
their respective target codecs (§1.4).

**Sliding window.** Read `W_draft = draft_window_cap` and
`S_sink = draft_sink_tokens` from `OpenC.manifest_fd`. Let
`W_ring = W_draft - S_sink`. Pin the first `S_sink` tokens and keep
the latest `W_ring` non-sink tokens in order. Sink slots consume part
of the window and add 0 B to its allocation.

- Qwen DSpark was trained with `full_attention`. Cap it explicitly at
  `W_draft = 2048..4096` with `draft_sink_tokens = 0 | 4 | 16`.
  Default to **4096** and **`S_sink = 16`** to retain attention sinks
  when the context exceeds the window.
- GLM DSpark uses its native `sliding_attention` window with
  `draft_sink_tokens = 0`.

**Non-destructive rollback.** Reserve `K_max = 16` extra positions,
so **`W_phys = W_draft + 16`**. Per layer, KV head and K/V stream allocate
separate 16-B aligned, coalesced `int8[W_phys][128]` and
`float[W_phys]` planes. Keep a private write cursor for tentative
`1+K` rows (K up to 7 for Qwen or 8 for GLM). Use the slack even at wrap
to protect every committed entry, including the oldest. Slack never
extends the visible attention window.
After target sampling, `update` publishes only the surviving path and
evicts only the positions displaced by committed inputs. Rewind rejected
writes in **O(1)** with 0-diff surviving ring contents and cursors (§5.2).

**Qwen capacity.** Five GQA layers with eight KV heads cost
`5 × 2 × 8 × (128 + 4) = 10,560 B/tok` (**10.3125 KiB/tok**) versus
20.0 KiB/tok for BF16. At 16 × 32K, unbounded INT8 alone would take
5.156 GiB, exceeding the 4 GiB cap. The v6 window estimates below exclude
rollback slack. The last column adds `16 × 10,560 = 168,960 B` (≈0.16 MiB)
per slot. Include any further alignment in admission.

| `W_draft` | Window MiB/slot | Window GiB at 16 slots | Window GiB at 32 slots | With slack GiB at 16 / 32 slots |
|---:|---:|---:|---:|---:|
| 2048 | 20.625 | 0.322 | 0.645 | 0.325 / 0.650 |
| 4096 | 41.250 | 0.645 | 1.289 | 0.647 / 1.294 |

**Offload.** Set `draft_kv_offload = false | true` via `OpenC.manifest_fd`.
The default `false` omits the ring from bundles, saving roughly
20–41 MiB/slot of SHM and PCIe traffic on PM preemption. Re-warm from the
committed prefix before resuming proposals without advancing target state.
With `true`, serialize the exact committed `S_sink + W_ring` window and
its metadata (§5.2) in `bundle_state_bytes[r]`. Exclude rollback slack
and speculative rows. Both modes preserve the target cut and sampling
continuation.

### 5.5 `sm_80` execution plans

**Execution mode.** `Strict` is eager only. Require IEEE round-to-nearest-even
with separate FP32 operations, no contraction or FTZ, deterministic reduction
order and sequential causal verification. Require 0-diff against the matched
CPU path and separately measure error against the high-precision reference
(§7.1). `Fast` admits individually qualified specializations under a distinct
fingerprint (§5.2). Match decision-critical router math, precision and tie
order between ordinary decode and verification. Keep the exact FP32 shared
expert gate separate.

**Integer MMA selection.** Let R count input rows. `U8xS8` (`m16n8k32`) is
the default for all packed codes and `plain8`, and mandatory in `Strict`.
Only `Fast` may select `U4v` (`m16n8k64`) at **`R <= 4`** for qualified
`t3p5` and `t4` kernels. Split the biased signed activation
`xq ^ 0x80` into nibbles and subtract `128 × W_row_sum` once at the
epilogue or Split-K join. Store row sums in W only for eligible tensors.
Require bitwise INT32 accumulator parity with the `U8xS8` CPU mirror.
Use the baseline outside the gate, including R=8 and unqualified t5/t6.

**Shared memory and occupancy.** At `hdlab_arena_init` request
`cudaFuncAttributePreferredSharedMemoryCarveout = 75` (`carveout=75`,
132 KiB SMEM and 60 KiB L1) for every compiled kernel. Opt in with
`cudaFuncAttributeMaxDynamicSharedMemorySize` above 48 KiB. For W u32
words per weight tile, use the bank-free stride
`W + ((W % 8 == 0) ? 4 : 0)`. Leave t2p5 and t3p5 at 20 and 28 words.
Use 36 words for activation staging and `h[64][132]` for the FP32 prefill
gate buffer. Verify emitted accesses and occupancy, allowing 1 KiB per CTA
for the driver.

| Kernel class | Threads/CTA | Target CTAs/SM | Max registers/thread | Max application SMEM/CTA |
|---|---:|---:|---:|---:|
| Lean cooperative decode, R=1, eager `Fast` only | 128 | 6 | 80 | 21 KiB |
| Fused multi-row R=2–8 and grouped MoE R=9–64 | 128 | 4 | 128 | 32 KiB |
| Heavy prefill, `N_TILE=64` | 256 | 2 | 128 | 65 KiB |

**Dispatch and state.** Ordinary GDN decode reads, updates and writes the
register-tiled state in one pass. Use §5.2 for verification. For R=1–8,
`FusedQsaBlockMega` covers all 12 QSA layers of the 48-layer Qwen model.
Run `QSA_in` via `SegTab`, the indexer and `QSA_RHT_INT8_256`
Flash-Decoding (§5.4.2), then the output gate, `o_proj` and HC. Keep
tentative KV and indexer writes private through sampling.

Dense prefill uses `N_TILE=64` from R=65. Dispatch routed work by actual
per-expert row count `m_exp`, even in prefill. Bucket 1, 2–4, 5–8, 9–16,
17–23 and ≥24 separately. Reserve heavy N64 tiles for ≥24. Emit BF16 or FP32.

1. Sort `gu_tasks` by gate/up code and expert. If CTAs split the intermediate
   width, finish the entire row before `rht_hq` computes its common scale,
   quantized values and sum. Sort `dn_tasks` independently by down code
   and expert.
2. Write down-projection results to `dbuf[row, k_slot, H]`. Combine in fixed
   route order without floating-point atomics. Keep Split-K partials and counters
   in T. Use device-scope release/acquire and a CTA barrier after reading
   partials before releasing a reset counter. Require **0 file-scope
   `__device__` globals in `.bss`**.
3. In Phase C, test a bounded persisting L2 `accessPolicyWindow` over
   contiguous `xq`, `hq`, `dbuf` and router scratch in T, with optional
   `L2::cache_hint` for streaming weights. Query device limits and fall back
   when unavailable. Only non-cooperative pure decode stages may enter
   the §7.2 graph buckets.

### 5.6 GLM-5.3-Flash 11-Layer MLA Distributed KV (`CP2-KV`) Addendum

**Stage 2 scope.** Under `beyond_opt/BEYOND_ORIGINAL_OPT_SPEC.md` v6 §6,
split KV and KPool pages across the two GPUs only for MLA layers 3, 7, …, 43.
Keep §4.3 TP+EP placement for all 34 KDA layers, dense MLPs 0–2, 42 shared
experts and 288 routed experts per routed layer (3–44, EP2, 144/GPU),
embeddings, `lm_head`, RMSNorm and four-stream Sinkhorn mHC. Exclude Vision
and MTP from these estimates. A future layer 45 NativeMTP uses the same
split (+0.019 GiB/card for replication).

**Partial replication.** With hidden width 4096, Q/KV ranks 1536/512 and
64 heads (NoPE 256, RoPE 0, V 256), each rank scores all heads on local KV.
Beyond existing TP2 replicas, copy only `q_b_proj` (+0.129 GiB),
`W_uk` (key half of `kv_b_proj`, +0.043 GiB) and `indexer.wq_b` (+0.032 GiB,
overriding §5.4). This adds **0.204 GiB/card** at 8 bits, about **0.22 GiB/card**
with scales. Keep `o_proj` and, by default, `W_uv` (value half) TP2-sharded
at 32 heads/rank. Summing two full `o_proj` outputs would yield `2×Y`.

Default **Pre-W_uv** exchanges 512-wide latents before applying `W_uv`.
Phase C may test **Post-W_uv** in `Fast` by replicating `W_uv` (+0.043 GiB,
about **0.27 GiB/card** total) and projecting each partial before exchange.
This halves the vector payload. Require an exactly linear per-head BF16/FP32
matmul so `W_uv(α₀O₀ + α₁O₁) = α₀W_uv(O₀) + α₁W_uv(O₁)`. Dynamic activation
quantization requires Pre-W_uv.

**Estimated effective `RHT_INT8` pool.** Per layer and token,
`MLA_RHT_INT8_512` costs 520 B plus 64 B for BF16 KPool by default.
The 36–64 B KPool planning range gives about 6.0–6.4 KiB across 11 layers,
subject to the §5.4.3 recall gate for compression. Re-query §4.1 before
admission. At balanced decode each
rank evaluates `64 × (L/2) = 32 × L` head-token pairs with half the KV latent
bytes read from HBM.

| Concurrency | TP2 replicated KV | CP2 with full MLA replication (+0.66 GiB/card) | CP2-KV with partial replication | Gain over TP2 |
|---|---:|---:|---:|---:|
| c=32 | ~570K | ~940K | **~1.05M–1.08M tokens** | +84–89% |
| c=16 | ~740K | ~1.28M | **~1.40M–1.43M tokens** | +89–93% |

**Three mandatory Stage 1 interfaces.** Keep §3 and `include/hdlab_backend_abi.h`
byte-identical. Use `OpenC.manifest_fd` for both settings. Keep model
identifiers (`glm`, `mla`, `kpool`) out of Tier 2 and `hdlab-core`.

1. **Page ownership.** Bind `cp_kv_degree ∈ {1, 2, 4}` into
   `ModelCapsC.layout_id` and `feature_bits`. For `mask = cp_kv_degree - 1`,
   `page_owner_rank = global_page_id & mask`. CP2 uses bit 0 and
   `local_page = global_page_id >> 1`. In `hdlab-core` maintain one parity
   free-list per owner. Choose a Radix root by `seq_id & mask` and each
   `child_owner = (parent_page.id + 1) & mask` to keep `|p_0 - p_1| <= 1`
   on every CP2 prefix path. Require `(dst.id & mask) == (src.id & mask)`
   for rank-local `CopyBlockOp` COW. For §3.1 SHM extents report
   `bundle_page_bytes[r] = align_up(full_page_bytes / cp_kv_degree, A)`
   and add one full page of parity slack to `bundle_state_bytes[r]` per
   split rank. Save `root_parity` in `OffloadC` bundle metadata so `RestoreC`
   preserves ownership with zero P2P. CP2 roughly halves SHM page storage.
2. **Mode isolation.** Salt `attn_kv_shard_mode = TP_SHARDED | CP_KV_SPLIT`
   into `ModelCapsC.layout_id`, the prefix key and `BundleHeader`. Reject
   cross-mode prefix and bundle reuse. Only Tier 4 maps these modes to
   `mla_shard_mode = TP2 | CP2_REPLICATED`. Establish TP2 golden parity
   in Stage 1, then enable CP2-KV by manifest in Stage 2 without kernel or
   ABI changes. Stage 1 Qwen TP1 stays local.
3. **Attention and exchange.** All sparse, MLA and QSA kernels return
   `O_partial` and accept `float* __restrict__ lse_out` (FP32 `[R, H_local]`,
   `nullptr` allowed when unsplit). For `|S_r| == 0` emit `O_partial = 0`
   and `lse = -INFINITY`. Provide internal P2P SendRecv primitives
   `hdlab_comm_exchange_topk_pairs` and `hdlab_comm_exchange_head_partials_lse`
   in `cuda/comm/` under the §2 ordering and workspace contract.

**Four-stage execution per MLA layer.**

1. **Write once.** Only `r == (page_id & 1)` writes the `R_512`-rotated
   INT8 latent and FP32 scale and updates the four-token KPool compressor
   (APE and gate). Each 64-token page holds 16 whole blocks. Keep
   speculative `1+K` writes private until post-sampler commit.
2. **Select global top-2048.** For sequence length `L <= 2048` attend densely
   with 0 B of selection traffic. Otherwise the 32 × 128 indexer scores local
   blocks `B_r`. Pin the incomplete tail on its owner and in the global result
   (`index_kpool_always_select_tail = true`). Exchange each rank's top
   `min(512, |B_r|)` pairs of `(float score, uint32_t global_block_id)`.
   Use `(score DESC, global_block_id ASC)` locally and in the merge so both
   ranks select the same 512 blocks, then retain local survivors `S_r`.
   At 8 B/pair send at most 4 KiB/token or 128 KiB per direction at c=32.
3. **Exchange and merge.** Each rank computes all 64 heads over `S_r` with
   the §5.4.3 rotated queries, yielding `O_rot_r[R, 64, 512]` and FP32
   `lse_r[R, 64]`. Pre-W_uv exchanges rotated partials directly. For
   Post-W_uv project each partial to width 256 first, using the inverse
   then `W_uv` (B) or the folded `W~_uv` (A). Rank 0 sends heads 32–63 to
   rank 1 and receives heads 0–31, including their FP32 LSEs. For each owned
   head, merge in fixed rank order. If both LSEs are `-INFINITY`, emit zero
   without evaluating the subtraction. Otherwise use the guarded weights below.

   ```text
   m   = max(lse_0, lse_1)
   w_k = isfinite(lse_k) ? exp(lse_k - m) : 0
   O   = (w_0 * O_0 + w_1 * O_1) / max(w_0 + w_1, eps)
   ```

   Per direction send `32 × (D × element_bytes + 4)` B/token including LSE.

   | Exchange | D | BF16 per token / c=32 | FP32 per token / c=32 |
   |---|---:|---:|---:|
   | Pre-W_uv | 512 | 32.125 KiB / 1,028 KiB | 64.125 KiB / 2,052 KiB |
   | Post-W_uv | 256 | 16.125 KiB / 516 KiB | 32.125 KiB / 1,028 KiB |

4. **Project once.** In Pre-W_uv apply `R_512^T` once per merged head
   before the local `W_uv` (B), or apply the folded `W~_uv` directly (A).
   Post-W_uv completed this in step 3. Project heads 0–31 through
   `o_proj[:, 0..8191]` on rank 0 and 32–63 through `o_proj[:, 8192..16383]`
   on rank 1. Finish with the existing single `[R, 4096]` `AllReduce(SUM)`.

**Stage 2 acceptance.**

- Compare CP2-KV against TP+EP with identical weights and KV format over
  `L = 128..32768` in deterministic `Strict` order. Require `KL < 1e-4`,
  top-1 agreement ≥99.9% and ≥900K usable `RHT_INT8` tokens at c=32
  (target ≥1.0M). Run the separate BF16 KV comparison in §7.1 as well.
- Test either or both partitions empty (zero partial, `-INFINITY` LSE,
  zero NaNs), cross-rank ties (`bit_diff = 0`), tail pinning for
  `L % 4 ∈ {1, 2, 3}` and the 2048 → 2049 transition.
- Check branching Radix balance, same-owner COW, 0-diff offload/restore
  and `layout_id` rejection between `TP2` and `CP2_REPLICATED`.
- On dual-GPU PCIe compare Pre-W_uv vs Post-W_uv and BF16 vs FP32 partials.
  Promote Post-W_uv or BF16 only if both accuracy and end-to-end ITL p99 improve.

## 6. Repository layout and Phase B Astra worktrees

### 6.1 Source layout and build

Use the C ABI as the only Rust/native boundary. Tier 4 composes Tier 2
operations with Tier 3 specializations. Model-specific epilogues instantiate
in the enabled plugin translation unit. Tier 2 imports descriptor contracts
only. No new scheduler, runtime model switch or fork of the allocator per
model.

```text
features.toml                  single build feature manifest
Cargo.toml                     four-crate workspace, matching feature set
crates/
  hdlab-sys/                   generated C ABI, safe wrapper, mock adapter
  hdlab-core/                  manifest, planner, scheduler, bundles, commit
  hdlab-worker/                TP group process and SHM endpoints
  hdlab-serve/                 gateway, supervision, OpenAI and admin
CMakeLists.txt                 sm_80, C++20, explicit enabled source lists
include/
  hdlab_backend_abi.h          public v1 source of truth
  hdlab/                       internal descriptors and plugin contracts
cuda/
  abi/                         C shims and group driver
  core/                        arena, streams, pages, sampling, verify,
                               rollback, generic Tap and injection hooks
  dma/  table_store/  comm/    per-device I/O, host rows and collectives
  quant/
    fitq10/                    loader, roles-to-views, tile/row decoders
    common/                    Linear, MoE, epilogues and shared KV primitives
    fp8/                       non-KV codecs only on sm_80
    gguf/                      shared IQ4_NL, Q4_K, Q8_0 and optional loader
    bf16/ mx/                  independent optional codec targets
  models/
    registry.cpp               compile-time plugin registry
    qwen38_fn/                 model, GDN, QSA, PLE IDs and router
    glm53_flash/               future, excluded
    deepseek_v41_flash/        future, excluded, routed DSpark MoE and CED
  capabilities/
    vision/                    FITQ encoder and projector adapter
    drafter/                   CPU proposals, MTP/VXD and shared block drafter
configs/                       deployment limits and validated profiles
tests/  tools/  ci/            conformance, references, experiments and guards
```

The first CMake preset uses `CMAKE_CUDA_ARCHITECTURES=80-real`,
`HDLAB_ENABLE_QUANT_FITQ10=ON` and §1.4 model flags. Build the Qwen
Vision and Drafter adapters with their Tier 3 codecs. Disable standalone
alternative trunk loaders including GGUF. Derive Cargo features, CMake
flags, enabled translation units, registration entries and explicit template
instantiations from root `features.toml`. Fail on mismatched generated
outputs or overrides. Never glob disabled sources. The host
gateway does not link CUDA. The release worker must pass the off-path tests
with both capability adapters compiled in.

### 6.2 KV codecs and internal plugin contracts

Use `RHT_INT8` by default on `sm_80`. Build the shared Tier 3 primitives
for widths 128, 256 and 512 as required by enabled adapters, alongside
the exact BF16 KV path. Tier 4 binds the §5.4 formats and operation order.
Tier 2 consumes descriptors for planes, extents and ownership. Validate
manifest choices before seal. Exclude all software E4M3FN KV encoders
and decoders from `sm_80` production builds, including draft and
verification paths.

Keep `DrafterAdapterIface` in `include/hdlab/capability_iface.hpp` generic.
Tier 4 implements `init` / `tap_hidden` / `propose` / `update` in
`cuda/capabilities/drafter/` with the §1.4 descriptor, optional shared
head and post-verify semantics.
Use the existing variable-length `TapC.layer_ids` and DFlash2 strategy bit.
Likewise, expose §2 EP2 Dispatch/Combine through `include/hdlab/comm_iface.hpp`
and table deadlines through `include/hdlab/table_store_iface.hpp`. These
internal contracts add no public fields, symbols or per-layer FFI calls.

### Read-only external reference corpus (zero wholesale porting, zero Zig runtime)

Four `ashhart/TensorFold` read-only artifacts cached under
`/dev/shm/hdlab-sportscar-ram/refs/tensorfold/` serve as strict architectural/math
references without porting the Zig host runtime:

| TensorFold reference (read-only) | Consumer worktree / tier | Purpose & mandatory local gate |
|---|---|---|
| `kernels/zig/kernels/cuda/{fitq_codes.cuh,fitq_common.cuh,common/fitq_mma.cuh}` | `w7` (Tier 3 Quant) | Official FITQ 1.0 `16x16` tile / 256-ring `sm_80` PTX fused decode + integer MMA (`u8×s8 m16n8k32`, `u4×u4 m16n8k64`) reference; must pass our `ptxas 0 B` spill gate and C++20 reference parity. |
| `recipes/flash-next-cuda.md` | `w6` (Tier 2 Comm) | `>=64`-row prefill `Reduce-Scatter -> local reduce -> AllGather` (illustrative `5.81 -> 3.43 MiB/tok`, 41% cut on Qwen NVFP4 over RoCE) as a selectable `TP2` pattern (re-derived for GLM PCIe) (no pre-fixed `TP2` default). |
| `glm_oracle/glm_index_emulate/` + `receipts/glm53-cuda-f3bed06e/` | 2nd-stage GLM (`w8` / Tier 4) | Numerical oracle for GLM-5.3-Flash sparse indexer and KDA/MLA boundary validation. |
| `tools/{cuda_round_attribution.py,cuda_prefill_ledger.py,cuda_unit_sass.py}` | `w1` (CI) / `w3` (P0) | Reference patterns for round attribution, cold-prefill A/B stage ledgers (`tensorfold.cuda-prefill-stage.v1`) and automated SASS inspection. |

### Exclusive worktree ownership

Use branches `work/<worktree>` from the same reviewed interface revision.
Each row owns only the listed paths, including local test and build
fragments. These are assignments for Phase B. Shared contract
changes go to their owner and trigger a coordinated rebuild and rebase.

| Astra worktree | Sole writable paths | Deliverable |
|---|---|---|
| `w0-engine-spec-v1` | `docs/ENGINE_SPEC_V1.md` | Architecture and contract decisions. |
| `w1-plan-v2` | `docs/integration/`, `docs/SPORTSCAR_ENGINE_PLAN.md`, `.github/CODEOWNERS`, `.github/workflows/`, `ci/`, `features.toml`, `rust-toolchain.toml`, direct files in `tests/` including `tests/tolerances.toml`, `tests/golden/` | Release plan, CI gates, single feature manifest, test entry points, independent evidence review and locked thresholds. |
| `w2-abi-rust` | `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml`, `include/hdlab_backend_abi.h`, `crates/`, `cuda/abi/`, `configs/`, `tests/abi/`, `tests/serving/` | C ABI, shims, mock, logical planner, Rust control, host image decode and preprocessing, serving and commit. |
| `w4-cuda-core-build` | `CMakeLists.txt`, `CMakePresets.json`, `cmake/` including native toolchain files, `cuda/CMakeLists.txt`, `include/hdlab/`, `cuda/core/`, `tests/core/` | Shared descriptors, native build, physical layout, common execution, verification and optional hooks. |
| `w5-cuda-dma-ple` | `cuda/dma/`, `cuda/table_store/`, `tests/dma/`, `tests/table_store/` | Async transfers, direct I/O, residency and completion fences. |
| `w6-cuda-comm` | `cuda/comm/`, `tests/comm/` | Topology probe, TP1/2/4 transports and device sequences. |
| `w7-cuda-quant-fp8` | `cuda/quant/`, `tests/quant/` | FITQ 1.0 loader, typed views, all quant/dequant codecs including shared `RHT_INT8` and BF16 KV, GGUF/VXD decoders and fused Linear/MoE. |
| `w9-qwen-plugins` | Direct files in `cuda/models/` including `registry.cpp`, `cuda/models/qwen38_fn/`, `cuda/capabilities/`, `tests/models/`, `tests/capabilities/` | Plugin registry, Qwen role mapping, QSA/GDN, router, PLE IDs, Vision recipe and encoder, Suffix, ExternalMTP binding and Tap client. |
| `w8-model-math-ref` | `tests/reference/`, `tests/vectors_src/` | Independent CPU model and codec math and fixture generators. |
| `w3-p0-tools` | `tools/`, `tests/integration/`, `tests/pressure/` | Independent P0-A through P0-H harnesses, failure injection, conformance and C1 reporting. |

The ABI and core owners publish the headers and build interfaces first.
Run the §3 mock with the independent probes. Implementation worktrees then
develop against those fixtures concurrently. Integrate arena and I/O,
communication, quantization, model and serving in dependency order. Only
the scheduler commits sessions, the logical allocator changes lease
generations, the backend writes physical memory, the bundle writer publishes
records, the gateway advances namespace epochs and the group coordinator
assigns collective ranges. Other components emit requests or completions.

### Mandatory merge and release checks

Map gate paths (`ci/`, `.github/workflows/`, CODEOWNERS itself), feature
manifest, toolchain files and test controls to independent review in
CODEOWNERS and enforce it with branch protection. Require a non-author
w1 or Opus approval, with Opus reviewing w1 changes. Dismiss approvals on
new commits. w4 cannot approve its own gates or change the required checks.

**Tier 2 lint.** For every build preset, `ci/check_tier2_isolation.py`
covers `include/hdlab/` and all units in `cuda/{core,comm,dma,table_store}/`.
Collect compiler dependency files, resolve real paths including generated
headers and fail on any direct or transitive include under `cuda/models/`
or `cuda/capabilities/`. Scan sources, preprocessed
tokens, demangled host/device symbols (`nm -C`, `cuobjdump`) and object
string literals (`strings -a -n 3`) for case-insensitive model names, aliases,
feature macros and registry symbols from the protected manifest and denylist.

Match compound identifiers before splitting on underscores and case changes.
Ban Qwen, GLM, versioned forms such as `qwen38`, `deepseek*` (including
`deepseek_dspark`), `dspark_moe`, `dspark_routed` and `ced` in Tier 2.
Do not blanket-ban bare `dspark`. A shared DSpark-style five-layer parallel
block drafter is permitted in `cuda/capabilities/drafter/` and remains
subject to the include boundary. Test that distinction with positive and
negative fixtures, injected indirect includes, symbols and literals. Reject
missing coverage. Review shape-based dispatch for concealed family selection.

For §5.5 also check `ptxas` stack frames and device symbols for hidden
scratch, enforce 0 B device `.bss`, and verify class-specific registers,
SMEM, occupancy and the 75% carveout request against the final inventory.

| Guard | Fail closed on |
|---|---|
| Device inventory and `ptxas` | Pin compiler and release flags. Capture separate verbose logs per compile and device-link job. Require **0 B spill stores and 0 B spill loads per enabled entry**. Missing, ambiguous or duplicate evidence fails. Match an independently required specialization list to the final `cuobjdump --dump-resource-usage` inventory, SM target and exercised dispatch paths. Fail above reviewed register ceilings or below occupancy floors. Check host-only units by symbols separately. |
| Post-seal `LD_PRELOAD` | Intercept runtime and driver device, managed, async, pool, virtual memory and pinned allocation/registration APIs including `cudaMalloc`, `cudaMallocAsync`, `cuMemAlloc_v2` and `cudaHostAlloc`. Abort on any post-seal attempt. Trace driver calls and memory deltas independently to catch indirect or static bypasses. Forbid hot-path heap growth, lazy events, handles, graph creation or workspace resize. Require 0 B across all enabled shapes, transfers, errors and toggles. Inject forbidden calls to prove interception. |
| ABI and build | Compile the header as C11 and C++20, generate Rust bindings, compare sizes, alignments, every offset, constants, calling signatures and exported names. Rebuild all dependent units after header changes. Fail disabled plugin symbols, non-`sm_80` code or model-dependent Tier 2 includes, conditions or registration. |
| Serving | Diff the route table against §1.1. Exercise every route including authenticated KV controls. Assert zero Anthropic routes and 404 on `/v1/messages`. |
| Integrity | Required checks run on the release binary digest. Protect workflow, feature manifest, symbol list, fixtures, tolerances and compiler options by CODEOWNERS and branch protection. No spill exceptions, new ignores, missing tests, lowered thresholds or self-approved golden changes. Require independent ABI and numerical review. |

Record native dependencies, binary/cubin size, kernel count, changed
translation units, build time, non-weight VRAM and cold-start TTFT with
each candidate. Never trade away correctness or occupancy to satisfy a
single counter.

## 7. Measurable pass/fail gates

These are prospective acceptance tests. Lock the artifact hashes, trusted
independent reference and tool versions, expected outputs, tolerance file,
prompt set, model options, seeds, hardware placement, load traces and
measurement windows before testing. A missing control, artifact, threshold
or required run fails the applicable gate. Keep synthetic, mock, interim
VX-P6 and real FITQ results separate. No CPU-only test certifies CUDA behavior.

### 7.1 Phase B · Engine completion, eager

All applicable rows must pass on the Qwen release build. Use the same ABI
suite against the adversarial mock and real backend. Test shared TP
mechanisms in isolated transport fixtures. Run future model-specific rows
before enabling those targets, outside the milestone-one binary.

**P0-0 asset prerequisites.** The recorded container `optimistic_grothendieck`
runs `qwen38-fn-uncensored-4.50bpw` with `--vision omit --mtp omit`.
Require the following inventory before Phase B sign-off. The last two
conversion jobs are required new builds, with names assigned here. The
references contain no completed sidecar runs. Use the same pinned
`fitq-fast:cu130-fla` image and converter revision as
`run-qwen38-uncensored-450bpw-3gpu.sh`, the same
`Qwen3.8-Flash-Next-Uncensored-BF16` source and `qwen4_exp-tf517.json`.
Record actual image and source digests, job logs, output hashes and byte
inventories. Give each job separate scratch and output paths.

| Job / container | Required output and binding |
|---|---|
| `qwen38-fn-uncensored-4.50bpw` / `optimistic_grothendieck` | Completed, verified text FITQ 1.0 including PLE, tokenizer, chat template, config and trusted target `weights_sha256`. |
| `qwen38-fn-vision` / `hdlab-qwen38-vision` | Export and verify `vision-bf16.fitq` from `model.visual.*` including projector, processor config and placeholder mapping. Produce `vision-int8.fitq` with scales for P3. Bind both to the target and supply independent image, embedding and position fixtures. |
| `qwen38-fn-mtp` / `hdlab-qwen38-mtp` | Convert and verify `mtp.fitq` from `mtp.*` including `mtp.fc_embedding.weight`, hidden projection, one full attention layer, indexer, experts, norms and signs. Bind to the completed target digest, tokenizer, vocabulary, hidden width and head/embedding sharing policy. |

Require complete capability containers with §5.3 integrity. A rehearsal
layer subset cannot satisfy these jobs. Separately inventory the bundled
`mtp.vxd` (fingerprint `0b3d4d3268c340a4`, token tag `70fc704111d8aec3`),
its independently verified target mapping and the five-layer Tap fixture.
Fail closed on missing or incompatible assets.

**P0-D staging measurement.** Time the warmed TP1 mock from Rust wrapper
entry through argument validation, synchronous packing into `h_in` and
mock return, excluding GPU copies and compute. Require p99 ≤20 µs
separately for a 32-slot reset/bind control (zero rows, no payloads)
and a text decode with 32 slots, 32 active and bucket rows, one token and
two PLE tail IDs per slot, resident penalty counts and one new page per
slot. Use greedy sampling with no masks, stop lists, top logprobs, COW,
draft or images. Run decode at both t=64 and t=32,768. The ABI input is
`256 + 32 × (264 + 72 + 4 + 2×4 + 24) = 12,160 B` at either length.
The longer fixture keeps 32 × 512 mappings resident. Require equal staged
byte counts at both lengths. Report real H2D, prefill, restore, Vision,
grammar and verify timings separately.

| Gate | Experiment and exact pass condition |
|---|---|
| P0-0 / P0-A · Artifact | Actual complete FITQ Qwen file and enabled assets present. Verify §5 integrity, required roles, exact tensor, table and rank inventories. Exercise six storage kinds, all seven codes, mixed gate/up/down, rotations and row tails. Zero wrong offsets, integer codes, sign bits or decoder fixture mismatches. Reject every malformed required record, wrong target and corrupted part. |
| Build / P0-B · Capacity | All §6 guards pass. Ship only the requested targets. Exactly 0 graph instances, 0 B spills, 0 B post-seal allocations. `max(init_peak,serve_peak) + G <= usable` per rank, with peaks excluding G. Verify context creation, binding, peak prefill, decode, PM preemption, COW, draft verification, Vision and largest concurrent restore. Every infeasible profile rejected or replanned before seal. |
| P0-C · Math | Compare independent CPU codec outputs, de-rotation, FP32 KV scales, signed INT8 codes, gathered values, GDN, QSA, PLE and router. Zero nonfinite results, wrong discrete IDs and out-of-tolerance tensors versus matched-path fixtures. Cover ties, all-zero groups, subnormals, saturation, malformed masks, large routed batches and second-step reads. Run independent KDA, MLA, KPool and native draft vectors for their respective plugins before enablement. |
| P0-D · ABI | Identical C11, C++20 and Rust layout and signatures. Reject nonzero reserved fields, all stale, truncated, misaligned, overflowing, undersized and mismatched plans and incorrect bundle extents before writes. Overwrite caller inputs immediately after return. Zero dangling accesses, padding writes, stale completions and leaked leases. Pass both staging shapes above. |
| P0-D · Isolation | Two mock TP2 groups behind one gateway. SHM command publish-to-acquire p99 <15 µs. Compare each rank's ordered step hash. Kill one worker mid-copy and stall a rank. Fence the failed generation within 100 ms of detected failure, no interrupted neighbor streams, stale output, hangs or torn recovery. Separately kill the gateway during transfer and verify §2 teardown, fresh rings and rejection of old generations. Repeat device-error handling with real workers in the transport suite. |
| Serving | Exercise the complete §1.1 allowlist, buffered and SSE outputs, cancellation, slot reset, split UTF-8 stops, length/EOS, tool calls and results, JSON/schema, lang-guard, penalties, seeded sampling and top logprobs. Zero invalid successful completions, duplicate terminal events, tokens after abort, wrong sampled IDs, Anthropic handlers or unauthorized KV actions. All PM reservations honored within guarantees. |
| Capabilities | Run real Qwen Vision including multiple spans, position recovery, pixel/tile limits, image mismatch and disabled-input rejection. Match encoder and logits fixtures. Test Suffix + Token Recycling, bound `mtp.vxd` and `mtp.fitq` end to end. Exercise the four block drafter hooks with the DFlash2 Tap fixture, variable tap counts, shared-head binding and KV cap. Reject at each depth and tree branch. Zero differences in committed target tokens and surviving target state versus seeded target-only execution. Vary confidence and batch size. The throttle honors the shadow cap, reaches K=0 under saturation and resumes under low load. |
| Off paths | With `vision=off`, `draft=off` and Tap off, 0 B incremental residency and scratch. Identical text-decode kernel and instruction trace to the stripped build, 0 additional hook loads, branches or launches. Suffix and Token Recycling producers together add 0 B device storage. |
| State and namespace | Both §5 triggers pass the boundary suite. Require 0-diff valid bytes for KV, scales, all companions, cursors and continuation on round trip and rollback. Identical logits and tokens for the same schedule. Zero cross-salt hits or leaks, late republications, double updates and incomplete bundle hits. Every logical tombstone <5 ms. |
| Host tables | Compare `ram`, `page_cache`, `hybrid` and `nvme-cache` against direct row fixtures with cold, warm, duplicate and failed reads. Two readers plus SHM pressure up to the admitted limit. Zero wrong rows, 0 resident-table major page faults after warm-up, 0 steady-state table disk reads in RAM mode. Reproduce §4.5 with mock counters, including negative headroom, limited cgroup space and pending leases. Refuse the first over-budget park. |
| P0-E · Positive control | Benchmark interim AmpereXceed VX-P6 on C1 with draft off, offered counts 1, 8, 16, 24, 32, 48, short and mixed long prompts and a priority arrival behind 32 ordinary requests. Record actual active IDs, GPU rows, refill, queue time, fixed memory, kernel throughput, TTFT and ITL. Demonstrate the harness distinguishes queued from running work. No inferred FITQ speedup from different weights or KV. |
| P0-F · Transport | TP1 has zero collective work. Validate configurable TP2 modes (BF16 P2P, Reduce-Scatter+AllGather split, block INT8) and TP4 block INT8 controls, asymmetric pairs, odd/even sequences, near-ties and backpressure. Require `bit_diff=0` between replicated results, exact reference codec output and FP32 error within locked limits on every shape. No bank race, device trap or host toggle. |
| P0-G · Transfers | Restore an exact 32,768-token cut with no prefetch or shared GPU residency. Verify all bytes, segment coverage and progress of unrelated decode during H2D and D2H. Zero premature reuse, lost completion or concurrent access to a mutable lease. Measure latency and interference for Phase C. |

**Additional checks for enabled plans.**

- Cross each KV admission threshold in both directions with short requests
  and 30K–48K+ contexts. Check PM reservations, page exhaustion and refill.
  For Stage 2 verify each routed expert has exactly one owner, including
  under skew and empty peer traffic. Compare EP2 Dispatch/Combine with
  ordered local routing.
- Check inverse repack and output rotation order, `U4v` accumulator parity
  at R=1–4 and fallback above 4. Verify `Strict` bit parity, reject mode
  and precision mismatches on reuse, and compare chain and tree commits
  after sampling to target-only state. Time journal replay separately.
- Trace the Layer 1 ready event on cold and warm gathers. Require correct
  rows before `ple_mix`, no dependency delaying Embedding or Layer 0 in
  RAM mode, and identical committed history with and without overlap.

#### KV acceptance gates (v6 §7.6)

1. **DC/BOS and scales.** For each supported width test constant
   `[1, …, 1]`, sink and outlier vectors. Require rotated constant crest
   ≈3.3 without a coordinate-zero spike. Match the independent CPU reference
   on tiny and large scales and on exact zero (`amax == 0`, `scale = 1.0f`,
   all codes zero). Require zero NaNs and infinities.
2. **Order and isolation.** Assert QK-Norm and M-RoPE before `R_256`,
   and `R_256^T` before the sigmoid gate and `o_proj` for rotated V.
   Verify `R_512` commutation across the CP2-KV `lse` merge, including
   empty partitions and both enabled projection paths. Check 16-B alignment
   and coalescing of INT8 planes. Verify `ModelCapsC.layout_id` and
   `BundleHeader` reject prefix and bundle reuse across K-only, K+V and
   BF16, as well as mismatched sign versions, draft formats, windows or sinks.
3. **Serving.** Verify by build inventory and execution traces that zero
   software E4M3FN KV codecs run on `sm_80`. Benchmark `RHT_INT8` directly
   against BF16 KV with matched weights and workloads on C1 (Qwen3.8-FN)
   and dual GPUs (GLM-5.3-Flash). Require KL, top-1 agreement and ITL p99
   to pass the locked limits. Isolate KV precision from the same-format
   CP2-KV comparison in §5.6.
4. **Bounded drafter.** Require `separate_draft_KV <= 4 GiB` including
   slack (16 × 4K Qwen window ≈0.645 GiB before slack, §5.4.4). Verify
   16-B coalesced `int8[W_phys][128]` rows, absolute RoPE before `R_128`,
   pinned sinks and repeated wrap. At `pos > W_draft` force partial and
   full rejection. Require 0-diff committed data, scales and cursors versus
   processing only the surviving inputs. Check both offload policies and
   exact target continuation. On C1 at **L = 8K, 16K and 32K**, compare
   mean accepted tokens for every combination of `W_draft ∈ {2K, 4K}`
   and `S_sink ∈ {0, 16}` against an unbounded BF16 drafter KV control.
   Hold target KV fixed and report each acceptance rate separately.

#### Numerical comparisons

Use teacher-forced positions. Compare BF16,
FITQ with high-precision activations, any INT8 activation variant, `RHT_INT8` KV,
compressed collectives and snapshots one step at a time. Record top-1,
mean KL divergence and maximum tensor error for each change. Use the
review's proposed top-1 floors of 96% Qwen and 95% GLM against BF16 for
conversion quality. For each remaining approximate path require every error
metric ≤ its pre-registered per-shape limit and every agreement metric ≥
its locked floor. Compare both replicated ranks against independent data.
No tolerance applies to same-format serialization, discrete codec vectors,
rejection rollback or same-schedule replay.
Before qualifying optional FP16 GDN/KDA state, lock long-context drift
limits and compare recurrent state, logits and token agreement with FP32
through prefill, decode, rollback and restore. Missing or failed evidence
keeps FP32 mandatory.

**Boundary and failure suite.** Cover lengths `0,1,3,4,5,31,32,33,63,64,65`,
`127,128,129,4095,4096,4097,8191,8192,8193,32768`, a 16K cut in 32K,
delta 0/1, EOS on either side, partial pooling, edited suffixes, repeated
rewinds, images, COW exhaustion and immediate slot-ID reuse. Compare
uninterrupted, same-cut HBM and actual SHM paths. Separately measure
chunk-versus-sequential FP32 drift. Inject 1–16-step DMA delays, reordered
and duplicate completions, rank failure after writes, cancellation during
compute, tombstone during restore, crash on either side of publication and
shutdown with transfers outstanding. Require zero unsafe transitions.

### 7.2 Phase C · Profiling-driven optimization

Freeze B's eager C1 FITQ release with `vision=off`, `draft=off` and
`table_mode=ram`. Alternate paired A/B and B/A runs after equal warm-up.
One variable changes per experiment. Hold topology, power policy, inputs,
seed, admitted context, arrival trace, output lengths and unrelated flags
fixed. Report cold and warm separately. Compare per-workload medians of
paired ratios. Compute nearest-rank p50/p95/p99 per run, including the
slowest rank. Count only committed output tokens per wall second.

For promotion require **throughput ratio B/A ≥1.00**, **TTFT and ITL p99
ratios ≤1.00**, no additional errors, rejections or lost context guarantees
at matched load and all Phase B correctness and resource gates. A speed
claim additionally requires strict improvement in the nominated metric.
Measure maximum admission separately. A failed experiment retains its
baseline. A requested capability can remain available without a speed claim.

For the C1 matrix offer `c={1,2,4,8,9,16,17,32,64}` and report actual
admissions. Include AmpereXceed and TensorFold as separate controls with
their weight and KV differences recorded. Compare eager cooperative decode
with non-cooperative graph stages under P0-H and measure cold and warm
hugepage RAM versus each PLE cache size in separate trials. Gate §5.5
kernel promotions on measured C1 results. Keep the §5.4 KV defaults
fixed except in the explicit §7.1 comparisons and the Stage 2 KPool
recall experiment.

| Single change | Required evidence and decision |
|---|---|
| Max concurrency and Vision | Sweep admitted rows and refill with both features off, then switch only Vision on. Report maximum feasible concurrency, pages, peak bytes and text-only ratios. Confirm off-path 0 B and 0% added decode work. Measure image pre-encoding and multimodal TTFT separately. |
| Interactive drafting | With Vision off compare `draft=off` to each bound strategy separately (`draft=on` must name the strategy) at low load and through saturation. Then sweep K or throttle alone. Log acceptance by depth, wasted nodes, time per committed token and p99. Promote interactive drafting as a speed default only with higher useful tokens/s and no p99 regression. Retain off for maximum concurrency. |
| PLE residency | Compare 48.28 GiB `ram` to `nvme-cache` at 16 and 24 GiB separately with matched warm-up and access traces. Report total resident bytes including metadata, hit rate, prefetch usefulness, SSD reads, faults and SHM headroom. Promote memory savings only if residency falls, protected major faults remain zero and matched-load gates pass. |
| FITQ, QSA and GDN | Change one tile, grouped specialization, epilogue, occupancy setting, gather, scan or chunk size. Require §6 inventory and 0 B spills again, exact discrete parity and a strict gain in useful throughput or smaller p99 at matched load. |
| P0-F · TP2 Transport A/B | No `TP2` transport format or compression is pre-fixed before real `GLM-5.3-Flash` A/B benchmarks. On actual two-rank pairs compare direct `BF16` P2P, `>=64`-row lossless `Reduce-Scatter+AllGather` (recipe pattern; re-derived for GLM PCIe), and `INT8` compression across decode & prefill shapes; promote only the variant passing every numerical gate with lowest net p99 / highest throughput. Does not alter C1 TP1 baseline. |
| P0-G · BounceDma | Compare continuous buffer, scattered pages, adjacent coalescing, then staged scatter. For each direction require `100 × (ITL_p99_with_transfer / ITL_p99_decode_only − 1) <= 20%` under matched load. Include table gather, simultaneous restores and TP traffic in separate stress cohorts. Throttle or slice and retest on failure. |
| P0-H · CUDA Graphs | Only 1–2 pure decode buckets pre-captured and instantiated before seal. Charge F and recheck peaks. Require bit-exact eager outputs and all state, 0 B dynamic allocation, strictly lower net ITL p99 and no throughput or TTFT regression. Alternate replay/eager, buckets, generations, slot churn, partial pages, COW and odd/even collectives. A failed gate keeps eager. |

Calibrate P0-F/G with pairwise link and peer copies, a contiguous DMA control
and TP4 H=5120, M=48. Sweep small decode, 47/48/49, 64/65 and maximum
admitted prompt shapes. For Qwen 32K text, `32768 × 14016 B = 438 MiB`
of KV payload plus 112.59375 MiB slot state gives 550.59375 MiB before
padding and metadata (556.59375 MiB at the §4.2 R2 budget). Count actual
data, scale and index segments before and after coalescing. Report actual
transfer count, bytes, bandwidth, CPU staging, pure DMA, queue delay,
request-to-all-ranks-ready, delta prefill and resume TTFT separately.
Test idle and concurrent load, including two simultaneous TP2 groups on
a shared root and a cold table plus restore. Claim sub-50 ms restore only if **p99
restore-ready <50 ms** for that named 32K exact-hit, prefetch-miss cohort.

Keep prefill, mixed steps, recurrence chunks, verify and unknown buckets
eager. A capture failure on one rank disables replay group-wide. Invalidate
graphs on model, layout, workspace or generation change. Record the decision
for every trial, rerun the full matrix on the combined candidate and provide
the final ledger, binary digest, traces, failure logs and comparisons to
Opus for audit. Unresolved P0 defects block release.
