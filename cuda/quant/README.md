# Quantization plugins

Link `hdlab::quant` and include `quant/common/dispatch.hpp` in the plugin translation
unit. CMake exports the enabled formats to consumers. A C++ translation unit
runs the host implementation. Compile the calling translation unit with
nvcc for stream-ordered device execution. Include only the row codec header
and link `hdlab::gguf_codecs` when the container is unnecessary.

## SM80 KV codec

Link `hdlab::quant_rht_kv` or `hdlab::quant`. The scalar reference lives in
`quant/rht_kv/rht_kv.hpp` and the CUDA implementation in `quant/rht_kv/rht_kv.cuh`.
Include `rht_kv::sign_mask_version` in the layout identity. Use one
`rht_kv::Page<D>` per 64 vectors, with D equal to 128, 256 or 512. Its signed
byte rows precede one contiguous FP32 scale plane. For a bounded window,
`Ring<D, Window, Sink, Slack>::slot(pos)` maps absolute positions to physical
rows. The window includes the sink prefix. Rewind the absolute cursor on
rejection and keep outstanding writes within the slack (16 by default).

On device, each group of `Warp<D>::width` consecutive lanes handles one
vector. Each lane owns 16 consecutive floats in `values`. Apply positional
encoding at the absolute position before `rotate()`, then call
`store_rotated(planes, row)`. The host `planes.store(row, x)` includes
rotation. Both reject nonfinite rotated values and positive peaks whose
scale rounds to zero. Rotate the query once, use `load_rotated` in the
attention loop, and call `inverse` once after merging outputs, before gating.
At the FP32 limit, reconstruction overflow saturates to the largest finite
magnitude. BF16 remains available for reference. FP8 KV comparisons run on
the host, independently of FP8 matrix weight support.

## FITQ binding

`fitq10::Container::open` maps the file read-only and requires a trusted
weights digest. `parse` borrows an existing buffer and permits offline
inspection without a supplied digest. Both check the three stored hashes.
Keep the container and its backing bytes alive through the last use.
An unknown extension must be explicitly listed as optional. The reader
computes SHA-256 internally. The dictionary is generated from the pinned JSON with
`tests/quant/generate_codes.py`.

Part offsets are absolute file offsets. Rank-two matrices with representable
dtypes have a `weight` view. Other exact tensors retain the original shape,
dtype and raw data. Matrix weights are N by K. Packed data strides span a
row of 16 by 16 tiles. Packed lookup strides span a single table row.
The block count is the number of tiles or row pieces across K. The code
is the underlying value of `fitq10::Code`. Scales normally point directly
to half values. A custom unit uses a U8 buffer with a four-byte LE float
prefix followed by the row halves. Stage that whole view when copying to
a device. Each sign buffer uses LE words with a four-byte stride.

`matrix_shard` slices complete tile and rotation blocks with the original
row stride. It returns Unsupported for slices needing a new sign word or
custom scale prefix. `decode_matrix` is the allocating FP64 unrotation
reference for host checks. The floating-point kernels transform inputs
and outputs in blocks, supporting input rotations through 4096 and output
rotations through 1024. The compatibility overload of `integer_mma` takes
pre-rotated I8 rows, F32 multipliers and canonical packed weights. It
uses U8S8 because canonical views have no precomputed weight sums.

## SM80 initialization and projections

1. On a verified container call `sm80_plan(name, options)` before seal.
   Reserve `plan.bytes()` in W at a 16-byte boundary. Charge one reusable
   aligned `options.init_peak_bytes` strip (16 to 32 MiB). Input and output
   rotations must divide their dimensions and are capped at 4096 and 128.
   K is a multiple of 16 up to 65535.
2. Use `stage_sm80(name, strip, weights, options)` to get a bound
   `Sm80Weight`. The CUDA build waits for each copy on `weights.stream`
   before reusing the strip. For custom transfers `repack_sm80` takes a
   synchronous writer and returns an unbound descriptor. Every chunk is
   inverse-checked before transfer. In the last N block each packet
   contains four lanes per active tile row. Missing K tiles are zero.
   Raw half scales, sign words and optional INT32 row sums follow the tiles.
   Fast plans with `min_rows <= 4` store sums only for t3p5 and t4.
3. Call `fitq10::init_sm80()` during CUDA arena setup to set the 75 percent
   carveout and opt in to large dynamic shared memory. For each dense
   projection use `weight.group(source_id, rounding_policy, reduction_domain)`
   and `SegTab::append`. Use a separate table on a group mismatch or after
   eight entries. Source IDs identify the same live input and version.
4. Call `integer_mma(input, table, scratch, options)` with a dedicated
   16-byte aligned lease of `workspace_bytes(table, options)`. Zero a
   Split-K lease once before first use and whenever its layout changes.
   Each launch quantizes the entire input row once and shares it across
   the table. The default is Strict U8S8. Fast can use U4v for one to four
   rows. A gated segment stores both halves in one weight and emits half
   as many columns after both output rotations and signs.

Fast FMAD builds interleave 128-point output transforms across four dense
or Down rows and two Gate rows. Set `HDLAB_FWHT_INTERLEAVE=0` before
`init_sm80()` to select the serial transform. Initialization caches the
setting for the process. For Fast SM86 builds, define
`HDLAB_FITQ10_SMALL_SMEM=1` to fit two wide CTAs in 100 KiB of shared
memory. In that configuration the compact Gate uses its output buffer
for BF16 rows that do not fit in the shared cache until Up consumes them.

For `routed_moe`, provide an immutable `ExpertDesc` array with a host
mirror, one shared input group, and host selections in row and slot order.
`routed_bytes` sizes the mapped queue lease and the device scratch lease.
Keep both exclusive until stream completion. The latter starts with the
quantized rows, per-slot FP32 outputs and statistics. Pass its
`l2_prefix` extent to `bind_l2_window` once during stream setup. Each
expert's population controls its tile size. A standalone whole-row
transform separates gate/up and down. The final reduction walks the
original slot order.

## Projection and routing

Activation matrices are row-major F32, BF16 or F16. Outputs are F32 or
BF16. Supply byte strides, extents and separate buffers. The gate epilogues
take either a separate up activation or a weight with gate rows followed
by up rows. The clamp limit is a positive caller parameter.

Use one projection per call. `MoE` accepts a single format with multiple
codes. `quant::bucketed_moe` also groups across formats. The caller passes
host route and weight descriptors, with device-accessible backing data
for CUDA. Route weights multiply the result after the epilogue. Equal
output slots sum in original route order. Untouched slots retain their
contents. Reserve `quant::moe_workspace_bytes(routes, output_rows, output_columns)`
bytes aligned for a WeightView, with a distinct lease through stream
completion. CUDA needs mapped host storage with the same UVA address
on the CPU and device. Linear uses only the workspace stream.

## Tests

Run `bash tests/quant/run_host.sh` with Python 3 and a C++20 compiler.
Set `SANITIZE=1` for ASan and UBSan. Set `FITQ_CODES_JSON` to check
regeneration when the dictionary lives outside the usual reference directory.
`bash tests/quant/run_cuda_compile.sh` uses CUDA 13.0 to compile without
opening a device. It checks ptxas logs for spills, verifies the RHT KV
kernels use no stack or shared memory, and checks device ELF symbols with
`cuobjdump` for retired FP8 KV helpers. Release inventory and numerical
device parity are separate checks.
