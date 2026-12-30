# Independent CPU vectors

Run from the repository root on Linux with Python 3.10+ and a C++20 compiler.
The Python code uses the standard library and the system math library's
single-precision `fmaf` for the GLM emulator's explicit fused operations.

```sh
tests/reference/run_ref_tests.sh
tests/vectors_src/generate.sh /tmp/w8-vectors
/tmp/w8_test /tmp/w8-vectors/all.fitq /tmp/w8-vectors/all.bin
/tmp/w8_test --reject /tmp/w8-vectors/*.invalid
```

The first command runs all tests, checks `synthetic.sha256` with scratch
files under `/tmp`, and leaves the host executable at `/tmp/w8_test`.
The second keeps the generated files.
Each Python oracle also accepts `--emit DIR` individually. With no arguments
each runs just its own checks. Use a fresh output directory.

These are deterministic **synthetic** controls for engine spec §§5 and 7.
They do not establish checkpoint quality, GPU parity or release acceptance.
They contain no backend outputs or checkpoint data.

## FITQ

`all.fitq` covers snapshot 1.0, all six kinds, all seven codes, mixed fused
and separate expert projections, two-sided and one-sided rotations, exact
dtypes and lookup widths 32, 160, 256, 288, 480 and 544. The split codes use
a circular coarse stream followed by the fine plane. For t3p5 a partial
coarse word can have padding before the fine plane. The MSB-first stream
convention and LSB-first sign convention are independent.

`fitq.json` records hashes and indexes `all.bin` by tensor name. Offsets and
sizes count bytes. All numeric payloads are little-endian, in row-major order.

| Kind | Expected bytes per tensor |
| --- | --- |
| packed, packedrow, plain8, int8row | All unsigned codes followed by all decoded FP32 weights in the original basis |
| signs | One signed byte per entry, +1 or −1 |
| exact | Raw data at its declared precision |

`stored_unit.fitq` and `stored_unit.bin` exercise a non-default exact FP32
unit. Each `*.invalid` is a negative control. Some malformed files carry
valid digests to exercise semantic validation. The Python API accepts a
mapping of tensor names to records with byte-valued `parts`. `write_fitq`
returns bytes. `read_fitq` returns metadata and records and accepts a trusted
weights digest and an optional set of required names.

The two constant tables come from the pinned code dictionary. Check them
without writing files using the following command. Omitting `--check`
explicitly regenerates both tables.

```sh
python3 -B tests/vectors_src/extract_codes.py /dev/shm/hdlab-sportscar-ram/refs/fitq10/codes_fitq10.json --check
```

## Model vectors

* `fp8_kv.json` contains split MLA bytes in hex, dequantized values, gather
  and attention answers. `qsa_page.bin` holds one full 64-token source in K,
  V, K scales, V scales and pooled FP32 key order. Pooled keys are supplied
  after position encoding. The page accepts one completed key per four rows.
* `qwen.json` includes 512-way router cases, zero-centered HC norm weights,
  eight bigram and eight trigram IDs, and normalized GDN rows in
  `[query,key,value,log_decay,beta]` order. Ordered cuts store twelve
  FP32 state entries followed by three FP32 outputs in hex. The small
  replay simulation checks serialized state and pending draws across tree
  rejection. Its cut hashes describe the test simulation only.
* `glm.json` includes router, SwiGLU, mHC, one 128-wide KDA head, KPool and
  sparse index data. Score words are raw FP32 bits, including masked and
  untouched lanes. The emulator uses 512-token logical pages, four-token
  pools, and a zero populated count on its dense fallback. The 20-head and
  32-head expected score words and paged token rows were checked against
  the supplied host `model_score` and `token_rows` functions.

The arithmetic follows the pinned FITQ schema files, code dictionary and
TensorFold host emulator. Additional model equation references are the
[Qwen implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py),
[GLM implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm5_next/modeling_glm5_next.py)
and [Flash configuration](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16/blob/main/config.json).
No model framework or network access is required to run the tests.
