# Stage 2B TP3 text inference

The Linux CUDA build requires `HDLAB_ENABLE_MODEL_DEEPSEEK_V41` and
`HDLAB_ENABLE_QUANT_FITQ10`. The registry accepts `deepseek-v4.1-flash`,
`deepseek-v41-flash`, `deepseek_v41_flash` and `deepseek-v4.1-flash-1214`.
Point `checkpoint_dir` at the hybrid checkpoint and `ple_table_path` at the
Engram directory, including its index and SHA-256 assets.

The ABI driver supports one active text slot. Use the raw C++ API in
`dsv41_driver.hpp` for diagnostics, taps, or equal-length greedy decode batches.
Each batch row has its own history, ring, compressed pages and carry. Keep
the batch size fixed until reset. The total context budget is shared across
the batch. The default engine accepts up to 2,048 rows per call and 66,048
positions in a single sequence. No MTP or vision weights are loaded.

The rank threads use logical devices 0 through 2 and CPUs 24 through 26.
Hybrid placement warms the first table on NUMA node 1. The unlocked fallback
uses the OS page cache, so pages can be reclaimed under memory pressure.
Set `HDLAB_ENGRAM_MLOCK=0` to request unlocked mappings and row caches.
By default the loader checks the lock limit and attempts to lock admitted
memory. Admission accounts for free and reclaimable memory on node 1 when
binding is available. The second table uses direct I/O at queue depth 64.
Each layer has a separate pinned staging buffer. The submitting thread
publishes L14 events through a shared future while workers enqueue earlier
layers. Each compute stream waits on its own rank's copy event.

## CPU verification

With `CUDA_VISIBLE_DEVICES=""`, build `test_dsv41_registry` and
`test_dsv41_host`. These targets link only host code. The registry test
supplies a synthetic three-device topology and prohibits engine initialization.
Run `ctest --test-dir "$B" -R '^dsv41[.]' --output-on-failure` for registration
and corrupt inputs. To include the real hash vectors and checkpoint metadata,
run the following from a writable build directory.

```bash
export CUDA_VISIBLE_DEVICES=""
"$B/cuda/models/deepseek_v41_flash/test_dsv41_host" "$TABLES" "$MODEL"
```

## Real checkpoint test

Run from the checkout with the configured CMake launcher on PATH and
Hugging Face `tokenizers` available to Python. Set `B`, `MODEL` and `TABLES`
to the build, checkpoint and Engram directories.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3 CUDA_MODULE_LOADING=EAGER
cmake --build "$B" -j6 --target test_dsv41_stage2b
python3 tests/models/dsv41_stage2b_text.py "$MODEL" > "$B/prompts"
"$B/cuda/models/deepseek_v41_flash/test_dsv41_stage2b" "$MODEL" "$TABLES" \
    < "$B/prompts" > "$B/live2b.log" 2>&1
python3 tests/models/dsv41_stage2b_text.py "$MODEL" "$B/live2b.log"
```

Pass `--hybrid-first` after the directory arguments to reverse placement order.
The first load includes model weights and table initialization. The second
placement reuses the GPU weights. Generation uses the checkpoint's chat tokens
and ends at EOS or 64 tokens. Separate math and code continuations check
answers that exceed that budget.

Throughput uses elapsed host time over ten decode iterations or two prefill
iterations after warmup. Per-component times come from CUDA events on rank 0
in a separate iteration. Attention includes mHC and residual checks.
Engram timing includes GPU projection and gating. Host row lookup and staging
are included in elapsed throughput. Prefill computes the last row of logits.
Debug hashing stays enabled during the test. The long-context fixture repeats
a short document before the France question and tests cache and position
handling, without measuring retrieval accuracy on diverse documents.
