# Qwen38 padded decode audit

## Replay contract

`Live::bind` reserves fourteen decode slots, eight verify slots and one proposal slot. Expanded Fast configurations capture 1, 2, 4, 8, 16, 24 and 32 rows for both short and long contexts. Set `HDLAB_LONG_CTX_MULTI_GRAPH=0` before bind to capture only the single-row long graph. The verify loop records short lengths 2 through the eligible maximum and one long maximum. Capacity, slot count and logits limits still apply. The descriptor charges the same two 16 MiB pools. CUDA runtime memory consumed by executable graphs requires a serving measurement.

`Live::forward` accepts only Fast, ordinary, uncompacted, one-token-per-sequence decode with all rows sampled and compatible taps. Exact matches win. With the default padding switch, a miss can use the smallest eligible bucket through 32 in the same context class. The padded metadata and real page map must fit one 2 MiB pinned stage. Set `HDLAB_DECODE_GRAPH_PAD=0` before binding for exact-only lookup.

The live prefix has n rows and the graph has B. For every tail row r, the staging copy contains a value-initialized BatchRow with first, start, input and logit set to r. No page or state is assigned. The sequence directory is indexed by sequence ordinal. Only heads have a nonzero count, so shared kernels that process individual tokens must preserve valid prefill and verify continuations. The decode router may use count directly because every real decode token is a head.

## Kernel checklist

This static audit covers B in {1, 2, 4, 8, 16, 24, 32}. Template variants with the same ownership are grouped together. The optional fast-math paths are included for source review. Runtime dispatch depends on weights, device capabilities and build flags.

| Kernel or operation | Padding behavior |
|---|---|
| Pinned H2D, PLE D2D and memset | Upload B metadata records and the original page count. Wait for PLE, copy n rows when external, clear the remaining B−n rows on the replay stream. PLE owns capacity × hidden floats. |
| apply&lt;Embed&gt;, Gather, SaveHidden, MergeInput | Embed zeros all four streams for an inactive sequence. Compact gather and sampled gather are bypassed. MTP hidden and merge operations are excluded. |
| ple_gate_kernel, ple_conv_kernel, ple_conv_prefill_kernel | Projected keys, values and gate reductions are row-local. The convolution checks the sequence head before forming a history pointer. The tiled prefill path requires a single sequence of at least 64 tokens. |
| norm_kernel, hc_norm_kernel, hc_norm_small_kernel, hc_norm_inject_decode_kernel, inject4_kernel, apply&lt;Inject&gt; | RMS reductions, gates, residuals and stores stay within a row and its four streams. The fused MoE input uses the guarded combine. |
| hc_down_inject_act, hc_down_inject_act_sm80, hc_down_finish, hc_down_reduce_kernel, hc_up_mix, hc_up_mix_sm80, hc_activate_fast_kernel, hc_sigmoid_mix_bf16_kernel, apply&lt;Activate&gt;, apply&lt;Mix&gt; | Output row is independent of the reduction over features and splits. Packed decode and HC up/mix variants use scratch only. Single-row GEMV and large prefill paths do not handle padded buckets. |
| BF16 GEMV halfwarp, warp1, warp2, bf16_tc_m8_batch_kernel, bf16_tc_split_batch_kernel, exact_gemv_*, exact_split_gemv_kernel, exact_bf16_tc_*, exact_gemm_tiled_kernel, bf16_pack_kernel, bf16_pack8_kernel, bf16_tc | Projection rows share weights. Accumulation is along the input feature axis. Split partials belong to distinct output coordinates. No metadata access. |
| FITQ rht_reg*_kernel, rht_small_n_kernel, rht_rot_amax, rht_quantize, dense_stream_kernel, dense_fast_kernel, mma_kernel, packed and plain8 GEMV | Rotations and input scales are per token. Output tiles and split reductions preserve row coordinates. This also covers PLE, attention projections and the vocabulary head. |
| apply&lt;Convolve&gt;, conv_decode, conv_prep_decode_kernel, gdn_prep_kernel, apply&lt;Decay&gt; | Skip missing sequence histories. Decode kernels zero the channel before returning. Decay reads only projected scalars. The fallback uses per-sequence convolution then scratch-only normalization. |
| ConvRows, ConvPublish, conv_prefill_*, gdn_publish_kernel, gdn_wy_* | Parallel stencils require more tokens than sequences. WY requires at least 64 tokens. The single-sequence history paths cannot run on padded decode. The GDN publisher also checks state. |
| scan_decode_kernel (streaming and cached), scan_fast_kernel, scan_kernel | Check the head before computing a recurrent pointer and write zero output for padding. Both storage precisions use the same guards. Replay and tree scan paths are excluded. |
| gdn_norm_rht2048_kernel, gdn_norm_rht2048_fast_kernel, fallback normalization | Read the row's scan output and projected gate. Reductions stay within that row. Split counters belong to the output projection. |
| Rope, qsa_norm_rope_* | Rotation reads inline phase data and row scratch. The staged phases are initialized. No state pointer is needed. |
| Pool, PoolRows, PoolPublish, PoolRope | Pool writes zero for an inactive sequence before forming the ring pointer. Parallel pooling requires more tokens than sequences. PoolPublish checks the head. PoolRope checks pages before publication. |
| qsa_prep_kv_prologue_kernel, store_kv_head, store_kv, store_kv_tiny | When sequences equal rows, each CTA skips a zero-count row before RoPE, KV or pooling. Multi-token continuations remain valid. Parallel pooling requires at least 64 rows. Both KV writers check pages. Tiny dispatch is single-row only. |
| score_groups*, select_groups* | The short capture has longest length 1 and skips scoring and selection. Long captures use a maximum grid. Padded rows have zero complete groups and require no page reads. |
| attention_gqa12_split_kernel, attention_gqa12_combine_kernel, attention_gqa12_epi_kernel | Every padded split provides initialized zero values, maximum zero and unit mass before any page read. Both reducers consume finite inputs. Direct output is single-row only. |
| attention_gqa12_prefill_kernel | Both CTA halves derive the same loop bound from both lengths. A missing page map means zero keys and no shared or private page loads. All threads reach the barriers before the inactive half stores zeros. |
| attention_kernel, attention_gqa12_sparse_kernel, sparse_qreg4w and sparse_qreg4w_occ4 | A missing page map causes a uniform zero store and return before any lookup. Dense QG4 requires a host-confirmed prefix, unavailable during capture. Q16 requires shared-sequence work. |
| exact_pack_mlp_kernel, finish_router_decode, rht_gate_decode, shared_gate_up_swiglu_*, bf16_tc fused SwiGLU, shared down projection | Shared expert and router logits use per-row scratch. Only routed top-k creates expert jobs. |
| router_topk_decode_kernel, router_topk_row | Both reduction widths reuse the original row routine for live tokens. Padding emits a full row of UINT32_MAX IDs and zero weights. Single-row and prefill routers are outside this path. |
| group_routes, group_decode_routes, route_counts, route_scatter | Invalid IDs never index counts, bit masks, ranks, starts or scatter destinations. Only valid slots produce jobs. Multi-block histograms require more than 1024 slots and also filter invalid IDs. |
| small_input, gu_swiglu, small_projection, small_gu_finish, exp_down | Multi-row small MoE uses the queue size before loading a task. The separate GU finish checks the slot before reading expert data. Single-row fused kernels are excluded. |
| grouped_gemv, finish_gemv, routed_kernel, routed_stream_kernel, rs_job | Queue size or bucket count limits task loads. Zero jobs execute no job body. Slots still determine workspace offsets. Direct slot dispatch is single-row only. The standalone GEMV finish checks the sentinel. |
| rht_reference, rht_hq, moe_combine, combine4, post_moe | Down transforms skip inactive slots. The one-warp down transform requires at least 1024 slots. Standalone and fused combines return zero before reading an unwritten down row. |
| count_active_experts, merge_expert_masks, queue votes | The bitmap rejects out-of-range IDs. Queue votes count nonempty expert masks. Decode uses one bitmap block and needs no merge. |
| Capture, TapHc4Mean, DSpark ingest | Plane j starts at j × B × hidden inside the capacity-sized capture allocation. Both single and multi-slot ingest use B as plane stride and only live sequence offsets and counts. Verify-only overlap is excluded. |
| Final mix, head projection, Driver::Impl::sample_batch | All B logits rows fit logits_cap. The parallel sampler compacts only rows with write_mask and sample set and stop_after clear. Live::scores uses the original index and b.n remains n. No tail slot enters sampling, commit or ring advancement. |

## Overlap and packed projections

For decode through 32 rows, `moe_aux()` selects `aux_stream_`. The GDN A/B and QSA K/V/index projections wait on the fork event. FITQ runs on the main stream with disjoint scratch. Both streams rejoin through `join_aux` before downstream use, including during capture. The QSA single-split path writes directly to its three output planes. GDN uses the separate router split counters.

`bf16_packed_tc_decode_kernel` zero-fills lanes beyond B and bounds output stores by B. Each token accumulates independently. Inactive rows within B can write projection scratch only. The shared gate/up and down projections default on. The router requires `HDLAB_DECODE_ROUTER_BF16TC=1`.

## Checks and limits

The CPU tests exercise the production selector and staging routines, including unordered captures, missing executables, both context classes and exact-only mode. The production timetable emits `drv_gpu_submit` with `mode=graph,verify=0` on a decode launch. The scaled test also increments `graph_replays`.

Row isolation alone cannot establish bitwise eager parity. Changing B can change split counts, tile dispatch and reduction order. Compare live logits, state, KV, DSpark ring contents and expert counts across both switch settings on a GPU before claiming parity. Record actual replay counts, allocation guard calls and peak memory in the same serving configuration.

## Fixed prefill replay

With graph pools enabled, Fast production builds capture one additional executable during bind for a configured chunk of 4096 tokens. Set `HDLAB_PREFILL_GRAPH=0` before bind to disable it. The existing graph pool charge is unchanged. Capture requires dynamic score stride, the R32 scorer and enough scratch for one slice without changing the scalar tail.

| Stage | Replay contract |
|---|---|
| Input | One uncompacted sequence of 4096 contiguous rows with one page map, no shadows or branches, and the captured tap configuration. Profiling, proposal and MTP stay outside this path. |
| Upload | Each row includes two inline phase tables. The 2,424,832 bytes of metadata use the existing chunked transfer before launch. Upload the live page map, wait for PLE and copy external PLE data into the captured buffer on the launch stream. |
| Projection and recurrence | Packed projections use existing scratch during capture. GDN uses the single-sequence path. Dense unpack, shared projections and routed expert work rejoin the main stream through events. |
| Attention | Start at position 2048 or later and end at or before 16384 tokens. Earlier positions may use a host-selected dense prefix. Capture uses 4096 pooled groups and a 4096-float stride. The R32 scorer limits page reads by live row positions and repeats independent 64-group tiles. The selector reads only live scores and breaks ties in group order. |
| Output | The executable ends after the last layer. When sampling is requested, the ordinary final mixer, gather and projection run on the same stream with the live sample count. |

## Packed decode router

`HDLAB_DECODE_ROUTER_BF16TC_SK` defaults to 0. Set it to 1 to opt in. Eligible packed projections use eight K stripes per CTA for 9–32 rows of input when the eight-output tiles underfill the device and K is at least 1024. Each stripe accumulates independent K32 tiles. The first warp sums the eight partials in shared memory. This changes floating-point reduction order relative to the generic BF16 kernel. For that baseline, set both this switch and `HDLAB_DECODE_ROUTER_BF16TC` to 0 before bind. To test the older four-warp kernel, enable only `HDLAB_DECODE_ROUTER_BF16TC`.
