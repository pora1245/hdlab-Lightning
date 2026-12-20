# DSpark low-concurrency measurements

Use the live Qwen profile `configs/qwen38_fitq10_tp1_c1_dspark.toml` with one
replica, a compatible target and drafter, and the allocation guard preloaded.
Restart the server and worker for each cell. Keep prompts, sampling, output
lengths and device assignment fixed. Drive c simultaneous requests with equal
priority, no grammar or guard, and enough output tokens to reach steady state.

* For a plain baseline set `HDLAB_DRAFT_MAX_ACTIVE=0` with the default auto gate.
* For fixed-depth measurements set `HDLAB_DRAFT_AUTO_GATE=0`,
  `HDLAB_DRAFT_MAX_ACTIVE=c` and `HDLAB_DRAFT_K_OVERRIDE=K`. Substitute each
  c in 1, 2, 3, 4 and each K in 2, 3, 4, 6. This disables adaptive skipping
  and baseline injection. Use external throughput to compare with plain.
* For online calibration keep the same limits and set `HDLAB_DRAFT_AUTO_GATE=1`
  and `HDLAB_DRAFT_EMPIRICAL_COST=1` (both default). After the first full
  round, collect four full plain samples and refresh every 32 full rounds.
  The controller uses the measured ratio once both costs have four samples.
  Only full rounds train costs. Partial rounds still contribute to acceptance.
* For deployment omit the override and optionally set
  `HDLAB_DRAFT_K_BY_ACTIVE=6,4,3,2` to supply measured caps indexed from c=1.
  These example values are illustrative. The scalar override takes precedence.
  Without either setting, the controller adjusts depth based on acceptance.
  The active limit defaults to the profile value (1 with the default auto gate).

Depth is bounded by the profile and the shortest remaining output in the
round. EOS and confidence filtering can shorten a proposal. Mixed plain
and CHAIN batches use plain decode. Each eligible slot runs a singleton
proposal and verify pair in order. Persistent rings, page maps and tails
use the lease slot. Step-local shadow and row slot indices are zero.
With either one or four planned shadows this uses at most K+1 verify rows
at once. Increasing the shadow reservation does not parallelize verification.

The worker compares the wall time of the serial round including any fallback
draws with one batched plain step at the same c. Each EMA uses weight 0.25.
The cutoff is the cost ratio minus one, compared strictly with mean accepted
tokens per slot. Until calibrated, or with `HDLAB_DRAFT_EMPIRICAL_COST=0`,
the ratio is the sum of `HDLAB_DRAFT_PROPOSAL_COST` and
`HDLAB_DRAFT_VERIFY_COST` (profile defaults 0.5 and 1.5 in plain-step units).
An explicit profile `draft_min_accept_ema` takes precedence over both.

On orderly shutdown inspect `dspark_adaptive_summary`. Counts are slot
attempts, samples are full rounds, and K is requested depth after capping.
Check for full rounds at the intended c. Record throughput, accepted tokens,
`F_mib` (at most 96) and `post_seal_calls` (zero) for every cell.
