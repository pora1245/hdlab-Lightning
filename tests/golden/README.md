# Golden evidence

This directory contains no approved numerical fixtures yet. Missing fixtures
block the corresponding [§7 gate](../../docs/ENGINE_SPEC_V1.md#7-measurable-passfail-gates).
Synthetic checker fixtures and VX-P6 results cannot certify FITQ.

Before running a candidate, have an independent reviewer freeze the CPU
reference revision, input and expected output SHA-256 values, model and
sidecar digests, tokenizer/template, dtype, shape, layout, schedule, seeds,
positions and boundary cases. Record the generator command and tool versions.
Keep immutable large fixtures in the evidence store and commit their reviewed
index and hashes here. Check every hash before use.

Use [tolerances.toml](../tolerances.toml) for the global limits. Register
per-shape error ceilings and agreement floors before any approximate comparison.
A missing limit fails the comparison. Compare same-format bytes, discrete
vectors, rollback and same-schedule replay exactly. Keep chunk-order drift
measurements separate.

Regeneration requires a reviewed change with old and new hashes, the reason,
an independent reproduction and impact on each affected gate. Never derive
expected values from the candidate or update them during CI. Opus must review
changes to these controls independently of the author.
