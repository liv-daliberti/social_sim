# Independent checkpoint execution

November 6, 2026. The user asked to run forecasts for models that have completed
training. This amendment removes the execution barrier requiring all nine final
adapters before any forecasts can begin. It changes execution order, not the
scientific design, materials, eligibility, decoding, or planned comparisons.

Freeze the validated 316-market release once, with all three model families and
all four systems per family (base and seeds 42/43/44). Record the already pinned
base manifests and exact training job IDs for every planned seed. The resulting
1,580 prompts and 94,800-forecast roster cannot change when later seeds finish.

Each base can run immediately. A seed can run only after its own registered job
has a complete final-step-301 adapter, a matching weight hash, the frozen base
manifest, and the original training-data manifest. Missing other seeds do not
block that system. Each job verifies its base snapshot and binds the selected
checkpoint in its own immutable manifest before inference. One system has one
output directory and exclusive writer lock. Responses, including invalid draws,
are preserved and are never replaced on resume. A fully completed system is not
rerun. An interrupted unsaved batch must be disclosed before explicit recovery.

Initial execution uses one A5000 GPU on node105 per system, bfloat16, a 4,096-token
context, batch size 8, and at most 32 active sequences. All systems use identical
execution settings and the original five-draw sampling parameters. Hardware,
runtime versions, prompt hashes, checkpoint identity, and job ID are recorded.
No training job is interrupted to obtain inference capacity.

Remaining seed jobs depend only on their own training job. Final analysis is
queued after all 12 system jobs complete. It verifies all system manifests and
response hashes, merges their records, and uses the existing family-bootstrap
analysis with the same 316-market denominator and three-seed trained means.
Incomplete runs remain incomplete; they do not become a smaller comparison set.
Materials must not be revised after any target-model intervention output exists.
