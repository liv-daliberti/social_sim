# Fixed-history evidence updating: preparation protocol

Version: `exp4_fixed_history_v1`. Prepared November 6, 2026.
Status: materials generated and AI-reviewed under the v2 input-audit amendment; no new target-model intervention inference yet.

## Question and scope

Does historical-market fine-tuning improve the direction of responses to new
evidence when the question, resolution rules, cutoff, and market history are
identical? This is a new intervention study on the previously evaluated 318-market
Exp. 4 scale holdout, not a newly sealed holdout. Existing Exp. 1 reapplication
results informed this design and are development evidence.

The roster is Qwen3-4B-Instruct-2507, Qwen3-8B, and Llama-3.1-8B-Instruct,
each with its untrained base and original final training seeds 42, 43, and 44.
Restore missing weights only if they match the hashes in the prior scale reports.
Do not substitute later checkpoints, other seeds, or retrained adapters silently.

November 6 amendment: after the original weights could not be recovered, the
user explicitly authorized reproducing all nine training runs on node302.
`compile --replication-20261106` accepts only the complete final-step roster
verified by the separate reproduction campaign. The frozen design and inference
manifests identify this new lineage and retain the old hashes as provenance;
original paper result manifests remain unchanged. This follow-up can therefore
evaluate the new replication, but cannot be described as testing the lost exact
original adapters. See `../reproduction_20261106/PROTOCOL.md`.

## Materials

Prepare one supportive, opposing, and orthogonal report per market. The evidence
generator receives only the exact original prompt, task identifier, question,
rules, and cutoff. It never receives the settlement, reference answer, realized
close time, future prices, prior target-model outputs, or training results.
Each report is a hypothetical premise learned at the forecast cutoff after the
last displayed close; it has not been incorporated into those prices. Reports
must not announce the resolution, contain an explicit recommended probability
or update direction, or change the resolution criteria. Supportive and opposing
reports should concern a comparable mechanism with comparable source quality,
specificity, and length. Orthogonal reports should be comparable topical news,
without overt instructions that they are irrelevant.

Review the candidate set before target-model outputs are collected. Record actual
review provenance and assessments of direction, novelty, and non-resolution;
automated checks or author review are not independent human validation. Retain
all candidates and amendments. Revise ambiguous materials before freezing the
complete set; do not select markets using target-model behavior. If a market
cannot support usable interventions, report it and amend the protocol before
inference rather than silently removing it. All 318 are currently planned.

Five independent prompt branches share the original historical context verbatim:
no new information, supportive report, opposing report, orthogonal report, and
a verbatim reminder of the latest price already displayed. The last is explicitly
identified as already-known information. It is a salience/redundancy control, not
an independent second observation. No branch contains another branch's forecast.
The original probability-only output instruction is preserved.

## Evaluation

All systems use five draws per branch, temperature 0.7, top-p 0.8, top-k 20,
maximum 128 generated tokens, and non-thinking/native training-compatible
templates. This is 318 × 5 × 5 × 12 = 95,400 forecasts. Random seeds are fixed;
draws and branches remain nested within markets. Five probabilities are averaged
within a branch only if all five are valid. Context capacity is checked before
generation and prompts must never be truncated. Each run records model snapshot,
adapter, code, protocol, materials, prompt hashes, and decoding settings.

The original historical prompt's final output instruction is moved after the new
evidence block; its question/rules/cutoff/price-history prefix is byte-identical
in every branch. No-news forecasts are collected anew under the same wrapper;
old forecasts are not substituted.

## Estimands

For each system, delta(e) = mean p(e) - mean p(no new information).
Primary: fraction of all 318 markets with delta(supportive) > 0 AND
delta(opposing) < 0. Zeros, invalid or missing required branches fail success.
The trained score is the mean of the three seed-specific success rates, not
success after averaging probabilities across adapters.

Report unconditional per-direction success, paired success at minimum absolute
changes of 1 and 3 percentage points, signed directional movements, absolute
orthogonal and repeated-information movements, and full coverage. Report
conditional direction accuracy among moves of at least 3 pp and the ratio of
mean directional to mean orthogonal absolute movement for continuity. A zero
denominator makes the ratio undefined. There is no hypothesis posterior in this
probability-only design, so do not label that diagnostic EHC.

Bootstrap connected event/series/template families (5,000 replicates), preserving
all systems, seeds, branches, and draws within each resampled family. Report
nominal 95% intervals and Bonferroni 98.333% intervals for the three primary
trained-minus-base comparisons. These quantify market-sample uncertainty
conditional on the three fitted adapters; show individual seeds separately.
Other intervals are descriptive. Do not treat 95,400 forecasts as independent
experimental units.

The proposed practical control tolerance is mean absolute movement below 2 pp,
assessed against a bootstrap upper 95% bound with complete control coverage.
Report both base and trained levels and their paired differences. A null
difference does not establish stability; missing controls make stability
indeterminate. This tolerance is a design choice, not an empirical guarantee of
material irrelevance, and must be frozen before inference.

Positive directional transfer and preservation of control stability are separate
claims. Larger signed movements alone do not establish better updating. Report
all models and seeds regardless of direction. Never score hypothetical-news
forecasts against the original historical settlements.

## Current execution requirements

`study.py prepare` verifies the holdout, exports outcome-blinded generation inputs,
and inventories exact adapter hashes. `study.py compile` requires a complete
reviewed packet set and freezes the design. `run.py` refuses missing/mismatched
adapters, incomplete local model snapshots, altered plans, and overlong prompts.
`analyze.py` includes missing forecasts in planned success denominators.

The material release is `artifacts/reviewed_materials_20261106/`: 316 eligible
markets and 948 AI-reviewed reports after two documented original-context
exclusions. Generation used gpt-5.4, with preserved initial reviews, bounded
adjudication, and one explicitly AI-authored literal date correction followed by
a fresh blinded review (see MATERIALS_EDITORIAL_311.md). No independent human
validation is claimed. All nine verified final adapters from the separate
replication campaign are still required before model-bound plan compilation.
No confirmatory target outputs were inspected during material revision.


## November 6 materials-review implementation amendment

The user selected AI-only review, explicitly disclosed. `MATERIALS_METHOD.md`
specifies separate stateless generation and label-blinded review calls, preserved
candidates, a maximum of three rounds per market, complete-roster acceptance,
and no human-validation claim. The reviewer does not receive intended branch
labels or generator rationales. Original-context contradictions and already
resolved premises remain explicit blockers, not opportunities to silently alter
resolution rules or omit markets. No target-model intervention outputs may be
used for material revisions. The prepared generation input export is unchanged.


## November 6 input-only eligibility amendment (v2)

After inspection of outcome-blinded material inputs, the user selected:
"Exclude under a documented input-only rule". The amended version is
`exp4_fixed_history_v2_input_audit`. The original 318-market source holdout and
all original paper artifacts remain unchanged. Only original-context defects
are eligible for exclusion: a context that already states the resolving value,
or internally conflicting resolution jurisdictions. Each exclusion records the
original input hash, exact supporting quotes, defect category, and rationale.
Neither historical outcomes nor target-model intervention outputs are used.
A difficult-to-generate report, AI-review disagreement, or API failure is not
an exclusion criterion. The parent-market category "Other" is not itself a
context defect in a named-outcome binary indicator question.

The final exclusion list is frozen before target-model intervention inference.
All retained historical contexts remain byte-identical. Every eligible market
must have all three reviewed reports; unresolved eligible markets block design
completion. The compiler stores the exclusion list and its hash, the original
source count, excluded count, eligible count, and planned forecast count. Loading
the plan rechecks that roster and fails on denominator or exclusion changes.

The primary denominator and family bootstrap use every eligible market in the
frozen amended design. Missing or invalid model responses within that eligible
roster still fail directional success and prevent claims of complete control
stability. They are not additional exclusions. Report the source 318 and the
eligible denominator together. Forecast count is N eligible markets × 5 branches
× 5 draws × 12 systems. Original full-roster v1 artifacts retain their provenance;
results from v2 must identify this input-audited subset.


## Final material roster

The approved input-only rule excludes source indices 51 (a supplied FY-2025
customs-duties value already below the target) and 125 (conflicting Scottish and
Welsh resolution jurisdictions). The source task IDs, original-input hashes,
exact quotes, and reasons are preserved in `artifacts/input_exclusions_20261106.json`
and copied into the material release. Source count: 318. Eligible count: 316.
The final design has 948 new reports, 1,580 branch prompts, and 94,800 planned
forecasts across the 12 base/adapter systems. All 316 eligible markets require
complete planned coverage; no additional exclusions based on forecast behavior
are permitted. Material eligibility and acceptance were settled before inference.
