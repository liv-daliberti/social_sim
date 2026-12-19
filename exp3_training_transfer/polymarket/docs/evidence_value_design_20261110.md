# Draft: Does post-training increase the value of new evidence?

Status: design proposal, not registered or launched. November 10, 2026.
Motivation: Reviewer WCUG asks whether real-market fine-tuning improves responses
to new evidence with market history held fixed, beyond better use of prices.

## What the current experiment establishes

The historical training input contains question, rules, cutoff and pre-cutoff
price history. `biased_news/forecast_scoring.py:score_binary_forecast` rewards
`1 - (p - y)^2`; the market price is logged, not separately rewarded. There is
no fresh-news training input. Matching market prices can nevertheless earn a
good outcome score. The fixed-history evaluation adds hypothetical reports;
these reports have directional labels but not real counterfactual outcomes.

The completed three-seed results do not establish stronger evidence updating
from 25 to 50 rounds. Preserve that result. A different experiment can test a
different limitation; a favorable result must not replace the original null.

## Recommended first experiment: evaluate existing adapters on factual news

Question: Does supplying genuine new information reduce outcome forecast error
more for a trained model than for its untrained base, holding price information
constant across conditions?

Begin with 4B and 8B. For a direct response about the paper, inventory and use
the paper's original final checkpoints. The current 50-round checkpoints can be
a separately specified exploratory comparison. Do not select checkpoints or
training seeds by their performance on this new evaluation. Fix the roster,
budget and checkpoint hashes before any test predictions.

For each market select a pre-resolution time t0 and a later decision time t1.
Use the same question, rules and price history H ending at t0 in every arm.
All arms forecast at t1 and disclose the price-history endpoint explicitly.
Every arm receives the same numerical reference forecast p0 (the last genuine
price in H). No later prices are shown to the models.

| Input arm | Information available |
| --- | --- |
| H | Frozen history and reference forecast, no added evidence |
| H + E | Same history plus genuine, relevant evidence published in (t0,t1] |
| H + C | Same history plus timestamped control text, reviewed as not informative about resolution |

Evidence may be an official release, poll, announced policy action, or other
documented information. Retain source URL, publication/revision timestamps,
archived text and hash, excerpt boundaries, and an inclusion rationale. Strip
quoted prediction-market odds and outcome disclosures. Reject hindsight-edited
sources without an auditable pre-t1 version. Reject evidence that already
settles the event at t1. Judge information relevance before inspecting target
model predictions and without selecting for agreement with the final outcome.
News selection must not depend on subsequent price movement or realized y.
Random assignment controls which prompt variant the model sees; it does not
make historically selected news itself randomized or eliminate model-memory
contamination. Disclose these remaining limitations.

Prefer documented pre-t0 evidence already represented in the prompt for a
redundancy control; otherwise use reviewed irrelevant text matched reasonably
for topic, source style and length. Do not blindly substitute another market's
article: it can be informative or misleading rather than a valid placebo.
No model-controlled retrieval: all systems receive identical frozen packets.

## Primary contrast and interpretation

For model system m and market i, define

    V[m,i] = (p[m,H,i] - y[i])^2 - (p[m,H+E,i] - y[i])^2.

Positive V means that access to evidence reduced error. The primary training
contrast is the paired mean V[trained] - V[base], averaging trained systems
equally across all prespecified seeds. Report the two V values as well: a
positive difference alone can mean that news harms both systems but harms the
trained one less. Report the trained/base by evidence interaction alongside
all absolute Brier scores and coverage, not just the interaction coefficient.

Repeat the contrast for H+C. A similar gain from control text would weaken a
claim of evidence-specific improvement. Also report forecast changes in
probability and log odds, harmful revisions, and performance across prespecified
prior-probability strata. Evaluate calibration on a separate development set;
improved calibration and available headroom can affect the interaction.

Baselines: copying p0, and the original train-only price-calibration model.
Both receive no news and have exactly zero incremental evidence benefit. Report
total loss relative to these baselines as well as incremental benefit. A later
market price at t1 may be an informational reference, clearly separated because
it has additional information, not an equal-input control or the target label.

Use actual outcomes only for factual evidence arms. Never score hypothetical
supportive/opposing reports against unchanged historical outcomes. This design
does not reward large revisions per se: a small useful revision can succeed.

Prespecify family-held-out test sampling and connected-event clustering. Pair
the same markets across arms and systems. Report per-seed contrasts and
uncertainty over both training seeds and market families, describing uncertainty
with only a few seeds. Do not count generations as independent markets.
Historical evaluation cannot fully rule out pretrained outcome knowledge;
consider a prospective replication for a stronger generalization claim.

## Feasibility and staging

1. Audit 40-60 candidate market families for timestamped evidence availability,
   independently of target-model outputs. Current registered training rows do
   not contain this news field; factual packet construction is new work.
2. Use a separate development sample to validate relevance, time boundaries,
   prompt length and scoring. If estimating sample size from development effect
   variability, do not reuse those observations in the final test estimate.
3. Freeze a family-disjoint test set, inclusion rules, model/checkpoint roster,
   decode policy, seed aggregation, primary contrast and uncertainty method.
   Size the final test for a prespecified practically meaningful difference;
   do not promise power from an arbitrary market count.
4. Evaluate existing checkpoints first. This requires no new RL training and
   does not alter currently queued experiments.

## If the goal is to teach evidence use rather than audit the original training

That is a separate follow-up claim. Train matched arms from the same base with
the same market families, outcomes, optimizer, presentation budget and paired
seeds: (A) H only, (B) H plus timestamp-valid factual E, and (C) H plus reviewed
control text. Keep the outcome-based proper-score reward. Evaluate all arms on
the fresh fixed-H evidence design above, with train/development/test family and
time separation. This tests whether evidence-bearing training adds evidence
use beyond outcome training and extra text. It cannot retroactively establish
that the original history-only training learned the same skill.

Controlled synthetic signals with known likelihood ratios are another useful
mechanism diagnostic, but would support a controlled-task claim rather than
establish added forecasting value from real-world news. Keep that distinction.

## Outcomes to report regardless of direction

- Positive genuine-news benefit and positive trained-minus-base benefit, with
  weaker control-text effects: evidence consistent with improved news use.
- Similar genuine-news benefit before and after training: retained capability
  without demonstrated improvement from post-training.
- Better H-only accuracy with no added news benefit: consistent with improved
  use/calibration of market information; narrow the real-world claim accordingly.
- Negative news benefit: investigate evidence quality and calibration using the
  prespecified diagnostics; retain the result rather than changing the test.
