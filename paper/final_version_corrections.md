# Corrections for the supplied final paper

Reference: `/n/fs/resemble/forecasting-49.pdf` (SHA-256
`cd2e66a15c5b27044cea6d50bf3563f4b97cc0449d1735aebc378fb4705963ef`).
The local `main.tex` and `appendix.tex` predate this PDF and do not contain its
updating section. Apply the replacements below to the final LaTeX/Overleaf
source. The updating corrections do not change frozen forecasts or updating point estimates.
The complete page-by-page handoff, including the additional Table 21 rounding
correction, is in [OVERLEAF_CHECKLIST.md](OVERLEAF_CHECKLIST.md).

## 1. Correct the updating denominator

In Table 1's caption (PDF p. 8), replace **“318 held-out questions”** with
**“316 eligible held-out questions”**. The 318-market scale-accuracy holdout in
Experiment 4 and Appendix E.4 remains correct. Also change the page 9 updating
paragraph from “Across 318 held-out questions” to “Across 316 eligible held-out
questions in these separate 50-round runs”.

Replace the opening paragraph of Appendix E.6 (PDF p. 44) with:

> We applied the evidence-update design from Experiment 1 (App. B) to 316
> eligible questions from the 318-market Experiment 4 scale holdout. Two
> questions were excluded before model evaluation under an input-only rule:
> one original context already determined the target outcome, and the other
> contained conflicting resolution criteria. For each retained question, we
> held the question and market history fixed and varied only the new evidence.

The accepted plans contain 316 distinct question IDs, 221 connected market
families and five branches per question (1,580 prompts per system). The two
input exclusions are recorded in
`exp3_training_transfer/polymarket/fixed_history/artifacts/reviewed_materials_20261106/exclusions.json`.
They were selected from original inputs, not from forecast quality.

## 2. Correct one confidence bound in Table 22

For **Qwen3-14B, “Raise if supporting”**, replace
`−0.63 [−1.96, +0.62]` with **`−0.63 [−1.92, +0.62]`**.
The saved unrounded lower bound is −1.9195046439628483 percentage points.
The point estimate is unchanged, and the interval still includes zero.

The corrected table bodies are generated from the saved five-seed analysis:

```bash
python paper/generate_final_updating_tables.py
```

Use `tables/final_updating_main.tex` for Table 1 and
`tables/final_updating_intervals.tex` for Table 22. Their first comments record
the source-analysis checksum. Table numbers remain controlled by the final
manuscript, not by these table bodies.

## 3. Disclose the separate updating training runs

Append this paragraph in E.6 after the opening paragraph:

> We compared Qwen3-4B, Qwen3-8B and Qwen3-14B base models with separate
> post-training runs stopped at 50 rounds, using seeds 42–46. These updating
> checkpoints differ from the 300-round, three-seed checkpoints used for the
> forecasting-accuracy results. Each condition uses the mean of five sampled
> forecasts before scoring. The hypothetical evidence materials were generated
> and reviewed by models; they did not undergo independent human validation.

The final PDF currently says “their post-trained counterparts” without this
budget distinction. That could imply the accuracy and updating tables evaluate
the same fitted checkpoints. The completion receipts establish 50 rounds and
400 optimizer steps for the updating runs.

Also add **“in a separate 50-round, five-seed updating diagnostic”** to the
Table 1 caption and the paragraph introducing it. Qualify its heading as
**“Directional updating after a separate 50-round post-training diagnostic”**
so the claim is scoped to the checkpoints actually evaluated. For example:

> Entries show the change from base models in a separate 50-round,
> five-seed updating diagnostic on 316 eligible questions with market history
> fixed. Bold entries have unadjusted 95% confidence intervals excluding zero.

If the intended claim is specifically about the *same* checkpoints as the
300-round accuracy experiment, text changes alone cannot support it: the
corresponding updating forecasts would need to be collected and analyzed.

## 4. Specify scoring and interval scope in E.6

Keep the existing directional definitions, and add:

> An irrelevant-evidence forecast counts as unchanged when its absolute
> difference from the no-news forecast is at most 10⁻¹². We calculate each
> fitted seed's success indicators after averaging the five forecasts within
> each condition, average the indicators across the five training seeds, and
> subtract the corresponding base-model indicator for each question. Reported
> effects are question-weighted means of these paired differences. The 95%
> percentile intervals use 100,000 paired bootstrap resamples of the 221
> connected market families, preserving questions, branches, models and seeds
> within each sampled family. These exploratory intervals condition on the
> fitted training seeds and saved forecasts; they do not include uncertainty
> over new training runs and are not adjusted for multiple comparisons.

This prevents the seed average from being read as a training-seed bootstrap.
It also states the exact stability rule and the dependence between observations.

## Reproduction and what remains

The following check independently reproduces all nine changes and intervals,
including the corrected 14B bound, from the released saved forecasts:

```bash
OPENBLAS_NUM_THREADS=1 python release/reproduce_updating.py --intervals
```

These corrections leave the reported Table 1 point estimates intact. The two
numerical corrections preserve their original interval classifications. The
training-budget disclosure narrows the interpretation to the actual updating
diagnostic; it should not be presented as a direct evaluation of the longer
accuracy-training runs.

The final LaTeX source is still needed to apply these changes to the final PDF
and check the complete revised manuscript. The old local manuscript's tests
provide checks for that local source; they do not certify identity with the
supplied final PDF.

## 5. Correct Table 21 rounding and finish the final-source handoff

On PDF page 44, change Qwen3-32B's with-price Brier from `.1151` to `.1150`,
both in Table 21 and the adjacent prose. The matched with-price summary gives
0.11504794376627724, which independent recomputation from all 1,024 saved
forecasts per seed reproduces under the registered scoring rule (including its
10⁻⁶ probability clamp). The older local appendix has been corrected.

Page 45's shared training configuration should explicitly except the separate
50-round, 400-optimizer-step, seeds-42–46 updating diagnostic.

The user will apply final-paper changes in Overleaf. The complete
[artifact audit](https://github.com/liv-daliberti/social_sim/blob/main/paper/FINAL_ARTIFACT_AUDIT.md) maps all 23 tables and nine figures,
checks 98 numeric rows, and distinguishes exact printed-cell agreement from
unresolved final-figure and 90%-interval provenance. Export final source/assets
so those remaining reproduction items can be closed before versioning.
