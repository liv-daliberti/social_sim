# Overleaf checklist for forecasting-49.pdf

Page numbers refer to the supplied 45-page final PDF. The available local LaTeX
predates it. Apply these edits in the actual Overleaf source, then export the
revised source, figures and compiled PDF for the release checks.

| Location | Required edit |
| --- | --- |
| Page 8, Table 1 caption | Change **318 held-out questions** to **316 eligible held-out questions**. |
| Page 9, updating-results paragraph | Change **Across 318 held-out questions** to **Across 316 eligible held-out questions in these separate 50-round runs**. |
| Page 44, E.6 opening | Describe 316 eligible questions from the 318-market holdout, after two input-only exclusions: an already-resolved context and contradictory resolution criteria. |
| Page 44, Table 22, Qwen3-14B / Raise if supporting | Change **−0.63 [−1.96, +0.62]** to **−0.63 [−1.92, +0.62]** percentage points. |
| Page 44, Table 21, Qwen3-32B / Trained with prices | Change **.1151** to **.1150**, and make the same correction in the nearby prose. The saved matched with-price rerun gives 0.11504794376627724; independently recomputed raw forecasts agree using the registered 10⁻⁶ probability clamp. The older local appendix is corrected. |
| Pages 8–9, updating heading, introduction, Table 1 caption and takeaway | Explicitly identify a **separate 50-round, five-seed updating diagnostic**, using seeds 42–46. These are different fitted checkpoints from the 300-round, three-seed accuracy runs. |
| Page 44, E.6 methods | Add the scoring, bootstrap and material-review disclosures below. |
| Page 45, shared-training description / Table 23 | State the updating exception: **50 rounds, 400 optimizer updates, seeds 42–46**. Keep the 300-round schedule for the accuracy study. |

Keep **318** for the separate accuracy-scale holdout, Figure 8 and Table 20.
Do not globally replace that number.

## Paste-ready methods additions

> We compared Qwen3-4B, Qwen3-8B and Qwen3-14B base models with separate
> post-training runs stopped at 50 rounds, using seeds 42–46. These updating
> checkpoints differ from the 300-round, three-seed checkpoints used for the
> forecasting-accuracy results. Each condition uses the mean of five sampled
> forecasts before scoring. The hypothetical evidence materials were generated
> and reviewed by models; they did not undergo independent human validation.

> Supporting success requires a strict increase, opposing success a strict
> decrease, and irrelevant stability an absolute change at most 10⁻¹² from
> the no-news forecast. We average the success indicators across the five
> fitted seeds and subtract the corresponding base indicator for each question.
> Effects are question-weighted means. Unadjusted 95% percentile intervals use
> 100,000 paired bootstrap resamples of 221 connected market families, preserving
> questions, branches, models and seeds within each sampled family. These
> exploratory intervals condition on the fitted seeds and saved forecasts; they
> do not include uncertainty over new training runs or multiplicity adjustment.

Suggested takeaway qualification:

> The updating diagnostic uses separate, shorter-budget training runs, so it
> does not directly test evidence updating in the checkpoints used for the
> accuracy results.

See [final_version_corrections.md](https://github.com/liv-daliberti/social_sim/blob/main/paper/final_version_corrections.md) for the fuller
replacement text and generated corrected Tables 1/22.

## Reproducibility handoff, separate from definite text corrections

- Export the exact final figure assets. The compared local assets for Figures
  3, 5, 6, 8 and 9 differ from the embedded drawing commands in the final PDF;
  Figure 4 matches. A drawing mismatch alone does not establish numerical error.
- Supply the procedure producing the final **90%** intervals. Several legacy
  generators read **95%** bounds, including Figure 9 and Tables 5, 11, 14 and 17.
  The [artifact audit](https://github.com/liv-daliberti/social_sim/blob/main/paper/FINAL_ARTIFACT_AUDIT.md) records the object-specific scope.
  Do not relabel or mechanically rescale interval endpoints. The eight-seed
  transfer 90% intervals and updating 95% intervals already reproduce independently.
- Compile the revised final manuscript and check references, numbering, page
  limits, bold significance markers and artifact links.

The artifact audit covers all 23 tables and nine figures. Its 98 numeric-row
comparisons match the local table cells except the two documented corrections.
Matching printed cells does not independently certify every confidence bound.
