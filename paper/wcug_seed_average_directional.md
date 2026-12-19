| Model | Seeds | Brier Δ [95% CI] | Positive success Δ [95% CI] | Negative success Δ [95% CI] | Neutral unchanged Δ [95% CI] |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B | 5 | -0.00902 [-0.01733, -0.00064] | -2.72 [-5.32, -0.06] | +3.61 [+0.49, +6.81] | +7.97 [+4.70, +11.23] |
| Qwen3-8B | 5 | -0.00691 [-0.01251, -0.00261] | -0.95 [-2.53, +0.48] | +0.82 [-1.90, +3.65] | +6.14 [+3.39, +9.02] |
| Qwen3-14B | 3 | -0.00093 [-0.00226, -0.00002] | -0.63 [-1.96, +0.62] | +0.63 [-1.19, +2.58] | +1.37 [-0.86, +3.58] |

All changes are trained minus base. Brier changes are in Brier-score units; all other effects and intervals are in percentage points (pp). Results average seeds 42–46 for Qwen3-4B/8B and 42–44 for Qwen3-14B, at 50 training rounds. Positive success means increasing YES probability after supportive evidence; negative success means decreasing it after opposing evidence. Neutral unchanged means no movement after irrelevant evidence, allowing only 1e-12 probability units for floating-point arithmetic. Lower Brier and larger success/unchanged rates indicate improvement; smaller neutral absolute movement indicates improvement. Each evidence condition’s probability averages five sampled forecasts before scoring; historical Brier uses one greedy forecast per question.

## Complementary measures

| Model | Seeds | Neutral absolute movement Δ [95% CI] | Paired directional success Δ [95% CI] |
| --- | --- | --- | --- |
| Qwen3-4B | 5 | -1.81 [-2.85, -0.80] | +3.67 [+0.24, +7.19] |
| Qwen3-8B | 5 | -3.18 [-4.43, -2.07] | +0.76 [-2.11, +3.69] |
| Qwen3-14B | 3 | -0.51 [-1.13, +0.14] | +0.74 [-1.32, +2.91] |

For each question, score each training seed separately, average its metric across seeds, and subtract the same model’s base metric. Compute the question-weighted mean of these paired differences. The 95% percentile intervals use 100,000 bootstrap resamples of connected market families: 466 families over 1,024 questions for Brier, and 221 families over 316 questions for updating. Each family is resampled jointly across all seeds, models, and branches within its cohort. This preserves shared-question, shared-base, and within-family dependence. Intervals are conditional on the observed training seeds and saved forecasts: they do not include uncertainty over new training runs. They are exploratory, unadjusted for multiple comparisons or sequential inspection, and are not averages of per-seed confidence limits. The branch-specific breakdown is post-hoc. Exact-neutrality rates are sensitive to sampling/output precision; the average absolute neutral movement is supplied as a complementary stability measure.

## Paired tests for seed-averaged effects

| Model | Outcome | Change [95% CI] | Raw p | Holm p (12 tests) |
| --- | --- | --- | --- | --- |
| Qwen3-4B | Brier | -0.00902 [-0.01733, -0.00064] | 0.03541 | 0.28328 |
| Qwen3-4B | Positive success (pp) | -2.72 [-5.32, -0.06] | 0.04380 | 0.30660 |
| Qwen3-4B | Negative success (pp) | +3.61 [+0.49, +6.81] | 0.02589 | 0.23301 |
| Qwen3-4B | Neutral unchanged (pp) | +7.97 [+4.70, +11.23] | 0.00001 | 0.00012 |
| Qwen3-8B | Brier | -0.00691 [-0.01251, -0.00261] | 0.00976 | 0.09760 |
| Qwen3-8B | Positive success (pp) | -0.95 [-2.53, +0.48] | 0.22014 | 1.00000 |
| Qwen3-8B | Negative success (pp) | +0.82 [-1.90, +3.65] | 0.56779 | 1.00000 |
| Qwen3-8B | Neutral unchanged (pp) | +6.14 [+3.39, +9.02] | 0.00002 | 0.00022 |
| Qwen3-14B | Brier | -0.00093 [-0.00226, -0.00002] | 0.08978 | 0.53867 |
| Qwen3-14B | Positive success (pp) | -0.63 [-1.96, +0.62] | 0.34128 | 1.00000 |
| Qwen3-14B | Negative success (pp) | +0.63 [-1.19, +2.58] | 0.52334 | 1.00000 |
| Qwen3-14B | Neutral unchanged (pp) | +1.37 [-0.86, +3.58] | 0.23318 | 1.00000 |

P-values test zero mean trained-minus-base change using a two-sided, null-centered paired family bootstrap with the same 100,000 resamples. Subtract the observed change from each bootstrap mean to construct the approximate null distribution; p=(1+number of null samples with absolute magnitude at least as large as the observed change)/100001. Holm correction covers the 12 displayed model-by-outcome tests (three models × four outcomes). It does not correct for earlier sequential inspection, choice of outcomes after observing results, or all other tests in this project. These tests condition on the observed training seeds and saved responses; they do not support inference over new training seeds. Percentile confidence intervals and null-centered tests are different bootstrap constructions and need not agree at the .05 boundary. Complementary paired-success and neutral-movement p-values are stored separately as unadjusted exploratory results and are not part of the 12-test correction. A nonsignificant result is not evidence of equivalence.
