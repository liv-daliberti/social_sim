| Model | Seed | Change in Brier | Change in paired directional success (pp) |
| --- | --- | --- | --- |
| Qwen3-4B | 42 | -0.006333 | +0.95 |
| Qwen3-4B | 43 | -0.006936 | +3.48 |
| Qwen3-4B | 44 | -0.012567 | +6.65 |
| Qwen3-4B | 45 | -0.014869 | +6.01 |
| Qwen3-4B | 46 | -0.004372 | +1.27 |
| Qwen3-8B | 42 | -0.004479 | +0.32 |
| Qwen3-8B | 43 | -0.007668 | +1.58 |
| Qwen3-8B | 44 | -0.008159 | -0.63 |
| Qwen3-8B | 45 | -0.006303 | +2.22 |
| Qwen3-8B | 46 | -0.007930 | +0.32 |
| Qwen3-14B | 42 | -0.001863 | +0.63 |
| Qwen3-14B | 43 | +0.000002 | +1.27 |
| Qwen3-14B | 44 | -0.000919 | +0.32 |

Changes are trained minus the same model’s base. Each row is a separate training seed at 50 rounds (400 optimizer updates). Negative Brier and positive directional-success changes indicate improvement. Brier uses 1,024 questions; paired directional success uses 316 questions. pp denotes percentage points, not relative percent. Five response samples are averaged within each evidence condition before scoring.

## Exploratory significance tests

| Model | Seed | Metric | Change [95% CI] | Raw p | Holm p (26 tests) |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B | 42 | Brier | -0.0063 [-0.0145, +0.0018] | 0.1259 | 1.0000 |
| Qwen3-4B | 42 | Directional (pp) | +0.95 [-2.56, +4.56] | 0.6362 | 1.0000 |
| Qwen3-4B | 43 | Brier | -0.0069 [-0.0158, +0.0020] | 0.1227 | 1.0000 |
| Qwen3-4B | 43 | Directional (pp) | +3.48 [+0.00, +7.24] | 0.0705 | 1.0000 |
| Qwen3-4B | 44 | Brier | -0.0126 [-0.0218, -0.0034] | 0.0079 | 0.1812 |
| Qwen3-4B | 44 | Directional (pp) | +6.65 [+1.55, +11.80] | 0.0121 | 0.2549 |
| Qwen3-4B | 45 | Brier | -0.0149 [-0.0252, -0.0047] | 0.0050 | 0.1290 |
| Qwen3-4B | 45 | Directional (pp) | +6.01 [+0.29, +11.85] | 0.0464 | 0.8359 |
| Qwen3-4B | 46 | Brier | -0.0044 [-0.0119, +0.0030] | 0.2434 | 1.0000 |
| Qwen3-4B | 46 | Directional (pp) | +1.27 [-1.89, +4.47] | 0.4641 | 1.0000 |
| Qwen3-8B | 42 | Brier | -0.0045 [-0.0096, -0.0010] | 0.0402 | 0.7647 |
| Qwen3-8B | 42 | Directional (pp) | +0.32 [-2.40, +3.03] | 0.8650 | 1.0000 |
| Qwen3-8B | 43 | Brier | -0.0077 [-0.0136, -0.0030] | 0.0072 | 0.1792 |
| Qwen3-8B | 43 | Directional (pp) | +1.58 [-1.73, +5.00] | 0.3819 | 1.0000 |
| Qwen3-8B | 44 | Brier | -0.0082 [-0.0145, -0.0030] | 0.0074 | 0.1792 |
| Qwen3-8B | 44 | Directional (pp) | -0.63 [-4.14, +2.92] | 0.7554 | 1.0000 |
| Qwen3-8B | 45 | Brier | -0.0063 [-0.0120, -0.0020] | 0.0166 | 0.3318 |
| Qwen3-8B | 45 | Directional (pp) | +2.22 [-0.91, +5.39] | 0.1790 | 1.0000 |
| Qwen3-8B | 46 | Brier | -0.0079 [-0.0144, -0.0027] | 0.0100 | 0.2200 |
| Qwen3-8B | 46 | Directional (pp) | +0.32 [-3.34, +4.05] | 0.9029 | 1.0000 |
| Qwen3-14B | 42 | Brier | -0.0019 [-0.0046, -0.0000] | 0.0853 | 1.0000 |
| Qwen3-14B | 42 | Directional (pp) | +0.63 [-1.86, +3.12] | 0.6614 | 1.0000 |
| Qwen3-14B | 43 | Brier | +0.0000 [-0.0001, +0.0001] | 0.9650 | 1.0000 |
| Qwen3-14B | 43 | Directional (pp) | +1.27 [-0.32, +3.11] | 0.1850 | 1.0000 |
| Qwen3-14B | 44 | Brier | -0.0009 [-0.0026, +0.0000] | 0.1358 | 1.0000 |
| Qwen3-14B | 44 | Directional (pp) | +0.32 [-2.39, +3.02] | 0.8638 | 1.0000 |

Exploratory two-sided paired, null-centered family-cluster bootstrap tests of zero mean change, with 100,000 resamples. Entire connected families are resampled (466 for Brier; 221 for directional updating), preserving within-family dependence and question weighting. Null samples subtract the observed mean difference from each bootstrap mean; p=(1+number of null samples at least as extreme in absolute value as the observed change)/(100,001). Confidence intervals are unadjusted 95% percentile family-bootstrap intervals; tests and intervals need not agree exactly. Holm adjustment covers all 26 comparisons (five 4B seeds, five 8B seeds, and three 14B seeds, each with two outcomes). The tests assume independent family clusters and are approximate, not exact randomized-experiment tests. Inference conditions on each fitted seed and saved response draws; it does not estimate training-seed variability. This post-hoc analysis does not correct for earlier sequential inspection or other explored outcomes. A nonsignificant result is not evidence of equivalence.
