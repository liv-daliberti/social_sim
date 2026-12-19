| Model | Seed | Positive success Δ (pp) | Negative success Δ (pp) | Neutral unchanged Δ (pp) |
| --- | --- | --- | --- | --- |
| Qwen3-4B | 42 | -2.53 | +1.90 | +4.75 |
| Qwen3-4B | 43 | -0.95 | +2.53 | +4.75 |
| Qwen3-4B | 44 | -4.43 | +6.96 | +10.44 |
| Qwen3-4B | 45 | -4.43 | +5.06 | +18.67 |
| Qwen3-4B | 46 | -1.27 | +1.58 | +1.27 |
| Qwen3-8B | 42 | -1.58 | +1.27 | +4.75 |
| Qwen3-8B | 43 | -1.27 | +2.22 | +6.33 |
| Qwen3-8B | 44 | -0.95 | -0.95 | +6.33 |
| Qwen3-8B | 45 | -0.95 | +2.53 | +5.06 |
| Qwen3-8B | 46 | +0.00 | -0.95 | +8.23 |
| Qwen3-14B | 42 | -0.32 | +0.00 | +1.90 |
| Qwen3-14B | 43 | -0.63 | +1.58 | -0.32 |
| Qwen3-14B | 44 | -0.95 | +0.32 | +2.53 |

Positive/supportive success means p(supportive)>p(no evidence); negative/opposing success means p(opposing)<p(no evidence). Neutral refers to orthogonal/irrelevant information, not the no-evidence or repeated-price condition. Neutral unchanged means p(irrelevant)=p(no evidence), allowing only 1e-12 probability units for floating-point arithmetic. No substantive movement threshold is imposed. Each probability averages five sampled forecasts. All rates use 316 questions and the same model-specific base; each trained row is a separate 50-round seed. Changes are trained minus base in percentage points (pp). These conditions are evaluated separately, not disjoint categories of a common success count. Paired directional success requires supportive and opposing success on the same question and is not their average.

## Absolute rates and neutral movement

| Model | Seed | Positive success: base → trained (%) | Negative success: base → trained (%) | Neutral unchanged: base → trained (%) | Neutral mean absolute change: base → trained (pp) |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B | 42 | 78.16 → 75.63 | 56.96 → 58.86 | 17.09 → 21.84 | 9.98 → 8.94 |
| Qwen3-4B | 43 | 78.16 → 77.22 | 56.96 → 59.49 | 17.09 → 21.84 | 9.98 → 9.46 |
| Qwen3-4B | 44 | 78.16 → 73.73 | 56.96 → 63.92 | 17.09 → 27.53 | 9.98 → 7.88 |
| Qwen3-4B | 45 | 78.16 → 73.73 | 56.96 → 62.03 | 17.09 → 35.76 | 9.98 → 5.31 |
| Qwen3-4B | 46 | 78.16 → 76.90 | 56.96 → 58.54 | 17.09 → 18.35 | 9.98 → 9.24 |
| Qwen3-8B | 42 | 86.08 → 84.49 | 68.35 → 69.62 | 18.35 → 23.10 | 12.41 → 10.17 |
| Qwen3-8B | 43 | 86.08 → 84.81 | 68.35 → 70.57 | 18.35 → 24.68 | 12.41 → 9.65 |
| Qwen3-8B | 44 | 86.08 → 85.13 | 68.35 → 67.41 | 18.35 → 24.68 | 12.41 → 8.30 |
| Qwen3-8B | 45 | 86.08 → 85.13 | 68.35 → 70.89 | 18.35 → 23.42 | 12.41 → 9.99 |
| Qwen3-8B | 46 | 86.08 → 86.08 | 68.35 → 67.41 | 18.35 → 26.58 | 12.41 → 8.05 |
| Qwen3-14B | 42 | 89.87 → 89.56 | 72.47 → 72.47 | 32.91 → 34.81 | 7.55 → 6.74 |
| Qwen3-14B | 43 | 89.87 → 89.24 | 72.47 → 74.05 | 32.91 → 32.59 | 7.55 → 7.54 |
| Qwen3-14B | 44 | 89.87 → 88.92 | 72.47 → 72.78 | 32.91 → 35.44 | 7.55 → 6.81 |

This branch breakdown is descriptive and was requested after inspecting the paired endpoint. Exact neutrality is a stringent stability diagnostic sensitive to sampling and output precision; it is not a previously validated success criterion. The mean absolute neutral movement is provided alongside it: smaller values indicate greater stability. Existing p-values for paired success do not apply to these newly separated endpoints. No significance tests are added for this breakdown.
