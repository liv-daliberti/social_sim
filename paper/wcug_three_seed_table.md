| Model | Training seeds | Change in Brier, Trained − base | Change in paired directional success, Trained − base (pp) |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 3 | −0.0086 | +3.69 |
| Qwen3-8B | 3 | −0.0068 | +0.42 |
| Qwen3-14B | 3 | −0.0009 | +0.74 |

Changes are trained minus base, averaged over training seeds 42–44 after 50 rounds (400 optimizer updates). Negative Brier changes indicate improved accuracy; positive paired directional success changes indicate improved updating. Directional-success changes are percentage points (pp), not relative percentages. Brier uses the same 1,024 held-out questions as Experiment 4; paired directional success uses 316 questions from its separate model-size comparison set. Paired success requires both an increase under supportive evidence and a decrease under opposing evidence relative to no added evidence. Five sampled forecasts are averaged within each evidence condition before computing metrics; metrics are then averaged across training seeds.
