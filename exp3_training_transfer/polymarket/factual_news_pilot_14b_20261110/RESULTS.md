# Factual-news pilot

Positive value means news reduced Brier error. Brier uses the mean of five draws; any invalid draw penalizes the task with loss 1.

| Model | Checkpoint | No news | With news | Value of news | Equal-packet value |
|---|---|---:|---:|---:|---:|
| 14b | base | 0.130452 | 0.242209 | -0.111758 | -0.132362 |
| 14b | round50_seed42 | 0.130452 | 0.257943 | -0.127491 | -0.148095 |

14b: training change in news value -0.015733; equal-packet change -0.015733.


Exploratory only: nine markets, three shared news events, one training seed per model. No population claim or significance test. Source editions retrieved retrospectively; historical revision risk is not eliminated. See analysis.json for every market and packet.
