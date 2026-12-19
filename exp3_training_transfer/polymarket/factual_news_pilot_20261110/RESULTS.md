# Factual-news pilot

Positive value means news reduced Brier error. Brier uses the mean of five draws; any invalid draw penalizes the task with loss 1.

| Model | Checkpoint | No news | With news | Value of news | Equal-packet value |
|---|---|---:|---:|---:|---:|
| 4b | base | 0.161404 | 0.267156 | -0.105752 | -0.145617 |
| 4b | round50_seed42 | 0.168337 | 0.234801 | -0.066464 | -0.097776 |

4b: training change in news value +0.039288; equal-packet change +0.047840.

| 8b | base | 0.143233 | 0.149520 | -0.006287 | -0.006131 |
| 8b | round50_seed42 | 0.143267 | 0.142820 | +0.000447 | +0.000603 |

8b: training change in news value +0.006734; equal-packet change +0.006734.


Exploratory only: nine markets, three shared news events, one training seed per model. No population claim or significance test. Source editions retrieved retrospectively; historical revision risk is not eliminated. See analysis.json for every market and packet.
