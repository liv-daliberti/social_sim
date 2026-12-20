# Final-paper artifact audit

Reference: `forecasting-49.pdf`, SHA-256 `cd2e66a15c5b27044cea6d50bf3563f4b97cc0449d1735aebc378fb4705963ef`.

This inventories every numbered object in the supplied final PDF. It distinguishes matching printed cells, independently checked numerical authorities, configuration/design objects, and unresolved final-rendering or interval provenance. It does not certify a rebuilt final manuscript.

**23 tables, 9 figures; 98 numeric rows checked.** 96 match local table cells; 1 carries the known Table 22 correction and 1 carries the Table 21 rounding correction. Unexpected row mismatches: 0.

| Object | PDF page | Scope | Inspection / remaining issue |
| --- | ---: | --- | --- |
| Table 1: Separate fixed-history updating diagnostic | 8 | result | 3 printed numeric rows compared. Correct denominator to 316; disclose separate 50-round/five-seed runs. All nine effects independently reproduced. |
| Table 2: Descriptive coin-flip forecasts | 16 | result | 4 printed numeric rows compared.  |
| Table 3: Experiment 1 deployment roster | 18 | configuration | Input/source mapping checked. Requested repetitions are protocol quantities, not observed counts. |
| Table 4: Evidence-packet taxonomy | 19 | design | Input/source mapping checked.  |
| Table 5: Revision frequency and conditional magnitude | 22 | result | 9 printed numeric rows compared. Final printed bounds are 90%; original generator and saved authority carry 95%. Final 90% generation provenance is not established by matching local LaTeX. |
| Table 6: Finite-rule reversal with thinking on/off | 25 | result | 8 printed numeric rows compared. Saved summaries contain both ci90 and ci95. 80 scenarios; eight recurring mechanisms; unavailable answers remain failures. |
| Table 7: Relational-depth diagnostic | 26 | result | 4 printed numeric rows compared. Development-only diagnostic; 16 triples per rung. |
| Table 8: Coin City design | 27 | design | Input/source mapping checked.  |
| Table 9: Primary deployment settings and usable responses | 28 | configuration | 6 printed numeric rows compared. Numerical row comparison includes token limits and parse counts; provider settings differ across models. |
| Table 10: Zero-shot semantic-context forecasts | 30 | result | 6 printed numeric rows compared.  |
| Table 11: Arbitrary-label contrasts across 15 models | 30 | result | 15 printed numeric rows compared. Final 90% printed bounds differ from the original generator's ci_95 inputs; point estimates can be checked directly. |
| Table 12: Arbitrary-label regime probes | 33 | result | 7 printed numeric rows compared. Full activation reconstruction requires excluded tensors and model files; saved probe results are distributed. |
| Table 13: Fixed-window label-position intervention | 34 | result | 4 printed numeric rows compared. 88 fresh episodes; four primary tests; one-sided p-value bounds are printed in scientific notation. |
| Table 14: Generator-population robustness | 35 | result | 10 printed numeric rows compared. Final 90% printed bounds differ from the legacy generator's 95% source intervals. |
| Table 15: Training and transfer conditions | 37 | design | Input/source mapping checked.  |
| Table 16: Eight-seed transfer contrasts | 38 | result | 4 printed numeric rows compared. Both original 95% intervals and final 90% intervals independently reproduced from exact registered endpoint scores. |
| Table 17: Gain-change tracking | 40 | result | 4 printed numeric rows compared. Five seeds per arm; final table has 90% intervals and omits the base column, while the legacy generator emits 95% intervals and a base column. |
| Table 18: Historical-market training configuration | 42 | configuration | Input/source mapping checked.  |
| Table 19: Original 1,024-market test | 42 | result | 3 printed numeric rows compared. Three fitted seeds; final printed intervals are 90%, while original frozen comparisons also retain 95% bounds. |
| Table 20: 318-market Qwen3 scale comparison | 43 | result | 5 printed numeric rows compared. Distinct 318-market accuracy holdout; seeds 42–44; five forecasts averaged per question. |
| Table 21: Price-history ablation | 44 | result | 3 printed numeric rows compared. 1,024 markets, temperature-zero decoding; averaged per-seed Brier scores; no retraining for ablation. Correct Qwen3-32B with-price Brier from .1151 to .1150, independently reproduced from all 1,024 saved forecasts for each seed. |
| Table 22: Updating changes with confidence intervals | 44 | result | 3 printed numeric rows compared. Qwen3-14B supporting lower bound must be −1.92, not −1.96; all nine 95% intervals independently reproduced. |
| Table 23: Shared optimization configuration | 45 | configuration | Input/source mapping checked. Add an explicit exception for 50 rounds / 400 optimizer steps / seeds 42–46 in the updating diagnostic. |
| Figure 1: Descriptive coin-flip illustration | 1 | illustration | Input/source mapping checked. Illustrative graphic; empirical pooled mean is checked against 24 saved calls. |
| Figure 2: Prospective-updating procedure | 3 | schematic | Input/source mapping checked.  |
| Figure 3: Evidence-selective forecast revisions | 4 | result | Input/source mapping checked. Final embedded drawing differs from the released asset; exact final figure source is still needed. |
| Figure 4: Coin City prompt illustration | 4 | schematic | Input/source mapping checked. Final embedded drawing stream exactly matches the local asset. |
| Figure 5: Context effects across evidence depths | 6 | result | Input/source mapping checked. Final embedded drawing differs from the local asset; data/curve authority is released. |
| Figure 6: Representation patching | 5 | result | Input/source mapping checked. Development illustration uses the selected-window study; confirmatory inference is separately reported in Table 13. Final embedded drawing differs from the local asset. |
| Figure 7: Domain-by-structure transfer | 7 | result | Input/source mapping checked. Inline TikZ graphic; eight-seed numerical macros and Table 16 share registered endpoint scores. |
| Figure 8: Historical forecasting across scale | 9 | result | Input/source mapping checked. Final embedded drawing differs from the local asset; current generator and numerical authorities have dedicated tests. |
| Figure 9: Reference selection conditional on regime | 31 | result | Input/source mapping checked. Final caption specifies 90%; local generator reads ci_95 and its drawing differs. Recreating final 90% whiskers needs the final figure source or a new explicit 90% computation. |

## Exact inputs and commands

Run generators in a scratch copy: several legacy generators overwrite their default output files. Commands below identify implementations; they are not claims that legacy 95% generators reproduce the final 90% intervals.

### Table 1: Separate fixed-history updating diagnostic

`python release/reproduce_updating.py --data-root DATA --intervals`

- `paper/wcug_five_seed_updating_20261112.json` — SHA-256 `7ae7a5ec05956519f6063bc5906fddc1398f122fa9cc4e1139c14e0ec2b9dfdb`

### Table 2: Descriptive coin-flip forecasts

`python -m pytest -q paper/tests/test_result_claims.py -k figure1`

- `exp2_simulated_worlds/biased_news/data/coin_probe/coin_probe_2026-06-30.jsonl` — SHA-256 `3ea2ccdbe6d09521956a64b440a3f6b39d70e9668a7e952d57e238f83ca6c5d3`

### Table 3: Experiment 1 deployment roster

`Inspect Table 3 against the provider-specific agent configurations`

- `exp1_prospective/agent/run_forecast.py` — SHA-256 `4ab9282fdbc831e89301e29cedef18faafd680998373d47f04cff35fd5370b3d`

### Table 4: Evidence-packet taxonomy

`Inspect the nine packet slots and construction protocol`

- `exp1_prospective/data/counterfactuals/counterfactuals_2026-06-10.jsonl` — SHA-256 `6741be0afd69cb7a3e7e42b2ddf55719c6f93c495a77facea6b40eb1b8796d36`

### Table 5: Revision frequency and conditional magnitude

`python exp1_prospective/agent/audit_orthogonal_abstention.py`

- `exp1_prospective/data/results/orthogonal_abstention.json` — SHA-256 `13633db8e7cc65970f29c1fb600f02b4cf2e2f442853da0c3730cc544ec325cc`

### Table 6: Finite-rule reversal with thinking on/off

`python exp1_prospective/context_reversal/fresh/analyze.py --help`

- `exp1_prospective/context_reversal/results/fresh_evaluation_v1/disabled.json` — SHA-256 `7eb222532068cba972d8d434119aa10c01334a1552629b6e90b4a1b159859f6d`
- `exp1_prospective/context_reversal/results/fresh_evaluation_v1/enabled.json` — SHA-256 `7480291cceff0ab5550b47a7e927922e41f693087f5bb2e52b8334714dad4b5d`

### Table 7: Relational-depth diagnostic

`python exp1_prospective/context_reversal/ladder/make_table.py`

- `exp1_prospective/context_reversal/results/ladder_dev_v1/ladder_calibration.json` — SHA-256 `743de2a3a1cfed9751918dd03054fd05c7af1a71c731ef769055ca96cc94b0d0`

### Table 8: Coin City design

`Inspect the frozen design and simulator parameters`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/design/validation.json` — SHA-256 `a3bd35914ff108e21b283ed0eeef7446ff95e95b4e56975810e70f55b72bc2e5`

### Table 9: Primary deployment settings and usable responses

`python paper/generate_coin_city_split_figures.py --output-dir OUTPUT`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/analysis/multimodel_results.json` — SHA-256 `bddba9bdf11ccd2a25845a008e84c8a42fedb16f250c9460231b6ccc2997029d`

### Table 10: Zero-shot semantic-context forecasts

`python paper/generate_coin_city_split_figures.py --output-dir OUTPUT`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/analysis/multimodel_results.json` — SHA-256 `bddba9bdf11ccd2a25845a008e84c8a42fedb16f250c9460231b6ccc2997029d`

### Table 11: Arbitrary-label contrasts across 15 models

`python paper/generate_coin_city_symbol_context_tables.py`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/analysis/symbol_context_model_comparison_20260824.json` — SHA-256 `df2e8c5e1fbd119d2e57a7b9681ab78c074e3dfaa7f3dea1630c1bd693774d37`

### Table 12: Arbitrary-label regime probes

`python paper/generate_coin_city_probe_power_table.py`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/mechanistic_probe/qwen3_4b_symbol_probe_v2/probe_results.json` — SHA-256 `6739b82221107f38f9d5136bb4df8f6b8bf18ca8b95681af13d5602dd957180f`
- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/mechanistic_probe/qwen3_8b_symbol_probe_v2/probe_results.json` — SHA-256 `41cf77b81872738764940d0827fbedae6999b9c590ffee259577e47d291c25ff`
- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/mechanistic_probe/qwen3_14b_symbol_probe_v2/probe_results.json` — SHA-256 `b02aafe3a5d2012e1bafade81f2622b077bc9f9e74cd8209b30e471902ca45a2`
- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/mechanistic_probe/qwen2_5_32b_symbol_probe_v2/probe_results.json` — SHA-256 `6765f87631161e6d14dd85126a5565e4db2b09f8984b5a1b8725095e99984314`
- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/mechanistic_probe/qwen2_5_72b_symbol_probe_v2/probe_results.json` — SHA-256 `b5b003a0a3af99cbe27891b02ad26093e37df1db5952946512b85d48ad2fdad9`
- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/mechanistic_probe/llama3_1_8b_symbol_probe_v2/probe_results.json` — SHA-256 `642bbf474ed898823da3b977a5bb4c2fc3a5a515c483bbc2dce4565afb26afee`
- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/mechanistic_probe/llama3_1_70b_symbol_probe_v2/probe_results.json` — SHA-256 `b59ac310960620169f5e94d9c619156df59b40f7d4adf1b8b1c92a4e64499b94`

### Table 13: Fixed-window label-position intervention

`Inspect the preregistered fixed-window results and Holm-adjusted tests`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/mechanistic_probe/fixed_window_confirmation_v1/results.json` — SHA-256 `5fde9a435cb764d381edf09cde39d812977564e4760841138c56e21bd40d324b`

### Table 14: Generator-population robustness

`python paper/generate_coin_city_robustness_tables.py`

- `exp2_v2/biased_news/data/coin_city_population_075_040_sd010_v1/analysis/population_robustness_results_v1.json` — SHA-256 `8148579de6249449a29d45454728b118ac524b3bc6df3fea161d5d33c6c0eaa6`

### Table 15: Training and transfer conditions

`Inspect the training/evaluation domain-by-structure grid`

- `exp3_training_transfer/coin_city_structural/protocol/coin_city_structural_manifest.json` — SHA-256 `5c502fe0e8ca7465a3d78f06730ac77d9a8d5fb061d1eb63a303b8c2ee3849bf`

### Table 16: Eight-seed transfer contrasts

`python experiments/exp3_transfer/summarize.py --data-root DATA --out OUTPUT`

- `exp3_training_transfer/coin_city_structural/reports/qwen3_8b_step300_stochastic_eight_seed.json` — SHA-256 `82827fa74da9cf291350ceb35693a32ee9af44d909b8187b3fd8ab4a4413089e`
- `exp3_training_transfer/coin_city_structural/reports/qwen3_4b_step300_stochastic_eight_seed.json` — SHA-256 `72933b43e40b935068adcb9ee7c1821938a479982217f5a0fa6d65374d638078`

### Table 17: Gain-change tracking

`python paper/generate_exp3_diagnostic_tables.py`

- `exp3_training_transfer/overnight_diagnostics_20260921/evidence_use/analysis_ext/summary.json` — SHA-256 `4614641e0666553f0fcef8ba012fc3fab1aac1e43b81a37921ae7372c0dcfa70`

### Table 18: Historical-market training configuration

`Inspect frozen split counts and training/evaluation settings`

- `exp3_training_transfer/polymarket/data/exp3b_registered/manifest.json` — SHA-256 `91ee617aff7e8629ed2d17fd7165d80c01e4c78384ef4520e9d184ef8618de6d`

### Table 19: Original 1,024-market test

`python experiments/exp4_markets/summarize.py --data-root DATA --out OUTPUT`

- `exp3_training_transfer/polymarket/reports/exp3b_locked_test_j30505540.summary.json` — SHA-256 `f003ea5218fc1f7dccc461707a2a0b2d152fe85cbfe31df8ea1131f60d043b1a`
- `exp3_training_transfer/polymarket/reports/exp3b_qwen3_8b_locked_test_j30856250.summary.json` — SHA-256 `ef0cea8a35b1fe44876ea379f80706e8fda0ded911ceba09b9121b630c4b82a3`
- `exp3_training_transfer/polymarket/reports/exp3b_llama3_1_8b_locked_test_j30856254.summary.json` — SHA-256 `41169ee8937302d14a4e708ba4fd68c67fcdb815643bc8629aea2ed73e886a8c`

### Table 20: 318-market Qwen3 scale comparison

`python paper/generate_exp4_scale_figure.py`

- `exp3_training_transfer/polymarket/reports/exp4_scale_latest.summary.json` — SHA-256 `d8a6361b86a0aad2d8d15216383fe48e0d74c05a2dc4e7a9e3e83596d51473c8`
- `exp3_training_transfer/polymarket/reports/exp4_scale_qwen3_32b_stochastic_j30913533.summary.json` — SHA-256 `408ef7bb125ecd25b30c55b11a7ce57f5ee4fae00769da9469c0fb4c4fd919ab`

### Table 21: Price-history ablation

`python experiments/exp4_markets/summarize.py --data-root DATA --out OUTPUT`

- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_1_7b_test1024_greedy_no_price_j31509808.summary.json` — SHA-256 `3b0e9b24b0f138661f5a32fef7b0bd7cabcfdba1221b7b15902ab8de121ad279`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_1_7b_test1024_greedy_with_price_j31509808.summary.json` — SHA-256 `540b13cc9aedccbf9df547685ca93e27325941b86039998972d7f0fd583e334b`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_14b_test1024_greedy_no_price_j31509810.summary.json` — SHA-256 `f3811141f6a435a6ff302701fdb9e086618b7b305c07924ffe9ca25171e7e4de`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_14b_test1024_greedy_with_price_j31509810.summary.json` — SHA-256 `dddbe3dc68c9b688ad1eebcb67338b616c1c965e300d90dcef650d7a09ae302f`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_32b_test1024_greedy_no_price_j31509811.summary.json` — SHA-256 `493fef2b198f5f7323a61e6260582c12deb098c11749fadfc4202380804c8eb1`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_32b_test1024_greedy_with_price_j31509811.summary.json` — SHA-256 `f50dfb5d105efca6d2fe3ff16f765c404e45d1553b62274f38f58c1df22ceeac`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_1_7b_test1024_greedy_no_price_j31509808.jsonl` — SHA-256 `de6369042b29c6679266c677769eb448dc80bb430a78f559a78b01e7e5bb57bb`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_1_7b_test1024_greedy_with_price_j31509808.jsonl` — SHA-256 `e6099b8c3d679e5de4294704c7f318035f5a551a18811a25402134d33857d87c`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_14b_test1024_greedy_no_price_j31509810.jsonl` — SHA-256 `b3c5f90ee44b6dcc3f667e0a32bf9e6fb8432b7838b0fee46ceed81ce652da85`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_14b_test1024_greedy_with_price_j31509810.jsonl` — SHA-256 `3125ff047f6e776ca3fbd13f17d3667d6e8ced5dd675f504aa648edea7881539`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_32b_test1024_greedy_no_price_j31509811.jsonl` — SHA-256 `7ab39e736e09c44efdcdac173ef2bf1f29fa0e511d9be4c3387a986583e6095e`
- `exp3_training_transfer/polymarket/reports/exp4_price_ablation_qwen3_32b_test1024_greedy_with_price_j31509811.jsonl` — SHA-256 `c8c07d9d97235493c6989281fe07cd0bdb423b7c22db4b4a7a91bb7503e6aff8`

### Table 22: Updating changes with confidence intervals

`python release/reproduce_updating.py --data-root DATA --intervals`

- `paper/wcug_five_seed_updating_20261112.json` — SHA-256 `7ae7a5ec05956519f6063bc5906fddc1398f122fa9cc4e1139c14e0ec2b9dfdb`

### Table 23: Shared optimization configuration

`Inspect trainer arguments and updating completion receipts`

- `exp3_training_transfer/polymarket/scripts/polymarket_rl.sh` — SHA-256 `30875fdcfbbc3b666ad424975ae6e91ed3927a22f3957277172010c5e69ca58a`

### Figure 1: Descriptive coin-flip illustration

`python -m pytest -q paper/tests/test_result_claims.py -k figure1`

- `exp2_simulated_worlds/biased_news/data/coin_probe/coin_probe_2026-06-30.jsonl` — SHA-256 `3ea2ccdbe6d09521956a64b440a3f6b39d70e9668a7e952d57e238f83ca6c5d3`

### Figure 2: Prospective-updating procedure

`Inspect the three evidence branches and fixed-history protocol`

- `exp1_prospective/data/counterfactuals/counterfactuals_2026-06-10.jsonl` — SHA-256 `6741be0afd69cb7a3e7e42b2ddf55719c6f93c495a77facea6b40eb1b8796d36`

### Figure 3: Evidence-selective forecast revisions

`python paper/generate_figures.py`

- `exp1_prospective/data/results/clustered_movement_uncertainty.json` — SHA-256 `0d69cc3ede8d9bb46376435c55669ad01c13156fa4f8922e0705181f4c2ac7f7`
- `exp1_prospective/data/results/orthogonal_abstention.json` — SHA-256 `13633db8e7cc65970f29c1fb600f02b4cf2e2f442853da0c3730cc544ec325cc`
- `exp1_prospective/data/results/threshold_robustness.json` — SHA-256 `3feeb38d0ea4f6877804f92587c7e88b869fcc92b8bc759ab65a4589b28ebae2`

### Figure 4: Coin City prompt illustration

`python paper/generate_coin_city_prompt_stack_figure.py`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/design/episodes.jsonl` — SHA-256 `c1d9ea5a2ae17010f7d34ce11bc02b4d1bf7bfed462b0f81b64495c994db3f5f`
- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/design/scoring_key.jsonl` — SHA-256 `030c761560e3212be1327687f6719b7a47dd48ef495539af2b339d8727a9928f`

### Figure 5: Context effects across evidence depths

`python paper/generate_coin_city_split_figures.py --output-dir OUTPUT`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/analysis/multimodel_results.json` — SHA-256 `bddba9bdf11ccd2a25845a008e84c8a42fedb16f250c9460231b6ccc2997029d`
- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/analysis/symbol_context_model_comparison_20260824.json` — SHA-256 `df2e8c5e1fbd119d2e57a7b9681ab78c074e3dfaa7f3dea1630c1bd693774d37`

### Figure 6: Representation patching

`python paper/generate_coin_city_patch_swap_figure.py --output-dir OUTPUT --model qwen3_14b`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/mechanistic_probe/qwen3_14b_symbol_relational_v2/relational_probe_results.json` — SHA-256 `249a07a54ddd1fe8478eea40a127cf421c8d92926d6b9ec8e8ad997f96bbba78`

### Figure 7: Domain-by-structure transfer

`python experiments/exp3_transfer/summarize.py --data-root DATA --out OUTPUT`

- `exp3_training_transfer/coin_city_structural/reports/qwen3_8b_step300_stochastic_eight_seed.json` — SHA-256 `82827fa74da9cf291350ceb35693a32ee9af44d909b8187b3fd8ab4a4413089e`

### Figure 8: Historical forecasting across scale

`python paper/generate_exp4_scale_figure.py`

- `exp3_training_transfer/polymarket/reports/exp4_scale_latest.summary.json` — SHA-256 `d8a6361b86a0aad2d8d15216383fe48e0d74c05a2dc4e7a9e3e83596d51473c8`
- `exp3_training_transfer/polymarket/reports/exp4_scale_qwen3_32b_stochastic_j30913533.summary.json` — SHA-256 `408ef7bb125ecd25b30c55b11a7ce57f5ee4fae00769da9469c0fb4c4fd919ab`

### Figure 9: Reference selection conditional on regime

`python paper/generate_coin_city_reference_selection_figure.py`

- `exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4/analysis/reference_selection_results.json` — SHA-256 `804ec483340e91cd5fe5ef481840a6669473d3d1c74223b9b27b2417d666edde`

## Remaining before final-paper certification

- Actual final LaTeX source is required to apply corrections and rebuild the supplied final version.
- Tables 1/22 and the main-text updating paragraph need 316 eligible questions, the corrected CI bound and separate training-budget disclosure.
- Table 21 and its paragraph need Qwen3-32B with-price Brier 0.1150; saved per-question forecasts reproduce 0.11504794376627724. The older local source is corrected; the supplied final PDF is not.
- Several final 90% intervals cannot be regenerated by the legacy 95% generators without an explicit final-analysis procedure; matching printed LaTeX alone is insufficient.
- Five compared final figure streams differ from local assets; exact final rendering requires the final source/assets. Numerical error must not be inferred from a drawing-stream mismatch.
