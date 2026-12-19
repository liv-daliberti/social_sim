"""Regression checks tying main-paper numerical claims to frozen artifacts."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import pytest

from paper.manuscript_checks import (
    active_source,
    compact as compact_tex,
    table_source,
    row_values,
    assert_rounded_values,
)
from paper.verify_transfer_table import recompute as recompute_transfer


ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text())


def close(actual: float, expected: float, tolerance: float = 5e-10) -> None:
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance)


def compact(relative: str) -> str:
    return compact_tex(active_source(ROOT / relative))


def test_figure1_probe_means_recompute_from_raw_calls() -> None:
    path = ROOT / (
        "exp2_simulated_worlds/biased_news/data/coin_probe/"
        "coin_probe_2026-06-30.jsonl"
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [row for row in rows if not row.get("_meta")]
    expected = {
        "gpt-5.4": 0.64375,
        "claude-opus-4-8": 0.68125,
        "DeepSeek-V4-Pro": 0.7125,
    }
    assert len(rows) == 24
    for model, mean in expected.items():
        values = [row["p_heads"] for row in rows if row["model"] == model]
        assert len(values) == 8
        close(statistics.mean(values), mean)

    # The per-deployment means moved from a main-text sentence into the
    # appendix probe table; main text now cites only the pooled average.
    assert "$P(H)\\approx0.68$" in compact("paper/main.tex")
    appendix = compact("paper/appendix.tex")
    for cell in ("$.644$", "$.681$", "$.712$"):
        assert cell in appendix, cell


def test_experiment1_headline_values_match_clustered_artifacts() -> None:
    clustered = load_json(
        "exp1_prospective/data/results/clustered_movement_uncertainty.json"
    )["per_model"]
    thresholds = load_json("exp1_prospective/data/results/threshold_robustness.json")[
        "per_model"
    ]
    models = (
        "claude-opus-4-8",
        "gpt-5.4",
        "DeepSeek-V4-Pro",
        "llama3.3:70b",
        "llama3.1:70b",
        "qwen2.5:72b",
        "qwen2.5:32b",
        "qwen2.5:14b",
        "llama3.1:8b",
    )

    n_updates = sum(
        clustered[model]["absolute_revision"][direction]["n_records"]
        for model in models
        for direction in ("pro_H1", "anti_H1", "orthogonal")
    )
    assert n_updates == 30_094

    llama = clustered["llama3.1:8b"]["sensitivity_ratio"]
    claude = clustered["claude-opus-4-8"]["sensitivity_ratio"]
    close(llama["estimate"], 1.9455053847945423)
    close(llama["ci_low"], 1.8397096589764088)
    close(llama["ci_high"], 2.057986762547885)
    close(claude["estimate"], 24.03626290200292)
    close(claude["ci_low"], 17.21112195569617)
    close(claude["ci_high"], 36.324802728462835)
    assert all(clustered[model]["sensitivity_ratio"]["ci_low"] > 1 for model in models)

    ehc3 = [
        thresholds[model]["EHC"]["thresholds"]["3"][
            "market_macro_directional_correctness"
        ]
        for model in models
    ]
    close(min(ehc3), 0.8874909688013136)
    close(max(ehc3), 0.9903234483694254)

    frontier = ("claude-opus-4-8", "gpt-5.4", "DeepSeek-V4-Pro")
    unconditional = [
        thresholds[model]["EHC"]["thresholds"]["0"][
            "market_macro_directional_correctness"
        ]
        for model in frontier
    ]
    omitted = [thresholds[model]["EHC"]["below_3pp_fraction"] for model in frontier]
    assert round(100 * min(unconditional), 1) == 97.3
    assert round(100 * max(unconditional), 1) == 98.4
    assert round(100 * min(omitted), 1) == 6.9
    assert round(100 * max(omitted), 1) == 18.1

    # The table reports selectivity as two separable components rather than the
    # single unconditional ratio, so guard the decomposition and its identity.
    selectivity = load_json("exp1_prospective/data/results/orthogonal_abstention.json")[
        "per_model"
    ]
    group = load_json("exp1_prospective/data/results/group_contrast.json")["per_model"]
    assert set(selectivity) == set(group) == set(models)
    for model in models:
        entry = selectivity[model]
        close(
            entry["sensitivity_given_move"]["estimate"]
            * entry["abstention_factor"]["estimate"],
            entry["sensitivity"]["estimate"],
            tolerance=1e-9,
        )
        # "every market-clustered 95% interval excluding one"
        assert entry["sensitivity_given_move"]["ci_lower"] > 1
        close(
            group[model]["sens_move"],
            entry["sensitivity_given_move"]["estimate"],
            tolerance=5e-5,
        )
    # The frozen and re-enumerated lineages disagree for the models whose
    # aggregate carries runs the enumeration misses; selectivity_robustness.json
    # owns that reconciliation, so pin each lineage to the value it records
    # rather than asserting the two agree.
    robust = load_json("exp1_prospective/data/results/selectivity_robustness.json")[
        "per_model"
    ]
    for model in models:
        assert (
            round(selectivity[model]["sensitivity"]["estimate"], 2)
            == robust[model]["reproduced_sensitivity_ratio"]
        ), model
        assert (
            round(clustered[model]["sensitivity_ratio"]["estimate"], 3)
            == robust[model]["frozen_sensitivity_ratio"]
        ), model

    def spread(values, digits):
        return round(min(values), digits), round(max(values), digits)

    held = [selectivity[model]["orth_abstention"]["estimate"] for model in models]
    held_directional = [
        selectivity[model]["dir_abstention"]["estimate"] for model in models
    ]
    moved = [
        selectivity[model]["sensitivity_given_move"]["estimate"] for model in models
    ]
    ratio = [selectivity[model]["sensitivity"]["estimate"] for model in models]
    within_market = [group[model]["auc"] for model in models]
    assert spread([100 * value for value in held], 1) == (1.1, 71.4)
    assert spread([100 * value for value in held_directional], 1) == (0.0, 1.4)
    assert spread(moved, 1) == (1.9, 7.5)
    assert spread(ratio, 1) == (1.9, 24.2)
    assert spread(within_market, 3) == (0.791, 0.994)

    # Check the active text and table, rather than wording from removed drafts.
    source = compact("paper/main.tex")
    assert f"{n_updates:,} valid forecast revisions" in source
    assert "$1.9$--$7.5\\times$ farther" in source
    assert "$.887$--$.990$" in source
    for model, cell in (("claude-opus-4-8", "7.0"), ("llama3.1:8b", "1.9")):
        assert round(
            selectivity[model]["sensitivity_given_move"]["estimate"], 1
        ) == float(cell)
        assert f"${cell}\\times$" in source
    appendix = compact("paper/appendix.tex")
    assert "conditional on moving" in appendix
    assert "descriptive rather than controlled effects" in appendix
    assert "cannot establish that models inferred outcome relevance" in appendix


def test_experiment1_human_review_values_match_frozen_export() -> None:
    final = load_json(
        "exp1_prospective/stage3_materials_annotation/data/exports/"
        "final_summary_current.json"
    )
    assert final["analysis"] == "final_descriptive_materials_review"
    assert final["analysis_status"] == "complete"
    assert final["collection"] == {
        "closed": True,
        "completed_reviewer_count": 9,
        "included_reviewer_count": 8,
        "excluded_reviewer_count": 1,
        "minimum_included_reviewers": 6,
        "descriptive_target_met": True,
    }
    assert final["excluded_reviewers"] == ["annotator_02"]
    assert len(final["included_completed_reviewers"]) == 8
    assert final["pooled_included"]["direction_correct_n"] == 108
    assert final["pooled_included"]["direction_denom"] == 144
    assert final["all_completed_sensitivity"]["direction_correct_n"] == 115
    assert final["all_completed_sensitivity"]["direction_denom"] == 162
    excluded = final["reviewers"]["annotator_02"]
    assert excluded["quality_excluded"] is True
    assert excluded["direction_correct_n"] == 7
    assert excluded["direction_response_pattern"] == {
        "more_likely": 17,
        "no_material_effect": 1,
    }
    for obsolete in ("final_gate_available", "reason_final_gate_unavailable", "status"):
        assert obsolete not in final

    agreement = load_json(
        "exp1_prospective/stage3_materials_annotation/data/exports/"
        "agreement_current.json"
    )
    human = agreement["human_key"]
    assert agreement["n_reviewers"] == 8
    assert human["pooled_correct"] == 108
    assert human["pooled_denom"] == 144
    close(human["majority_exact"], 17 / 18)
    close(human["majority_kappa"], 0.9189189189189189)
    classes = human["by_packet_class"]
    assert classes["pro_H1"]["reviewer_correct"] == 35
    assert classes["anti_H1"]["reviewer_correct"] == 37
    assert classes["orthogonal"]["reviewer_correct"] == 36

    # One-sided exact binomial tests against three-option directional guessing.
    for row in human["per_reviewer"].values():
        correct = row["correct"]
        p_value = sum(
            math.comb(18, k) * (1 / 3) ** k * (2 / 3) ** (18 - k)
            for k in range(correct, 19)
        )
        assert p_value < 0.05

    appendix = compact("paper/appendix.tex")
    for claim in (
        "Nine adult reviewers assessed 18 synthetic reports",
        "leaving eight eligible reviewers",
        "108 of 144 judgments (75.0\\%)",
        "17 of 18 items (94.4\\%",
        "124 of 144 judgments (86.1\\%)",
        "115 of 162 judgments (71.0\\%)",
        "response-pattern criterion after selecting the same direction on 17 of 18",
        "materials-validity check rather than a matched human forecasting baseline",
    ):
        assert claim in appendix, claim


def test_coin_city_misleading_endpoints_are_complete_and_fail_closed(
    tmp_path: Path, monkeypatch
) -> None:
    from paper import generate_coin_city_split_figures as generator

    for model in generator.MODELS:
        assert len(generator.load_wrong_context_responses(model)) == 1_250

    monkeypatch.setattr(generator, "RESPONSES", tmp_path)
    with pytest.raises(RuntimeError, match="missing misleading-arm endpoint"):
        generator.load_wrong_context_responses(generator.MODELS[0])


def test_experiment2_main_ranges_match_frozen_results() -> None:
    result = load_json(
        "exp2_v2/biased_news/data/"
        "coin_city_stable_relationship_claude_n250_v4/analysis/"
        "multimodel_results.json"
    )
    assert result["complete"] is True
    assert len(result["models"]) == 6

    models = result["models"].values()
    k0 = [row["curves"]["0"] for row in models]
    improvements = [
        curve["arms"]["abc_no_context"]["forecast_mae"]
        - curve["arms"]["abc_context"]["forecast_mae"]
        for curve in k0
    ]
    assert round(min(improvements), 2) == 0.37
    assert round(max(improvements), 2) == 0.92
    no_context = [curve["arms"]["abc_no_context"]["forecast_mae"] for curve in k0]
    context = [curve["arms"]["abc_context"]["forecast_mae"] for curve in k0]
    assert round(statistics.median(no_context), 2) == 2.59
    assert round(statistics.median(context), 2) == 1.85
    context_rho = [curve["arms"]["abc_context"]["rho"] for curve in k0]
    no_context_rho = [curve["arms"]["abc_no_context"]["rho"] for curve in k0]
    assert round(min(context_rho), 2) == 0.52
    assert round(max(context_rho), 2) == 0.70
    assert (
        round(min(no_context_rho), 2) == -0.06 or round(min(no_context_rho), 2) == -0.07
    )
    assert round(max(no_context_rho), 2) == 0.08

    k4 = [row["curves"]["4"] for row in result["models"].values()]
    remaining_advantage = [
        curve["arms"]["abc_no_context"]["forecast_mae"]
        - curve["arms"]["abc_context"]["forecast_mae"]
        for curve in k4
    ]
    assert round(min(remaining_advantage), 2) == 0.12
    assert round(max(remaining_advantage), 2) == 0.23

    symbol_results = load_json(
        "exp2_v2/biased_news/data/"
        "coin_city_stable_relationship_claude_n250_v4/analysis/"
        "symbol_context_model_comparison_20260824.json"
    )
    expected_symbol_models = {
        "Qwen3-4B-Instruct-2507",
        "Qwen2.5-7B-Instruct",
        "Qwen3-8B",
        "Qwen2.5-14B-Instruct",
        "Qwen3-14B",
        "Qwen3-32B",
        "Qwen2.5-32B-Instruct",
        "Qwen2.5-72B-Instruct",
        "Llama-3.1-8B-Instruct",
        "Llama-3.1-70B-Instruct",
        "DeepSeek-V4-Pro",
        "FW-Kimi-K3",
        "claude-opus-4-8",
        "claude-opus-5",
        "gpt-5.6-sol",
    }
    assert symbol_results["status"] == "complete_posthoc_comparison"
    assert symbol_results["not_for_paper"] is False
    assert set(symbol_results["models"]) == expected_symbol_models
    for result in symbol_results["models"].values():
        assert result["record_counts"] == {
            "abc_context": 1_250,
            "abc_no_context": 1_250,
            "abc_symbol_context": 1_250,
        }

    symbol_models = symbol_results["models"]
    deepseek = symbol_models["DeepSeek-V4-Pro"]["curves"]["0"]
    close(deepseek["arms"]["abc_no_context"]["rho"], 0.017955582400171515)
    close(deepseek["arms"]["abc_symbol_context"]["rho"], 0.45433182016359375)
    rho = deepseek["paired_discrimination"]["symbol_minus_no_context_rho"]
    close(rho["difference"], 0.4363762377634222)
    accuracy = deepseek["paired_discrimination"][
        "symbol_minus_no_context_regime_accuracy"
    ]
    close(accuracy["difference"], 0.172)

    # The matched Qwen3 series crosses from null intervals at 4B/8B to a
    # positive discrimination interval at 14B. This is a family-specific
    # scaling result, not a universal parameter cutoff.
    for model in (
        "Qwen3-4B-Instruct-2507",
        "Qwen3-8B",
    ):
        low, high = symbol_models[model]["curves"]["0"]["paired_discrimination"][
            "symbol_minus_no_context_rho"
        ]["ci_95"]
        assert low < 0 < high
    qwen14_rho = symbol_models["Qwen3-14B"]["curves"]["0"]["paired_discrimination"][
        "symbol_minus_no_context_rho"
    ]
    assert qwen14_rho["difference"] > 0
    assert qwen14_rho["ci_95"][0] > 0

    llama70 = symbol_models["Llama-3.1-70B-Instruct"]["curves"]["0"]
    llama70_rho = llama70["paired_discrimination"]["symbol_minus_no_context_rho"]
    close(llama70_rho["difference"], 0.4238620422170436)
    close(llama70_rho["ci_95"][0], 0.31449774490666854)
    close(llama70_rho["ci_95"][1], 0.5425014691104199)
    assert llama70_rho["ci_95"][0] > 0
    llama70_accuracy = llama70["paired_discrimination"][
        "symbol_minus_no_context_regime_accuracy"
    ]
    close(llama70_accuracy["difference"], 0.092)
    assert llama70_accuracy["ci_95"][0] > 0
    llama70_mae = llama70["paired_forecast_mae"]["symbol_minus_no_context"]
    close(llama70_mae["mean"], 0.4483310883847305)
    assert llama70_mae["ci_95"][0] > 0

    kimi = symbol_models["FW-Kimi-K3"]["curves"]["0"]
    kimi_rho = kimi["paired_discrimination"]["symbol_minus_no_context_rho"]
    close(kimi_rho["difference"], 0.633030521080501)
    close(kimi_rho["ci_95"][0], 0.5196448902038018)
    close(kimi_rho["ci_95"][1], 0.7419758050630081)
    kimi_mae = kimi["paired_forecast_mae"]["symbol_minus_no_context"]
    close(kimi_mae["mean"], -0.49742812660290125)
    assert kimi_mae["ci_95"][1] < 0

    # Kimi, both Opus deployments, and GPT recover the mapping and improve the
    # numerical forecast, unlike the Qwen2.5 checkpoints' positive-Delta-MAE
    # pattern. Mapping induction and calibrated use are separate outcomes.
    for model in (
        "FW-Kimi-K3",
        "claude-opus-4-8",
        "claude-opus-5",
        "gpt-5.6-sol",
    ):
        curve = symbol_models[model]["curves"]["0"]
        assert (
            curve["paired_discrimination"]["symbol_minus_no_context_rho"]["ci_95"][0]
            > 0
        )
        assert curve["paired_forecast_mae"]["symbol_minus_no_context"]["ci_95"][1] < 0
    for model in (
        "Qwen2.5-7B-Instruct",
        "Qwen2.5-14B-Instruct",
        "Qwen2.5-32B-Instruct",
        "Qwen2.5-72B-Instruct",
        "Qwen3-32B",
    ):
        curve = symbol_models[model]["curves"]["0"]
        assert (
            curve["paired_discrimination"]["symbol_minus_no_context_rho"]["ci_95"][0]
            > 0
        )
        assert curve["paired_forecast_mae"]["symbol_minus_no_context"]["mean"] > 0

    result_table = compact("paper/tables/exp2_symbol_context_results.tex")
    for model in (
        "Qwen3-4B",
        "Qwen2.5-7B",
        "Qwen3-8B",
        "Qwen2.5-14B",
        "Qwen3-14B",
        "Qwen3-32B",
        "Qwen2.5-32B",
        "Qwen2.5-72B",
        "Llama-3.1-8B",
        "Llama-3.1-70B",
        "DeepSeek V4-Pro",
        "Kimi K3",
        "Claude Opus~4.8",
        "Claude Opus~5",
        "GPT-5.6",
    ):
        assert compact_tex(model) in result_table
    scaling_table = compact("paper/tables/exp2_symbol_context_scaling.tex")
    for model in (
        "Qwen2.5-32B",
        "Qwen2.5-72B",
        "Llama-3.1-8B",
        "Llama-3.1-70B",
    ):
        assert model in scaling_table
    appendix_raw = active_source(PAPER / "appendix.tex")
    symbols = table_source(appendix_raw, "tab:coin-city-symbol-context")
    # The appendix inlines this table. Pin its reported effects to the saved
    # analysis; no particular generator comment or prose sentence is required.
    labels = {
        "Qwen3-4B-Instruct-2507": "Qwen3-4B",
        "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
        "Qwen3-8B": "Qwen3-8B",
        "Qwen2.5-14B-Instruct": "Qwen2.5-14B",
        "Qwen3-14B": "Qwen3-14B",
        "Qwen3-32B": "Qwen3-32B",
        "Qwen2.5-32B-Instruct": "Qwen2.5-32B",
        "Qwen2.5-72B-Instruct": "Qwen2.5-72B",
        "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
        "Llama-3.1-70B-Instruct": "Llama-3.1-70B",
        "DeepSeek-V4-Pro": "DeepSeek V4-Pro",
        "FW-Kimi-K3": "Kimi K3",
        "claude-opus-4-8": "Claude Opus 4.8",
        "claude-opus-5": "Claude Opus 5",
        "gpt-5.6-sol": "GPT-5.6",
    }
    symbols = symbols.replace("~", " ")
    for key, label in labels.items():
        curve = symbol_models[key]["curves"]["0"]
        values = row_values(symbols, label)
        assert values[0] == (242 if key == "Llama-3.1-8B-Instruct" else 250)
        assert_rounded_values(
            [values[1], values[4], values[7]],
            [
                curve["paired_forecast_mae"]["symbol_minus_no_context"]["mean"],
                curve["paired_discrimination"]["symbol_minus_no_context_rho"][
                    "difference"
                ],
                curve["paired_discrimination"][
                    "symbol_minus_no_context_regime_accuracy"
                ]["difference"],
            ],
            3,
        )
    source = compact("paper/main.tex")
    positive = sum(
        m["curves"]["0"]["paired_discrimination"]["symbol_minus_no_context_rho"][
            "ci_95"
        ][0]
        > 0
        for m in symbol_models.values()
    )
    assert f"{positive} of {len(symbol_models)} tested models" in source
    assert "{exp2_coin_city_results.pdf}" in source
    assert "{exp2_causal_patch_swap.pdf}" in source
    assert "same zero-shot causal effect with Llama-3.1-70B" in source
    appendix = compact_tex(appendix_raw)
    for scope in (
        "residual target only as a specificity check",
        "None identifies a unique internal algorithm",
        "pointwise and do not provide simultaneous coverage",
        "binary and well separated",
    ):
        assert scope in appendix, scope


def test_experiment3_main_values_match_analysis() -> None:
    protocol = load_json(
        "exp3_training_transfer/coin_city_structural/protocol/"
        "coin_city_structural_manifest.json"
    )
    assert protocol["status"] == "passed"
    for check in (
        "causal_prior_prompts_byte_identical",
        "population_prior_exact_target_marginal",
        "population_prior_no_fixed_reward_links",
        "causal_rewards_are_episode_truth",
        "training_contains_only_structure_a",
        "structure_b_language_absent_from_training",
        "heldout_byte_identical_across_training_arms",
        "disjoint_train_eval_identifiers",
    ):
        assert protocol["checks"][check] is True

    analysis_report = load_json(
        "exp3_training_transfer/coin_city_structural/reports/registered_results.json"
    )
    assert analysis_report["validated_jobs"] == 24
    assert analysis_report["validated_tasks_per_job"] == 1_440
    assert analysis_report["row_draws"] == 207_360
    score_files = [
        path if path.is_absolute() else ROOT / path
        for path in map(Path, analysis_report["score_files"])
    ]
    stochastic_files = [path for path in score_files if "stochastic_n5" in path.name]
    greedy_files = [path for path in score_files if "stochastic_n5" not in path.name]
    assert len(stochastic_files) == len(greedy_files) == 24
    stochastic_total = 0
    stochastic_parsed = 0
    endpoint_rates = []
    for path in stochastic_files:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        assert len(rows) == 7_200
        parsed = sum(bool(row["parsed"]) for row in rows)
        stochastic_total += len(rows)
        stochastic_parsed += parsed
        endpoint_rates.append(parsed / len(rows))
    assert stochastic_total == 172_800
    assert stochastic_parsed == 172_732
    assert min(endpoint_rates) >= 0.99819

    result = analysis_report["registered_estimates"]
    qwen8 = next(
        row
        for row in result["primary"]
        if row["model"] == "qwen3_8b" and row["decode"] == "stochastic"
    )
    close(qwen8["mean_response_mae"]["base"], 5.7176971283333335)
    close(qwen8["mean_response_mae"]["population_prior"], 4.708329330972223)
    close(qwen8["mean_response_mae"]["causal"], 4.457035298888889)
    contrast = qwen8["population_prior_minus_causal"]
    close(contrast["estimate"], 0.2512940320833334)
    close(contrast["ci95_low"], 0.058208621503472203)
    close(contrast["ci95_high"], 0.46998328662500005)

    qwen8_cells = [
        row for row in result["transfer_cells"] if row["model"] == "qwen3_8b"
    ]
    assert len(qwen8_cells) == 4
    assert sum(row["ci95_low"] > 0 for row in qwen8_cells) == 3
    structure_only = next(
        row
        for row in qwen8_cells
        if row["domain"] == "coin_city" and row["target_structure"] == "mediated_b"
    )
    assert structure_only["ci95_low"] < 0 < structure_only["ci95_high"]

    cues = next(row for row in result["cue_overall"] if row["model"] == "qwen3_8b")
    close(cues["absent_minus_correct"]["estimate"], 0.11696011833333332)
    close(cues["misleading_minus_correct"]["estimate"], 0.3086490208333334)
    qwen4 = next(
        row
        for row in result["primary"]
        if row["model"] == "qwen3_4b" and row["decode"] == "stochastic"
    )
    assert qwen4["population_prior_minus_causal"]["ci95_low"] > 0

    qwen14_roots = {
        ("causal", 42): "scale_causal_qwen3_14b_s42_20260826_025010_j30880155",
        ("causal", 43): "scale_causal_qwen3_14b_s43_20260924_011636_j31481143",
        ("causal", 44): "scale_causal_qwen3_14b_s44_20260826_183443_j30880157",
        (
            "population_prior",
            42,
        ): "scale_population_prior_qwen3_14b_s42_20260826_183724_j30880158",
        (
            "population_prior",
            43,
        ): "scale_population_prior_qwen3_14b_s43_20260826_183724_j30880159",
        (
            "population_prior",
            44,
        ): "scale_population_prior_qwen3_14b_s44_20260826_204654_j30880160",
    }

    def qwen14_primary_mean(arm: str, seed: int) -> float:
        path = ROOT / (
            "exp3_training_transfer/coin_city_structural/reports/"
            f"{qwen14_roots[arm, seed]}/stochastic_n5.scores.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        values = [
            float(row["response_mae"])
            for row in rows
            if row["domain"] == "coin_harbor"
            and row["target_structure"] == "mediated_b"
            and row["cue"] == "correct"
        ]
        assert len(values) == 600
        return statistics.mean(values)

    qwen14_seed_contrasts = [
        qwen14_primary_mean("population_prior", seed)
        - qwen14_primary_mean("causal", seed)
        for seed in (42, 43, 44)
    ]
    qwen14_contrast = statistics.mean(qwen14_seed_contrasts)
    close(qwen14_contrast, 0.10758215791666664)
    family_contrast = statistics.mean(
        (
            qwen4["population_prior_minus_causal"]["estimate"],
            qwen8["population_prior_minus_causal"]["estimate"],
            qwen14_contrast,
        )
    )
    close(family_contrast, 0.2259780243055556)
    assert sum(value > 0 for value in qwen14_seed_contrasts) == 2

    llama = next(
        row
        for row in result["primary"]
        if row["model"] == "llama3_1_8b" and row["decode"] == "stochastic"
    )
    close(llama["mean_response_mae"]["base"], 9.42750767125)
    close(llama["mean_response_mae"]["population_prior"], 4.687181567777778)
    close(llama["mean_response_mae"]["causal"], 4.267135969861111)
    llama_contrast = llama["population_prior_minus_causal"]
    close(llama_contrast["estimate"], 0.4200455979166667)
    assert llama_contrast["ci95_low"] < 0 < llama_contrast["ci95_high"]
    llama_cues = next(
        row for row in result["cue_overall"] if row["model"] == "llama3_1_8b"
    )
    close(llama_cues["absent_minus_correct"]["estimate"], 0.2188010929166666)
    close(llama_cues["absent_minus_correct"]["ci95_low"], 0.12323785587847232)
    close(llama_cues["misleading_minus_correct"]["estimate"], 0.20964923416666684)
    close(llama_cues["misleading_minus_correct"]["ci95_low"], 0.09205618988888888)
    llama_override = next(
        row for row in result["evidence_override"] if row["model"] == "llama3_1_8b"
    )
    close(llama_override["estimate"], -0.6210503149999999)
    close(llama_override["ci95_high"], -0.3228456566250002)

    # The main text quotes the base-relative gain both with and without the
    # parse penalty; both must follow from the saved cell means.
    base_gain = (
        qwen8["mean_response_mae"]["base"] - qwen8["mean_response_mae"]["causal"]
    )
    assert round(base_gain, 2) == 1.26
    matched_share = contrast["estimate"] / base_gain
    assert round(100 * matched_share) == 20

    # The current manuscript reports the eight-seed precision extension,
    # rather than the original three-seed estimates checked above.
    table = table_source(
        active_source(PAPER / "appendix.tex"), "tab:exp3-transfer-summary"
    )
    labels = {
        "ID": "In distribution",
        "Domain": "Domain shift",
        "Structure": "Structure shift",
        "Joint": "Joint shift",
    }
    for column, size in enumerate(("8b", "4b")):
        for cell in recompute_transfer(size):
            values = row_values(table, labels[cell["cell"]])[
                column * 3 : column * 3 + 3
            ]
            assert_rounded_values(values, [cell["estimate"], *cell["ci90"]], 3)
    source = compact("paper/main.tex")
    assert "$0.126$ (90\\% bootstrap CI $[0.018, 0.242]$) across eight seeds" in source
    appendix = compact("paper/appendix.tex")
    for scope in (
        "eight training seeds per reward arm",
        "precision extension",
        "before the added endpoints were available",
        "five stochastic forecasts per prompt",
        "all four hierarchical intervals include zero",
        "wild-cluster test gives",
        "six of eight seed-level effects are positive",
    ):
        assert scope in appendix, scope


def test_experiment4_main_values_match_heldout_evaluation() -> None:
    manifest = load_json(
        "exp3_training_transfer/polymarket/data/exp3b_registered/manifest.json"
    )
    preflight = load_json(
        "exp3_training_transfer/polymarket/protocol/exp3b_preflight.json"
    )
    expected_counts = {"train": 1_736, "dev": 512, "test": 1_024}
    assert {
        split: manifest["selected"][split]["count"] for split in expected_counts
    } == expected_counts
    assert manifest["cross_split_key_overlap"] == {
        "train_dev": 0,
        "train_test": 0,
        "dev_test": 0,
    }
    assert manifest["design"]["cross_split_exclusions"] == [
        "event_id",
        "series_id",
        "normalized_question_template",
    ]
    assert preflight["status"] == "pass"
    assert preflight["counts"] == expected_counts
    assert preflight["cross_split_key_overlap"] == manifest["cross_split_key_overlap"]
    assert preflight["training_evaluation_split"] == "dev"
    assert preflight["locked_final_split"] == "test"

    summaries = {
        "qwen3_4b": load_json(
            "exp3_training_transfer/polymarket/reports/"
            "exp3b_locked_test_j30505540.summary.json"
        ),
        "qwen3_8b": load_json(
            "exp3_training_transfer/polymarket/reports/"
            "exp3b_qwen3_8b_locked_test_j30856250.summary.json"
        ),
        "llama3_1_8b": load_json(
            "exp3_training_transfer/polymarket/reports/"
            "exp3b_llama3_1_8b_locked_test_j30856254.summary.json"
        ),
    }
    endpoint = summaries["qwen3_8b"]
    assert endpoint["models"]["base"]["n"] == 1_024
    assert all(row["parse_coverage"] == 1 for row in endpoint["models"].values())
    close(endpoint["models"]["base"]["brier"], 0.12866662963871944)
    trained_brier = statistics.mean(
        endpoint["models"][f"seed_{seed}"]["brier"] for seed in (42, 43, 44)
    )
    close(trained_brier, 0.11641605647787746)
    comparison = endpoint["comparisons_brier"]["trained_seed_mean_minus_base"]
    close(comparison["estimate"], -0.01225057316084212)
    close(comparison["ci95_low"], -0.01948130056448668)
    close(comparison["ci95_high"], -0.006019195538087603)
    assert all(
        endpoint["models"][f"seed_{seed}"]["brier"]
        < endpoint["models"]["base"]["brier"]
        for seed in (42, 43, 44)
    )
    close(endpoint["models"]["base"]["log_loss_nats"], 0.5003233749857193)
    trained_log_loss = statistics.mean(
        endpoint["models"][f"seed_{seed}"]["log_loss_nats"] for seed in (42, 43, 44)
    )
    close(trained_log_loss, 0.4090920161877383)
    close(endpoint["baselines"]["market"]["brier"], 0.11369354125976557)
    close(
        endpoint["baselines"]["platt_market_train_only"]["brier"],
        0.11232485790149636,
    )
    for summary in summaries.values():
        base_comparison = summary["comparisons_brier"]["trained_seed_mean_minus_base"]
        assert base_comparison["estimate"] < 0
        assert base_comparison["ci95_high"] < 0
        market_comparison = summary["comparisons_brier"][
            "trained_seed_mean_minus_market"
        ]
        assert market_comparison["ci95_low"] <= 0 <= market_comparison["ci95_high"]
    for model_key in ("qwen3_8b", "llama3_1_8b"):
        platt_comparison = summaries[model_key]["comparisons_brier"][
            "trained_seed_mean_minus_platt_market"
        ]
        assert platt_comparison["ci95_low"] > 0
    llama = summaries["llama3_1_8b"]
    close(llama["models"]["base"]["parse_coverage"], 1012 / 1024)
    assert all(
        llama["models"][f"seed_{seed}"]["parse_coverage"] == 1 for seed in (42, 43, 44)
    )

    movement = load_json(
        "exp3_training_transfer/polymarket/reports/"
        "exp3b_exp1_reapplication_j30535058/movement_component_analysis.json"
    )["comparisons"]["trained_mean_minus_base_EHC"]
    close(movement["estimate"], 0.01011111111111111)
    close(movement["ci95_low"], 0.0004444444444444462)
    close(movement["ci95_high"], 0.020666666666666663)

    scale = load_json(
        "exp3_training_transfer/polymarket/reports/exp4_scale_latest.summary.json"
    )
    assert scale["status"] == "pass"
    assert scale["protocol_version"] == "exp4_qwen_scale_v1"
    assert scale["n"] == 318
    assert scale["decoding"]["mode"] == "five_draw_non_thinking_stochastic"
    assert set(scale["models"]) == {"qwen3_4b", "qwen3_8b", "qwen3_14b"}
    close(scale["models"]["qwen3_4b"]["trained_seed_mean_brier"], 0.13664273538365726)
    close(scale["models"]["qwen3_8b"]["trained_seed_mean_brier"], 0.12858730072328203)
    close(scale["models"]["qwen3_14b"]["trained_seed_mean_brier"], 0.1269518425262066)
    scale_contrast = scale["cross_model_brier"]["qwen3_14b_minus_qwen3_8b"]
    close(scale_contrast["estimate"], -0.0016354581970754708)
    close(scale_contrast["ci95_low"], -0.0033189760086375386)
    close(scale_contrast["ci95_high"], -0.00024060183652547788)
    assert scale["decision_flags"]["qwen3_14b_beats_qwen3_8b_conclusive"] is True
    assert scale["decision_flags"]["qwen3_14b_beats_market_conclusive"] is False
    assert (
        scale["decision_flags"]["qwen3_14b_beats_train_only_platt_conclusive"] is False
    )
    close(scale["baselines"]["market"]["brier"], 0.12654794182389942)
    crowd_contrast = scale["qwen3_14b_trained_minus_market"]
    close(crowd_contrast["estimate"], 0.0004039007023071293)
    close(crowd_contrast["ci95_low"], -0.00027547354297484427)
    close(crowd_contrast["ci95_high"], 0.0013911306120218579)

    qwen32 = load_json(
        "exp3_training_transfer/polymarket/reports/"
        "exp4_scale_qwen3_32b_stochastic_j30913533.summary.json"
    )
    assert qwen32["model"] == "Qwen/Qwen3-32B"
    assert qwen32["model_key"] == "qwen3_32b"
    assert qwen32["holdout"]["n"] == 318
    close(qwen32["models"]["base"]["brier"], 0.126592910345912)
    close(
        sum(qwen32["models"][f"seed_{seed}"]["brier"] for seed in (42, 43, 44)) / 3,
        0.1265183279454927,
    )
    qwen32_base = qwen32["comparisons_brier"]["trained_seed_mean_minus_base"]
    close(qwen32_base["estimate"], -0.00007458240041928731)
    close(qwen32_base["ci95_low"], -0.00045125965079365147)
    close(qwen32_base["ci95_high"], 0.0002891352089407185)
    qwen32_crowd = qwen32["comparisons_brier"]["trained_seed_mean_minus_market"]
    close(qwen32_crowd["estimate"], -0.000029613878406706672)
    close(qwen32_crowd["ci95_low"], -0.00009404889927310381)
    close(qwen32_crowd["ci95_high"], 0.000023584238683130192)

    scale_llama = load_json(
        "exp3_training_transfer/polymarket/reports/"
        "exp4_scale_llama3_1_8b_stochastic_j30889436.summary.json"
    )
    assert scale_llama["model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert scale_llama["model_key"] == "llama3_1_8b"
    assert scale_llama["holdout"]["n"] == 318
    close(scale_llama["models"]["base"]["brier"], 0.16417377306307376)
    close(scale_llama["models"]["base"]["draw_parse_coverage"], 1581 / 1590)
    close(
        sum(scale_llama["models"][f"seed_{seed}"]["brier"] for seed in (42, 43, 44))
        / 3,
        0.12642974319706817,
    )
    llama_crowd = scale_llama["comparisons_brier"]["trained_seed_mean_minus_market"]
    close(llama_crowd["estimate"], -0.00011819862683123503)
    close(llama_crowd["ci95_low"], -0.0004550035753476317)
    close(llama_crowd["ci95_high"], 0.00011862905623393738)
    llama_ledger = load_json(
        "exp3_training_transfer/polymarket/runs/"
        "exp4_scale_llama_posthoc_20260825T201141Z.json"
    )
    assert llama_ledger["status"] == "complete"
    assert llama_ledger["classification"] == "post_hoc_architecture_comparator"

    ensemble = load_json(
        "exp3_training_transfer/polymarket/reports/"
        "exp4_hosted_ensemble_posthoc.summary.json"
    )
    available = ensemble["results"]["available_member_pool_all_tasks"]
    close(available["brier"], 0.1272244734449249)
    close(available["ensemble_minus_market"]["estimate"], 0.0006765316210255076)
    close(available["ensemble_minus_market"]["ci95_low"], -0.00044147920282186894)
    close(available["ensemble_minus_market"]["ci95_high"], 0.001821431894290121)
    assert "do not beat" in ensemble["conclusion"]

    # Exp. 4 was consolidated into main.tex and now reports the scale sweep from
    # the figure rather than as an inline Brier list; the per-size pairs and the
    # protocol counts moved to the appendix. The assertions above already
    # Current tables inline their values and report 90% intervals. The saved
    # 95% bounds checked above remain frozen authorities, not prose templates.
    source = compact("paper/main.tex")
    for claim in (
        "a further 318-market holdout disjoint from both",
        "1,024 held-out questions",
        "$.1265$ versus $.1266$",
        "{exp4_qwen_scale_results.pdf}",
        "does not establish that these gains arise from the episode-specific relationship learning",
    ):
        assert claim in source, claim
    appendix_raw = active_source(PAPER / "appendix.tex")
    endpoint = table_source(appendix_raw, "tab:exp4-endpoint-results")
    # These means are pinned above against the exact locked-test artifacts.
    for label, numbers in {
        "Qwen3-4B": [0.1316, 0.1159, -0.0157],
        "Qwen3-8B": [0.1287, 0.1164, -0.0123],
        "Llama-3.1-8B": [0.1520, 0.1150, -0.0370],
    }.items():
        assert_rounded_values(row_values(endpoint, label)[:3], numbers, 4)
    scale_table = table_source(appendix_raw, "tab:exp4-qwen-scale-results")
    for label, numbers in {
        "Qwen3-1.7B": [0.2253, 0.1248, -0.1005],
        "Qwen3-4B-Instruct-2507": [0.1522, 0.1366, -0.0156],
        "Qwen3-8B": [0.1369, 0.1286, -0.0083],
        "Qwen3-14B": [0.1281, 0.1270, -0.0012],
        "Qwen3-32B": [0.1266, 0.1265, -0.0001],
    }.items():
        assert_rounded_values(row_values(scale_table, label), numbers, 4)
    appendix = compact_tex(appendix_raw)
    for scope in (
        "separate 318-market holdout",
        "227 event families and 288 normalized templates",
        "before computing Brier loss",
        "conditional on the three fitted models",
        "rather than superiority to prediction-market forecasts",
        "does not establish whether training on price-free prompts",
    ):
        assert scope in appendix, scope
