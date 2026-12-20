"""Build a browsable, source-linked index of the paper's frozen results."""

from __future__ import annotations

from collections import Counter
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

from manage import ROOT, digest

sys.path.insert(0, str(ROOT))
from paper.verify_transfer_table import recompute

COIN = "exp2_v2/biased_news/data/coin_city_stable_relationship_claude_n250_v4"
POLY = "exp3_training_transfer/polymarket/reports"
DIAG = "exp3_training_transfer/overnight_diagnostics_20260921"
HF = "https://huggingface.co/datasets/od2961/inductive-forecasting-data/blob/main/"


class Results:
    def __init__(self, data_root=ROOT):
        self.root = Path(data_root)
        self.rows = []
        self.sources = {}

    def read(self, source):
        path = self.root / source
        self.sources[source] = digest(path)
        return json.loads(path.read_text())

    def add(
        self,
        experiment,
        analysis,
        model,
        condition,
        metric,
        value,
        source,
        pointer,
        *,
        interval=None,
        confidence=None,
        n=None,
        unit="",
        notes="",
    ):
        if value is None:
            return
        if (
            not isinstance(value, (float, int))
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid result value: {source}:{pointer}")
        if interval is not None and (
            len(interval) != 2 or not all(math.isfinite(v) for v in interval)
        ):
            raise ValueError("Invalid result interval")
        self.rows.append(
            dict(
                experiment=experiment,
                analysis=analysis,
                model=model.replace("~", " "),
                condition=condition,
                metric=metric,
                estimate=float(value),
                interval_lower=None if interval is None else float(interval[0]),
                interval_upper=None if interval is None else float(interval[1]),
                confidence_level=confidence,
                n_observations=n,
                unit=unit,
                source_file=source,
                source_sha256=self.sources[source],
                source_pointer=pointer,
                notes=notes,
            )
        )

    def estimates(self, data, experiment, analysis, model, source, path="", notes=""):
        if not isinstance(data, dict):
            return
        if isinstance(data.get("estimate"), (float, int)):
            ci, level = None, None
            for name, probability in [("ci90", 0.90), ("ci95", 0.95)]:
                if data.get(name) is not None:
                    ci, level = data[name], probability
                    break
            if "ci95_low" in data:
                ci, level = [data["ci95_low"], data["ci95_high"]], 0.95
            self.add(
                experiment,
                analysis,
                model,
                path,
                path.split("/")[-1],
                data["estimate"],
                source,
                path + "/estimate",
                interval=ci,
                confidence=level,
                n=data.get("n_planned"),
                notes=notes,
            )
            return
        for key, value in data.items():
            if isinstance(value, dict):
                self.estimates(
                    value, experiment, analysis, model, source, path + "/" + key, notes
                )


def collect_experiment1(out):
    source = "exp1_prospective/data/results/orthogonal_abstention.json"
    for model, data in out.read(source)["per_model"].items():
        for metric in ("sensitivity_given_move", "orth_abstention", "dir_abstention"):
            d = data[metric]
            out.add(
                "Experiment 1",
                "Evidence selectivity",
                model,
                "all evidence packets",
                metric,
                d["estimate"],
                source,
                f"/per_model/{model}/{metric}/estimate",
                interval=[d["ci_lower"], d["ci_upper"]],
                confidence=0.95,
                n=data["n_markets"],
                notes="Source's 95% market-bootstrap interval; sample sizes are markets.",
            )
    for name in (
        "qwen3_32b",
        "qwen2_5_72b_instruct",
        "llama3_1_70b_instruct",
        "frontier_gpt56_pilot_v1",
    ):
        source = f"exp1_prospective/context_reversal/results/{name}/summary.json"
        d = out.read(source)
        out.estimates(
            d["primary"],
            "Experiment 1",
            "Exploratory 20-family context reversal",
            d["model_key"],
            source,
            "/primary",
        )
    for name in ("disabled", "enabled", "frontier"):
        source = (
            f"exp1_prospective/context_reversal/results/fresh_evaluation_v1/{name}.json"
        )
        d = out.read(source)
        out.estimates(
            d["by_variant"],
            "Experiment 1",
            "Finite-rule context reversal",
            d["model_key"],
            source,
            "/by_variant",
            notes="Descriptive scenario bootstrap; unavailable intervals remain absent.",
        )

    source = "exp1_prospective/context_reversal/results/ladder_dev_v1/ladder_calibration.json"
    for index, cell in enumerate(out.read(source)["rungs"]):
        for metric in (
            "triples_won",
            "sign_correct",
            "exact_correct",
            "posterior_error_mean_pp",
        ):
            out.add(
                "Experiment 1",
                "Relational-depth diagnostic",
                "Qwen3-32B",
                cell["rung"],
                metric,
                cell[metric],
                source,
                f"/rungs/{index}/{metric}",
                n=cell["items"],
                notes="Development-only; 16 triples and 48 updates per rung.",
            )


def collect_experiment2(out):
    for filename, analysis in [
        ("multimodel_results.json", "Coin City primary"),
        ("symbol_context_model_comparison_20260824.json", "Coin City arbitrary labels"),
    ]:
        source = f"{COIN}/analysis/{filename}"
        d = out.read(source)
        for model, data in d["models"].items():
            for k, curve in data["curves"].items():
                for arm, values in curve["arms"].items():
                    for metric in ("forecast_mae", "rho", "slope_mae"):
                        if metric in values:
                            out.add(
                                "Experiment 2",
                                analysis,
                                model,
                                f"k={k}; {arm}",
                                metric,
                                values[metric],
                                source,
                                f"/models/{model}/curves/{k}/arms/{arm}/{metric}",
                                n=curve.get("n"),
                            )
                for contrast, values in curve.get("paired_forecast_mae", {}).items():
                    out.add(
                        "Experiment 2",
                        analysis,
                        model,
                        f"k={k}; {contrast}",
                        "forecast_mae_difference",
                        values["mean"],
                        source,
                        f"/models/{model}/curves/{k}/paired_forecast_mae/{contrast}/mean",
                        interval=values.get("ci_95"),
                        confidence=0.95,
                        n=curve.get("n"),
                    )
                for contrast, values in curve.get("paired_discrimination", {}).items():
                    out.add(
                        "Experiment 2",
                        analysis,
                        model,
                        f"k={k}",
                        contrast,
                        values["difference"],
                        source,
                        f"/models/{model}/curves/{k}/paired_discrimination/{contrast}/difference",
                        interval=values.get("ci_95"),
                        confidence=0.95,
                        n=curve.get("n"),
                    )

    for model, directory in (
        ("Qwen3-4B", "qwen3_4b_symbol_probe_v2"),
        ("Qwen3-8B", "qwen3_8b_symbol_probe_v2"),
        ("Qwen3-14B", "qwen3_14b_symbol_probe_v2"),
        ("Qwen2.5-32B", "qwen2_5_32b_symbol_probe_v2"),
        ("Qwen2.5-72B", "qwen2_5_72b_symbol_probe_v2"),
        ("Llama-3.1-8B", "llama3_1_8b_symbol_probe_v2"),
        ("Llama-3.1-70B", "llama3_1_70b_symbol_probe_v2"),
    ):
        source = f"{COIN}/mechanistic_probe/{directory}/probe_results.json"
        d = out.read(source)
        for k in (0, 4):
            for arm, values in d["primary"]["conditions"][f"k{k}:regime"][
                "selected_test"
            ].items():
                for target, metrics in values["probe"].items():
                    if "roc_auc" in metrics:
                        out.add(
                            "Experiment 2",
                            "Arbitrary-label regime probes",
                            model,
                            f"k={k}; {arm}; {target}",
                            "roc_auc",
                            metrics["roc_auc"],
                            source,
                            f"/primary/conditions/k{k}:regime/selected_test/{arm}/probe/{target}/roc_auc",
                        )
    source = f"{COIN}/mechanistic_probe/fixed_window_confirmation_v1/results.json"
    for model, data in out.read(source)["models"].items():

        def walk(values, path):
            if not isinstance(values, dict):
                return
            if "mean" in values and "bootstrap_ci95" in values:
                out.add(
                    "Experiment 2",
                    "Fixed-window causal confirmation",
                    model,
                    path,
                    "mean_regime_shift",
                    values["mean"],
                    source,
                    f"/models/{model}/{path}/mean",
                    interval=values["bootstrap_ci95"],
                    confidence=0.95,
                    n=values["n"],
                )
            else:
                for name, child in values.items():
                    walk(child, path + "/" + name if path else name)

        walk(data, "")

    source = f"{COIN}/analysis/reference_selection_results.json"
    report = out.read(source)
    for population in ("primary", "symbol"):
        for model, item in report[population].items():
            for arm, levels in item["arms"].items():
                cell = levels["0"]
                for name, metric in cell.items():
                    if not isinstance(metric, dict) or "partial_r" not in metric:
                        continue
                    out.add(
                        "Experiment 2",
                        "Reference-selection analysis",
                        model,
                        f"{population}; k=0; {arm}; {name}",
                        "partial_r",
                        metric["partial_r"],
                        source,
                        f"/{population}/{model}/arms/{arm}/0/{name}/partial_r",
                        interval=metric["ci_95"],
                        confidence=0.95,
                        n=cell["n"],
                        notes="Original frozen 95% interval; final Figure 9 caption specifies 90%, whose generation remains to be reconciled.",
                    )
    source = "exp2_v2/biased_news/data/coin_city_population_075_040_sd010_v1/analysis/population_robustness_results_v1.json"
    report = out.read(source)
    original_population = out.read(
        f"{COIN}/analysis/symbol_context_model_comparison_20260824.json"
    )
    for model, populations in report["k0_point_comparison"].items():
        for population in ("original_population", "harder_population"):
            metric = populations[population]["symbol_minus_no_context_rho"]
            out.add(
                "Experiment 2",
                "Generator-population robustness",
                model,
                population,
                "symbol_minus_no_context_rho",
                metric["difference"],
                source,
                f"/k0_point_comparison/{model}/{population}/symbol_minus_no_context_rho/difference",
                interval=metric["ci_95"],
                confidence=0.95,
                n=(
                    report if population == "harder_population" else original_population
                )["models"][model]["curves"]["0"]["n"],
                notes="Original frozen 95% interval; the final table reports 90% bounds. Sample size is the observed complete-case cohort.",
            )


def collect_experiment3(out):
    for size in ("8b", "4b"):
        source = f"exp3_training_transfer/coin_city_structural/reports/qwen3_{size}_step300_stochastic_eight_seed.json"
        out.read(source)
        for index, cell in enumerate(recompute(size, data_root=out.root)):
            out.add(
                "Experiment 3",
                "Eight-seed domain/structure transfer",
                cell["model"],
                cell["cell"],
                "prior_minus_matched_response_mae",
                cell["estimate"],
                source,
                f"/transfer_cells/{index}/hierarchical_bootstrap/estimate",
                interval=cell["ci90"],
                confidence=0.90,
                n=8,
                notes="90% seed-first bootstrap recomputed from hash-verified score files; n is training seeds.",
            )
    for seed in range(42, 46):
        source = f"{DIAG}/learnability/runs/forecast_lr2e5_s{seed}/component_results/qwen3_8b_sft_forecast_lr2e5_s{seed}.summary.json"
        d = out.read(source)
        for index, cell in enumerate(d["cells"]):
            if cell["interface"] != "original":
                continue
            for metric, ci in [
                ("accuracy", "accuracy_pair_bootstrap_ci95"),
                ("response_mae", "response_mae_pair_bootstrap_ci95"),
            ]:
                out.add(
                    "Experiment 3",
                    "Supervised learnability",
                    f"Qwen3-8B SFT seed {seed}",
                    cell["domain"] + "; " + cell["label_kind"],
                    metric,
                    cell[metric],
                    source,
                    f"/cells/{index}/{metric}",
                    interval=cell.get(ci),
                    confidence=0.95,
                    n=cell["n"],
                    notes="Exploratory diagnostic; n counts prompts, not independent training runs.",
                )
    source = f"{DIAG}/evidence_use/analysis_ext/summary.json"
    for index, cell in enumerate(out.read(source)["gain_summary"]):
        for metric in ("change_mae", "tracking_slope", "direction_accuracy"):
            out.add(
                "Experiment 3",
                "Gain-intervention diagnostic",
                cell["checkpoint"],
                cell["disclosure"] + "; " + cell["group"],
                metric,
                cell[metric],
                source,
                f"/gain_summary/{index}/{metric}",
                n=cell["n_pairs"],
            )
    source = f"{DIAG}/shuffled_control/results.json"
    for index, cell in enumerate(out.read(source)["contrasts"]):
        out.add(
            "Experiment 3",
            "Distribution-matched shuffled-target control",
            "Qwen3-4B",
            cell["disclosure"] + "; " + cell["decode"] + "; " + cell["scope"],
            cell["metric"] + "_shuffled_minus_matched",
            cell["effect"],
            source,
            f"/contrasts/{index}/effect",
            interval=cell["hierarchical_seed_trajectory_95ci"],
            confidence=0.95,
            n=cell["training_seeds"],
            notes="Same-hardware five-seed comparator; n counts training seeds.",
        )


def collect_experiment4(out):
    for file in (
        "exp3b_locked_test_j30505540.summary.json",
        "exp3b_qwen3_8b_locked_test_j30856250.summary.json",
        "exp3b_llama3_1_8b_locked_test_j30856254.summary.json",
    ):
        source = POLY + "/" + file
        d = out.read(source)
        for endpoint, values in d["models"].items():
            out.add(
                "Experiment 4",
                "Original 1,024-market test",
                d["model"],
                endpoint,
                "brier",
                values["brier"],
                source,
                f"/models/{endpoint}/brier",
                n=1024,
                unit="Brier score",
            )
        out.estimates(
            d["comparisons_brier"],
            "Experiment 4",
            "Original 1,024-market test",
            d["model"],
            source,
            "/comparisons_brier",
        )
    source = f"{POLY}/exp4_scale_latest.summary.json"
    scale = out.read(source)
    for model, data in scale["models"].items():
        for metric in ("base_brier", "trained_seed_mean_brier"):
            out.add(
                "Experiment 4",
                "318-market scale holdout",
                model,
                "three-seed accuracy study",
                metric,
                data[metric],
                source,
                f"/models/{model}/{metric}",
                n=318,
                unit="Brier score",
            )
    source = f"{POLY}/exp4_architecture_extension_recovered_latest.summary.json"
    for model, data in out.read(source)["models"].items():
        for metric in ("base_brier", "trained_seed_mean_brier"):
            out.add(
                "Experiment 4",
                "318-market scale holdout",
                model,
                "architecture extension",
                metric,
                data[metric],
                source,
                f"/models/{model}/{metric}",
                n=318,
                unit="Brier score",
            )
    for file in (
        "exp4_scale_qwen3_32b_stochastic_j30913533.summary.json",
        "exp4_scale_llama3_1_8b_stochastic_j30889436.summary.json",
    ):
        source = POLY + "/" + file
        d = out.read(source)
        for endpoint, data in d["models"].items():
            out.add(
                "Experiment 4",
                "318-market scale holdout",
                d["model_key"],
                endpoint,
                "brier",
                data["brier"],
                source,
                f"/models/{endpoint}/brier",
                n=318,
                unit="Brier score",
            )
        out.add(
            "Experiment 4",
            "318-market scale holdout",
            d["model_key"],
            "base",
            "base_brier",
            d["models"]["base"]["brier"],
            source,
            "/models/base/brier",
            n=318,
            unit="Brier score",
        )
        mean = sum(d["models"][f"seed_{seed}"]["brier"] for seed in (42, 43, 44)) / 3
        out.add(
            "Experiment 4",
            "318-market scale holdout",
            d["model_key"],
            "three-seed mean",
            "trained_seed_mean_brier",
            mean,
            source,
            "/models",
            n=318,
            unit="Brier score",
            notes="Arithmetic mean of seed_42/43/44 Brier losses, not ensemble probabilities.",
        )
        out.estimates(
            d["comparisons_brier"],
            "Experiment 4",
            "318-market scale holdout",
            d["model_key"],
            source,
            "/comparisons_brier",
        )

    source = "paper/wcug_five_seed_updating_20261112.json"
    for index, data in enumerate(out.read(source)["results"]):
        for metric, value in data["effects"].items():
            out.add(
                "Experiment 4",
                "Fixed-history updating (Tables 1/22)",
                data["model"],
                "50 rounds; seeds 42–46",
                metric,
                100 * value["change"],
                source,
                f"/results/{index}/effects/{metric}/change",
                interval=[100 * value["ci95_low"], 100 * value["ci95_high"]],
                confidence=0.95,
                n=value["questions"],
                unit="percentage points",
                notes="100,000 paired resamples of 221 families; conditional on saved training seeds.",
            )
    for file in (
        "exp4_hosted/exp4_hosted_DeepSeek-V4-Pro_stochastic.summary.json",
        "exp4_hosted/exp4_hosted_claude-opus-4-8_stochastic.summary.json",
        "exp4_hosted/exp4_hosted_gpt-5.summary.json",
        "exp4_hosted_kimi_repair/exp4_hosted_FW-Kimi-K3_stochastic.summary.json",
    ):
        source = POLY + "/" + file
        d = out.read(source)
        out.add(
            "Experiment 4",
            "Hosted model references",
            d["model"],
            "five-draw mean",
            "brier",
            d["endpoint_summary"]["brier"],
            source,
            "/endpoint_summary/brier",
            n=d["holdout"]["n"],
            unit="Brier score",
            notes="Provider settings differ; this is a descriptive external reference.",
        )

    for model, job in (("1_7b", "31509808"), ("14b", "31509810"), ("32b", "31509811")):
        for condition in ("no_price", "with_price"):
            source = f"{POLY}/exp4_price_ablation_qwen3_{model}_test1024_greedy_{condition}_j{job}.summary.json"
            report = out.read(source)
            mean = (
                sum(report["models"][f"seed_{seed}"]["brier"] for seed in (42, 43, 44))
                / 3
            )
            out.add(
                "Experiment 4",
                "Price-history ablation",
                report["model_key"],
                condition + "; base",
                "base_brier",
                report["models"]["base"]["brier"],
                source,
                "/models/base/brier",
                n=1024,
                unit="Brier score",
            )
            out.add(
                "Experiment 4",
                "Price-history ablation",
                report["model_key"],
                condition + "; three-seed mean",
                "trained_seed_mean_brier",
                mean,
                source,
                "/models",
                n=1024,
                unit="Brier score",
                notes="Temperature-zero; mean seed-specific Brier loss; no retraining for the ablation.",
            )


def build_results(data_root=ROOT, experiments=None):
    requested = {1, 2, 3, 4} if experiments is None else set(experiments)
    if not requested or not requested <= {1, 2, 3, 4}:
        raise ValueError("Choose experiments 1 through 4")
    out = Results(data_root)
    collectors = {
        1: collect_experiment1,
        2: collect_experiment2,
        3: collect_experiment3,
        4: collect_experiment4,
    }
    for number in sorted(requested):
        collectors[number](out)
    return out


def write_results(destination, data_root=ROOT, experiments=None):
    if destination.exists():
        raise ValueError(f"Refusing to overwrite: {destination}")
    result = build_results(data_root, experiments)
    if {r["experiment"] for r in result.rows} != {
        f"Experiment {i}" for i in (experiments or range(1, 5))
    }:
        raise ValueError("Incomplete experiment coverage")
    destination.mkdir(parents=True)
    data = destination / "paper_results.jsonl"
    with data.open("x") as stream:
        for row in result.rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    with (destination / "paper_results.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result.rows[0]))
        writer.writeheader()
        writer.writerows(result.rows)
    counts = dict(Counter(row["analysis"] for row in result.rows))
    provenance = dict(
        rows=len(result.rows),
        analyses=counts,
        sources=result.sources,
        output_sha256=digest(data),
        generator_sha256=digest(Path(__file__)),
        scope="Browsable derived summaries. Source files retain full results and their original confidence levels; no missing interval is imputed.",
    )
    lines = [
        "# Results and supporting data",
        "",
        "The `paper_results` dataset configuration provides filterable numerical summaries across all four experiments. Each row identifies its source file, source hash, metric, confidence level and analysis scope.",
        "",
        "Some original reports contain 95% intervals while the final paper prints 90% intervals. The viewer labels the interval level explicitly; the eight-seed transfer rows recompute the paper's 90% intervals from the frozen score files.",
        "",
        "| Analysis | Viewer rows |",
        "| --- | ---: |",
    ]
    lines += [f"| {name} | {count} |" for name, count in counts.items()]
    lines += headline_tables(result.rows)
    lines += [
        "",
        "## Frozen authorities",
        "",
        "| Result file | SHA-256 |",
        "| --- | --- |",
    ]
    lines += [
        f"| [{name}]({HF + name}) | `{sha}` |" for name, sha in result.sources.items()
    ]
    lines += [
        "",
        "## Reproduce and interpret",
        "",
        "Download the data and companion code to reproduce saved results. `release/reproduce_updating.py --intervals` checks Tables 1/22, and `paper/verify_transfer_table.py` recomputes the current eight-seed transfer table. The manuscript tests pass; two model-dependent integration checks still require the original weights or pinned model reference.",
        "",
        "The updating diagnostic has 316 eligible questions, 221 families, five training seeds and 50 training rounds. The separate accuracy-scale holdout has 318 questions and three seeds trained for 300 rounds. The corrected Qwen3-14B supporting-evidence lower bound is −1.92 pp. See [the final-paper corrections](https://huggingface.co/datasets/od2961/inductive-forecasting-data/blob/main/PAPER_CORRECTIONS.md).",
        "",
        "Supporting diagnostic outputs are enumerated in [SUPPORTING_DATA.json](https://huggingface.co/datasets/od2961/inductive-forecasting-data/blob/main/SUPPORTING_DATA.json); the complete distribution is listed in [release_component.json](https://huggingface.co/datasets/od2961/inductive-forecasting-data/blob/main/release_component.json). Original research files are preserved byte-for-byte. Individual human-review records, bulk upstream scrapes, model/optimizer weights, activation tensors, logs and failed pilots are excluded. This release supports inspection of reported results; it does not claim every training environment or original checkpoint is included.",
        "",
    ]
    (destination / "RESULTS.md").write_text("\n".join(lines))
    provenance["outputs"] = {
        name: digest(destination / name)
        for name in ("paper_results.jsonl", "paper_results.csv", "RESULTS.md")
    }
    (destination / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(
        json.dumps(
            dict(rows=len(result.rows), analyses=counts, sources=len(result.sources))
        )
    )


def headline_tables(rows):
    lines = [
        "",
        "## Selected result tables",
        "",
        "These are derived views of the frozen authorities linked below. The full viewer includes all indexed conditions and metrics.",
        "",
    ]
    for analysis, metric in [
        ("Evidence selectivity", "sensitivity_given_move"),
        ("Eight-seed domain/structure transfer", "prior_minus_matched_response_mae"),
    ]:
        selected = [
            r for r in rows if r["analysis"] == analysis and r["metric"] == metric
        ]
        if selected:
            lines += [
                "### " + analysis,
                "",
                "| Model | Condition | Estimate | Interval |",
                "| --- | --- | ---: | --- |",
            ]
            for r in selected:
                ci = (
                    "—"
                    if r["confidence_level"] is None
                    else f"{100*r['confidence_level']:.0f}% [{r['interval_lower']:.3f}, {r['interval_upper']:.3f}]"
                )
                lines.append(
                    f"| {r['model']} | {r['condition']} | {r['estimate']:.3f} | {ci} |"
                )
            lines += [""]
    for analysis, metrics in [
        ("Coin City primary", ["forecast_mae"]),
        ("318-market scale holdout", ["base_brier", "trained_seed_mean_brier"]),
        (
            "Fixed-history updating (Tables 1/22)",
            ["positive_success", "negative_success", "neutral_unchanged"],
        ),
    ]:
        selected = [
            r for r in rows if r["analysis"] == analysis and r["metric"] in metrics
        ]
        if analysis == "Coin City primary":
            selected = [r for r in selected if r["condition"].startswith("k=0;")]
        if selected:
            lines += [
                "### " + analysis,
                "",
                "| Model | Condition / metric | Estimate | Interval |",
                "| --- | --- | ---: | --- |",
            ]
            for r in selected:
                ci = (
                    "—"
                    if r["confidence_level"] is None
                    else f"{100*r['confidence_level']:.0f}% [{r['interval_lower']:.2f}, {r['interval_upper']:.2f}]"
                )
                label = (
                    r["condition"] if analysis == "Coin City primary" else r["metric"]
                )
                lines.append(f"| {r['model']} | {label} | {r['estimate']:.4f} | {ci} |")
            lines += [""]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "release/derived/results")
    parser.add_argument("--experiment", type=int, choices=(1, 2, 3, 4), action="append")
    args = parser.parse_args()
    write_results(args.out, args.data_root, args.experiment)
