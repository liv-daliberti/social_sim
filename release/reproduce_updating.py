#!/usr/bin/env python3
"""Recompute final Tables 1/22 from saved forecasts, without inference or writes."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from manage import digest, read_json, recorded_relative, regular_file


ROOT = Path(__file__).resolve().parents[1]
AUTHORITY = "paper/wcug_five_seed_updating_20261112.json"
KEYS = ("positive_success", "negative_success", "neutral_unchanged")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def interval(rows, differences, connected_groups):
    groups = connected_groups(rows)
    require(len(groups) == 221, "Expected 221 connected market families")
    n = np.array([len(group) for group in groups])
    sums = np.array([differences[group].sum(axis=0) for group in groups])
    rng = np.random.default_rng(2026111103)
    samples = []
    for _ in range(100):
        counts = rng.multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=1000
        )
        samples.append((counts @ sums) / (counts @ n)[:, None])
    low, high = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    return low, high


def reproduce(data_root, with_intervals=False):
    authority = read_json(regular_file(data_root, AUTHORITY))
    for path, expected in authority["sources"].items():
        relative = recorded_relative(path, ROOT)
        require(
            digest(regular_file(data_root, relative)) == expected,
            f"Saved source checksum mismatch: {relative}",
        )
    module_path = ROOT / "exp3_training_transfer/polymarket/scripts/family_clusters.py"
    spec = importlib.util.spec_from_file_location(
        "release_family_clusters", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    all_differences, reference, results = [], None, []
    poly = data_root / "exp3_training_transfer/polymarket"
    for model_index, size in enumerate(("4b", "8b", "14b")):
        campaign = poly / f"qwen3_{size}_matched50_20261109"
        day = "20261111" if size == "14b" else "20261110"
        extension = poly / f"qwen3_{size}_matched50_seeds5_{day}"
        plan = read_lines(campaign / "plan.jsonl")
        require(
            plan == read_lines(extension / "plan.jsonl"),
            "Seed extension changed prompts",
        )
        rows = list({r["task_id"]: r for r in plan}.values())
        expected = {(r["task_id"], r["branch"]): r for r in plan}
        require(
            len(expected) == len(plan) == 1580 and len(rows) == 316,
            "Wrong updating cohort",
        )
        if reference is None:
            reference = rows
        require(reference == rows, "Model cohorts differ")
        arrays = {}
        for system in ["base"] + [f"seed_{seed}" for seed in range(42, 47)]:
            source = extension if system in {"seed_45", "seed_46"} else campaign
            folder = (
                source
                / "results"
                / ("base" if system == "base" else f"step_050/{system}")
            )
            records = read_lines(folder / "responses.jsonl")
            table = {(r["task_id"], r["branch"]): r for r in records}
            require(
                len(table) == len(records) == len(expected)
                and set(table) == set(expected),
                f"Incomplete or duplicate responses: {size}/{system}",
            )
            for key, row in table.items():
                draws = row["draws"]
                require(
                    row["system"] == system
                    and row["prompt_sha256"] == expected[key]["prompt_sha256"],
                    "Response identity/prompt mismatch",
                )
                require(
                    len(draws) == 5
                    and all(
                        type(p) in (float, int) and math.isfinite(p) and 0 <= p <= 1
                        for p in draws
                    ),
                    "Invalid or missing draws",
                )
                require(
                    type(row["probability"]) in (float, int)
                    and math.isfinite(row["probability"])
                    and abs(float(np.mean(draws)) - row["probability"]) < 1e-12,
                    "Saved probability disagrees with five draws",
                )
            if system != "base":
                manifest = read_json(folder / "manifest.json")
                checkpoint = manifest["checkpoint"]
                receipt = checkpoint["completion"]
                completion = regular_file(
                    data_root, recorded_relative(receipt["path"], ROOT)
                )
                training = read_json(completion)
                require(
                    digest(completion) == receipt["sha256"],
                    "Training completion checksum mismatch",
                )
                require(
                    checkpoint["seed"] == int(system[5:])
                    and checkpoint["evaluation_step"] == 50,
                    "Wrong training seed or evaluation step",
                )
                require(
                    training["status"] == "complete"
                    and training["training_rounds"] == 50
                    and training["step50_matches_final"]
                    and training["checked_counters"]["misc/policy_sgd_step"] == 400
                    and training["checkpoints"]["50"]["sha256"] == checkpoint["sha256"],
                    "Training completion disagrees with the saved analysis",
                )
            probs = {
                branch: np.array(
                    [table[r["task_id"], branch]["probability"] for r in rows]
                )
                for branch in ("none", "supportive", "opposing", "orthogonal")
            }
            arrays[system] = np.array(
                [
                    probs["supportive"] > probs["none"],
                    probs["opposing"] < probs["none"],
                    abs(probs["orthogonal"] - probs["none"]) <= 1e-12,
                ],
                dtype=float,
            ).T
        differences = (
            np.mean([arrays[f"seed_{s}"] for s in range(42, 47)], axis=0)
            - arrays["base"]
        )
        all_differences.append(differences)
        saved = authority["results"][model_index]
        require(
            saved["model"] == f"Qwen3-{size.upper()}"
            and saved["seeds"] == list(range(42, 47)),
            "Unexpected saved model roster",
        )
        effects = {}
        for j, key in enumerate(KEYS):
            value = float(differences[:, j].mean())
            require(
                abs(value - saved["effects"][key]["change"]) < 1e-12,
                "Point estimate mismatch",
            )
            require(
                saved["effects"][key]["questions"] == 316, "Saved denominator mismatch"
            )
            effects[key] = 100 * value
        results.append(dict(model=saved["model"], change_percentage_points=effects))
    if with_intervals:
        low, high = interval(
            reference,
            np.concatenate(all_differences, axis=1),
            module.connected_index_groups,
        )
        for i, result in enumerate(results):
            result["ci95_percentage_points"] = {}
            for j, key in enumerate(KEYS):
                saved = authority["results"][i]["effects"][key]
                lo, hi = float(low[i * 3 + j]), float(high[i * 3 + j])
                require(
                    abs(lo - saved["ci95_low"]) < 1e-12
                    and abs(hi - saved["ci95_high"]) < 1e-12,
                    "Bootstrap confidence interval mismatch",
                )
                result["ci95_percentage_points"][key] = [100 * lo, 100 * hi]
    return dict(
        status="reproduced",
        questions=316,
        training_seeds=list(range(42, 47)),
        draws_per_condition=5,
        intervals_recomputed=with_intervals,
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument(
        "--intervals",
        action="store_true",
        help="Recompute 100,000 paired family bootstrap draws",
    )
    args = parser.parse_args()
    print(
        json.dumps(reproduce(args.data_root, args.intervals), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
