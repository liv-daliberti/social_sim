"""Check the manuscript's eight-seed transfer table against frozen score files."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def recompute(size: str, data_root: Path = ROOT) -> list[dict]:
    report = json.loads(
        (
            data_root
            / "exp3_training_transfer/coin_city_structural/reports"
            / f"qwen3_{size}_step300_stochastic_eight_seed.json"
        ).read_text()
    )
    if report["seeds"] != list(range(42, 50)) or report["draws_per_task"] != 5:
        raise ValueError("Unexpected transfer roster")
    grouped = defaultdict(list)
    for relative, expected in report["score_file_sha256"].items():
        path = data_root / relative
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Frozen endpoint changed: {relative}")
        for line in raw.splitlines():
            row = json.loads(line)
            if row["arm"] in {"causal", "population_prior"} and row["cue"] == "correct":
                key = (
                    row["arm"],
                    int(row["seed"]),
                    row["domain"],
                    row["target_structure"],
                    row["task_id"],
                )
                grouped[key].append(float(row["response_mae"]))
    if any(len(values) != 5 for values in grouped.values()):
        raise ValueError("Incomplete five-draw endpoint")
    means = {key: float(np.mean(values)) for key, values in grouped.items()}
    output = []
    for cell in report["transfer_cells"]:
        domain, structure = cell["domain"], cell["target_structure"]
        differences = {}
        for seed in report["seeds"]:
            causal = {
                k[-1]: v
                for k, v in means.items()
                if k[:4] == ("causal", seed, domain, structure)
            }
            prior = {
                k[-1]: v
                for k, v in means.items()
                if k[:4] == ("population_prior", seed, domain, structure)
            }
            if len(causal) != 120 or set(prior) != set(causal):
                raise ValueError("Unpaired transfer task universe")
            differences[seed] = np.asarray(
                [prior[key] - causal[key] for key in sorted(causal)]
            )
            if (
                abs(
                    float(differences[seed].mean())
                    - cell["seed_level_contrasts"][str(seed)]
                )
                > 1e-12
            ):
                raise ValueError("Saved seed contrast disagrees with raw scores")
        original = cell["hierarchical_bootstrap"]
        rng = np.random.default_rng(original["bootstrap_seed"])
        draws = []
        seeds = np.asarray(report["seeds"])
        for _ in range(original["repetitions"]):
            selected = rng.choice(seeds, len(seeds), replace=True)
            draws.append(
                float(
                    np.mean(
                        [
                            np.mean(
                                rng.choice(
                                    differences[int(seed)],
                                    len(differences[int(seed)]),
                                    replace=True,
                                )
                            )
                            for seed in selected
                        ]
                    )
                )
            )
        estimate = float(np.mean([v.mean() for v in differences.values()]))
        low95, high95 = np.quantile(draws, [0.025, 0.975])
        if (
            max(
                abs(estimate - original["estimate"]),
                abs(low95 - original["ci95_low"]),
                abs(high95 - original["ci95_high"]),
            )
            > 1e-12
        ):
            raise ValueError("Original bootstrap authority does not reproduce")
        low90, high90 = np.quantile(draws, [0.05, 0.95])
        output.append(
            dict(
                model=f"Qwen3-{size.upper()}",
                cell=cell["key"],
                estimate=estimate,
                ci90=[float(low90), float(high90)],
                ci95=[float(low95), float(high95)],
            )
        )
    return output


if __name__ == "__main__":
    print(json.dumps({size: recompute(size) for size in ("8b", "4b")}, indent=2))
