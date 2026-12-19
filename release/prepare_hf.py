#!/usr/bin/env python3
"""Create a tidy Hugging Face preview from verified frozen updating predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from manage import digest, write_new
from reproduce_updating import reproduce, read_lines, ROOT


def prepare(destination):
    if destination.exists():
        raise ValueError(f"Refusing to overwrite: {destination}")
    verification = reproduce(ROOT)
    records = []
    sources = {}
    poly = ROOT / "exp3_training_transfer/polymarket"
    for size in ("4b", "8b", "14b"):
        campaign = poly / f"qwen3_{size}_matched50_20261109"
        day = "20261111" if size == "14b" else "20261110"
        extension = poly / f"qwen3_{size}_matched50_seeds5_{day}"
        plan = read_lines(campaign / "plan.jsonl")
        tasks = list({r["task_id"]: r for r in plan}.values())
        for system in ["base"] + [f"seed_{seed}" for seed in range(42, 47)]:
            source = extension if system in {"seed_45", "seed_46"} else campaign
            folder = (
                source
                / "results"
                / ("base" if system == "base" else f"step_050/{system}")
            )
            path = folder / "responses.jsonl"
            sources[path.relative_to(ROOT).as_posix()] = digest(path)
            table = {
                (r["task_id"], r["branch"]): r["probability"] for r in read_lines(path)
            }
            for task in tasks:
                probabilities = {
                    branch: table[task["task_id"], branch]
                    for branch in ("none", "supportive", "opposing", "orthogonal")
                }
                records.append(
                    dict(
                        model=f"Qwen3-{size.upper()}",
                        system=system,
                        training_seed=0 if system == "base" else int(system[5:]),
                        training_rounds=0 if system == "base" else 50,
                        task_id=task["task_id"],
                        event_id=str(task["event_id"]),
                        probability_no_news=probabilities["none"],
                        probability_supporting=probabilities["supportive"],
                        probability_opposing=probabilities["opposing"],
                        probability_irrelevant=probabilities["orthogonal"],
                        success_supporting=probabilities["supportive"]
                        > probabilities["none"],
                        success_opposing=probabilities["opposing"]
                        < probabilities["none"],
                        success_irrelevant=abs(
                            probabilities["orthogonal"] - probabilities["none"]
                        )
                        <= 1e-12,
                    )
                )
    if len(records) != 5688:
        raise ValueError("Unexpected preview row count")
    destination.mkdir(parents=True)
    output = destination / "updating_per_question.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_new(
        destination / "provenance.json",
        dict(
            rows=len(records),
            inputs=sources,
            output_sha256=digest(output),
            generator_sha256=digest(Path(__file__)),
            verification=verification,
            note="Derived preview only. Frozen response files are retained separately without rewriting.",
        ),
    )
    print(json.dumps(dict(rows=len(records), output=str(output))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "release/derived")
    prepare(parser.parse_args().out)
