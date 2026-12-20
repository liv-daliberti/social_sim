"""Check that public result rows preserve frozen values and run with external data."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
LOCAL_PREVIEW = ROOT / "release/derived/results-browser"
DATA_ROOT = (
    ROOT
    if LOCAL_PREVIEW.is_dir()
    else Path(os.environ.get("SOCIAL_SIM_DATA_ROOT", ROOT / "data")).resolve()
)
PREVIEW = LOCAL_PREVIEW if LOCAL_PREVIEW.is_dir() else DATA_ROOT / "results"
pytestmark = pytest.mark.skipif(
    not (PREVIEW / "paper_results.jsonl").exists(),
    reason="Results-data tests require the downloaded release; set SOCIAL_SIM_DATA_ROOT to its directory.",
)


def rows():
    return [
        json.loads(line)
        for line in (PREVIEW / "paper_results.jsonl").read_text().splitlines()
    ]


def pointer(data, path):
    for component in path.strip("/").split("/"):
        component = component.replace("~1", "/").replace("~0", "~")
        data = data[int(component)] if isinstance(data, list) else data[component]
    return data


def test_every_public_result_points_to_its_exact_frozen_value():
    reports = {}
    for row in rows():
        source = row["source_file"]
        if source not in reports:
            raw = (DATA_ROOT / source).read_bytes()
            reports[source] = (hashlib.sha256(raw).hexdigest(), json.loads(raw))
        sha, data = reports[source]
        assert row["source_sha256"] == sha
        value = pointer(data, row["source_pointer"])
        if isinstance(value, dict):
            assert row["metric"] == "trained_seed_mean_brier"
            value = sum(value[f"seed_{seed}"]["brier"] for seed in (42, 43, 44)) / 3
        if row["unit"] == "percentage points":
            value *= 100
        assert abs(row["estimate"] - value) < 1e-12
        assert row["confidence_level"] in (None, 0.90, 0.95)
        assert (row["interval_lower"] is None) == (row["confidence_level"] is None)


def test_results_cover_all_experiments_and_both_holdout_denominators():
    data = rows()
    assert {r["experiment"] for r in data} == {f"Experiment {i}" for i in range(1, 5)}
    analyses = {r["analysis"] for r in data}
    assert {
        "Arbitrary-label regime probes",
        "Fixed-window causal confirmation",
        "Supervised learnability",
        "Distribution-matched shuffled-target control",
        "Hosted model references",
        "Relational-depth diagnostic",
        "Reference-selection analysis",
        "Generator-population robustness",
        "Price-history ablation",
    } <= analyses
    updating = [
        r for r in data if r["analysis"] == "Fixed-history updating (Tables 1/22)"
    ]
    assert len(updating) == 9 and {r["n_observations"] for r in updating} == {316}
    corrected = next(
        r
        for r in updating
        if r["model"] == "Qwen3-14B" and r["metric"] == "positive_success"
    )
    assert round(corrected["interval_lower"], 2) == -1.92
    scale = [
        r
        for r in data
        if r["analysis"] == "318-market scale holdout" and r["metric"] == "base_brier"
    ]
    assert len(scale) == 7 and {r["n_observations"] for r in scale} == {318}
    robustness = {
        r["condition"]: r["n_observations"]
        for r in data
        if r["analysis"] == "Generator-population robustness"
        and r["model"] == "Llama-3.1-8B-Instruct"
    }
    assert robustness == {"original_population": 242, "harder_population": 229}
    with (PREVIEW / "paper_results.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == len(data)
    assert [float(r["estimate"]) for r in csv_rows] == [r["estimate"] for r in data]


@pytest.mark.parametrize(
    "number,folder",
    [
        (1, "exp1_updating"),
        (2, "exp2_context"),
        (3, "exp3_transfer"),
        (4, "exp4_markets"),
    ],
)
def test_experiment_entry_point_reads_only_explicit_data_directory(
    tmp_path, number, folder
):
    data = [r for r in rows() if r["experiment"] == f"Experiment {number}"]
    sources = {r["source_file"] for r in data}
    if number == 3:
        for source in list(sources):
            if "eight_seed.json" in source:
                sources.update(
                    json.loads((DATA_ROOT / source).read_text())["score_file_sha256"]
                )
    external = tmp_path / "downloaded-data"
    for source in sources:
        target = external / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DATA_ROOT / source, target)
    output = tmp_path / "generated-results"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / f"experiments/{folder}/summarize.py"),
            "--data-root",
            str(external),
            "--out",
            str(output),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
    )
    regenerated = [
        json.loads(line)
        for line in (output / "paper_results.jsonl").read_text().splitlines()
    ]
    assert regenerated == data
    assert {p.name for p in output.iterdir()} == {
        "paper_results.csv",
        "paper_results.jsonl",
        "RESULTS.md",
        "provenance.json",
    }
