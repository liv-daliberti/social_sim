"""The corrected paper tables must reproduce released predictions and intervals."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from paper.manuscript_checks import row_values, assert_rounded_values


def test_corrected_tables_match_saved_forecasts_and_family_bootstrap(tmp_path):
    authority = ROOT / "paper/wcug_five_seed_updating_20261112.json"
    original = authority.read_bytes()
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "paper/generate_final_updating_tables.py"),
            "--out",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
    )
    result = subprocess.run(
        [sys.executable, str(ROOT / "release/reproduce_updating.py"), "--intervals"],
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
    )
    report = json.loads(result.stdout)
    assert report["status"] == "reproduced" and report["questions"] == 316
    assert report["training_seeds"] == list(range(42, 47))
    assert report["intervals_recomputed"]
    main = (tmp_path / "final_updating_main.tex").read_text()
    appendix = (tmp_path / "final_updating_intervals.tex").read_text()
    keys = ("positive_success", "negative_success", "neutral_unchanged")
    for row in report["results"]:
        changes = [row["change_percentage_points"][key] for key in keys]
        intervals = [
            value
            for key in keys
            for value in [
                row["change_percentage_points"][key],
                *row["ci95_percentage_points"][key],
            ]
        ]
        assert_rounded_values(row_values(main, row["model"]), changes, 2)
        assert_rounded_values(row_values(appendix, row["model"]), intervals, 2)
    assert "-1.92" in appendix and "-1.96" not in appendix
    assert authority.read_bytes() == original
    # Checked-in table bodies must be regenerated when the frozen authority changes.
    for name in ("final_updating_main.tex", "final_updating_intervals.tex"):
        assert (ROOT / "paper/tables" / name).read_bytes() == (
            tmp_path / name
        ).read_bytes()
