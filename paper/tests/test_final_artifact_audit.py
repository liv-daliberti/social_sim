"""Guard exact printed-cell comparison without requiring a model or final PDF."""

import json
from pathlib import Path

import pytest

from paper.audit_final_artifacts import compare_table_rows, audit

ROOT = Path(__file__).resolve().parents[2]


def test_artifact_map_covers_every_final_number():
    items = json.loads((ROOT / "paper/final_artifact_map.json").read_text())["objects"]
    assert {r["id"] for r in items} == {
        *[f"Table {i}" for i in range(1, 24)],
        *[f"Figure {i}" for i in range(1, 10)],
    }
    assert len(items) == 32
    assert all(r["inputs"] and r["command"] for r in items)


def test_printed_numeric_drift_is_rejected():
    table = r"\midrule" + "\nModel & .123 & -.456 \\\\\n"
    assert compare_table_rows(table, "Model .123 -.456", 10)[0]["status"] == "matches"
    assert (
        compare_table_rows(table, "Model .124 -.456", 10)[0]["status"]
        == "unresolved_row"
    )
    assert (
        compare_table_rows(table, "Model .123 +.456", 10)[0]["status"]
        == "unresolved_row"
    )


def test_known_ci_exception_does_not_accept_other_changes():
    table = r"\midrule" + "\nQwen3-14B & -.63 [-1.92, +.62] \\\\\n"
    assert (
        compare_table_rows(table, "Qwen3-14B -.63 [-1.96, +.62]", 22)[0]["status"]
        == "known_ci_correction"
    )
    assert (
        compare_table_rows(table, "Qwen3-14B -.64 [-1.96, +.62]", 22)[0]["status"]
        == "unresolved_row"
    )


def test_audit_rejects_an_unregistered_pdf_before_parsing(tmp_path):
    path = tmp_path / "different.pdf"
    path.write_bytes(b"not-the-reference-paper")
    with pytest.raises(ValueError, match="Unexpected reference PDF"):
        audit(path, tmp_path)
