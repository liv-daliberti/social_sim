"""Collect final-paper diagnostic inputs through their recorded provenance hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from manage import ROOT, allowed_data, recorded_relative, regular_file

DIAGNOSTICS = "exp3_training_transfer/overnight_diagnostics_20260921"
CONTEXT = "exp1_prospective/context_reversal"
EXTENSIONS = {".json", ".jsonl", ".csv", ".arrow"}


def collect():
    selected = {}
    pending = []

    def add(value, expected=None):
        relative = recorded_relative(value, ROOT)
        if Path(relative).suffix not in EXTENSIONS or not allowed_data(Path(relative)):
            return
        if not relative.startswith((DIAGNOSTICS + "/", CONTEXT + "/")):
            return
        path = regular_file(ROOT, relative)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and digest != expected:
            raise ValueError(f"Frozen diagnostic checksum mismatch: {relative}")
        if relative in selected:
            return
        selected[relative] = digest
        if path.suffix == ".json":
            pending.append((relative, json.loads(path.read_text())))

    # Exact scientific authorities used by the final manuscript's diagnostics.
    for file in [
        "shuffled_control/results.json",
        "shuffled_control/finalization_status.json",
        "shuffled_control/freeze.json",
        "shuffled_control/data/manifest.json",
        "evidence_use/analysis_ext/summary.json",
        "evidence_use/data_ext/frozen_manifest.json",
        "structure/completion_receipt.json",
        "structure/manifest.json",
        "structure/diagnostic.jsonl",
        "structure/baseline_omission_audit.json",
    ]:
        add(f"{DIAGNOSTICS}/{file}")
    # Include every component result used in the four-seed SFT and native-cell
    # appendix tables. Training adapters and optimizer states remain excluded.
    for parent, pattern in [
        ("learnability/runs", "forecast_*/component_results/*"),
        ("native_cells/runs", "native_*/component_results/*"),
    ]:
        for path in sorted((ROOT / DIAGNOSTICS / parent).glob(pattern)):
            if path.is_file():
                add(path.relative_to(ROOT).as_posix())
    for path in (ROOT / DIAGNOSTICS / "native_cells").glob("train_*.jsonl"):
        add(path.relative_to(ROOT).as_posix())
    receipt = json.loads(
        (ROOT / DIAGNOSTICS / "structure/completion_receipt.json").read_text()
    )
    for model, metadata in receipt["models"].items():
        for suffix, key in [
            (".jsonl", "outputs_sha256"),
            (".summary.json", "summary_sha256"),
        ]:
            add(f"{DIAGNOSTICS}/structure/results/{model}{suffix}", metadata[key])
    # The earlier 20-family comparison is reported in Appendix B alongside the
    # later finite-rule experiment, so its designs and predictions are needed too.
    for name in (
        "qwen3_32b",
        "qwen2_5_72b_instruct",
        "llama3_1_70b_instruct",
        "frontier_gpt56_pilot_v1",
    ):
        add(f"{CONTEXT}/results/{name}/summary.json")

    add(f"{CONTEXT}/results/ladder_dev_v1/ladder_calibration.json")

    # Copy the table-generator authorities, resolving the virtual /summary keys
    # to the actual component summary files named by the generator.
    for file in ("exp3_diagnostics_sources.json", "exp3_shuffled_control_sources.json"):
        spec = json.loads((ROOT / "paper/tables" / file).read_text())
        base = spec["artifact_root"]
        for name, digest in spec["source_sha256"].items():
            if name.endswith("/summary"):
                candidates = list(
                    (ROOT / base / name[: -len("/summary")] / "component_results").glob(
                        "*.summary.json"
                    )
                )
                if len(candidates) != 1:
                    raise ValueError(f"Ambiguous component summary: {name}")
                relative = candidates[0].relative_to(ROOT).as_posix()
            else:
                relative = base + "/" + name
            add(relative, digest)

    def walk(obj, base):
        if isinstance(obj, dict):
            if isinstance(obj.get("path"), str) and "files_sha256" in obj:
                base = recorded_relative(obj["path"], ROOT)
                if obj.get("donor_map_sha256"):
                    add(base + "/donor_map.json", obj["donor_map_sha256"])
            if isinstance(obj.get("jsonl"), str) and re.fullmatch(
                r"[0-9a-f]{64}", str(obj.get("sha256", ""))
            ):
                add(obj["jsonl"], obj["sha256"])
            if isinstance(obj.get("path"), str) and re.fullmatch(
                r"[0-9a-f]{64}", str(obj.get("sha256", ""))
            ):
                value = obj["path"]
                if not value.startswith(("/", "exp1_", "exp3_")):
                    value = base + "/" + value
                add(value, obj["sha256"])
            for key, value in obj.items():
                if (
                    "/" in key
                    and isinstance(value, str)
                    and re.fullmatch(r"[0-9a-f]{64}", value)
                ):
                    path = (
                        key
                        if key.startswith(("/", "exp1_", "exp3_"))
                        else base + "/" + key
                    )
                    add(path, value)
                elif isinstance(value, (dict, list)):
                    walk(value, base)
        elif isinstance(obj, list):
            for value in obj:
                walk(value, base)

    while pending:
        relative, data = pending.pop()
        # Relative gain-prediction paths are rooted in evidence_use, while the
        # other recorded diagnostic paths are generally absolute project paths.
        base = (
            DIAGNOSTICS + "/evidence_use"
            if "/evidence_use/" in relative
            else str(Path(relative).parent)
        )
        walk(data, base)
    return dict(
        schema_version=1,
        purpose="Final-paper supporting diagnostic data; excludes weights, activations and human participant records.",
        files=dict(sorted(selected.items())),
    )


if __name__ == "__main__":
    result = collect()
    destination = Path(__file__).with_name("supporting_data.json")
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(files=len(result["files"]), output=str(destination))))
