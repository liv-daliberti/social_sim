"""Exercise the release boundary against altered, missing and unsafe inputs."""

import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "release_manage", Path(__file__).parents[1] / "manage.py"
)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


@pytest.fixture
def candidate(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    (root / "tasks.jsonl").write_text('{"task_id":"frozen"}\n')
    (root / "run.py").write_text('print("offline")\n')
    records = []
    for component, name in [("code", "run.py"), ("data", "tasks.jsonl")]:
        records.append(
            dict(
                component=component,
                path=name,
                group="fixture",
                bytes=(root / name).stat().st_size,
                sha256=m.digest(root / name),
                executable=False,
            )
        )
    return root, dict(files=records), tmp_path / "bundle"


def test_export_verifies_without_original_workspace(candidate):
    root, plan, bundle = candidate
    m.build(root, plan, bundle)
    (root / "tasks.jsonl").unlink()
    assert m.verify(bundle)["files"] == plan["files"]


def test_components_verify_when_distributed_separately(candidate, tmp_path):
    root, plan, bundle = candidate
    m.build(root, plan, bundle)
    data = tmp_path / "huggingface-data"
    (bundle / "data").rename(data)
    assert m.verify_component(data)["component"] == "data"
    (data / "tasks.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        m.verify_component(data)


def test_huggingface_download_metadata_is_not_research_data(candidate):
    root, plan, bundle = candidate
    m.build(root, plan, bundle)
    data = bundle / "data"
    metadata = data / ".cache/huggingface/download"
    metadata.mkdir(parents=True)
    (metadata / "tasks.jsonl.metadata").write_text("download metadata")
    assert m.verify_component(data)["component"] == "data"
    (data / ".cache/other-file").write_text("unexpected research payload")
    with pytest.raises(ValueError, match="member mismatch"):
        m.verify_component(data)


def test_component_metadata_must_match_bundle_authority(candidate):
    root, plan, bundle = candidate
    m.build(root, plan, bundle)
    path = bundle / "data/release_component.json"
    value = json.loads(path.read_text())
    value["files"] = []
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="metadata"):
        m.verify(bundle)


def test_changed_source_never_publishes_partial_bundle(candidate):
    root, plan, bundle = candidate
    (root / "tasks.jsonl").write_text('{"task_id":"changed"}\n')
    with pytest.raises(ValueError, match="changed after planning"):
        m.build(root, plan, bundle)
    assert not bundle.exists()
    assert not list(bundle.parent.glob(".release-stage-*"))


def test_existing_export_is_never_overwritten(candidate):
    root, plan, bundle = candidate
    m.build(root, plan, bundle)
    with pytest.raises(ValueError, match="overwrite"):
        m.build(root, plan, bundle)
    assert m.verify(bundle)


@pytest.mark.parametrize("change", ["edit", "remove", "extra", "symlink"])
def test_verify_rejects_incomplete_or_modified_bundle(candidate, change):
    root, plan, bundle = candidate
    m.build(root, plan, bundle)
    data = bundle / "data/tasks.jsonl"
    if change == "edit":
        data.write_text('{"task_id":"tampered"}\n')
    elif change == "remove":
        data.unlink()
    elif change == "extra":
        (bundle / "data/extra.json").write_text("{}")
    else:
        data.unlink()
        data.symlink_to(root / "tasks.jsonl")
    with pytest.raises(ValueError):
        m.verify(bundle)


@pytest.mark.parametrize(
    "name", ["../outside", "/absolute", "a/../../outside", "a\\outside", "a//b", "."]
)
def test_untrusted_plan_cannot_escape_export_directory(candidate, name):
    root, plan, bundle = candidate
    plan["files"][0]["path"] = name
    with pytest.raises(ValueError):
        m.build(root, plan, bundle)
    assert not bundle.exists()


def test_source_directory_symlink_is_rejected(candidate):
    root, plan, bundle = candidate
    (root / "alias").symlink_to(root, target_is_directory=True)
    plan["files"][0]["path"] = "alias/run.py"
    with pytest.raises(ValueError, match="Symlinks"):
        m.build(root, plan, bundle)


def test_renaming_a_prohibited_source_does_not_bypass_boundary(candidate):
    root, plan, bundle = candidate
    path = root / "weights.safetensors"
    path.write_bytes(b"fake weights")
    plan["files"][0].update(
        source=path.name, sha256=m.digest(path), bytes=path.stat().st_size
    )
    with pytest.raises(ValueError, match="Prohibited release source"):
        m.build(root, plan, bundle)


def test_credential_split_across_scan_blocks_is_rejected(tmp_path):
    path = tmp_path / "sensitive.txt"
    path.write_bytes(b" " * (1024 * 1024 - 5) + b"sk-" + b"a" * 40)
    with pytest.raises(ValueError, match="provider credential") as error:
        m.check_content(path)
    assert "a" * 40 not in str(error.value)
    path.write_bytes(
        b"/financial-stability/monitoring-risk-across-the-financial-system.htm"
    )
    m.check_content(path)


def test_invalid_jsonl_is_rejected(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{}\nnot-json\n")
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        m.check_content(path)


def test_duplicate_members_are_rejected(candidate):
    root, plan, bundle = candidate
    plan["files"].append(plan["files"][0].copy())
    with pytest.raises(ValueError, match="Duplicate"):
        m.build(root, plan, bundle)


def test_human_review_export_contains_only_pooled_counts():
    data = json.loads(
        (Path(__file__).parents[1] / "human_review_aggregate.json").read_text()
    )
    assert set(data) == {
        "protocol_version",
        "completed_reviewers",
        "included_completed_reviewers",
        "excluded_reviewers",
        "pooled_included",
        "source_sha256",
        "scope",
    }
    assert all(
        type(data[k]) is int
        for k in (
            "completed_reviewers",
            "included_completed_reviewers",
            "excluded_reviewers",
        )
    )
    assert set(data["pooled_included"]) == {
        "direction_correct_n",
        "direction_correct_rate",
        "direction_denom",
        "premise_usable_denom",
        "premise_usable_rate",
        "premise_usable_yes_n",
    }
