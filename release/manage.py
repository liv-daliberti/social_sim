#!/usr/bin/env python3
"""Plan, export and verify a local research release without changing inputs.

Only the standard library is required. The selection policy is reviewed source;
the generated plan pins the actual worktree bytes, including uncommitted work.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
POLICY = Path(__file__).with_name("policy.json")
PRUNED = {
    ".git",
    ".runtime",
    ".pytest_cache",
    "__pycache__",
    "_archive",
    "archive",
    "adapter",
    "adapters",
    "artifacts",
    "backups",
    "build",
    "cache",
    "data",
    "dist",
    "failed_attempts",
    "logs",
    "outputs",
    "raw",
    "reports",
    "responses",
    "results",
    "runs",
    "wandb",
    "checkpoints",
    "snapshots",
    "audit",
    "results_ext",
    "analysis_ext",
    "analysis",
    "live",
}
CODE_SUFFIXES = {
    ".py",
    ".sh",
    ".sbatch",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".toml",
    ".html",
    ".css",
    ".js",
    ".tex",
    ".bib",
    ".bst",
    ".sty",
    ".svg",
    ".png",
    ".pdf",
    ".json",
}
FORBIDDEN_SUFFIXES = {
    ".pt",
    ".pth",
    ".safetensors",
    ".npz",
    ".npy",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".log",
    ".out",
    ".err",
    ".pyc",
    ".bak",
    ".orig",
    ".zip",
}
SECRETS = {
    "private key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "AWS credential": re.compile(rb"(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "provider credential": re.compile(
        rb"(?:sk-[A-Za-z0-9_-]{24,}|hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{30,})\b"
    ),
}


def relative_path(value):
    """Reject traversal and platform-dependent archive member names."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Invalid release path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value or value == ".":
        raise ValueError(f"Unsafe release path: {value!r}")
    return Path(value)


def regular_file(root, value):
    relative = relative_path(value)
    path = root / relative
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Symlinks are not release inputs: {value}")
    if not path.is_file():
        raise ValueError(f"Missing release input: {value}")
    return path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def check_content(path):
    """Never print matched credential contents; include only type and path."""
    tail = b""
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            text = tail + block
            for label, expression in SECRETS.items():
                for match in expression.finditer(text):
                    # Test the initial word boundary only at candidate matches.
                    # This avoids scanning every byte for a boundary in Arrow
                    # payloads and rejects substrings such as "risk-across-...".
                    if (
                        label != "private key"
                        and match.start()
                        and text[match.start() - 1]
                        in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"
                    ):
                        continue
                    raise ValueError(
                        f"Possible {label} in {path.name}; inspect locally"
                    )
            tail = text[-512:]
    if path.suffix == ".json":
        read_json(path)
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        json.loads(line)
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid JSONL: {path.name}:{line_number}"
                        ) from error


def allowed_data(path):
    parts = path.parts
    return (
        path.suffix not in FORBIDDEN_SUFFIXES
        and not any(
            p
            in {
                "logs",
                "cache",
                "__pycache__",
                "adapter",
                "adapters",
                "backups",
                "pilots",
                "archive",
                "_archive",
                "failed_attempts",
            }
            for p in parts
        )
        and not any(
            p.startswith(".") and p not in {".gitignore", ".gitattributes"}
            for p in parts
        )
        and not any(
            s in path.name.lower()
            for s in (".private.", "corrupt", "tokenizer", "resume", "optimizer")
        )
        and not path.name.startswith("private_key")
    )


def code_files(root, policy):
    """Select source from the existing Git candidate set, never Git history."""
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
    )
    for raw in sorted(set(result.stdout.split(b"\0"))):
        if not raw:
            continue
        value = os.fsdecode(raw)
        path = relative_path(value)
        if not (root / path).is_file() or (root / path).is_symlink():
            continue
        if value in policy["root_files"]:
            yield value
        elif path.parts[0] in policy["code_roots"] and path.suffix in CODE_SUFFIXES:
            if any(path.match(pattern) for pattern in policy.get("code_exclude", [])):
                continue
            if any(
                p in PRUNED or p.startswith((".venv", "generated_v"))
                for p in path.parts
            ):
                continue
            if any(
                word in path.name.lower()
                for word in ("draft", "private_interim", "proposed_paper")
            ):
                continue
            if any(p.startswith(("interim_", "pause_for_")) for p in path.parts):
                continue
            if path.suffix == ".json" and not any(
                path.match(pattern) for pattern in policy["code_json_patterns"]
            ):
                continue
            if path.suffix == ".txt" and not path.name.startswith(
                ("requirements", "README")
            ):
                continue
            if path.suffix == ".pdf" and "figures" not in path.parts:
                continue
            if allowed_data(path):
                yield value


def recorded_relative(value, root):
    for prefix in (
        str(root) + "/",
        "/n/fs/resemble/social_sim/",
        "/n/fs/similarity/social_sim/",
    ):
        if value.startswith(prefix):
            return value[len(prefix) :]
    return relative_path(value).as_posix()


def selection(root, policy):
    selected = {("code", p): "maintained_source" for p in code_files(root, policy)}
    for group in policy["data_groups"]:
        for pattern in group["patterns"]:
            matches = [
                p
                for p in root.glob(pattern)
                if p.is_file() and allowed_data(p.relative_to(root))
            ]
            if not matches:
                raise ValueError(f"Empty data selection: {pattern}")
            for path in matches:
                selected[("data", path.relative_to(root).as_posix())] = group["id"]
    # Exact score files and ledgers, selected by frozen authorities rather than
    # broad recursive report/runs globs that also collect failed runs.
    for authority in policy["score_authorities"]:
        report = read_json(regular_file(root, authority))
        selected[("data", authority)] = "frozen_authorities"
        hashes = report.get("score_file_sha256")
        if hashes is None:
            hashes = {value: None for value in report["score_files"]}
        for value, expected in hashes.items():
            relative = recorded_relative(value, root)
            path = regular_file(root, relative)
            if not allowed_data(Path(relative)) or (
                expected is not None and digest(path) != expected
            ):
                raise ValueError(f"Frozen score checksum mismatch: {relative}")
            selected[("data", relative)] = "registered_scores"
        if "ledger" in report:
            relative = recorded_relative(report["ledger"], root)
            if digest(regular_file(root, relative)) != report["ledger_sha256"]:
                raise ValueError(f"Frozen ledger checksum mismatch: {relative}")
            selected[("data", relative)] = "registered_ledgers"
    # Every input read by the final five-seed updating analysis is explicitly
    # enumerated and hashed by that saved analysis, including completion receipts.
    report = read_json(root / policy["updating_authority"])
    for value, expected in report["sources"].items():
        relative = recorded_relative(value, root)
        if digest(regular_file(root, relative)) != expected:
            raise ValueError(f"Updating source checksum mismatch: {relative}")
        if not allowed_data(Path(relative)):
            raise ValueError(f"Disallowed updating source: {relative}")
        selected[("data", relative)] = "five_seed_updating"
        if Path(relative).name == "manifest.json":
            endpoint = read_json(regular_file(root, relative))
            receipt = (endpoint.get("checkpoint") or {}).get("completion")
            if receipt:
                completion = recorded_relative(receipt["path"], root)
                if (
                    not allowed_data(Path(completion))
                    or digest(regular_file(root, completion)) != receipt["sha256"]
                ):
                    raise ValueError(
                        f"Training completion checksum mismatch: {completion}"
                    )
                selected[("data", completion)] = "updating_training_completions"
    for authority in policy.get("response_authorities", []):
        report = read_json(regular_file(root, authority))
        hashes = dict(report.get("response_sha256", {}))
        if isinstance(report.get("provenance"), dict):
            hashes.update(report["provenance"].get("response_sha256", {}))
            response = report["provenance"].get("responses")
            if response:
                hashes[response["path"]] = response["sha256"]
        if not hashes:
            raise ValueError(f"Missing response provenance: {authority}")
        for value, expected in hashes.items():
            relative = recorded_relative(value, root)
            if (
                not allowed_data(Path(relative))
                or digest(regular_file(root, relative)) != expected
            ):
                raise ValueError(f"Frozen response checksum mismatch: {relative}")
            selected[("data", relative)] = "registered_context_responses"
    if policy.get("preview_provenance"):
        preview = read_json(regular_file(root, policy["preview_provenance"]))
        for value, expected in preview["inputs"].items():
            if digest(regular_file(root, value)) != expected:
                raise ValueError(f"Stale Hugging Face preview input: {value}")
        if (
            digest(regular_file(root, policy["preview_data"]))
            != preview["output_sha256"]
        ):
            raise ValueError("Modified Hugging Face preview")
    if policy.get("supporting_registry"):
        registry = read_json(regular_file(root, policy["supporting_registry"]))
        for relative, expected in registry["files"].items():
            if not allowed_data(Path(relative)):
                raise ValueError(f"Disallowed supporting data: {relative}")
            if digest(regular_file(root, relative)) != expected:
                raise ValueError(f"Supporting data checksum mismatch: {relative}")
            selected[("data", relative)] = "final_paper_supporting_data"
    if policy.get("results_provenance"):
        provenance = read_json(regular_file(root, policy["results_provenance"]))
        for relative, expected in provenance["sources"].items():
            if digest(regular_file(root, relative)) != expected:
                raise ValueError(f"Stale results-index input: {relative}")
        if (
            digest(regular_file(root, policy["results_data"]))
            != provenance["output_sha256"]
        ):
            raise ValueError("Modified results index")
        if (
            digest(root / "release/prepare_results.py")
            != provenance["generator_sha256"]
        ):
            raise ValueError("Results index needs regeneration after generator changes")
    # Keep a path in one component only: data overlays the code tree on unpack.
    for component, path in list(selected):
        if component == "data":
            selected.pop(("code", path), None)
    return selected


def make_plan(root, policy_path):
    policy = read_json(policy_path)
    selected = selection(root, policy)
    overrides = {
        (item["component"], item["path"]): item["source"]
        for item in policy.get("publish_files", [])
    }
    for key in overrides:
        selected[key] = "distribution_metadata"
    records = []
    for (component, relative), group in sorted(selected.items()):
        source = overrides.get((component, relative), relative)
        path = regular_file(root, source)
        if not allowed_data(Path(relative)):
            raise ValueError(f"Prohibited release file: {relative}")
        check_content(path)
        records.append(
            dict(
                component=component,
                path=relative,
                source=source,
                group=group,
                bytes=path.stat().st_size,
                sha256=digest(path),
                executable=bool(path.stat().st_mode & 0o111),
            )
        )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    return dict(
        schema_version=1,
        status="local_candidate",
        source_revision=revision,
        worktree_is_dirty=bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
        ),
        policy_sha256=digest(policy_path),
        files=records,
        publication_blockers=policy["publication_blockers"],
        excluded=policy["excluded"],
        paper=policy["paper"],
        licenses=policy.get("licenses", {}),
    )


def validate_records(records):
    seen = set()
    paths = set()
    for record in records:
        if record["component"] not in {"code", "data"}:
            raise ValueError("Unknown component")
        relative_path(record["path"])
        source = relative_path(record.get("source", record["path"]))
        if not allowed_data(source):
            raise ValueError(f"Prohibited release source: {source}")
        if record["path"] in {"release_manifest.json", "release_component.json"}:
            raise ValueError("Reserved release metadata path")
        key = (record["component"], record["path"])
        if key in seen or (
            record["path"] in paths
            and record["path"]
            not in {"README.md", ".gitattributes", "LICENSE", "THIRD_PARTY.md"}
        ):
            raise ValueError(f"Duplicate release member: {key}")
        seen.add(key)
        paths.add(record["path"])
        if not allowed_data(Path(record["path"])):
            raise ValueError(f"Prohibited release member: {record['path']}")
        if not re.fullmatch(r"[a-f0-9]{64}", record["sha256"]):
            raise ValueError("Invalid checksum")
    return seen


def build(root, plan, destination):
    validate_records(plan["files"])
    if destination.exists():
        raise ValueError(f"Refusing to overwrite: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".release-stage-", dir=destination.parent))
    try:
        for record in plan["files"]:
            source = regular_file(root, record.get("source", record["path"]))
            if digest(source) != record["sha256"]:
                raise ValueError(f"Input changed after planning: {record['path']}")
            check_content(source)
            target = stage / record["component"] / record["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            target.chmod(0o755 if record["executable"] else 0o644)
            if (
                target.stat().st_size != record["bytes"]
                or digest(target) != record["sha256"]
            ):
                raise ValueError(f"Input changed during export: {record['path']}")
        write_new(stage / "release_manifest.json", plan)
        for component in {record["component"] for record in plan["files"]}:
            write_new(
                stage / component / "release_component.json",
                component_metadata(plan, component),
            )
        verify(stage)
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def component_metadata(plan, component):
    return dict(
        schema_version=1,
        status=plan.get("status", "local_candidate"),
        source_revision=plan.get("source_revision"),
        component=component,
        publication_blockers=plan.get("publication_blockers", []),
        licenses=plan.get("licenses", {}),
        files=[record for record in plan["files"] if record["component"] == component],
    )


def verify_component(directory):
    plan = read_json(regular_file(directory, "release_component.json"))
    validate_records(plan["files"])
    if plan["component"] not in {"code", "data"} or any(
        record["component"] != plan["component"] for record in plan["files"]
    ):
        raise ValueError("Component identity mismatch")
    expected = {record["path"] for record in plan["files"]}
    actual = set()
    for base, dirs, names in os.walk(directory, followlinks=False):
        for name in dirs + names:
            if (Path(base) / name).is_symlink():
                raise ValueError("Unexpected symlink in component")
        if Path(base) == directory:
            dirs[:] = [name for name in dirs if name != ".git"]
        if Path(base) == directory / ".cache":
            dirs[:] = [name for name in dirs if name != "huggingface"]
        for name in names:
            path = (Path(base) / name).relative_to(directory).as_posix()
            if path != "release_component.json":
                actual.add(path)
    if expected != actual:
        raise ValueError("Component member mismatch")
    for record in plan["files"]:
        path = regular_file(directory, record["path"])
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Component checksum mismatch: {record['path']}")
    return plan


def verify(bundle):
    plan = read_json(regular_file(bundle, "release_manifest.json"))
    expected = validate_records(plan["files"])
    actual = set()
    for directory, dirs, names in os.walk(bundle, followlinks=False):
        for name in dirs + names:
            if (Path(directory) / name).is_symlink():
                raise ValueError("Unexpected symlink in bundle")
        for name in names:
            relative = (Path(directory) / name).relative_to(bundle)
            if relative.as_posix() == "release_manifest.json":
                continue
            if len(relative.parts) == 2 and relative.name == "release_component.json":
                component = relative.parts[0]
                metadata = read_json(regular_file(bundle, relative.as_posix()))
                if metadata != component_metadata(plan, component):
                    raise ValueError("Component metadata disagrees with bundle")
                continue
            actual.add((relative.parts[0], Path(*relative.parts[1:]).as_posix()))
    if actual != expected:
        raise ValueError(
            f"Bundle member mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}"
        )
    for record in plan["files"]:
        path = regular_file(bundle, record["component"] + "/" + record["path"])
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Bundle checksum mismatch: {record['path']}")
    for component in {record["component"] for record in plan["files"]}:
        if not (bundle / component / "release_component.json").is_file():
            raise ValueError("Missing component metadata")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("build")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("verify")
    p.add_argument("bundle", type=Path)
    p = commands.add_parser("verify-component")
    p.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        plan = make_plan(ROOT, POLICY)
        write_new(args.out, plan)
    elif args.command == "build":
        plan = read_json(args.plan)
        build(ROOT, plan, args.out)
    elif args.command == "verify":
        plan = verify(args.bundle)
    else:
        plan = verify_component(args.directory)
    totals = Counter()
    for record in plan["files"]:
        totals[record["component"]] += record["bytes"]
    print(
        json.dumps(
            dict(
                files=len(plan["files"]),
                bytes=dict(totals),
                status=plan["status"],
                publication_blockers=plan["publication_blockers"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
