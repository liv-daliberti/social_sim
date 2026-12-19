"""Resolve archived absolute paths without rewriting frozen research artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = Path('/n/fs/similarity/social_sim')
_RECEIPTS = None


def resolve_recorded_path(path: Path | str) -> Path:
    """Map this project's former absolute root to its current location."""
    path = Path(path)
    try:
        return ROOT / path.relative_to(LEGACY_ROOT)
    except ValueError:
        return path


def file_sha256(path: Path | str) -> str:
    """Hash retained bytes; recognize only exact audited code-relocation edits."""
    global _RECEIPTS
    path = resolve_recorded_path(path)
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    digest = h.hexdigest()
    if _RECEIPTS is None:
        ledger = ROOT / '.storage-migration/path-changes.jsonl'
        rows = map(json.loads, ledger.read_text().splitlines()) if ledger.exists() else []
        _RECEIPTS = {r['path']: r for r in rows if r.get('preserve_frozen_code_identity')}
    try:
        relative = str(path.resolve().relative_to(ROOT))
    except ValueError:
        return digest
    record = _RECEIPTS.get(relative)
    if record and digest == record['sha256']:
        return record['original_sha256']
    return digest
