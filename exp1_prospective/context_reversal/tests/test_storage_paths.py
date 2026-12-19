"""Storage relocation preserves raw evidence and rejects unaudited code edits."""
import hashlib
import json
from pathlib import Path

from exp1_prospective.context_reversal import storage_paths as storage


def test_maps_only_the_legacy_project_root(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'ROOT', tmp_path)
    assert storage.resolve_recorded_path('/n/fs/similarity/social_sim/data/a') == tmp_path / 'data/a'
    assert storage.resolve_recorded_path('/n/fs/similarity/social_sim_other/a') == Path('/n/fs/similarity/social_sim_other/a')
    assert storage.resolve_recorded_path('relative/a') == Path('relative/a')


def test_legacy_data_hashes_exact_retained_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'ROOT', tmp_path)
    monkeypatch.setattr(storage, '_RECEIPTS', None)
    (tmp_path / 'artifact.json').write_bytes(b'{"record":"unchanged"}')
    assert storage.file_sha256('/n/fs/similarity/social_sim/artifact.json') == hashlib.sha256(b'{"record":"unchanged"}').hexdigest()


def test_only_exact_recorded_code_edit_preserves_frozen_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'ROOT', tmp_path)
    monkeypatch.setattr(storage, '_RECEIPTS', None)
    path = tmp_path / 'code.py'
    path.write_bytes(b'relocated code')
    original = hashlib.sha256(b'original code').hexdigest()
    receipt = {'path':'code.py','original_sha256':original,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'preserve_frozen_code_identity':True}
    ledger = tmp_path / '.storage-migration/path-changes.jsonl'
    ledger.parent.mkdir()
    ledger.write_text(json.dumps(receipt) + '\n')
    assert storage.file_sha256(path) == original
    path.write_bytes(b'later edit')
    assert storage.file_sha256(path) == hashlib.sha256(b'later edit').hexdigest()
    assert storage.file_sha256(path) != original
