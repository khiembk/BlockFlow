"""Correctness checks for `scripts/eval/periodic_real_checkpoint_eval.py`'s
pure trigger/manifest logic -- no GPU, no real model, no subprocess calls.
"""

from scripts.eval.periodic_real_checkpoint_eval import (
    extract_batch_number,
    find_latest_checkpoint,
    load_manifest,
    pending_eval_targets,
    save_manifest,
)


def test_extract_batch_number_matches_real_checkpoint_naming():
    assert extract_batch_number("ep0-ba16000-rank0.pt") == 16000
    assert extract_batch_number("ep0-ba120000-rank0.pt") == 120000


def test_extract_batch_number_ignores_latest_and_best_symlinks():
    assert extract_batch_number("latest-rank0.pt") is None
    assert extract_batch_number("best-rank0.pt") is None
    assert extract_batch_number("not-a-checkpoint.txt") is None


def test_find_latest_checkpoint_picks_highest_batch(tmp_path):
    for name in ["ep0-ba4000-rank0.pt", "ep0-ba20000-rank0.pt", "ep0-ba16000-rank0.pt"]:
        (tmp_path / name).write_bytes(b"fake")
    (tmp_path / "latest-rank0.pt").symlink_to(tmp_path / "ep0-ba20000-rank0.pt")

    result = find_latest_checkpoint(tmp_path)
    assert result is not None
    path, batch = result
    assert batch == 20000
    assert path.name == "ep0-ba20000-rank0.pt"


def test_find_latest_checkpoint_empty_dir_returns_none(tmp_path):
    assert find_latest_checkpoint(tmp_path) is None


def test_find_latest_checkpoint_nonexistent_dir_returns_none(tmp_path):
    assert find_latest_checkpoint(tmp_path / "does_not_exist") is None


def test_pending_eval_targets_only_multiples_of_eval_every():
    targets = pending_eval_targets(
        latest_batch=20000, eval_every=12000, max_duration=120000, done_batches=set()
    )
    assert targets == [12000]  # 24000 > 20000, not yet reached


def test_pending_eval_targets_excludes_already_done():
    targets = pending_eval_targets(
        latest_batch=40000,
        eval_every=12000,
        max_duration=120000,
        done_batches={12000},
    )
    assert targets == [24000, 36000]


def test_pending_eval_targets_never_exceeds_max_duration():
    targets = pending_eval_targets(
        latest_batch=200000,  # past the end, shouldn't happen but be safe
        eval_every=12000,
        max_duration=120000,
        done_batches=set(),
    )
    assert max(targets) == 120000
    assert all(t <= 120000 for t in targets)


def test_pending_eval_targets_ascending_order_for_catchup():
    targets = pending_eval_targets(
        latest_batch=60000, eval_every=12000, max_duration=120000, done_batches=set()
    )
    assert targets == sorted(targets)
    assert targets == [12000, 24000, 36000, 48000, 60000]


def test_save_manifest_creates_missing_parent_directory(tmp_path):
    """Regression test: a real run crashed with FileNotFoundError because
    `save_manifest` wrote directly to `manifest_path.with_suffix('.tmp')`
    without first ensuring `manifest_path.parent` exists (observed when
    `--manifest-path` pointed into a not-yet-created subdirectory)."""
    manifest_path = tmp_path / "not_yet_created" / "manifest.json"
    manifest = {"eval_type": "real_checkpoint_eval", "results": [{"batch": 12000}]}

    save_manifest(manifest_path, manifest)

    assert manifest_path.exists()
    assert load_manifest(manifest_path) == manifest
