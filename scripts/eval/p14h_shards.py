"""P14h Phase 1: atomic shard I/O, cheap resume, and N=150-record splicing
for the N=1000 sharded eval launcher.

Each arm's output lives under `outputs/p14h/phase1/<arm>/`:
  shards/shard_{lo:04d}-{hi:04d}.json  -- one file per 25-sample shard
  _shard_index.json                    -- {filename: {lo, hi, count}}, small
  _completion_report.json              -- written once, after full verification

A shard's existence in `_shard_index.json` is only ever written AFTER its
own file has been atomically replaced on disk, so resume never has to
distinguish a torn write from a missing shard -- if the index doesn't know
about it, it's missing, full stop. Resuming reads only this one small index
file, never the (up to 40) full shard files, to compute `missing_ids`.
"""
import glob
import hashlib
import json
import os

import torch

SHARD_SIZE = 25
TOTAL_SAMPLES = 1000


def _write_json_atomic(path: str, payload: dict) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def arm_dir(root: str, arm: str) -> str:
    return os.path.join(root, arm)


def shard_dir(root: str, arm: str) -> str:
    return os.path.join(arm_dir(root, arm), "shards")


def shard_filename(lo: int, hi: int) -> str:
    return f"shard_{lo:04d}-{hi:04d}.json"


def shard_index_path(root: str, arm: str) -> str:
    return os.path.join(arm_dir(root, arm), "_shard_index.json")


def completion_report_path(root: str, arm: str) -> str:
    return os.path.join(arm_dir(root, arm), "_completion_report.json")


def read_shard_index(root: str, arm: str) -> dict:
    path = shard_index_path(root, arm)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def write_shard(root: str, arm: str, lo: int, hi: int, meta: dict, records: list) -> None:
    """Writes one shard file atomically, then atomically updates the index
    -- only after the shard file's own `os.replace` has returned, so the
    index never claims a shard that isn't durably on disk yet."""
    assert len(records) == hi - lo + 1, f"shard [{lo},{hi}] expects {hi - lo + 1} records, got {len(records)}"
    sd = shard_dir(root, arm)
    os.makedirs(sd, exist_ok=True)
    payload = {**meta, "arm": arm, "shard_id_range": [lo, hi], "records": records}
    filename = shard_filename(lo, hi)
    _write_json_atomic(os.path.join(sd, filename), payload)

    os.makedirs(arm_dir(root, arm), exist_ok=True)
    index = read_shard_index(root, arm)
    index[filename] = {"lo": lo, "hi": hi, "count": len(records)}
    _write_json_atomic(shard_index_path(root, arm), index)


def missing_ids(root: str, arm: str, total: int = TOTAL_SAMPLES) -> list:
    index = read_shard_index(root, arm)
    covered = set()
    for entry in index.values():
        if entry["count"] == entry["hi"] - entry["lo"] + 1:
            covered.update(range(entry["lo"], entry["hi"] + 1))
    return sorted(set(range(total)) - covered)


def shard_record(sample_id: int, record: dict, source: str) -> dict:
    out = dict(record)
    out["sample_id"] = sample_id
    out["source"] = source
    return out


def splice_n150(
    root: str, arm: str, n150_path: str, policy_checkpoint_path: str,
    generator_checkpoint_sha256: str, architecture: str,
    expected_base_seed: int = 2815860, expected_h: int = 85, expected_window: int = 16,
) -> None:
    """Verifies the existing N=150 eval file's protocol matches a fresh
    N=1000 run's before splicing its 150 records in as sample IDs 0-149,
    converted into the same atomic-shard format fresh records use (so
    downstream merge/scoring code only ever has to understand one schema).
    Raises loudly on any mismatch rather than silently trusting a possibly
    stale/incompatible file."""
    with open(n150_path) as f:
        data = json.load(f)
    meta = data["metadata"]
    records = data["records"]
    if meta.get("H") != expected_h or meta.get("window") != expected_window:
        raise ValueError(f"{n150_path}: H/window={meta.get('H')}/{meta.get('window')}, expected {expected_h}/{expected_window}")
    if meta.get("num_samples") != len(records) or len(records) != 150:
        raise ValueError(f"{n150_path}: expected exactly 150 records, got {len(records)} (metadata says {meta.get('num_samples')})")
    seeds = [r["seed"] for r in records]
    expected_seeds = list(range(expected_base_seed, expected_base_seed + 150))
    if seeds != expected_seeds:
        raise ValueError(f"{n150_path}: seeds are not the exact contiguous range {expected_seeds[0]}..{expected_seeds[-1]}")

    payload = torch.load(policy_checkpoint_path, map_location="cpu", weights_only=False)
    trained_sha256 = payload.get("generator_checkpoint_sha256")
    if trained_sha256 != generator_checkpoint_sha256:
        raise ValueError(
            f"{policy_checkpoint_path}: generator_checkpoint_sha256={trained_sha256!r} does not match "
            f"the generator actually being used for this run ({generator_checkpoint_sha256!r})"
        )
    schema = payload.get("feature_schema", {})
    if schema.get("num_scalar_features") != 15:
        raise ValueError(f"{policy_checkpoint_path}: feature_schema.num_scalar_features={schema.get('num_scalar_features')!r}, expected 15")
    if schema.get("embedding_enabled") is not False:
        raise ValueError(f"{policy_checkpoint_path}: feature_schema.embedding_enabled={schema.get('embedding_enabled')!r}, expected False")
    if schema.get("architecture", "mlp") != architecture:
        raise ValueError(f"{policy_checkpoint_path}: feature_schema.architecture={schema.get('architecture')!r}, expected {architecture!r}")

    shard_meta = {
        "generator_checkpoint_sha256": generator_checkpoint_sha256,
        "policy_checkpoint_path": policy_checkpoint_path,
        "architecture": architecture, "rollout_mode": "local_adaptive",
        "H": expected_h, "window": expected_window, "feature_schema": schema,
        "base_seed": expected_base_seed,
    }
    for lo in range(0, 150, SHARD_SIZE):
        hi = lo + SHARD_SIZE - 1
        shard_records = [
            shard_record(seed - expected_base_seed, records[seed - expected_base_seed], "spliced_from_n150")
            for seed in range(expected_base_seed + lo, expected_base_seed + hi + 1)
        ]
        write_shard(root, arm, lo, hi, shard_meta, shard_records)


def write_completion_report(root: str, arm: str, total: int = TOTAL_SAMPLES, expect_budget: bool = True) -> dict:
    """One-time full read-back of every shard file for `arm` (only called
    when the arm is believed complete), asserting exactly `total` distinct
    sample IDs, `total` distinct seeds, every record decoded to the full
    128-position canvas, and budget compliance. Writes and returns the
    report; raises if any assertion fails."""
    index = read_shard_index(root, arm)
    all_records = []
    for filename, entry in sorted(index.items(), key=lambda kv: kv[1]["lo"]):
        with open(os.path.join(shard_dir(root, arm), filename)) as f:
            shard = json.load(f)
        all_records.extend(shard["records"])

    sample_ids = [r["sample_id"] for r in all_records]
    seeds = [r["seed"] for r in all_records]
    lengths_ok = all(len(r["raw_full_ids"]) == 128 for r in all_records)
    budget_ok = all(r.get("budget_feasible", True) for r in all_records) if expect_budget else True

    report = {
        "arm": arm, "total_records": len(all_records),
        "distinct_sample_ids": len(set(sample_ids)), "distinct_seeds": len(set(seeds)),
        "expected_total": total,
        "sample_ids_complete": sorted(set(sample_ids)) == list(range(total)),
        "all_length_128": lengths_ok, "all_budget_feasible": budget_ok,
    }
    report["ok"] = (
        report["distinct_sample_ids"] == total and report["distinct_seeds"] == total
        and report["sample_ids_complete"] and lengths_ok and budget_ok
    )
    _write_json_atomic(completion_report_path(root, arm), report)
    if not report["ok"]:
        raise ValueError(f"Completion report for arm={arm!r} failed: {report}")
    return report


def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
