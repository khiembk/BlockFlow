#!/usr/bin/env python
"""Periodic "real checkpoint eval" watcher for the ongoing LM1B
`AdaptiveBlockFlow` training run.

Distinct from the "internal training eval" already running inside the
composer training loop (teacher-forced PPL/NLL/BPD/Entropy over the full
306,688-row LM1B test set, every 4,000 steps -- see `src/tasks/metrics.py`
and `configs/metrics/entropy.yaml`): this script actually calls `generate()`
to produce real samples from a real checkpoint, every **12,000** steps (a
subset of the 4,000-step save points), and computes three *generation-based*
metrics from those samples: gen_ppl (external-LM-scored fluency), entropy at
the moment of commitment (not teacher-forced), and MAUVE (bootstrapped over
5 reference subsets, deliberately at N=100 -- a cheap diagnostic, NOT the
statistically-reliable N>=1000 regime; see docs/blockflow_periodic_real_eval.md
for how to run the full N=1000 version manually once quality warrants it).

Composer's checkpoint saving keeps only 1 file at a time
(`save_num_checkpoints_to_keep=1`): each new save (every 4,000 steps)
deletes the previous one. This watcher polls the live checkpoint directory
and, the moment it sees a new 12k-multiple checkpoint, immediately copies it
to a stable snapshot path *before* starting the (several-minute) generation
pass -- minimizing the race window against the next save (~55-60 minutes
later at this run's measured throughput).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CHECKPOINT_RE = re.compile(r"^ep\d+-ba(\d+)-rank0\.pt$")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _subprocess_env() -> dict:
    """`generate_samples_blockflow.py`/`compute_gen_ppl.py`/
    `robust_mauve_bootstrap.py` are invoked here as direct file paths (not
    `python -m ...`), so `sys.path[0]` is each script's own directory, not
    the repo root -- `import src...` fails unless `PYTHONPATH` includes the
    repo root (the same convention `setup_env.sh` sets up for interactive
    use, `export PYTHONPATH="${PWD}:..."`). Set it explicitly here so the
    watcher doesn't depend on its own launching shell having sourced that
    script first."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing}" if existing else str(REPO_ROOT)
    return env


def extract_batch_number(filename: str) -> int | None:
    match = CHECKPOINT_RE.match(filename)
    if match is None:
        return None
    return int(match.group(1))


def find_checkpoint_for_batch(checkpoint_dir: Path, batch: int) -> Path | None:
    """Returns the `ep{E}-ba{batch}-rank0.pt` file for the given `batch`,
    regardless of which epoch number `E` it was saved under. Checkpoint
    filenames embed the epoch they were saved in (`ep0-ba24000-rank0.pt`,
    `ep1-ba96000-rank0.pt`, ...), which increments whenever training crosses
    an epoch boundary -- a literal `ep0-ba{batch}-rank0.pt` path only matches
    checkpoints saved before the first epoch rollover and silently (and
    incorrectly) reports every later batch as "missing"."""
    if not checkpoint_dir.exists():
        return None
    for entry in checkpoint_dir.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        if extract_batch_number(entry.name) == batch:
            return entry
    return None


def find_latest_checkpoint(checkpoint_dir: Path) -> tuple[Path, int] | None:
    """Returns `(path, batch_number)` for the highest-batch-number
    `ep{E}-ba{N}-rank0.pt` file currently present, or `None` if none exist
    yet. Ignores `latest-rank0.pt`/`best-rank0.pt` (symlinks/copies that may
    point at the same or a different checkpoint depending on
    `save_best_checkpointing`'s metric) in favor of reading the real
    filename's embedded batch number directly."""
    best: tuple[Path, int] | None = None
    if not checkpoint_dir.exists():
        return None
    for entry in checkpoint_dir.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        batch = extract_batch_number(entry.name)
        if batch is None:
            continue
        if best is None or batch > best[1]:
            best = (entry, batch)
    return best


def pending_eval_targets(
    latest_batch: int, eval_every: int, max_duration: int, done_batches: set[int]
) -> list[int]:
    """Pure logic (no I/O): which 12k-multiple batch numbers are <= the
    latest observed checkpoint, <= max_duration, and not yet in
    `done_batches`. Returns them in ascending order so an interrupted/resumed
    watcher catches up through any multiples it missed, oldest first."""
    targets = []
    n = eval_every
    while n <= latest_batch and n <= max_duration:
        if n not in done_batches:
            targets.append(n)
        n += eval_every
    return targets


def load_manifest(manifest_path: Path) -> dict:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    return {"eval_type": "real_checkpoint_eval", "results": []}


def save_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp_path.replace(manifest_path)


def snapshot_checkpoint_with_retry(
    source: Path, dest: Path, attempts: int = 5, delay_seconds: float = 10.0
) -> None:
    """Composer may be mid-write to `source` (it writes a `.tmp` then
    renames, but a reader racing the exact rename instant could still see a
    transient stat/copy error) -- retry with backoff rather than propagating
    a spurious failure."""
    last_error = None
    for attempt in range(attempts):
        try:
            dest.write_bytes(source.read_bytes())
            return
        except OSError as error:  # pragma: no cover - timing-dependent
            last_error = error
            time.sleep(delay_seconds)
    raise RuntimeError(
        f"Failed to snapshot {source} to {dest} after {attempts} attempts"
    ) from last_error


def run_subprocess(cmd: list[str], log_path: Path) -> tuple[int, str]:
    with open(log_path, "w") as f:
        proc = subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=REPO_ROOT,
            env=_subprocess_env(),
        )
    return proc.returncode, log_path.read_text()[-4000:]


def evaluate_checkpoint(
    batch: int,
    checkpoint_src: Path,
    work_dir: Path,
    reference_subsets_json: Path,
    num_samples: int,
    device: str,
    extra_generate_args: list | None = None,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = work_dir / f"snapshot_ba{batch}.pt"
    t0 = time.time()
    snapshot_checkpoint_with_retry(checkpoint_src, snapshot_path)
    snapshot_seconds = time.time() - t0

    entry: dict = {
        "eval_type": "real_checkpoint_eval",
        "batch": batch,
        "num_samples": num_samples,
        "snapshot_seconds": snapshot_seconds,
        "status": "started",
    }

    samples_path = work_dir / f"samples_ba{batch}_n{num_samples}.json"
    gen_rc, gen_log = run_subprocess(
        [
            sys.executable,
            "scripts/eval/generate_samples_blockflow.py",
            "--checkpoint-path",
            str(snapshot_path),
            "--output-path",
            str(samples_path),
            "--num-samples",
            str(num_samples),
            "--device",
            device,
            "--capture-entropy-at-commit",
        ]
        + (extra_generate_args or []),
        work_dir / f"generate_ba{batch}.log",
    )
    if gen_rc != 0:
        entry["status"] = "failed_generation"
        entry["generation_log_tail"] = gen_log
        return entry

    entropy_path = samples_path.with_suffix(".entropy.json")
    entry["entropy"] = (
        json.loads(entropy_path.read_text())
        if entropy_path.exists()
        else {"mean_entropy_at_commit_nats": None}
    )

    gen_ppl_path = work_dir / f"gen_ppl_ba{batch}.json"
    ppl_rc, ppl_log = run_subprocess(
        [
            sys.executable,
            "scripts/eval/compute_gen_ppl.py",
            "--samples-path",
            str(samples_path),
            "--output-path",
            str(gen_ppl_path),
            "--device",
            device,
        ],
        work_dir / f"gen_ppl_ba{batch}.log",
    )
    entry["gen_ppl"] = (
        json.loads(gen_ppl_path.read_text()) if gen_ppl_path.exists() else None
    )
    if ppl_rc != 0 and entry["gen_ppl"] is None:
        entry["gen_ppl_log_tail"] = ppl_log

    mauve_output_dir = work_dir / f"mauve_ba{batch}"
    mauve_rc, mauve_log = run_subprocess(
        [
            sys.executable,
            "scripts/eval/robust_mauve_bootstrap.py",
            "--input",
            f"ba{batch}={samples_path}",
            "--output-dir",
            str(mauve_output_dir),
            "--dataset-path",
            "unused-reference-subsets-json-already-exists",
            "--reference-subsets-json",
            str(reference_subsets_json),
            "--max-generated",
            str(num_samples),
            "--device-id",
            device.split(":")[-1] if device.startswith("cuda") else "-1",
        ],
        work_dir / f"mauve_ba{batch}.log",
    )
    summary_path = mauve_output_dir / f"ba{batch}_summary.json"
    entry["mauve"] = (
        json.loads(summary_path.read_text())["mauve"]
        if summary_path.exists()
        else None
    )
    entry["mauve_note"] = (
        f"N={num_samples} is a cheap diagnostic, NOT the statistically "
        "reliable N>=1000 regime -- see docs/blockflow_periodic_real_eval.md"
    )
    if mauve_rc != 0 and entry["mauve"] is None:
        entry["mauve_log_tail"] = mauve_log

    entry["status"] = "complete"
    entry["total_wall_clock_seconds"] = time.time() - t0
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--reference-subsets-json", required=True)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--eval-every", type=int, default=12000)
    parser.add_argument("--max-duration", type=int, default=120000)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--poll-seconds", type=float, default=120.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--extra-generate-arg",
        action="append",
        default=[],
        help=(
            "Extra CLI arg to forward verbatim to generate_samples_blockflow.py "
            "(repeatable), e.g. --extra-generate-arg --hidden-size "
            "--extra-generate-arg 256"
        ),
    )
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    work_dir = Path(args.work_dir)
    manifest_path = Path(args.manifest_path)
    manifest = load_manifest(manifest_path)
    done_batches = {entry["batch"] for entry in manifest["results"]}

    print(f"Watching {checkpoint_dir} for ba%{args.eval_every}==0 checkpoints...")
    while True:
        done_batches = {entry["batch"] for entry in manifest["results"]}
        latest = find_latest_checkpoint(checkpoint_dir)
        if latest is not None:
            _, latest_batch = latest
            targets = pending_eval_targets(
                latest_batch, args.eval_every, args.max_duration, done_batches
            )
            for batch in targets:
                checkpoint_path = find_checkpoint_for_batch(checkpoint_dir, batch)
                if checkpoint_path is None:
                    print(
                        f"ba{batch} target but file missing (already evicted?) -- skip"
                    )
                    manifest["results"].append(
                        {
                            "eval_type": "real_checkpoint_eval",
                            "batch": batch,
                            "status": "skipped_missing_checkpoint_file",
                        }
                    )
                    save_manifest(manifest_path, manifest)
                    continue
                print(f"Evaluating checkpoint batch {batch}...")
                try:
                    result = evaluate_checkpoint(
                        batch=batch,
                        checkpoint_src=checkpoint_path,
                        work_dir=work_dir,
                        reference_subsets_json=Path(args.reference_subsets_json),
                        num_samples=args.num_samples,
                        device=args.device,
                        extra_generate_args=args.extra_generate_arg,
                    )
                except Exception as error:  # noqa: BLE001 - never crash the watcher
                    result = {
                        "eval_type": "real_checkpoint_eval",
                        "batch": batch,
                        "status": "failed_exception",
                        "error": repr(error),
                    }
                manifest["results"].append(result)
                save_manifest(manifest_path, manifest)
                print(f"ba{batch} -> {result.get('status')}")

            all_done_batches = {entry["batch"] for entry in manifest["results"]}
            all_targets = set(
                range(args.eval_every, args.max_duration + 1, args.eval_every)
            )
            if latest_batch >= args.max_duration and all_targets <= all_done_batches:
                print("Reached max_duration with all targets processed -- exiting.")
                break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
