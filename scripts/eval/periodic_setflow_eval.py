#!/usr/bin/env python
"""Periodic milestone watcher for the SetFlow P9 100k run (Sec 8.2/8.3):
enumerates all ten 10k-multiple targets after each checkpoint save completes,
generates 150 fixed-length samples + scores gen_ppl at each, resumes any
pending/interrupted targets, and writes results atomically. Reuses the
generic (non-BlockFlow-specific) checkpoint-discovery/manifest helpers from
`periodic_real_checkpoint_eval.py` rather than duplicating them.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

from scripts.eval.periodic_real_checkpoint_eval import (
    REPO_ROOT,
    extract_batch_number,
    find_checkpoint_for_batch,
    find_latest_checkpoint,
    load_manifest,
    pending_eval_targets,
    run_subprocess,
    save_manifest,
    snapshot_checkpoint_with_retry,
)

del extract_batch_number  # re-exported only for callers that want it directly


def resolve_source_tokenizer_and_length(config_path: Path) -> tuple[str, int]:
    """P13: the GenPPL subprocess call used to hardcode `--max-length 128`
    unconditionally (correct for LM1B/BERT, silently wrong for any other
    run) with no `--source-tokenizer` passed at all (silently defaulting to
    `compute_gen_ppl_flm.py`'s own `bert-base-uncased` default). Resolve
    both from the run's own saved config instead, mirroring
    `generate_samples_setflow.resolve_tokenizer_name`."""
    cfg = OmegaConf.load(config_path)
    return cfg.tokenizer.pretrained_model_name_or_path, int(cfg.model.config.length)


def evaluate_checkpoint(
    run_dir: Path,
    checkpoint_path: Path,
    batch: int,
    num_samples: int,
    base_seed: int,
    num_flow_steps: int,
    planner: str,
    num_workers: int = 1,
    time_schedule: str = "uniform_physical",
) -> dict:
    eval_dir = run_dir / "eval" / f"step_{batch:07d}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "resolved_config.yaml"
    if not config_path.exists():
        # Hydra's own composed-config dump, if the launcher didn't copy one
        # to the documented path.
        hydra_config = run_dir / ".hydra" / "config.yaml"
        if hydra_config.exists():
            config_path = hydra_config
        else:
            raise FileNotFoundError(
                f"No resolved config found for {run_dir} (looked for "
                f"{run_dir / 'resolved_config.yaml'} and {hydra_config})."
            )

    samples_path = eval_dir / "samples.json"
    gen_log = eval_dir / "generate.log"
    gen_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval" / "generate_samples_setflow.py"),
        "--checkpoint-path",
        str(checkpoint_path),
        "--config-path",
        str(config_path),
        "--output-path",
        str(samples_path),
        "--num-samples",
        str(num_samples),
        "--base-seed",
        str(base_seed),
        "--num-flow-steps",
        str(num_flow_steps),
        "--planner",
        planner,
        "--num-workers",
        str(num_workers),
        "--time-schedule",
        time_schedule,
    ]
    gen_rc, gen_log_tail = run_subprocess(gen_cmd, gen_log)

    result = {
        "batch": batch,
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_path),
        "samples_path": str(samples_path),
        "generate_returncode": gen_rc,
        "generate_log_tail": gen_log_tail,
        "status": "failed" if gen_rc != 0 else "generated",
    }
    if gen_rc != 0:
        return result

    # P10: the FLM-compatible GenPPL (scripts/eval/compute_gen_ppl_flm.py,
    # matching the official FLM/ELF evaluator protocol exactly) is now the
    # ONLY/default GenPPL computed for SetFlow milestones -- the older,
    # differently-decoded `compute_gen_ppl.py` implementation is retired
    # from this pipeline (it remains in place for the unrelated
    # AdaptiveBlockFlow pipeline in `periodic_real_checkpoint_eval.py`,
    # which still depends on it).
    source_tokenizer, model_length = resolve_source_tokenizer_and_length(config_path)
    ppl_path = eval_dir / "ppl.json"
    ppl_log = eval_dir / "gen_ppl.log"
    ppl_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval" / "compute_gen_ppl_flm.py"),
        "--samples-path",
        str(samples_path),
        "--output-path",
        str(ppl_path),
        "--eval-model-name",
        "gpt2-large",
        "--source-tokenizer",
        source_tokenizer,
        "--max-length",
        str(model_length),
    ]
    ppl_rc, ppl_log_tail = run_subprocess(ppl_cmd, ppl_log)
    result["ppl_path"] = str(ppl_path)
    result["gen_ppl_returncode"] = ppl_rc
    result["gen_ppl_log_tail"] = ppl_log_tail
    result["status"] = "completed" if ppl_rc == 0 else "generated_ppl_failed"
    if ppl_path.exists():
        ppl_summary = json.loads(ppl_path.read_text())
        ppl_summary["gen_ppl"] = ppl_summary.pop("gen_ppl_flm_compatible")
        if "mean_nll_flm_compatible" in ppl_summary:
            ppl_summary["mean_nll"] = ppl_summary.pop("mean_nll_flm_compatible")
        result["ppl_summary"] = ppl_summary
    if samples_path.exists():
        result["samples_metadata"] = json.loads(samples_path.read_text()).get(
            "metadata"
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--eval-every", type=int, default=10000)
    parser.add_argument("--max-duration", type=int, default=100000)
    parser.add_argument("--num-samples", type=int, default=150)
    parser.add_argument("--base-seed", type=int, default=1234)
    parser.add_argument("--num-flow-steps", type=int, default=16)
    parser.add_argument("--planner", default="ranked_first_hitting_grid")
    parser.add_argument(
        "--num-workers", type=int, default=1,
        help="Generation workers run concurrently on the eval GPU (see "
        "generate_samples_setflow.generate_samples_setflow_parallel).",
    )
    parser.add_argument(
        "--time-schedule", default="uniform_physical",
        choices=["flm_decoding_error", "uniform_physical"],
        help="Default as of the P11 ablation (docs/blockflow_p11_150m_"
        "scaling_results.md) -- 'uniform_physical' beat 'flm_decoding_error' "
        "on GenPPL/MAUVE at the standard 16-step eval budget. Inference-time "
        "choice only, no model/training change either way.",
    )
    parser.add_argument("--poll-interval-seconds", type=float, default=60.0)
    parser.add_argument(
        "--once", action="store_true",
        help="Run one catch-up pass over currently-available checkpoints and exit "
        "(instead of polling until max_duration is fully evaluated).",
    )
    parser.add_argument(
        "--manifest-path",
        default=str(REPO_ROOT / "results" / "p9" / "manifest.json"),
        help="Independent manifest path per run (P9's default is preserved for "
        "backward compatibility -- pass a different path for any other run, "
        "e.g. P11's 150M scaling run, so manifests never collide).",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    manifest_path = Path(args.manifest_path)
    manifest = load_manifest(manifest_path)
    manifest["eval_type"] = "setflow_periodic_milestone_eval"

    all_targets = list(range(args.eval_every, args.max_duration + 1, args.eval_every))

    while True:
        done_batches = {r["batch"] for r in manifest["results"] if r.get("status") == "completed"}
        latest = find_latest_checkpoint(checkpoint_dir)
        latest_batch = latest[1] if latest else 0
        targets = pending_eval_targets(
            latest_batch, args.eval_every, args.max_duration, done_batches
        )
        for batch in targets:
            ckpt = find_checkpoint_for_batch(checkpoint_dir, batch)
            if ckpt is None:
                continue
            snapshot_dir = run_dir / "eval_checkpoint_snapshots"
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            snapshot_path = snapshot_dir / ckpt.name
            if not snapshot_path.exists() or snapshot_path.stat().st_size != ckpt.stat().st_size:
                # A prior snapshot attempt can race composer's mid-write of
                # `ckpt` and silently copy a truncated file (no OSError is
                # raised, so snapshot_checkpoint_with_retry's own retry loop
                # never triggers) -- a size mismatch means the existing
                # snapshot is stale/corrupt and must be redone.
                snapshot_checkpoint_with_retry(ckpt, snapshot_path)
            result = evaluate_checkpoint(
                run_dir=run_dir,
                checkpoint_path=snapshot_path,
                batch=batch,
                num_samples=args.num_samples,
                base_seed=args.base_seed,
                num_flow_steps=args.num_flow_steps,
                planner=args.planner,
                num_workers=args.num_workers,
                time_schedule=args.time_schedule,
            )
            manifest["results"] = [
                r for r in manifest["results"] if r["batch"] != batch
            ] + [result]
            manifest["results"].sort(key=lambda r: r["batch"])
            save_manifest(manifest_path, manifest)
            print(f"[batch {batch}] status={result['status']}")

        done_batches = {r["batch"] for r in manifest["results"] if r.get("status") == "completed"}
        if done_batches.issuperset(all_targets) or args.once:
            break
        time.sleep(args.poll_interval_seconds)

    print(f"Manifest written to {manifest_path}")
    missing = [b for b in all_targets if b not in done_batches]
    if missing:
        print(f"NOTE: still missing milestones (not silently substituted): {missing}")


if __name__ == "__main__":
    main()
