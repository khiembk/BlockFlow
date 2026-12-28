#!/usr/bin/env python
"""Periodic milestone watcher for SetFlow training runs (P9/P11/P13):
enumerates all `eval_every`-multiple targets after each checkpoint save
completes, generates `num_samples` fixed-length samples ONCE per checkpoint
and reuses those same raw IDs/decoded text for every requested metric (FLM-
compatible GenPPL, clean/diagnostic GenPPL, raw entropy/repetition, MAUVE,
actual NFE), resumes any pending/interrupted targets, and writes results
atomically. Reuses the generic (non-BlockFlow-specific) checkpoint-
discovery/manifest helpers from `periodic_real_checkpoint_eval.py` rather
than duplicating them.

P13a: a checkpoint is only ever marked `"status": "completed"` once every
metric that was actually requested succeeded -- a failed/unavailable metric
is recorded explicitly (its own sub-status + log tail), never silently
dropped or treated as "good enough". The manifest/output paths default to
the run's OWN directory (not a shared `results/p9/manifest.json`), and a
`run_identity` fingerprint is checked on every invocation so a manifest
accidentally pointed at a DIFFERENT run/config/sampler/tokenizer can't be
silently treated as already covering the current run's targets.
"""
import argparse
import hashlib
import json
import subprocess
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


def pick_least_loaded_gpu(min_free_mib: int = 2048) -> int:
    """This watcher runs concurrently with the OWT training job on the same
    node, not a dedicated device -- hardcoding `cuda:0` means every scoring
    subprocess OOMs the moment training's own footprint on GPU 0 grows
    close to the device's full capacity (observed: 6.81 MiB free out of 79
    GiB), even though another GPU on the same node may have several GiB
    free at that exact moment. Re-queried fresh before EVERY metric
    subprocess (not cached), since free memory on both devices drifts as
    training progresses. `min_free_mib` is a soft floor purely for the
    warning below -- the GPU with the most free memory is always returned,
    even if it's below the floor (a best-effort choice beats hardcoding 0,
    and the downstream OOM-backoff in compute_gen_ppl_flm.py is the actual
    safety net)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        free_mib = [int(x.strip()) for x in out.strip().splitlines() if x.strip()]
    except Exception:
        return 0  # nvidia-smi unavailable -- fall back to the old hardcoded default
    if not free_mib:
        return 0
    best_idx = max(range(len(free_mib)), key=lambda i: free_mib[i])
    if free_mib[best_idx] < min_free_mib:
        print(
            f"[periodic_setflow_eval] WARNING: least-loaded GPU is cuda:{best_idx} "
            f"with only {free_mib[best_idx]} MiB free (below the {min_free_mib} MiB "
            f"soft floor) -- scoring may still OOM.",
            flush=True,
        )
    return best_idx


def resolve_run_config(config_path: Path) -> dict:
    """P13a: resolve everything the eval pipeline needs to stay config-
    driven in ONE place -- source tokenizer, model length (for GenPPL
    retokenization), and the run's own held-out eval dataset path (reused
    as the MAUVE reference corpus: it's exactly the right held-out split
    for whichever dataset this run trained on, LM1B or OWT, with no new
    CLI flag needed)."""
    cfg = OmegaConf.load(config_path)
    return {
        "source_tokenizer": cfg.tokenizer.pretrained_model_name_or_path,
        "model_length": int(cfg.model.config.length),
        "eval_dataset_path": cfg.eval_dataset.dataset_path,
    }


def compute_run_identity(
    run_dir: Path,
    config_path: Path,
    num_samples: int,
    base_seed: int,
    num_flow_steps: int,
    planner: str,
    time_schedule: str,
    run_config: dict,
) -> dict:
    """P13a: "verify manifest identity (run/config/checkpoint, sampler,
    tokenizer, length, sample count and reference settings) before
    skipping completed evaluations." Captures everything that would make a
    previously-"completed" result NOT actually answer the CURRENT
    invocation's question (e.g. a different --num-samples, a different
    --time-schedule, or -- the actual failure mode this guards against --
    a manifest path accidentally shared across two unrelated runs)."""
    config_text = Path(config_path).read_text()
    config_hash = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
    return {
        "run_dir": str(run_dir),
        "config_path": str(config_path),
        "config_hash": config_hash,
        "num_samples": num_samples,
        "base_seed": base_seed,
        "num_flow_steps": num_flow_steps,
        "planner": planner,
        "time_schedule": time_schedule,
        "source_tokenizer": run_config["source_tokenizer"],
        "model_length": run_config["model_length"],
        "eval_dataset_path": run_config["eval_dataset_path"],
    }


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
    mauve_reference_dir: Path | None = None,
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
    run_config = resolve_run_config(config_path)

    # --- Step 1: generate ONCE, reuse for every metric below. ---
    scoring_gpu = pick_least_loaded_gpu()
    samples_path = eval_dir / "samples.json"
    gen_log = eval_dir / "generate.log"
    gen_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval" / "generate_samples_setflow.py"),
        "--checkpoint-path", str(checkpoint_path),
        "--config-path", str(config_path),
        "--output-path", str(samples_path),
        "--num-samples", str(num_samples),
        "--base-seed", str(base_seed),
        "--num-flow-steps", str(num_flow_steps),
        "--planner", planner,
        "--num-workers", str(num_workers),
        "--time-schedule", time_schedule,
        "--device", f"cuda:{scoring_gpu}",
    ]
    gen_rc, gen_log_tail = run_subprocess(gen_cmd, gen_log)

    result = {
        "batch": batch,
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_path),
        "samples_path": str(samples_path),
        "generate_returncode": gen_rc,
        "generate_log_tail": gen_log_tail,
        "metrics_status": {"generate": "ok" if gen_rc == 0 else "failed"},
        "status": "failed" if gen_rc != 0 else "generated",
    }
    if gen_rc != 0:
        return result
    if samples_path.exists():
        result["samples_metadata"] = json.loads(samples_path.read_text()).get("metadata")

    # --- Step 2: FLM-compatible GenPPL (primary, paper-comparison metric). ---
    scoring_gpu = pick_least_loaded_gpu()
    ppl_path = eval_dir / "ppl.json"
    ppl_log = eval_dir / "gen_ppl.log"
    ppl_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval" / "compute_gen_ppl_flm.py"),
        "--samples-path", str(samples_path),
        "--output-path", str(ppl_path),
        "--device", f"cuda:{scoring_gpu}",
        "--eval-model-name", "gpt2-large",
        "--source-tokenizer", run_config["source_tokenizer"],
        "--config-path", str(config_path),
        "--max-length", str(run_config["model_length"]),
        # This watcher runs concurrently with training on the same GPU(s),
        # not a dedicated device -- free memory at scoring time is tight and
        # fluctuates with whatever the training step is doing. Score one
        # sample at a time (plus the OOM-backoff in compute_gen_ppl_flm.py
        # as a second line of defense) rather than the script's own
        # batch-of-8 default, which OOM'd against the live OWT training job.
        "--scoring-batch-size", "1",
    ]
    ppl_rc, ppl_log_tail = run_subprocess(ppl_cmd, ppl_log)
    result["ppl_path"] = str(ppl_path)
    result["gen_ppl_returncode"] = ppl_rc
    result["gen_ppl_log_tail"] = ppl_log_tail
    result["metrics_status"]["gen_ppl_flm_compatible"] = "ok" if ppl_rc == 0 else "failed"
    if ppl_path.exists():
        ppl_summary = json.loads(ppl_path.read_text())
        ppl_summary["gen_ppl"] = ppl_summary.pop("gen_ppl_flm_compatible")
        if "mean_nll_flm_compatible" in ppl_summary:
            ppl_summary["mean_nll"] = ppl_summary.pop("mean_nll_flm_compatible")
        result["ppl_summary"] = ppl_summary

    # --- Step 3: clean/diagnostic GenPPL (separately labeled, never
    # substituted for the FLM-compatible metric). Scores the already-
    # clean-decoded "samples" text one sample at a time (no batching -> no
    # padding at all, which trivially satisfies "use actual attention
    # masks for padding"'s intent of never letting padding contaminate the
    # loss, via the simpler mechanism of never padding in the first place).
    scoring_gpu = pick_least_loaded_gpu()  # re-query: free memory drifts between subprocess calls
    clean_ppl_path = eval_dir / "ppl_clean.json"
    clean_ppl_log = eval_dir / "gen_ppl_clean.log"
    clean_ppl_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval" / "compute_gen_ppl.py"),
        "--samples-path", str(samples_path),
        "--output-path", str(clean_ppl_path),
        "--model-name", "gpt2-large",
        "--device", f"cuda:{scoring_gpu}",
    ]
    clean_ppl_rc, clean_ppl_log_tail = run_subprocess(clean_ppl_cmd, clean_ppl_log)
    result["clean_ppl_path"] = str(clean_ppl_path)
    result["clean_ppl_returncode"] = clean_ppl_rc
    result["clean_ppl_log_tail"] = clean_ppl_log_tail
    result["metrics_status"]["gen_ppl_clean"] = "ok" if clean_ppl_rc == 0 else "failed"
    if clean_ppl_path.exists():
        clean_summary = json.loads(clean_ppl_path.read_text())
        result["clean_ppl_summary"] = {
            k: v for k, v in clean_summary.items() if k != "per_sample_nll"
        }

    # --- Step 4: raw entropy/repetition -- aggregated from the diagnostics
    # generate_samples_setflow.py already computed per-record, NOT
    # recomputed here (same raw IDs reused, per the task's own
    # instruction). ---
    if samples_path.exists():
        records = json.loads(samples_path.read_text())["records"]
        n = len(records) or 1
        result["entropy_repetition_summary"] = {
            "mean_entropy_nats_raw_full_sequence": sum(
                r["diagnostics"]["views"]["raw_full_sequence"]["entropy_nats"] for r in records
            ) / n,
            "mean_entropy_ratio_raw_full_sequence": sum(
                r["diagnostics"]["views"]["raw_full_sequence"]["ratio"] for r in records
            ) / n,
            "mean_repeated_unigram_fraction": sum(
                r["diagnostics"]["repeated_unigram_fraction"] for r in records
            ) / n,
            "mean_repeated_4gram_fraction": sum(
                r["diagnostics"]["repeated_4gram_fraction"] for r in records
            ) / n,
            "mean_mask_id_fraction": sum(
                r["diagnostics"].get("mask_id_fraction_in_continuation", 0.0) for r in records
            ) / n,
        }
        result["metrics_status"]["entropy_repetition"] = "ok"
    else:
        result["metrics_status"]["entropy_repetition"] = "failed"

    # --- Step 5: MAUVE, against this run's OWN held-out eval split
    # (`cfg.eval_dataset.dataset_path`) -- never an LM1B/legacy reference
    # for an OWT run or vice versa; validated by
    # robust_mauve_bootstrap.py's own reference-identity check regardless.
    scoring_gpu = pick_least_loaded_gpu()  # re-query: free memory drifts between subprocess calls
    mauve_dir = mauve_reference_dir or (run_dir / "mauve")
    mauve_dir.mkdir(parents=True, exist_ok=True)
    mauve_label = f"ba{batch}"
    mauve_log = eval_dir / "mauve.log"
    mauve_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval" / "robust_mauve_bootstrap.py"),
        "--input", f"{mauve_label}={samples_path}",
        "--output-dir", str(mauve_dir),
        "--dataset-path", run_config["eval_dataset_path"],
        "--reference-subsets-json", str(mauve_dir / f"reference_{num_samples}.json"),
        "--tokenizer", run_config["source_tokenizer"],
        "--reference-size", str(num_samples),
        "--num-subsets", "5",
        "--device-id", str(scoring_gpu),
    ]
    mauve_rc, mauve_log_tail = run_subprocess(mauve_cmd, mauve_log)
    result["mauve_log_tail"] = mauve_log_tail
    result["metrics_status"]["mauve"] = "ok" if mauve_rc == 0 else "failed"
    mauve_summary_path = mauve_dir / f"{mauve_label}_summary.json"
    if mauve_rc == 0 and mauve_summary_path.exists():
        result["mauve_summary"] = json.loads(mauve_summary_path.read_text())

    # --- Overall status: "completed" iff every requested metric succeeded. ---
    all_ok = all(v == "ok" for v in result["metrics_status"].values())
    result["status"] = "completed" if all_ok else "partial_" + "_".join(
        k for k, v in result["metrics_status"].items() if v != "ok"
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
        default=None,
        help="P13a: defaults to `<run-dir>/eval/manifest.json` (run-specific) "
        "when not given -- NOT a shared `results/p9/manifest.json` default, "
        "which risked two unrelated runs silently sharing/overwriting one "
        "manifest. Pass explicitly only to deliberately reuse a specific "
        "manifest file.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    manifest_path = Path(args.manifest_path) if args.manifest_path else run_dir / "eval" / "manifest.json"
    manifest = load_manifest(manifest_path)
    manifest["eval_type"] = "setflow_periodic_milestone_eval"

    config_path = run_dir / "resolved_config.yaml"
    if not config_path.exists():
        config_path = run_dir / ".hydra" / "config.yaml"
    run_config = resolve_run_config(config_path)
    run_identity = compute_run_identity(
        run_dir, config_path, args.num_samples, args.base_seed, args.num_flow_steps,
        args.planner, args.time_schedule, run_config,
    )

    cached_identity = manifest.get("run_identity")
    if cached_identity is not None and cached_identity != run_identity:
        mismatched = {
            k for k in run_identity
            if cached_identity.get(k) != run_identity[k]
        }
        print(
            f"WARNING: manifest {manifest_path} was built under a DIFFERENT "
            f"run identity (mismatched fields: {sorted(mismatched)}) -- "
            f"treating all its previously-'completed' results as NOT "
            f"covering this invocation (they will be re-evaluated, not "
            f"silently trusted or overwritten in place -- old entries are "
            f"kept under their own batch numbers but excluded from "
            f"done_batches)."
        )
        identity_ok_batches = set()
    else:
        identity_ok_batches = None  # None = "all batches are identity-OK"
    manifest["run_identity"] = run_identity

    all_targets = list(range(args.eval_every, args.max_duration + 1, args.eval_every))

    while True:
        done_batches = {
            r["batch"] for r in manifest["results"]
            if r.get("status") == "completed"
            and (identity_ok_batches is None or r["batch"] in identity_ok_batches)
        }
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
            print(f"[batch {batch}] status={result['status']} metrics={result.get('metrics_status')}")

        done_batches = {
            r["batch"] for r in manifest["results"]
            if r.get("status") == "completed"
            and (identity_ok_batches is None or r["batch"] in identity_ok_batches)
        }
        if done_batches.issuperset(all_targets) or args.once:
            break
        time.sleep(args.poll_interval_seconds)

    print(f"Manifest written to {manifest_path}")
    missing = [b for b in all_targets if b not in done_batches]
    if missing:
        print(f"NOTE: still missing milestones (not silently substituted): {missing}")


if __name__ == "__main__":
    main()
