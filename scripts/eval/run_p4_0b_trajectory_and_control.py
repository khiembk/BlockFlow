#!/usr/bin/env python
"""P4-0B: free-running Euler-trajectory diagnostics (via
`scripts/eval/trajectory_diagnostics.py`'s opt-in hook) + teacher-forced
raw-vs-corrected control (reusing `scripts/eval/gaussian_evidence_channel.py`
unmodified) on the real P3 24k checkpoints. NO training.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.eval.gaussian_evidence_channel import run_channel_vs_model_at_tau
from scripts.eval.generate_samples_blockflow import load_blockflow_checkpoint
from scripts.eval.trajectory_diagnostics import TrajectoryLog, install_trajectory_diagnostics, save_trajectory_log
from src.datasets.preprocessed_dataset import load_preprocessed_dataset

ARCH = dict(hidden_size=256, num_layers=8, n_heads=8)
CKPT_OFF = (
    "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
    "blockflow_p3_30M_commit16_residualOFF_24k/checkpoints/ep0-ba24000-rank0.pt"
)
CKPT_ON = (
    "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
    "blockflow_p3_30M_commit16_residualON_scale1_24k/checkpoints/ep0-ba24000-rank0.pt"
)
NUM_TRAJECTORY_SAMPLES = 10
MAX_NEW_TOKENS = 127
NUM_FLOW_STEPS = 16
# ceil(127/16) = 8 rounds (0-indexed 0..7): early=0, middle=3, late=7.
ROUNDS_TO_RECORD = {0, 3, 7}
TAUS = [0.1, 0.3, 0.5, 0.7, 0.9]
DATASET_PATH = "/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_test_bs128_unwrapped.dat"


def run_trajectory_for_checkpoint(
    tokenizer, device, checkpoint_path, gaussian_logit_residual, evidence_scale, label, work_dir
):
    model, metadata = load_blockflow_checkpoint(
        checkpoint_path,
        tokenizer,
        device,
        hidden_size=ARCH["hidden_size"],
        num_layers=ARCH["num_layers"],
        n_heads=ARCH["n_heads"],
        gaussian_logit_residual=gaussian_logit_residual,
        evidence_scale=evidence_scale,
        evidence_max_coeff=50.0,
    )
    assert not metadata["missing_keys"] and not metadata["unexpected_keys"]
    model.flow_scope = "next_block_only"  # training-matched, primary setting

    bos_id = model.bos_token_id
    full_log = TrajectoryLog()
    for i in range(NUM_TRAJECTORY_SAMPLES):
        torch.manual_seed(20261211 + i)
        inputs = torch.tensor([[bos_id]], dtype=torch.long, device=device)
        with install_trajectory_diagnostics(model, full_log, rounds_to_record=ROUNDS_TO_RECORD):
            model.generate(
                inputs=inputs, max_new_tokens=MAX_NEW_TOKENS,
                num_flow_steps=NUM_FLOW_STEPS, do_sample=True,
            )

    save_trajectory_log(full_log, str(work_dir / f"{label}_trajectory.json"))

    # Aggregate by round for a compact summary (avoid re-reading full log in doc).
    by_round = {}
    for r in full_log.records:
        by_round.setdefault(r.round_idx, []).append(r)
    summary = {}
    for round_idx, records in sorted(by_round.items()):
        n = len(records)
        summary[round_idx] = {
            "n_step_records": n,
            "mean_t_cur": sum(r.t_cur for r in records) / n,
            "mean_beta_t": sum(r.beta_t for r in records) / n,
            "mean_relative_residual_magnitude": sum(r.relative_residual_magnitude for r in records) / n,
            "mean_top1_disagreement_frac": sum(r.top1_disagreement_frac for r in records) / n,
            "mean_commit_entropy": (
                sum(r.commit_entropy_mean for r in records if r.commit_entropy_mean is not None)
                / max(1, sum(1 for r in records if r.commit_entropy_mean is not None))
            ),
            "mean_commit_max_prob": (
                sum(r.commit_max_prob_mean for r in records if r.commit_max_prob_mean is not None)
                / max(1, sum(1 for r in records if r.commit_max_prob_mean is not None))
            ),
            "mean_commit_top1_flip_frac": (
                sum(r.commit_top1_flip_frac for r in records if r.commit_top1_flip_frac is not None)
                / max(1, sum(1 for r in records if r.commit_top1_flip_frac is not None))
            ),
            "mean_euler_update_norm": sum(r.euler_update_norm_mean for r in records) / n,
            "total_nonfinite": sum(r.num_nonfinite for r in records),
        }
    del model
    torch.cuda.empty_cache()
    print(f"[{label}] {len(full_log.records)} step-records across {NUM_TRAJECTORY_SAMPLES} samples")
    return summary


def run_teacher_forced_control(tokenizer, device, work_dir):
    dataset = load_preprocessed_dataset(DATASET_PATH)
    generator = torch.Generator().manual_seed(20261211)
    indices = torch.randperm(len(dataset), generator=generator)[:32].tolist()
    rows = [dataset[int(i)] for i in indices]
    input_ids = torch.stack([row["input_ids"] for row in rows]).long()
    attention_mask = torch.stack([row["attention_mask"] for row in rows]).bool()

    results = {}
    for ckpt_label, ckpt_path, trained_residual in [
        ("OFF", CKPT_OFF, False), ("ON", CKPT_ON, True),
    ]:
        model, metadata = load_blockflow_checkpoint(
            ckpt_path, tokenizer, device,
            hidden_size=ARCH["hidden_size"], num_layers=ARCH["num_layers"], n_heads=ARCH["n_heads"],
            gaussian_logit_residual=trained_residual, evidence_scale=1.0, evidence_max_coeff=50.0,
        )
        assert not metadata["missing_keys"] and not metadata["unexpected_keys"]

        rows_out = []
        for tau in TAUS:
            # Natural (trained) setting.
            model.gaussian_logit_residual = trained_residual
            natural = run_channel_vs_model_at_tau(
                model=model, input_ids=input_ids, attention_mask=attention_mask,
                tau=tau, base_seed=999, device=device, force_full_active=True,
            )
            # Diagnostic-intervention: flip the residual flag on this same checkpoint.
            model.gaussian_logit_residual = not trained_residual
            flipped = run_channel_vs_model_at_tau(
                model=model, input_ids=input_ids, attention_mask=attention_mask,
                tau=tau, base_seed=999, device=device, force_full_active=True,
            )
            model.gaussian_logit_residual = trained_residual  # restore

            raw_diag = natural.model if not trained_residual else flipped.model
            corrected_diag = flipped.model if not trained_residual else natural.model
            rows_out.append({
                "tau": tau,
                "t_mapped": natural.t_mapped,
                "raw_top1_accuracy": raw_diag.top1_accuracy,
                "raw_nll": raw_diag.nll,
                "corrected_top1_accuracy": corrected_diag.top1_accuracy,
                "corrected_nll": corrected_diag.nll,
                "channel_top1_accuracy": natural.channel.top1_accuracy,
                "channel_nll": natural.channel.nll,
                "num_positions": natural.channel.num_positions,
            })
        results[ckpt_label] = rows_out
        del model
        torch.cuda.empty_cache()

    out_path = work_dir / "teacher_forced_control.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote teacher-forced control to {out_path}")
    return results


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    work_dir = Path("/scratch/khiem.tran@ad.wsu.edu/blockflow_p4_eval/p4_0b_trajectory")
    work_dir.mkdir(parents=True, exist_ok=True)

    traj_summary = {}
    traj_summary["OFF_residualOFF_natural"] = run_trajectory_for_checkpoint(
        tokenizer, device, CKPT_OFF, False, 0.0, "OFF_residualOFF_natural", work_dir
    )
    traj_summary["ON_residualON_lambda1_natural"] = run_trajectory_for_checkpoint(
        tokenizer, device, CKPT_ON, True, 1.0, "ON_residualON_lambda1_natural", work_dir
    )
    (work_dir / "trajectory_summary.json").write_text(json.dumps(traj_summary, indent=2) + "\n")
    print(f"Wrote trajectory summary to {work_dir / 'trajectory_summary.json'}")

    run_teacher_forced_control(tokenizer, device, work_dir)


if __name__ == "__main__":
    main()
