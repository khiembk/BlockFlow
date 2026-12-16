#!/usr/bin/env python
"""P4-0A: inference-only Gaussian-evidence-strength (lambda=evidence_scale)
sweep on the real P3 24k checkpoints. NO training. Reuses
`generate_samples_blockflow.load_blockflow_checkpoint`/`generate_samples`
directly (no subprocess) so entropy/max-prob capture threads through
in-process.

Each setting: ~N samples, matched `--base-seed` across lambda values within
the same (checkpoint, flow_scope) group so differences are attributable to
lambda, not RNG. Computes entropy/max-prob-at-commit (real, non-teacher-
forced), 4-gram repetition, simple looping flag, output lengths. gen_ppl
computed separately as supplementary (see `compute_gen_ppl.py`). MAUVE is
deliberately NOT computed here -- the task brief forbids ranking configs by
MAUVE at this sample size (32-50).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.eval.generate_samples_blockflow import generate_samples, load_blockflow_checkpoint

ARCH = dict(hidden_size=256, num_layers=8, n_heads=8)
CKPT_OFF = (
    "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
    "blockflow_p3_30M_commit16_residualOFF_24k/checkpoints/ep0-ba24000-rank0.pt"
)
CKPT_ON = (
    "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
    "blockflow_p3_30M_commit16_residualON_scale1_24k/checkpoints/ep0-ba24000-rank0.pt"
)
NUM_SAMPLES = 40
BASE_SEED = 7777
MAX_NEW_TOKENS = 127
NUM_FLOW_STEPS = 16


def four_gram_repetition_stats(text: str) -> dict:
    tokens = text.split()
    if len(tokens) < 4:
        return {"num_4grams": 0, "repeat_rate": 0.0, "looping": False}
    grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    counts = Counter(grams)
    total = len(grams)
    repeated = sum(c for c in counts.values() if c > 1)
    looping = any(c >= 3 for c in counts.values())
    return {
        "num_4grams": total,
        "repeat_rate": repeated / total if total else 0.0,
        "looping": looping,
    }


def run_one_setting(
    tokenizer,
    device,
    checkpoint_path: str,
    gaussian_logit_residual: bool,
    evidence_scale: float,
    flow_scope: str,
    label: str,
    work_dir: Path,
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
    assert not metadata["missing_keys"] and not metadata["unexpected_keys"], (
        f"{label}: checkpoint did not load cleanly -- "
        f"missing={metadata['missing_keys']} unexpected={metadata['unexpected_keys']}"
    )
    model.flow_scope = flow_scope

    samples, elapsed, entropies, max_probs, _token_diversity = generate_samples(
        model=model,
        tokenizer=tokenizer,
        num_samples=NUM_SAMPLES,
        max_new_tokens=MAX_NEW_TOKENS,
        num_flow_steps=NUM_FLOW_STEPS,
        base_seed=BASE_SEED,
        device=device,
        capture_entropy_at_commit=True,
    )
    del model
    torch.cuda.empty_cache()

    rep_stats = [four_gram_repetition_stats(s) for s in samples]
    lengths = [len(s.split()) for s in samples]

    frac_gt_90 = sum(1 for p in max_probs if p > 0.9) / len(max_probs) if max_probs else None
    frac_gt_99 = sum(1 for p in max_probs if p > 0.99) / len(max_probs) if max_probs else None

    result = {
        "label": label,
        "checkpoint_path": checkpoint_path,
        "flow_scope": flow_scope,
        "gaussian_logit_residual": gaussian_logit_residual,
        "evidence_scale": evidence_scale,
        "evidence_max_coeff": 50.0,
        "num_samples_requested": NUM_SAMPLES,
        "num_samples_generated": len(samples),
        "base_seed": BASE_SEED,
        "generation_wall_clock_seconds": elapsed,
        "mean_entropy_at_commit_nats": (
            sum(entropies) / len(entropies) if entropies else None
        ),
        "mean_max_prob_at_commit": (
            sum(max_probs) / len(max_probs) if max_probs else None
        ),
        "frac_max_prob_gt_0.9": frac_gt_90,
        "frac_max_prob_gt_0.99": frac_gt_99,
        "num_committed_positions": len(entropies),
        "mean_4gram_repeat_rate": (
            sum(r["repeat_rate"] for r in rep_stats) / len(rep_stats) if rep_stats else None
        ),
        "frac_samples_looping": (
            sum(1 for r in rep_stats if r["looping"]) / len(rep_stats) if rep_stats else None
        ),
        "mean_output_length_words": sum(lengths) / len(lengths) if lengths else None,
        "min_output_length_words": min(lengths) if lengths else None,
        "max_output_length_words": max(lengths) if lengths else None,
        "example_samples": samples[:5],
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / f"{label}.json"
    out_path.write_text(json.dumps({"result": result, "all_samples": samples}, indent=2) + "\n")
    print(f"[{label}] done: mean_entropy={result['mean_entropy_at_commit_nats']:.4f} "
          f"frac>0.9={frac_gt_90} mean_len={result['mean_output_length_words']:.1f} "
          f"-> {out_path}")
    return result


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    work_dir = Path(
        "/scratch/khiem.tran@ad.wsu.edu/blockflow_p4_eval/p4_0a_residual_sweep"
    )

    settings = []
    # OFF checkpoint, lambda sweep, primary flow_scope = next_block_only (training-matched)
    for lam in [0.1, 0.25, 0.5, 1.0]:
        settings.append(dict(
            checkpoint_path=CKPT_OFF, gaussian_logit_residual=True, evidence_scale=lam,
            flow_scope="next_block_only", label=f"OFFckpt_nbo_residualON_lambda{lam}",
        ))
    settings.append(dict(
        checkpoint_path=CKPT_OFF, gaussian_logit_residual=False, evidence_scale=0.0,
        flow_scope="next_block_only", label="OFFckpt_nbo_residualOFF_flag",
    ))
    settings.append(dict(
        checkpoint_path=CKPT_OFF, gaussian_logit_residual=True, evidence_scale=0.0,
        flow_scope="next_block_only", label="OFFckpt_nbo_residualON_lambda0",
    ))

    # ON checkpoint, lambda sweep, primary flow_scope = next_block_only
    for lam in [0.25, 0.5, 1.0]:
        settings.append(dict(
            checkpoint_path=CKPT_ON, gaussian_logit_residual=True, evidence_scale=lam,
            flow_scope="next_block_only", label=f"ONckpt_nbo_residualON_lambda{lam}",
        ))
    settings.append(dict(
        checkpoint_path=CKPT_ON, gaussian_logit_residual=False, evidence_scale=0.0,
        flow_scope="next_block_only", label="ONckpt_nbo_residualOFF_flag",
    ))
    settings.append(dict(
        checkpoint_path=CKPT_ON, gaussian_logit_residual=True, evidence_scale=0.0,
        flow_scope="next_block_only", label="ONckpt_nbo_residualON_lambda0",
    ))

    # Explicitly-separate all_remaining deviation check (each checkpoint's
    # own natural trained-equivalent lambda only -- not a full redundant grid).
    settings.append(dict(
        checkpoint_path=CKPT_OFF, gaussian_logit_residual=False, evidence_scale=0.0,
        flow_scope="all_remaining", label="DEVIATIONCHECK_allremaining_OFFckpt_residualOFF",
    ))
    settings.append(dict(
        checkpoint_path=CKPT_ON, gaussian_logit_residual=True, evidence_scale=1.0,
        flow_scope="all_remaining", label="DEVIATIONCHECK_allremaining_ONckpt_lambda1",
    ))

    all_results = []
    for cfg in settings:
        try:
            result = run_one_setting(tokenizer=tokenizer, device=device, work_dir=work_dir, **cfg)
            all_results.append(result)
        except Exception as exc:  # noqa: BLE001 -- never silently drop a setting
            print(f"[{cfg['label']}] FAILED: {exc!r}")
            all_results.append({"label": cfg["label"], "status": "failed", "error": repr(exc)})

    summary_path = work_dir / "summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
