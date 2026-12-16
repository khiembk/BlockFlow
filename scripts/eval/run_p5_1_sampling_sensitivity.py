#!/usr/bin/env python
"""P5-1 Part 1: flow-step-resolution sweep on the P4 Arm C 8k shared-linear
checkpoint (gaussian_logit_residual OFF throughout -- isolated from the
residual question). NO training. Reuses `generate_samples`/
`load_blockflow_checkpoint` directly (no subprocess) so entropy/max-prob
capture threads through in-process, same pattern as
`run_p4_0a_residual_sweep.py`. MAUVE is deliberately NOT computed here (task
brief forbids ranking configs by MAUVE at this sample size).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.eval.generate_samples_blockflow import generate_samples, load_blockflow_checkpoint
from scripts.eval.run_p4_0a_residual_sweep import four_gram_repetition_stats

ARCH = dict(hidden_size=256, num_layers=8, n_heads=8)
CKPT_ARMC = (
    "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
    "blockflow_p4_armC_sharedlinear_residualOFF_8k/checkpoints/ep0-ba8000-rank0.pt"
)
NUM_SAMPLES = 70
BASE_SEED = 31415
MAX_NEW_TOKENS = 127
FLOW_SCOPE = "next_block_only"
OUT_DIR = Path("/scratch/khiem.tran@ad.wsu.edu/blockflow_p5_eval/sampling_sensitivity")


def run_one_setting(tokenizer, device, num_flow_steps: int, work_dir: Path) -> dict:
    model, metadata = load_blockflow_checkpoint(
        CKPT_ARMC,
        tokenizer,
        device,
        hidden_size=ARCH["hidden_size"],
        num_layers=ARCH["num_layers"],
        n_heads=ARCH["n_heads"],
        gaussian_logit_residual=False,
        continuous_embedding_type="shared_linear",
    )
    assert not metadata["missing_keys"] and not metadata["unexpected_keys"], (
        f"num_flow_steps={num_flow_steps}: checkpoint did not load cleanly -- "
        f"missing={metadata['missing_keys']} unexpected={metadata['unexpected_keys']}"
    )
    model.flow_scope = FLOW_SCOPE

    import time

    t0 = time.time()
    samples, elapsed, entropies, max_probs, _token_diversity = generate_samples(
        model=model,
        tokenizer=tokenizer,
        num_samples=NUM_SAMPLES,
        max_new_tokens=MAX_NEW_TOKENS,
        num_flow_steps=num_flow_steps,
        base_seed=BASE_SEED,
        device=device,
        capture_entropy_at_commit=True,
    )
    wall_clock = time.time() - t0
    del model
    torch.cuda.empty_cache()

    num_rounds = MAX_NEW_TOKENS // 16 + (1 if MAX_NEW_TOKENS % 16 else 0)
    nfe_per_sample = num_rounds * num_flow_steps

    empty_count = sum(1 for s in samples if not s.strip())
    nonempty = [s for s in samples if s.strip()]
    rep_stats = [four_gram_repetition_stats(s) for s in nonempty]
    lengths = [len(s.split()) for s in nonempty]
    frac_gt_90 = sum(1 for p in max_probs if p > 0.9) / len(max_probs) if max_probs else None
    frac_gt_99 = sum(1 for p in max_probs if p > 0.99) / len(max_probs) if max_probs else None

    result = {
        "num_flow_steps": num_flow_steps,
        "num_samples_requested": NUM_SAMPLES,
        "num_samples_generated_nonempty": len(nonempty),
        "num_empty_samples": empty_count,
        "base_seed": BASE_SEED,
        "generation_wall_clock_seconds": wall_clock,
        "nfe_per_sample": nfe_per_sample,
        "seconds_per_sample": wall_clock / NUM_SAMPLES,
        "mean_entropy_at_commit_nats": sum(entropies) / len(entropies) if entropies else None,
        "mean_max_prob_at_commit": sum(max_probs) / len(max_probs) if max_probs else None,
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
        "example_samples": nonempty[:4],
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / f"nfs{num_flow_steps}_all_samples.json"
    out_path.write_text(json.dumps({"result": result, "all_samples": samples}, indent=2))

    gen_ppl_in = work_dir / f"nfs{num_flow_steps}_samples_for_ppl.json"
    gen_ppl_in.write_text(json.dumps({"samples": nonempty}, indent=2))

    return result


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    results = []
    for num_flow_steps in (16, 32, 64):
        print(f"=== num_flow_steps={num_flow_steps} ===")
        r = run_one_setting(tokenizer, device, num_flow_steps, OUT_DIR)
        print(json.dumps({k: v for k, v in r.items() if k != "example_samples"}, indent=2))
        results.append(r)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
