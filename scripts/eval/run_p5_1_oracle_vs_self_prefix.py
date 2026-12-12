#!/usr/bin/env python
"""P5-1 Part 2: oracle-clean-prefix vs self-generated-prefix one-block
diagnostic on the P4 Arm C 8k shared-linear checkpoint (residual OFF). NO
training, no modification to `src/denoiser/blockflow.py` (external wrap of
`_solve_flow_round` only, same technique as `generate_samples_blockflow.py`'s
own entropy capture / `trajectory_diagnostics.py`).

Design: for several real LM1B test sequences, truncate to the first
`PREFIX_BLOCKS` committed blocks (`PREFIX_BLOCKS * 16` tokens).
  (a) "oracle": commit the TRUE tokens as the prefix, then solve exactly one
      more block (16 tokens) and measure accuracy/entropy of that
      prediction against the REAL next-block tokens from the same sequence
      -- this isolates "can the denoiser get this block right GIVEN
      perfect context."
  (b) "self-generated": generate the first `PREFIX_BLOCKS` blocks
      unconditionally from BOS (fixed seed), i.e. a prefix the model itself
      produced (which will generally NOT match the true tokens -- there is
      no canonical "true next block" for a self-generated prefix), then
      solve one more block and measure entropy/confidence ONLY (accuracy
      against the original sequence's ground truth is not a well-posed
      comparison once the prefix has diverged from it -- reported
      explicitly as entropy/confidence, not accuracy, for this case).

The entropy/confidence GAP between (a) and (b) is the error-accumulation
signal: small gap => the denoiser's own decisiveness is roughly
context-quality-independent; large gap => conditioning on its own
(possibly-wrong) prefix measurably degrades confidence, i.e. error
accumulation is a real factor beyond intrinsic one-block weakness.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.eval.generate_samples_blockflow import load_blockflow_checkpoint
from src.datasets.preprocessed_dataset import load_preprocessed_dataset

ARCH = dict(hidden_size=256, num_layers=8, n_heads=8)
CKPT_ARMC = (
    "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
    "blockflow_p4_armC_sharedlinear_residualOFF_8k/checkpoints/ep0-ba8000-rank0.pt"
)
DATASET_PATH = "/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_test_bs128_unwrapped.dat"
NUM_SEQUENCES = 12
PREFIX_BLOCKS = 2  # 32 tokens of context
BLOCK = 16
NUM_FLOW_STEPS = 16
BASE_SEED = 20261212
OUT_PATH = Path(
    "/scratch/khiem.tran@ad.wsu.edu/blockflow_p5_eval/sampling_sensitivity/"
    "oracle_vs_self_prefix.json"
)


def entropy_and_top1(p_theta_row: torch.Tensor) -> tuple[float, float, int]:
    ent = -(p_theta_row * (p_theta_row.clamp_min(1e-12)).log()).sum().item()
    max_prob, argmax = p_theta_row.max(dim=-1)
    return ent, max_prob.item(), int(argmax.item())


def solve_one_block(model, device, committed_prefix_ids: torch.LongTensor):
    """Commits `committed_prefix_ids` as clean context, solves exactly one
    more block (BLOCK tokens) under `model.flow_scope="next_block_only"`
    (one round == one block), and returns (p_theta_at_commit[BLOCK,V],
    predicted_token_ids[BLOCK])."""
    prefix_len = committed_prefix_ids.shape[-1]
    canvas_length = prefix_len + BLOCK
    sequence = torch.cat(
        [committed_prefix_ids, torch.zeros(1, BLOCK, dtype=torch.long, device=device)],
        dim=-1,
    )
    committed_mask = torch.cat(
        [
            torch.ones(1, prefix_len, dtype=torch.bool, device=device),
            torch.zeros(1, BLOCK, dtype=torch.bool, device=device),
        ],
        dim=-1,
    )
    attention_mask_valid = torch.ones(1, canvas_length, dtype=torch.bool, device=device)
    position_idx = torch.arange(canvas_length, device=device)[None, :]

    p_theta, active_mask, _, _ = model._solve_flow_round(
        sequence=sequence,
        committed_mask=committed_mask,
        attention_mask_valid=attention_mask_valid,
        canvas_length=canvas_length,
        position_idx=position_idx,
        num_flow_steps=NUM_FLOW_STEPS,
        max_active_positions=BLOCK if model.flow_scope == "next_block_only" else None,
    )
    active_positions = active_mask[0].nonzero(as_tuple=True)[0][:BLOCK]
    block_probs = p_theta[0, active_positions]
    pred_ids = block_probs.argmax(dim=-1)
    return block_probs, pred_ids


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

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
    assert not metadata["missing_keys"] and not metadata["unexpected_keys"], metadata
    model.flow_scope = "next_block_only"

    ds = load_preprocessed_dataset(DATASET_PATH)
    split = ds["test"] if hasattr(ds, "keys") and "test" in ds else ds
    prefix_len = PREFIX_BLOCKS * BLOCK

    oracle_results = []
    self_gen_results = []

    with torch.no_grad():
        for i in range(NUM_SEQUENCES):
            row = split[i]
            ids = torch.tensor(row["input_ids"], dtype=torch.long, device=device)[None, :]
            true_prefix = ids[:, :prefix_len]
            true_next_block = ids[0, prefix_len : prefix_len + BLOCK]

            # (a) oracle prefix
            probs_a, pred_a = solve_one_block(model, device, true_prefix)
            correct_a = (pred_a == true_next_block).float().mean().item()
            ents_a, confs_a = [], []
            for row_idx in range(BLOCK):
                e, c, _ = entropy_and_top1(probs_a[row_idx])
                ents_a.append(e)
                confs_a.append(c)
            oracle_results.append(
                {
                    "seq_idx": i,
                    "top1_accuracy_vs_true_next_block": correct_a,
                    "mean_entropy_nats": sum(ents_a) / len(ents_a),
                    "mean_max_prob": sum(confs_a) / len(confs_a),
                }
            )

            # (b) self-generated prefix (fixed seed per sequence index)
            torch.manual_seed(BASE_SEED + i)
            bos_id = model.bos_token_id
            self_prefix = model.generate(
                inputs=torch.tensor([[bos_id]], dtype=torch.long, device=device),
                max_new_tokens=prefix_len - 1,
                num_flow_steps=NUM_FLOW_STEPS,
                do_sample=True,
            )
            if self_prefix.shape[-1] < prefix_len:
                pad = torch.zeros(
                    1, prefix_len - self_prefix.shape[-1], dtype=torch.long, device=device
                )
                self_prefix = torch.cat([self_prefix, pad], dim=-1)
            self_prefix = self_prefix[:, :prefix_len]

            probs_b, pred_b = solve_one_block(model, device, self_prefix)
            # No well-posed "true next block" for a self-generated,
            # diverged prefix -- entropy/confidence only, not accuracy.
            ents_b, confs_b = [], []
            for row_idx in range(BLOCK):
                e, c, _ = entropy_and_top1(probs_b[row_idx])
                ents_b.append(e)
                confs_b.append(c)
            self_gen_results.append(
                {
                    "seq_idx": i,
                    "mean_entropy_nats": sum(ents_b) / len(ents_b),
                    "mean_max_prob": sum(confs_b) / len(confs_b),
                    "prefix_text": tokenizer.decode(
                        self_prefix[0].tolist(), skip_special_tokens=True
                    ),
                }
            )

    summary = {
        "num_sequences": NUM_SEQUENCES,
        "prefix_blocks": PREFIX_BLOCKS,
        "block_size": BLOCK,
        "oracle": {
            "mean_top1_accuracy_vs_true_next_block": sum(
                r["top1_accuracy_vs_true_next_block"] for r in oracle_results
            )
            / len(oracle_results),
            "mean_entropy_nats": sum(r["mean_entropy_nats"] for r in oracle_results)
            / len(oracle_results),
            "mean_max_prob": sum(r["mean_max_prob"] for r in oracle_results)
            / len(oracle_results),
        },
        "self_generated": {
            "mean_entropy_nats": sum(r["mean_entropy_nats"] for r in self_gen_results)
            / len(self_gen_results),
            "mean_max_prob": sum(r["mean_max_prob"] for r in self_gen_results)
            / len(self_gen_results),
        },
        "per_sequence_oracle": oracle_results,
        "per_sequence_self_generated": self_gen_results,
    }
    summary["entropy_gap_self_minus_oracle_nats"] = (
        summary["self_generated"]["mean_entropy_nats"] - summary["oracle"]["mean_entropy_nats"]
    )
    summary["confidence_gap_oracle_minus_self"] = (
        summary["oracle"]["mean_max_prob"] - summary["self_generated"]["mean_max_prob"]
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("per_sequence")}, indent=2))


if __name__ == "__main__":
    main()
