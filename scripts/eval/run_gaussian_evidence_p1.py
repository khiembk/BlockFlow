#!/usr/bin/env python
"""Runs P1 of the Gaussian-evidence task (docs/blockflow_gaussian_evidence_audit.md)
on REAL LM1B test-split token IDs and the real `ep1-ba96000-rank0.pt` checkpoint:
compares the closed-form local-Gaussian-only channel posterior against the
trained network's own posterior, on the IDENTICAL interpolated states, across
low/medium/high flow times. Writes a JSON results file; if the checkpoint
can't be loaded, still runs the channel-only computation and labels the
model side "NOT RUN" rather than fabricating a comparison (see
`scripts/eval/gaussian_evidence_channel.py` and
`tests/test_gaussian_evidence_channel_plumbing.py` for the plumbing this
reuses and its CPU-only tests).
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.eval.gaussian_evidence_channel import run_channel_vs_model_at_tau
from scripts.eval.generate_samples_blockflow import load_blockflow_checkpoint
from src.datasets.preprocessed_dataset import load_preprocessed_dataset

DEFAULT_TAUS = [0.1, 0.3, 0.5, 0.7, 0.9]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint-path",
        default=(
            "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
            "lm1b_commit16_lr3e-4_bsz544_warm2500ba_layers24_hidden512_"
            "blockflow_vfm_stage1_discrete_lm1b_135M_winnull_120k/checkpoints/"
            "ep1-ba96000-rank0.pt"
        ),
    )
    parser.add_argument(
        "--dataset-path",
        default="/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_test_bs128_unwrapped.dat",
    )
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--num-sequences", type=int, default=32)
    parser.add_argument("--dataset-seed", type=int, default=20261210)
    parser.add_argument("--base-seed", type=int, default=20261210)
    parser.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-path", required=True)
    parser.add_argument(
        "--variant",
        choices=["force_full_active", "realistic_block"],
        default="force_full_active",
        help=(
            "force_full_active: every valid position scored at the same "
            "global t, zero clean context (cleanest channel-vs-model "
            "comparison, but an input configuration never seen in training). "
            "realistic_block: the model's REAL (randomly sampled) "
            "committed/active block split, training-distribution-faithful."
        ),
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    dataset = load_preprocessed_dataset(args.dataset_path)
    generator = torch.Generator().manual_seed(args.dataset_seed)
    indices = torch.randperm(len(dataset), generator=generator)[
        : args.num_sequences
    ].tolist()
    rows = [dataset[int(i)] for i in indices]
    input_ids = torch.stack([row["input_ids"] for row in rows]).long()
    attention_mask = torch.stack([row["attention_mask"] for row in rows]).bool()

    checkpoint_load_error = None
    model = None
    checkpoint_metadata = None
    try:
        model, checkpoint_metadata = load_blockflow_checkpoint(
            args.checkpoint_path, tokenizer, device
        )
        assert not checkpoint_metadata["missing_keys"]
        assert not checkpoint_metadata["unexpected_keys"]
    except Exception as exc:  # noqa: BLE001 -- intentionally broad: any load
        # failure must degrade to "NOT RUN", not crash the channel-only test.
        checkpoint_load_error = repr(exc)
        model = None

    skip_model_posterior = model is None
    if skip_model_posterior:
        # Still need a structurally-correct (untrained) model instance to
        # supply the real vocab-aware `_time_reparam`/`_prepare_inputs` --
        # the channel formula is NOT a reimplementation, it reuses these.
        from scripts.eval.generate_samples_blockflow import build_lm1b_blockflow_model

        model = build_lm1b_blockflow_model(tokenizer)
        model.eval()
        model = model.to(device)

    results = []
    for tau in args.taus:
        result = run_channel_vs_model_at_tau(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            tau=tau,
            base_seed=args.base_seed,
            device=device,
            skip_model_posterior=skip_model_posterior,
            force_full_active=(args.variant == "force_full_active"),
        )
        results.append(result.as_dict())
        print(json.dumps(results[-1], indent=2))

    payload = {
        "checkpoint_path": args.checkpoint_path,
        "checkpoint_metadata": checkpoint_metadata,
        "checkpoint_load_error": checkpoint_load_error,
        "model_posterior_status": "NOT RUN" if skip_model_posterior else "RUN",
        "variant": args.variant,
        "dataset_path": args.dataset_path,
        "num_sequences": args.num_sequences,
        "dataset_seed": args.dataset_seed,
        "base_seed": args.base_seed,
        "results_by_tau": results,
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote results to {output_path}")


if __name__ == "__main__":
    main()
