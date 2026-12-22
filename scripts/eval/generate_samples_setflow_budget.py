"""P14 Stage 2 evaluation entry point (spec section 7). Proposed new command
-- not an existing one prior to this change.

Generates samples under an explicit NFE budget using one of several
all-active-candidate baselines, the native (unmodified) ranked-first-hitting
planner for reference, or a trained learned Bernoulli controller -- all
against the SAME frozen generator, decoder, and seed/protocol, so quality
can be compared at matched (or reported) actual NFE.

Output JSON structure extends (not replaces) the existing sample-record
convention (`seed`, `raw_full_ids`, `decoded_text`, `nfe`, `num_rounds`,
`diagnostics`) used elsewhere in this repo's eval scripts, so downstream
tools (`compute_gen_ppl.py`, `compute_gen_ppl_flm.py`,
`robust_mauve_bootstrap.py`) can consume it without modification.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from scripts.eval.generate_samples_setflow import resolve_special_ids
from scripts.eval.token_diversity import token_diversity_diagnostics
from src.rl.budget_mask_policy import BudgetMaskPolicy, nonempty_bernoulli_logprob
from src.rl.setflow_checkpoint import load_frozen_setflow_generator
from src.rl.setflow_rollout import run_budget_episode

METHODS = ("native", "random", "confidence_topk", "left_to_right", "learned")


def _cardinality_for_round(num_active: int, b: int) -> int:
    k = math.ceil(num_active / max(b, 1))
    return max(1, min(k, num_active))


def _mask_from_indices(num_active: int, chosen_indices) -> torch.Tensor:
    mask = torch.zeros(num_active, dtype=torch.bool)
    mask[list(chosen_indices)] = True
    return mask


def _logprob_for_eval_mask(mask: torch.Tensor) -> torch.Tensor:
    # Evaluation-only baselines are not scored under any learned
    # distribution; record a well-defined (very confident, finite) logprob
    # for the realized mask so downstream trace consumers never see NaN.
    n = mask.shape[0]
    logits = torch.where(mask, torch.full((n,), 30.0), torch.full((n,), -30.0))
    return nonempty_bernoulli_logprob(logits, mask)


def _make_baseline_action_fn(method: str, rng_py_seed: int):
    import random as _random

    py_rng = _random.Random(rng_py_seed)

    def action_fn(scalars, token_embeds, b, H, rng):
        num_active = scalars.shape[0]
        k = _cardinality_for_round(num_active, b)
        if method == "random":
            chosen = py_rng.sample(range(num_active), k)
        elif method == "confidence_topk":
            top1_p = scalars[:, 0]
            chosen = torch.topk(top1_p, k).indices.tolist()
        elif method == "left_to_right":
            norm_pos = scalars[:, 4]
            chosen = torch.argsort(norm_pos)[:k].tolist()
        else:
            raise ValueError(f"Unknown baseline method {method!r}")
        mask = _mask_from_indices(num_active, chosen)
        return mask, _logprob_for_eval_mask(mask)

    return action_fn


def _make_learned_action_fn(policy: BudgetMaskPolicy):
    def action_fn(scalars, token_embeds, b, H, rng):
        return policy.sample_action(scalars, token_embeds, b, H, rng)

    return action_fn


def _run_native(model, tokenizer, seed: int, requested_budget_nfe) -> dict:
    t0 = time.time()
    out = model.generate(
        batch_size=1, device=next(model.parameters()).device.type,
        base_seed=seed, schedule_seed=seed,
        planner="ranked_first_hitting_grid",
        num_flow_steps=model.num_flow_steps,
        time_schedule="uniform_physical",
        return_dict_in_generate=True,
    )
    elapsed = time.time() - t0
    raw_full_ids = out.sequences[0].tolist()
    decoded_text = tokenizer.decode(raw_full_ids[1:], skip_special_tokens=True)
    budget_feasible = requested_budget_nfe is None or out.nfe <= requested_budget_nfe
    return {
        "seed": seed, "raw_full_ids": raw_full_ids, "decoded_text": decoded_text,
        "nfe": out.nfe, "num_rounds": out.num_rounds, "method": "native",
        "requested_budget_nfe": requested_budget_nfe, "budget_feasible": budget_feasible,
        "forced_final_rate": None, "elapsed_sec": elapsed,
    }


def _run_budgeted(model, tokenizer, seed: int, budget_B: int, method: str, policy=None) -> dict:
    if method == "learned":
        if policy is None:
            raise ValueError("method='learned' requires --policy-checkpoint")
        action_fn = _make_learned_action_fn(policy)
    else:
        action_fn = _make_baseline_action_fn(method, rng_py_seed=seed)

    trace = run_budget_episode(
        model, budget_B=budget_B, action_fn=action_fn,
        num_flow_steps=model.num_flow_steps, time_schedule="uniform_physical",
        device=next(model.parameters()).device.type,
        generator_seed=seed, mask_seed=seed + 1_000_000,
        decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
    )
    forced_rounds = sum(1 for r in trace.rounds if r.is_forced)
    subset_sizes = [int(r.mask.sum()) for r in trace.rounds]
    return {
        "seed": seed, "raw_full_ids": trace.raw_full_ids, "decoded_text": trace.decoded_text,
        "nfe": trace.actual_nfe, "num_rounds": trace.actual_rounds, "method": method,
        "requested_budget_nfe": budget_B, "requested_H": trace.requested_H,
        "effective_H": trace.effective_H, "budget_feasible": trace.actual_nfe <= budget_B,
        "forced_final_rate": forced_rounds / max(trace.actual_rounds, 1),
        "mean_subset_size": sum(subset_sizes) / max(len(subset_sizes), 1),
        "max_subset_size": max(subset_sizes) if subset_sizes else 0,
        "elapsed_sec": trace.elapsed_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--config-path", default=None)
    parser.add_argument("--expected-batch", type=int, default=None)
    parser.add_argument("--policy-checkpoint", default=None)
    budget_group = parser.add_mutually_exclusive_group(required=False)
    budget_group.add_argument("--budget-nfe", type=int, default=None)
    budget_group.add_argument("--budget-rounds", type=int, default=None, help="H; B=16*H")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--base-seed", type=int, default=1234)
    parser.add_argument("--num-samples", type=int, default=150)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.method != "native" and args.budget_nfe is None and args.budget_rounds is None:
        parser.error("--budget-nfe or --budget-rounds is required unless --method=native")
    if args.budget_nfe is not None and args.budget_rounds is not None:
        parser.error("--budget-nfe and --budget-rounds are mutually exclusive")

    loaded = load_frozen_setflow_generator(
        checkpoint_path=args.checkpoint_path, config_path=args.config_path,
        expected_batch=args.expected_batch, device=args.device,
    )
    model, tokenizer = loaded.model, loaded.tokenizer

    budget_B = args.budget_nfe
    if args.budget_rounds is not None:
        budget_B = model.num_flow_steps * args.budget_rounds

    policy = None
    if args.method == "learned":
        payload = torch.load(args.policy_checkpoint, map_location=args.device, weights_only=False)
        token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
        policy_cfg = payload.get("resolved_config", {}).get("policy", {})
        # Policy stays on CPU -- rollout observations are CPU tensors by
        # design (see `train_grpo_setflow_budget.py`'s identical choice).
        policy = BudgetMaskPolicy(
            token_embed_dim=token_embed_dim,
            hidden_dim=policy_cfg.get("hidden_dim", 128),
            dropout=0.0,
            use_budget_prior=policy_cfg.get("use_budget_prior", True),
        )
        policy.load_state_dict(payload["policy_state_dict"])
        policy.eval()

    special_ids = resolve_special_ids(tokenizer)
    records = []
    for i in range(args.num_samples):
        seed = args.base_seed + i
        if args.method == "native":
            record = _run_native(model, tokenizer, seed, budget_B)
        else:
            record = _run_budgeted(model, tokenizer, seed, budget_B, args.method, policy=policy)
        record["generator_checkpoint_sha256"] = loaded.checkpoint_sha256
        record["generator_batch"] = loaded.batch
        # Same per-sample entropy/repeat-ngram diagnostics convention as
        # `generate_samples_setflow.py`, so this output is interchangeable
        # with the existing eval pipeline, not just structurally compatible.
        record["diagnostics"] = token_diversity_diagnostics(
            raw_full_ids=record["raw_full_ids"], seed_len=1, special_ids=special_ids,
        )
        records.append(record)

    num_empty = sum(1 for r in records if not r["decoded_text"].strip())
    samples = [r["decoded_text"] for r in records]
    metadata = {
        "method": args.method, "budget_nfe": budget_B, "num_samples_requested": args.num_samples,
        "num_samples_attempted": len(records), "num_empty_decoded": num_empty,
        "base_seed": args.base_seed, "generator_checkpoint_path": loaded.checkpoint_path,
        "generator_checkpoint_sha256": loaded.checkpoint_sha256, "generator_batch": loaded.batch,
        "num_flow_steps": model.num_flow_steps,
        "mean_nfe": sum(r["nfe"] for r in records) / len(records) if records else None,
        "policy_checkpoint": args.policy_checkpoint,
    }
    output = {"samples": samples, "records": records, "metadata": metadata}
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"Wrote {len(records)} samples to {out_path}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
