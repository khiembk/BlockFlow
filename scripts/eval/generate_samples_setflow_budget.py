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
from src.rl.setflow_rollout import run_budget_episode, run_local_adaptive_episode, run_local_window_episode

METHODS = ("native", "random", "confidence_topk", "left_to_right", "learned", "local", "local_adaptive")


def _aggregate_forced_final_stats(forced_committed_sizes: list) -> dict:
    """P14a: `forced_committed_sizes` is `[(is_forced, committed_size), ...]`
    for every round of one episode. Separates NATURAL singleton finishes
    (only one position was active -- a trivial, meaningless-to-flag case)
    from MULTI-TOKEN budget-forced finishes (b==1 forced committing several
    positions at once) -- conflating the two into one "forced_final_rate"
    number (the previous convention) hides which kind actually occurred.
    For a FIXED schedule (e.g. this module's local-window arms, where every
    round commits exactly the planned `k=ceil(A/b)`), a multi-token final
    round is an intentional, expected part of the schedule, not evidence of
    anything going wrong -- report it, do not interpret it alone as a
    failure."""
    forced_sizes = [sz for is_forced, sz in forced_committed_sizes if is_forced]
    return {
        "num_rounds": len(forced_committed_sizes),
        "num_forced_rounds": len(forced_sizes),
        "num_natural_singleton_forced": sum(1 for sz in forced_sizes if sz == 1),
        "num_multi_token_forced_final": sum(1 for sz in forced_sizes if sz > 1),
        "forced_rate": len(forced_sizes) / max(len(forced_committed_sizes), 1),
        "final_round_size": forced_committed_sizes[-1][1] if forced_committed_sizes else 0,
    }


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
    subset_sizes = [int(r.mask.sum()) for r in trace.rounds]
    forced_stats = _aggregate_forced_final_stats([(r.is_forced, int(r.mask.sum())) for r in trace.rounds])
    return {
        "seed": seed, "raw_full_ids": trace.raw_full_ids, "decoded_text": trace.decoded_text,
        "nfe": trace.actual_nfe, "num_rounds": trace.actual_rounds, "method": method,
        "requested_budget_nfe": budget_B, "requested_H": trace.requested_H,
        "effective_H": trace.effective_H, "budget_feasible": trace.actual_nfe <= budget_B,
        "forced_final_rate": forced_stats["forced_rate"],  # kept for backward compat with earlier output consumers
        "forced_final_stats": forced_stats,
        "mean_subset_size": sum(subset_sizes) / max(len(subset_sizes), 1),
        "max_subset_size": max(subset_sizes) if subset_sizes else 0,
        "elapsed_sec": trace.elapsed_sec,
    }


def _run_local(model, tokenizer, seed: int, H: int, W: int) -> dict:
    trace = run_local_window_episode(
        model, H=H, W=W, num_flow_steps=model.num_flow_steps, time_schedule="uniform_physical",
        device=next(model.parameters()).device.type,
        generator_seed=seed, selector_seed=seed + 2_000_000,
        decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
    )
    subset_sizes = [len(r.committed_positions) for r in trace.rounds]
    forced_stats = _aggregate_forced_final_stats(
        [(r.b_before == 1, len(r.committed_positions)) for r in trace.rounds]
    )
    budget_nfe = model.num_flow_steps * H
    return {
        "seed": seed, "raw_full_ids": trace.raw_full_ids, "decoded_text": trace.decoded_text,
        "nfe": trace.actual_nfe, "num_rounds": trace.actual_rounds, "method": "local",
        "requested_budget_nfe": budget_nfe, "requested_H": trace.requested_H,
        "effective_H": trace.effective_H, "window": W,
        "budget_feasible": trace.actual_nfe <= budget_nfe,
        "forced_final_rate": forced_stats["forced_rate"],
        "forced_final_stats": forced_stats,
        "mean_subset_size": sum(subset_sizes) / max(len(subset_sizes), 1),
        "max_subset_size": max(subset_sizes) if subset_sizes else 0,
        "total_rejections": trace.total_rejections,
        "total_fallback_rounds": trace.total_fallback_rounds,
        "fallback_rate": trace.total_fallback_rounds / max(trace.actual_rounds, 1),
        "elapsed_sec": trace.elapsed_sec,
    }


def _make_adaptive_action_fn(policy: BudgetMaskPolicy):
    def action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
        return policy.sample_adaptive_action(
            scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=eligible_positions,
        )

    return action_fn


EMBEDDING_INTERVENTIONS = ("none", "zero", "permuted", "random_position")


def _make_intervention_action_fn(policy: BudgetMaskPolicy, intervention: str, seed: int):
    """P14d section 4: eval-ONLY interventions on the learned adaptive
    policy's action selection, each isolating one input the policy could be
    exploiting. All three change ONLY what is handed to the policy AFTER
    candidates are already generated -- generator ids, scalar features, and
    candidate order (E, ascending absolute position) are untouched, and the
    generator's own RNG stream is never touched (only a dedicated,
    intervention-only RNG, seeded independently of both `generator_seed` and
    `mask_seed`, is used here).

    - "zero": token_embeds replaced with zeros -- removes all direct token-
      identity information from the policy's input (it can only use the
      scalar features: confidence/entropy/margin/position/budget).
    - "permuted": token_embeds for the n eligible candidates are shuffled
      among themselves via the dedicated RNG -- breaks the (position,
      token-identity) association without changing which embeddings exist.
    - "random_position": the policy's own feasible mask is sampled NORMALLY
      (so its chosen SIZE m is unchanged), but which optional positions are
      turned on is then redrawn uniformly at random (keeping all r mandatory
      positions committed) -- isolates "how many to commit" (learned) from
      "which ones" (replaced with uniform random).
    """
    if intervention not in EMBEDDING_INTERVENTIONS:
        raise ValueError(f"intervention={intervention!r} must be one of {EMBEDDING_INTERVENTIONS}")
    intervention_rng = torch.Generator(device="cpu")
    intervention_rng.manual_seed(seed + 5_000_000)  # disjoint from generator_seed, mask_seed(+3e6)

    def action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
        if intervention == "zero":
            token_embeds = torch.zeros_like(token_embeds)
        elif intervention == "permuted":
            perm = torch.randperm(n, generator=intervention_rng)
            token_embeds = token_embeds[perm]

        mask, logprob = policy.sample_adaptive_action(
            scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=eligible_positions,
        )

        if intervention == "random_position":
            m = int(mask.sum().item())
            m = max(m, r)  # the r mandatory positions are always committed regardless of m
            new_mask = torch.zeros(n, dtype=torch.bool)
            new_mask[:r] = True
            num_optional_on = m - r
            if num_optional_on > 0 and n > r:
                optional_idx = torch.arange(r, n)
                choice = optional_idx[torch.randperm(n - r, generator=intervention_rng)[:num_optional_on]]
                new_mask[choice] = True
            mask = new_mask
            logprob = torch.tensor(0.0)  # eval-only intervention -- not used for any gradient/GRPO update

        return mask, logprob

    return action_fn


def adaptive_trace_to_record(trace, seed: int, H: int, W: int, num_flow_steps: int) -> dict:
    """P14c: converts a `LocalAdaptiveEpisodeTrace` (from either a direct
    `run_local_adaptive_episode` call OR a `ParallelRolloutPool.run_group`
    dispatch -- both return the exact same trace type) into the sample-
    record schema used throughout this script's output. Factored out of
    `run_local_adaptive_record` so `train_grpo_setflow_budget.py`'s periodic
    validation sweeps can reuse it on POOLED traces without re-running the
    rollout through a CPU-resident model (the main training process's
    `model` is CPU-only metadata-only whenever `num_gpus>1` -- the actual
    GPU-resident generators live inside the pool's worker processes)."""
    subset_sizes = [len(r.committed_positions) for r in trace.rounds]
    mandatory_sizes = [r.r for r in trace.rounds]
    optional_sizes = [len(r.committed_positions) - r.r for r in trace.rounds]
    forced_stats = _aggregate_forced_final_stats(
        [(r.is_deterministic, len(r.committed_positions)) for r in trace.rounds]
    )
    budget_nfe = num_flow_steps * H
    return {
        "seed": seed, "raw_full_ids": trace.raw_full_ids, "decoded_text": trace.decoded_text,
        "nfe": trace.actual_nfe, "num_rounds": trace.actual_rounds, "method": "local_adaptive",
        "requested_budget_nfe": budget_nfe, "requested_H": trace.requested_H,
        "effective_H": trace.effective_H, "window": W,
        "budget_feasible": trace.actual_nfe <= budget_nfe,
        "early_finish": trace.actual_rounds < trace.effective_H,
        "num_deterministic_rounds": forced_stats["num_forced_rounds"],
        "forced_final_rate": forced_stats["forced_rate"],
        "forced_final_stats": forced_stats,
        "mean_subset_size": sum(subset_sizes) / max(len(subset_sizes), 1),
        "max_subset_size": max(subset_sizes) if subset_sizes else 0,
        "mean_mandatory_size": sum(mandatory_sizes) / max(len(mandatory_sizes), 1),
        "mean_optional_size": sum(optional_sizes) / max(len(optional_sizes), 1),
        "action_size_per_round": subset_sizes,
        "elapsed_sec": trace.elapsed_sec,
    }


def run_local_adaptive_record(
    model, tokenizer, seed: int, H: int, W: int, policy: BudgetMaskPolicy, policy_version: int = 0,
    intervention: str = "none", use_extended_scalars: bool = False, embedding_enabled: bool = True,
) -> dict:
    """P14c: builds one sample record for the `local_adaptive` method --
    shared verbatim between this eval script's CLI and
    `scripts/rl/train_grpo_setflow_budget.py`'s periodic validation sweeps,
    so both consumers describe one episode identically (same keys, same
    diagnostics convention) rather than maintaining two independent record
    schemas that could silently drift apart.

    `intervention` (P14d, default "none" -- behavior-preserving for every
    existing caller including the training script's validation sweeps): one
    of `EMBEDDING_INTERVENTIONS`, applied via `_make_intervention_action_fn`
    instead of the plain `_make_adaptive_action_fn`.

    `use_extended_scalars`/`embedding_enabled` (P14f, defaults `False`/`True`
    -- legacy behavior unchanged): forwarded to `run_local_adaptive_episode`;
    for a P14f-trained checkpoint, callers should read these from the
    checkpoint's own saved `feature_schema`/`embedding_enabled` fields
    rather than guessing, to guarantee eval always replays the SAME
    observation convention the policy was trained under."""
    if intervention == "none":
        action_fn = _make_adaptive_action_fn(policy)
    else:
        action_fn = _make_intervention_action_fn(policy, intervention, seed)
    trace = run_local_adaptive_episode(
        model, H=H, W=W, action_fn=action_fn,
        num_flow_steps=model.num_flow_steps, time_schedule="uniform_physical",
        device=next(model.parameters()).device.type,
        generator_seed=seed, mask_seed=seed + 3_000_000,
        decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
        use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
        policy_version=policy_version,
    )
    return adaptive_trace_to_record(trace, seed, H, W, model.num_flow_steps)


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
    parser.add_argument("--window", type=int, default=None, help="W, required for --method=local")
    parser.add_argument(
        "--embedding-intervention", default="none", choices=EMBEDDING_INTERVENTIONS,
        help="P14d: evaluation-only intervention on the learned policy's input, --method=local_adaptive only",
    )
    parser.add_argument("--base-seed", type=int, default=1234)
    parser.add_argument("--num-samples", type=int, default=150)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.method != "native" and args.budget_nfe is None and args.budget_rounds is None:
        parser.error("--budget-nfe or --budget-rounds is required unless --method=native")
    if args.budget_nfe is not None and args.budget_rounds is not None:
        parser.error("--budget-nfe and --budget-rounds are mutually exclusive")
    window_methods = ("local", "local_adaptive")
    if args.method in window_methods and args.window is None:
        parser.error(f"--window is required for --method={args.method}")
    if args.method not in window_methods and args.window is not None:
        parser.error(f"--window is only valid for --method in {window_methods}")
    if args.method in window_methods and args.budget_rounds is None:
        parser.error(f"--budget-rounds (H) is required for --method={args.method} (not --budget-nfe)")
    if args.method == "local_adaptive" and args.policy_checkpoint is None:
        parser.error("--policy-checkpoint is required for --method=local_adaptive")
    if args.embedding_intervention != "none" and args.method != "local_adaptive":
        parser.error("--embedding-intervention is only valid for --method=local_adaptive")

    loaded = load_frozen_setflow_generator(
        checkpoint_path=args.checkpoint_path, config_path=args.config_path,
        expected_batch=args.expected_batch, device=args.device,
    )
    model, tokenizer = loaded.model, loaded.tokenizer

    budget_B = args.budget_nfe
    if args.budget_rounds is not None:
        budget_B = model.num_flow_steps * args.budget_rounds

    policy = None
    if args.method in ("learned", "local_adaptive"):
        payload = torch.load(args.policy_checkpoint, map_location=args.device, weights_only=False)
        # P14a: validate generator identity before trusting this policy
        # checkpoint at all -- a policy trained against a DIFFERENT
        # generator checkpoint is not meaningfully evaluable against this
        # one (its learned mask behavior was calibrated to different
        # weights entirely).
        trained_sha256 = payload.get("generator_checkpoint_sha256")
        if trained_sha256 is not None and trained_sha256 != loaded.checkpoint_sha256:
            raise ValueError(
                f"--policy-checkpoint={args.policy_checkpoint!r} was trained "
                f"against generator sha256={trained_sha256!r}, but this run "
                f"loaded sha256={loaded.checkpoint_sha256!r} -- refusing to "
                f"evaluate a learned policy against a mismatched generator."
            )
        token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
        policy_cfg = payload.get("resolved_config", {}).get("policy", {})
        # P14f: `num_scalar_features` MUST come from the checkpoint's own
        # `feature_schema` (defaulting to the legacy 12 only when that key
        # is absent, e.g. a pre-P14f checkpoint) -- this was previously
        # missing entirely here, silently relying on BudgetMaskPolicy's
        # own default of 12. That happened to be harmless for every
        # pre-P14f (12-feature) checkpoint, but would make `load_state_dict`
        # fail loudly (shape mismatch) on any 15-feature P14f checkpoint.
        feature_schema = payload.get("feature_schema", {})
        num_scalar_features = feature_schema.get("num_scalar_features", 12)
        # P14g: `architecture` and the transformer-only kwargs come from the
        # checkpoint's own `feature_schema` first (set by
        # `_save_adaptive_checkpoint_two_pass`), falling back to
        # `resolved_config.policy` for older checkpoints that predate
        # `feature_schema` carrying this field, and finally to "mlp" --
        # every pre-P14g checkpoint loads exactly as before.
        architecture = feature_schema.get("architecture", policy_cfg.get("architecture", "mlp"))
        # P14i: position-bias checkpoints set use_budget_prior=False and
        # position_bias_enabled=True (mutually exclusive with the old budget
        # prior by BudgetMaskPolicy's own constructor assertion) -- read both
        # from feature_schema first, same two-level priority already used for
        # every other P14g/P14i field here.
        use_budget_prior = bool(feature_schema.get("use_budget_prior", policy_cfg.get("use_budget_prior", True)))
        position_bias_enabled = bool(feature_schema.get("position_bias_enabled", policy_cfg.get("position_bias_enabled", False)))
        position_bias_init_alpha = float(feature_schema.get("position_bias_init_alpha", policy_cfg.get("position_bias_init_alpha", 0.0)))
        # Policy stays on CPU -- rollout observations are CPU tensors by
        # design (see `train_grpo_setflow_budget.py`'s identical choice).
        policy = BudgetMaskPolicy(
            token_embed_dim=token_embed_dim,
            num_scalar_features=num_scalar_features,
            hidden_dim=feature_schema.get("hidden_dim", policy_cfg.get("hidden_dim", 128)),
            dropout=0.0,
            use_budget_prior=use_budget_prior,
            residual_blocks=int(policy_cfg.get("residual_blocks", 0)),
            architecture=architecture,
            transformer_blocks=int(feature_schema.get("transformer_blocks", policy_cfg.get("transformer_blocks", 2))),
            transformer_heads=int(feature_schema.get("transformer_heads", policy_cfg.get("transformer_heads", 4))),
            transformer_ffn_dim=int(feature_schema.get("transformer_ffn_dim", policy_cfg.get("transformer_ffn_dim", 512))),
            position_bias_enabled=position_bias_enabled,
            position_bias_init_alpha=position_bias_init_alpha,
        )
        policy.load_state_dict(payload["policy_state_dict"])
        policy.eval()
        # P14f: a trained checkpoint's own embedding_enabled/use_extended_scalars
        # flags are the source of truth for eval replay -- never re-derived
        # from CLI args, so eval always matches what the policy was trained
        # under exactly.
        checkpoint_use_extended_scalars = num_scalar_features > 12
        checkpoint_embedding_enabled = bool(feature_schema.get("embedding_enabled", True))

    special_ids = resolve_special_ids(tokenizer)
    records = []
    for i in range(args.num_samples):
        seed = args.base_seed + i
        if args.method == "native":
            record = _run_native(model, tokenizer, seed, budget_B)
        elif args.method == "local":
            record = _run_local(model, tokenizer, seed, H=args.budget_rounds, W=args.window)
        elif args.method == "local_adaptive":
            record = run_local_adaptive_record(
                model, tokenizer, seed, H=args.budget_rounds, W=args.window, policy=policy,
                intervention=args.embedding_intervention,
                use_extended_scalars=checkpoint_use_extended_scalars,
                embedding_enabled=checkpoint_embedding_enabled,
            )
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
        "embedding_intervention": args.embedding_intervention,
    }
    output = {"samples": samples, "records": records, "metadata": metadata}
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"Wrote {len(records)} samples to {out_path}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
