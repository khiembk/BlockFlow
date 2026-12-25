"""P14c: budget-conditioned GRPO update for the `local_adaptive` rollout
(spec sections 2-3). Mirrors `src.rl.budget_grpo.budget_grpo_update`'s exact
math and multi-epoch semantics (same clipped surrogate, same `G*M`-fixed
denominator, same frozen-`old_logprob`-across-epochs contract -- see that
module's docstring for the full derivation) over `LocalAdaptiveEpisodeTrace`
instead of `EpisodeTrace`: the only real differences are (1) which rounds
count as "stochastic" (`not round_rec.is_deterministic` instead of `not
round_rec.is_forced`) and (2) the replay call, which must pass the extra
`A`/`r`/`n` arguments `policy.adaptive_log_prob` needs to reconstruct the
exact same mandatory-prefix-forced distribution the rollout sampled from.

Kept as a SEPARATE function (not a generalization of `budget_grpo_update`)
for the same reason P14a kept `run_local_window_episode` separate from
`run_budget_episode`: this is new, less-exercised code, and the two round-
record shapes are genuinely different data structures -- threading both
through one generic function would trade a small amount of duplication for
a real risk of subtly perturbing the already-validated P14/P14a path.
"""
import copy
import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List

import torch

from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.grpo import group_advantages
from src.rl.setflow_rollout import LocalAdaptiveEpisodeTrace


@dataclass
class AdaptiveGroupSample:
    episode: LocalAdaptiveEpisodeTrace
    reward: float


def adaptive_grpo_update(
    policy: BudgetMaskPolicy,
    optimizer: torch.optim.Optimizer,
    groups: List[List[AdaptiveGroupSample]],
    clip_eps: float = 0.2,
    max_grad_norm: float = 1.0,
    eps_a: float = 1e-4,
    epochs: int = 1,
) -> Dict[str, Any]:
    """One or more optimizer updates (`epochs`, default 1) over ONE freshly-
    collected set of GRPO groups (each group = `group_size` episodes sharing
    the same assigned budget `H`, but NOT necessarily the same realized
    actual-rounds/NFE, since the policy may finish early). See
    `budget_grpo_update` for the full derivation of the clipped surrogate
    and its fixed `G*M` denominator -- unchanged here.

    Deterministic rounds (`round_rec.is_deterministic`, i.e. `r >= n` or
    `n <= 1` -- no policy call was ever made) are excluded from the
    surrogate entirely in every epoch, exactly as `is_forced` rounds are
    excluded in `budget_grpo_update`: `old_logprob` is a fixed `0.0` for
    them by construction, so they would contribute `ratio == 1` always and
    skipping them is exactly equivalent to including them with their
    (fixed) contribution, scaled by the same fixed denominator.

    Skips every epoch's optimizer step entirely (returns `skipped=True`) if
    every group has zero advantage for every member, or if no group
    contains any stochastic (non-deterministic) round.
    """
    if not groups:
        return {"skipped": True, "reason": "no groups", "num_groups": 0, "group_size": 0, "epochs": []}

    group_size = len(groups[0])
    num_groups = len(groups)
    denom = max(group_size * num_groups, 1)

    weighted_samples = []
    for group in groups:
        rewards = [s.reward for s in group]
        advantages = group_advantages(rewards, eps=eps_a)
        for sample, advantage in zip(group, advantages):
            if advantage == 0.0:
                continue
            weighted_samples.append((sample, torch.tensor(float(advantage), dtype=torch.float32)))

    num_nonzero_advantage_trajectories = len(weighted_samples)
    stochastic_rounds = [
        (adv_t, round_rec)
        for sample, adv_t in weighted_samples
        for round_rec in sample.episode.rounds
        if not round_rec.is_deterministic
    ]
    num_stochastic_terms = len(stochastic_rounds)

    base_diagnostics: Dict[str, Any] = {
        "num_groups": num_groups,
        "group_size": group_size,
        "num_stochastic_terms": num_stochastic_terms,
        "num_nonzero_advantage_trajectories": num_nonzero_advantage_trajectories,
    }

    if num_stochastic_terms == 0:
        return {
            "skipped": True, "reason": "no stochastic decisions with nonzero advantage",
            "epochs": [], "max_abs_logp_delta": 0.0, **base_diagnostics,
        }

    epoch_results: List[Dict[str, Any]] = []
    for epoch_idx in range(max(int(epochs), 1)):
        total = torch.zeros(())
        ratios: List[float] = []
        max_abs_logp_delta = 0.0
        for adv_t, round_rec in stochastic_rounds:
            new_logprob = policy.adaptive_log_prob(
                round_rec.scalars, round_rec.token_embeds, round_rec.mask,
                round_rec.b_before, round_rec.H, round_rec.A_before, round_rec.r, round_rec.n,
            )
            old_logprob = round_rec.old_logprob.to(new_logprob.dtype)  # frozen, same every epoch
            delta = (new_logprob - old_logprob).detach()
            max_abs_logp_delta = max(max_abs_logp_delta, float(delta.abs()))
            ratio = torch.exp(new_logprob - old_logprob)
            ratios.append(float(ratio.detach()))
            unclipped = ratio * adv_t
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            term = torch.minimum(unclipped, clipped)
            total = total + term

        loss = -(total / denom)
        if not torch.isfinite(loss):
            epoch_results.append({"skipped": True, "reason": "non-finite loss", "epoch": epoch_idx, **base_diagnostics})
            break

        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad()
            epoch_results.append({"skipped": True, "reason": "non-finite grad norm", "epoch": epoch_idx, **base_diagnostics})
            break
        optimizer.step()

        clip_fraction = sum(1 for r in ratios if r < 1 - clip_eps or r > 1 + clip_eps) / max(len(ratios), 1)
        epoch_results.append({
            "skipped": False,
            "epoch": epoch_idx,
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
            "clip_fraction": clip_fraction,
            "mean_ratio": sum(ratios) / max(len(ratios), 1),
            "max_abs_logp_delta": max_abs_logp_delta,
            **base_diagnostics,
        })

    last = epoch_results[-1]
    return {**last, "epochs": epoch_results}


def _replay_logprobs(policy: BudgetMaskPolicy, stochastic_rounds: list, requires_grad: bool) -> list:
    """Recomputes `policy.adaptive_log_prob` for every `(adv_t, round_rec)`
    pair under the policy's CURRENT parameters, threading each round's own
    `eligible_positions` through (required for the transformer architecture,
    ignored by the MLP). `requires_grad=False` is used for pure
    (no-grad) post-step diagnostics; `requires_grad=True` for the real
    training-pass forward that feeds the clipped surrogate."""
    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    out = []
    with ctx:
        for _adv_t, round_rec in stochastic_rounds:
            lp = policy.adaptive_log_prob(
                round_rec.scalars, round_rec.token_embeds, round_rec.mask,
                round_rec.b_before, round_rec.H, round_rec.A_before, round_rec.r, round_rec.n,
                eligible_positions=round_rec.eligible_positions,
            )
            out.append(lp)
    return out


def adaptive_grpo_two_pass_update(
    policy: BudgetMaskPolicy,
    optimizer: torch.optim.Optimizer,
    groups: List[List[AdaptiveGroupSample]],
    clip_eps: float = 0.2,
    max_grad_norm: float = 1.0,
    eps_a: float = 1e-4,
    epochs: int = 2,
) -> Dict[str, Any]:
    """P14g: atomic N-pass (default 2) clipped-PPO update over ONE freshly
    collected group (spec section 3). Unlike `adaptive_grpo_update`, this
    function GUARANTEES atomicity at the group level: either every one of
    `epochs` passes succeeds (each producing one real `optimizer.step()`,
    counted in the returned `num_successful_steps`), or NONE of them do --
    the policy and optimizer are rolled back to their exact pre-call state
    and `skipped=True` is returned. Callers never reconstruct "how many of
    the requested passes actually landed"; after this call the state is
    either "all passes applied" or "nothing changed."

    Reuses the validated single-pass math from `adaptive_grpo_update` (same
    clipped surrogate, same fixed `G*M` denominator, same frozen-
    old_logprob-across-epochs contract, same deterministic-round exclusion).
    Advantages are computed ONCE and frozen; the SAME stochastic-round list
    (observations, sampled masks, feasibility metadata, behavior
    log-probabilities) is reused across every pass -- no new rollout
    happens between passes, only re-scoring of the stored batch under the
    policy's pass-to-pass evolving parameters ("the existing epoch loop
    already supports reuse... do not nest another replay loop" -- the
    per-epoch post-step diagnostic replay below is a no-grad inspection,
    not an additional optimization/clipping pass).

    Extra diagnostics vs. `adaptive_grpo_update` (spec section 4): ratio
    mean/min/max, fraction of terms outside `[1-clip_eps, 1+clip_eps]`,
    fraction where clipping actually changes which branch
    `min(unclipped, clipped)` selects (an out-of-range ratio does not
    always flip the winning branch for a negative advantage), and a
    POST-step no-grad replay of the same stochastic rounds producing a
    sampled-KL proxy `mean(expm1(d) - d)` (`d = logp_after - logp_behavior`),
    its 95th-percentile absolute value, and the post-step out-of-range
    fraction -- explicitly a SAMPLED diagnostic, not an exact KL guarantee.
    Pass 1's PRE-step ratio stats double as the "first-pass replay matches
    behavior" check: at the start of pass 1 the policy has not moved, so
    every ratio should be extremely close to 1; this is logged (WARN if it
    drifts beyond a generous tolerance) rather than hard-asserted, since
    tiny float32 CPU/GPU numerical drift between rollout and replay is
    expected, not a bug.
    """
    if not groups:
        return {
            "skipped": True, "reason": "no groups", "num_groups": 0, "group_size": 0,
            "epochs": [], "num_successful_steps": 0,
        }

    group_size = len(groups[0])
    num_groups = len(groups)
    denom = max(group_size * num_groups, 1)

    weighted_samples = []
    for group in groups:
        rewards = [s.reward for s in group]
        advantages = group_advantages(rewards, eps=eps_a)
        for sample, advantage in zip(group, advantages):
            if advantage == 0.0:
                continue
            weighted_samples.append((sample, torch.tensor(float(advantage), dtype=torch.float32)))

    num_nonzero_advantage_trajectories = len(weighted_samples)
    stochastic_rounds = [
        (adv_t, round_rec)
        for sample, adv_t in weighted_samples
        for round_rec in sample.episode.rounds
        if not round_rec.is_deterministic
    ]
    num_stochastic_terms = len(stochastic_rounds)

    base_diagnostics: Dict[str, Any] = {
        "num_groups": num_groups,
        "group_size": group_size,
        "num_stochastic_terms": num_stochastic_terms,
        "num_nonzero_advantage_trajectories": num_nonzero_advantage_trajectories,
    }

    if num_stochastic_terms == 0:
        return {
            "skipped": True, "reason": "no stochastic decisions with nonzero advantage",
            "epochs": [], "num_successful_steps": 0, **base_diagnostics,
        }

    # Atomicity: snapshot BEFORE touching anything. `copy.deepcopy` (not a
    # bare `state_dict()`) is required -- `state_dict()` aliases the live
    # parameter/optimizer-state tensors, which AdamW updates in place, so an
    # un-cloned "snapshot" would silently mutate alongside the real
    # parameters and be useless for rollback.
    policy_snapshot = copy.deepcopy(policy.state_dict())
    optimizer_snapshot = copy.deepcopy(optimizer.state_dict())

    old_logprobs = [round_rec.old_logprob.to(torch.float32) for _adv_t, round_rec in stochastic_rounds]
    epoch_results: List[Dict[str, Any]] = []

    for epoch_idx in range(max(int(epochs), 1)):
        new_logprobs = _replay_logprobs(policy, stochastic_rounds, requires_grad=True)

        total = torch.zeros(())
        ratios: List[float] = []
        clip_active_flags: List[bool] = []
        max_abs_logp_delta = 0.0
        for (adv_t, _round_rec), new_logprob, old_logprob in zip(stochastic_rounds, new_logprobs, old_logprobs):
            old_logprob = old_logprob.to(new_logprob.dtype)
            delta = (new_logprob - old_logprob).detach()
            max_abs_logp_delta = max(max_abs_logp_delta, float(delta.abs()))
            ratio = torch.exp(new_logprob - old_logprob)
            ratios.append(float(ratio.detach()))
            unclipped = ratio * adv_t
            clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            term = torch.minimum(unclipped, clipped)
            clip_active_flags.append(bool(float(clipped.detach()) < float(unclipped.detach())))
            total = total + term

        loss = -(total / denom)
        if not torch.isfinite(loss):
            policy.load_state_dict(policy_snapshot)
            optimizer.load_state_dict(optimizer_snapshot)
            epoch_results.append({"skipped": True, "reason": "non-finite loss", "epoch": epoch_idx, **base_diagnostics})
            return {
                "skipped": True, "reason": "non-finite loss", "epoch_failed_at": epoch_idx,
                "epochs": epoch_results, "num_successful_steps": 0, **base_diagnostics,
            }

        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)  # returns the PRE-clip norm
        if not torch.isfinite(grad_norm):
            policy.load_state_dict(policy_snapshot)
            optimizer.load_state_dict(optimizer_snapshot)
            epoch_results.append({"skipped": True, "reason": "non-finite grad norm", "epoch": epoch_idx, **base_diagnostics})
            return {
                "skipped": True, "reason": "non-finite grad norm", "epoch_failed_at": epoch_idx,
                "epochs": epoch_results, "num_successful_steps": 0, **base_diagnostics,
            }
        optimizer.step()

        n_terms = max(len(ratios), 1)
        out_of_range = [r for r in ratios if r < 1 - clip_eps or r > 1 + clip_eps]
        sorted_abs_ratio_log = sorted(abs(math.log(max(r, 1e-12))) for r in ratios)

        # Post-step diagnostics: no-grad replay of the SAME stochastic
        # rounds under the policy AS IT NOW STANDS (after this epoch's
        # step). `d = logp_after - logp_behavior` always measured against
        # the ORIGINAL frozen behavior policy (not this epoch's pre-step
        # logprob), matching the surrogate's own denominator.
        post_logprobs = _replay_logprobs(policy, stochastic_rounds, requires_grad=False)
        post_deltas = [
            float((post_lp - old_lp.to(post_lp.dtype)).detach())
            for post_lp, old_lp in zip(post_logprobs, old_logprobs)
        ]
        sampled_kl = sum(math.expm1(d) - d for d in post_deltas) / max(len(post_deltas), 1)
        sorted_abs_d = sorted(abs(d) for d in post_deltas)
        p95_abs_d = sorted_abs_d[int(0.95 * (len(sorted_abs_d) - 1))] if sorted_abs_d else 0.0
        post_out_of_range = sum(1 for d in post_deltas if math.exp(d) < 1 - clip_eps or math.exp(d) > 1 + clip_eps)
        post_out_of_range_frac = post_out_of_range / max(len(post_deltas), 1)

        if epoch_idx == 0 and max_abs_logp_delta > 1e-2:
            logging.getLogger(__name__).warning(
                "adaptive_grpo_two_pass_update: pass-1 pre-step max|logp_new - "
                "logp_behavior|=%.6f exceeds the expected near-zero tolerance "
                "(policy has not moved yet) -- check for a replay/rollout "
                "observation mismatch.", max_abs_logp_delta,
            )

        epoch_results.append({
            "skipped": False,
            "epoch": epoch_idx,
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
            "clip_fraction": len(out_of_range) / n_terms,
            "clip_active_fraction": sum(clip_active_flags) / n_terms,
            "mean_ratio": sum(ratios) / n_terms,
            "min_ratio": min(ratios),
            "max_ratio": max(ratios),
            "out_of_range_fraction": len(out_of_range) / n_terms,
            "max_abs_logp_delta": max_abs_logp_delta,
            "p95_abs_log_ratio_pre_step": sorted_abs_ratio_log[int(0.95 * (n_terms - 1))] if n_terms else 0.0,
            "post_step_sampled_kl": sampled_kl,
            "post_step_p95_abs_log_ratio": p95_abs_d,
            "post_step_out_of_range_fraction": post_out_of_range_frac,
            **base_diagnostics,
        })

    return {
        "skipped": False,
        "num_successful_steps": len(epoch_results),
        "epochs": epoch_results,
        **epoch_results[-1],
    }
