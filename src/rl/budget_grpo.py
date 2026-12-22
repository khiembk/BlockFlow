"""P14 Stage 2: budget-conditioned GRPO update (spec section 5).

Reuses `src.rl.grpo.group_advantages` verbatim (confirmed reusable: pure
group-normalized-advantage math, no dependency on `RolloutTrace`/
`RevelationPolicy`). Does NOT reuse `src.rl.grpo.grpo_update` -- that
function is hardwired to the WMT14 `RolloutTrace.steps[i].action["log_prob"]`
/`step.position_features` structure; `EpisodeTrace.rounds` (this module's
trace shape, from `src.rl.setflow_rollout`) is a different, budget-specific
layout, so the per-round replay/clipping LOOP below is a fresh
implementation mirroring `grpo_update`'s overall pattern (collect -> replay
under current params with grad -> clipped-ratio surrogate -> backward ->
clip-grad-norm -> step), not a copy of its body.

No cost penalty anywhere in this module -- the only term in the surrogate is
the clipped group-normalized-advantage-weighted ratio.
"""
from dataclasses import dataclass
from typing import Any, Dict, List

import torch

from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.grpo import group_advantages
from src.rl.setflow_rollout import EpisodeTrace


@dataclass
class BudgetGroupSample:
    episode: EpisodeTrace
    reward: float


def budget_grpo_update(
    policy: BudgetMaskPolicy,
    optimizer: torch.optim.Optimizer,
    groups: List[List[BudgetGroupSample]],
    clip_eps: float = 0.2,
    max_grad_norm: float = 1.0,
    eps_a: float = 1e-4,
    epochs: int = 1,
) -> Dict[str, Any]:
    """One or more optimizer updates (`epochs`, default 1) over ONE freshly-
    collected set of GRPO groups (each group = `group_size` episodes
    sharing the same assigned budget `H`, but NOT necessarily the same
    actual realized NFE). Spec's clipped surrogate, applied fresh each
    epoch:

        -1/(G*M) * sum_j sum_g sum_{k in I_{j,g}} min(rho*A, clip(rho)*A)

    `G` = group size, `M` = number of groups in this update; the denominator
    is FIXED at `G*M` regardless of how many (trajectory, round) terms
    actually survive filtering -- trajectories with zero advantage or no
    stochastic decisions contribute exactly zero to the numerator, and the
    denominator is deliberately NOT renormalized to the surviving count
    (spec: "do not change denominator to the number of contributing
    trajectories").

    P14a multi-epoch semantics (`epochs > 1`, default stays 1): groups are
    collected and `group_advantages`/the stochastic-round filter are computed
    EXACTLY ONCE, up front, and never change across epochs. `old_logprob` on
    every `RoundRecord` is the ORIGINAL rollout-time behavior-policy logprob
    (frozen for the entire call, every epoch) -- each epoch recomputes only
    `new_logprob` under the CURRENT (post-previous-epoch-step) policy
    parameters and re-derives `ratio = exp(new_logprob - old_logprob)`
    against that same frozen `old_logprob`, then takes one optimizer step.
    With the default `epochs=1`, `old_logprob` IS the on-policy behavior
    logprob with no prior step in between, so `ratio == 1` identically on
    the only pass -- clipping is provably INACTIVE for the default
    configuration, not merely unobserved in practice. Clipping can only
    engage starting from the second epoch of a multi-epoch call, once the
    first epoch's step has actually moved the parameters away from the
    frozen behavior policy. Returns `epochs` (a list of one dict per epoch
    actually run, each with its own `loss`/`grad_norm`/`clip_fraction`/
    `mean_ratio`/`max_abs_logp_delta`) in addition to top-level keys mirrored
    from the LAST epoch run, for backward compatibility with callers reading
    `result["loss"]` etc. directly.

    Forced rounds (`round.is_forced`) are excluded from the surrogate
    entirely in every epoch (`old_logprob` is a fixed 0.0 for them by
    construction, so `ratio == 1` always and skipping them is exactly the
    clipped term's own `min(A, A) == A` contribution scaled by the same
    fixed denominator -- i.e. forced rounds literally do not appear in
    `I_{j,g}`, not merely "zeroed out").

    Skips every epoch's optimizer step entirely (returns `skipped=True`) if
    every group has zero advantage for every member, or if no group
    contains any stochastic (non-forced) round.
    """
    if not groups:
        return {"skipped": True, "reason": "no groups", "num_groups": 0, "group_size": 0, "epochs": []}

    group_size = len(groups[0])
    num_groups = len(groups)
    denom = max(group_size * num_groups, 1)

    # Computed ONCE, frozen across every epoch: which (trajectory, round)
    # pairs are in I_{j,g} at all (nonzero advantage AND not forced).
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
        if not round_rec.is_forced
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
            new_logprob = policy.log_prob(
                round_rec.scalars, round_rec.token_embeds, round_rec.mask,
                round_rec.b_before, round_rec.H,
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
