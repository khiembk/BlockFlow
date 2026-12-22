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
) -> Dict[str, Any]:
    """One optimizer update over one or more GRPO groups (each group =
    `group_size` episodes sharing the same assigned budget `H`, but NOT
    necessarily the same actual realized NFE). Spec's clipped surrogate:

        -1/(G*M) * sum_j sum_g sum_{k in I_{j,g}} min(rho*A, clip(rho)*A)

    `G` = group size, `M` = number of groups in this update; the denominator
    is FIXED at `G*M` regardless of how many (trajectory, round) terms
    actually survive filtering -- trajectories with zero advantage or no
    stochastic decisions contribute exactly zero to the numerator, and the
    denominator is deliberately NOT renormalized to the surviving count
    (spec: "do not change denominator to the number of contributing
    trajectories").

    Forced rounds (`round.is_forced`) are excluded from the surrogate
    entirely (`old_logprob` is a fixed 0.0 for them by construction, so
    `ratio == 1` always and skipping them is exactly the clipped term's own
    `min(A, A) == A` contribution scaled by the same fixed denominator --
    i.e. forced rounds literally do not appear in `I_{j,g}`, not merely
    "zeroed out").

    Skips the optimizer step entirely (returns `skipped=True`) if every
    group has zero advantage for every member, or if no group contains any
    stochastic (non-forced) round.
    """
    if not groups:
        return {"skipped": True, "reason": "no groups", "num_groups": 0, "group_size": 0}

    group_size = len(groups[0])
    num_groups = len(groups)
    denom = max(group_size * num_groups, 1)

    total = torch.zeros(())
    num_stochastic_terms = 0
    num_nonzero_advantage_trajectories = 0
    max_abs_logp_delta = 0.0
    ratios: List[float] = []

    for group in groups:
        rewards = [s.reward for s in group]
        advantages = group_advantages(rewards, eps=eps_a)
        for sample, advantage in zip(group, advantages):
            if advantage == 0.0:
                continue
            num_nonzero_advantage_trajectories += 1
            adv_t = torch.tensor(float(advantage), dtype=torch.float32)
            for round_rec in sample.episode.rounds:
                if round_rec.is_forced:
                    continue
                new_logprob = policy.log_prob(
                    round_rec.scalars, round_rec.token_embeds, round_rec.mask,
                    round_rec.b_before, round_rec.H,
                )
                old_logprob = round_rec.old_logprob.to(new_logprob.dtype)
                delta = (new_logprob - old_logprob).detach()
                max_abs_logp_delta = max(max_abs_logp_delta, float(delta.abs()))
                ratio = torch.exp(new_logprob - old_logprob)
                ratios.append(float(ratio.detach()))
                unclipped = ratio * adv_t
                clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                term = torch.minimum(unclipped, clipped)
                total = total + term
                num_stochastic_terms += 1

    diagnostics: Dict[str, Any] = {
        "num_groups": num_groups,
        "group_size": group_size,
        "num_stochastic_terms": num_stochastic_terms,
        "num_nonzero_advantage_trajectories": num_nonzero_advantage_trajectories,
        "max_abs_logp_delta": max_abs_logp_delta,
    }

    if num_stochastic_terms == 0:
        return {"skipped": True, "reason": "no stochastic decisions with nonzero advantage", **diagnostics}

    loss = -(total / denom)
    if not torch.isfinite(loss):
        return {"skipped": True, "reason": "non-finite loss", "loss": float("nan"), **diagnostics}

    optimizer.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
    if not torch.isfinite(grad_norm):
        optimizer.zero_grad()
        return {"skipped": True, "reason": "non-finite grad norm", **diagnostics}
    optimizer.step()

    clip_fraction = sum(1 for r in ratios if r < 1 - clip_eps or r > 1 + clip_eps) / max(len(ratios), 1)

    return {
        "skipped": False,
        "loss": float(loss.detach()),
        "grad_norm": float(grad_norm),
        "clip_fraction": clip_fraction,
        "mean_ratio": sum(ratios) / max(len(ratios), 1),
        **diagnostics,
    }
