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
