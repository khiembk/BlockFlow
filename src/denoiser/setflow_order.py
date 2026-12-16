"""Pure order/mask/planner helpers for SetFlow (BlockFlow P9 Secs 4.1.1, 4.2,
6.1, 6.3), factored out of `src.denoiser.setflow.SetFlow` so they are
deterministic-unit-testable without a full model/backbone. Reuses
`StaggeredNoise.compute_first_hitting_times` for the order distribution --
no second, unrelated ordering scheme is introduced here.
"""
from typing import Optional

import torch

from src.noise_schedule.noise_schedules import StaggeredNoise


def make_setflow_order_schedule(
    length: int, desired_window: int = 4, max_window: int = 8, eps: float = 1e-3
) -> StaggeredNoise:
    """Section 4.1: `ordering_horizon=length` (the WHOLE canvas, including
    position 0/BOS), `desired_block_size=desired_window`,
    `max_block_size=max_window`. `block_size=length` so the schedule treats
    the entire canvas as one block (never overloading `block_size` with the
    acceptance-window meaning -- that is handled separately by the planner,
    not by this schedule object)."""
    return StaggeredNoise(
        eps=eps, length=length, block_size=length,
        desired_block_size=desired_window, max_block_size=max_window,
    )


def sample_singleton_order(
    batch_size: int,
    length: int,
    schedule: StaggeredNoise,
    device: torch.device,
) -> tuple[torch.LongTensor, torch.Tensor]:
    """Section 4.1.1: draws reversed-time first-hitting times T over the full
    [B, L] canvas (position 0 included), forces position 0 (BOS/context) to
    sort first by setting its score to +inf, and returns the resulting
    permutation `perm` (perm[:, 0] == 0 always) plus the raw `T` (so callers
    needing forward reveal time `r = 1 - T` for planning, Sec 6.1, don't need
    to resample).
    """
    T = schedule.compute_first_hitting_times(
        batch_size=batch_size, length=length, device=device, dtype=torch.float64
    )
    scores = T.clone()
    scores[:, 0] = float("inf")
    perm = scores.argsort(dim=-1, descending=True, stable=True)
    assert (perm[:, 0] == 0).all(), "position 0 (context) must always sort first"
    return perm, T


def build_dual_copy_keep_mask(length: int, device: Optional[torch.device] = None) -> torch.BoolTensor:
    """Section 4.2/4.3: the exact (2L-1)x(2L-1) rank-coordinate keep matrix
    (True = attend). Purely a function of `length` -- identical for every
    example and every sampled permutation (semantic position only enters via
    `position_ids`/RoPE, never via this mask), so it is cheap to build once
    per (length, device) and reuse across the whole run.

    Layout: ranks [0, L) are the clean copy (rank 0 = BOS/context, ranks
    [1, L) = clean targets in reveal order); ranks [L, 2L-1) are the M=L-1
    noisy queries, rank L+j corresponding to noisy query index j (the token
    revealed at clean rank j+1).
    """
    M = length - 1
    c = torch.arange(length, device=device)
    j = torch.arange(M, device=device)
    clean_to_clean = c[:, None] >= c[None, :]  # [L, L]: causal within clean copy
    clean_to_noisy = torch.zeros(length, M, dtype=torch.bool, device=device)
    noisy_to_clean = c[None, :] <= j[:, None]  # [M, L]: query j sees clean ranks 0..j
    noisy_to_noisy = j[:, None] == j[None, :]  # [M, M]: query j sees only itself
    top = torch.cat([clean_to_clean, clean_to_noisy], dim=1)
    bottom = torch.cat([noisy_to_clean, noisy_to_noisy], dim=1)
    return torch.cat([top, bottom], dim=0)


def build_generation_keep_mask(
    num_clean: int, num_candidates: int, device: Optional[torch.device] = None
) -> torch.BoolTensor:
    """Section 6.3: keep matrix for one `solve_candidates` call -- `num_clean`
    already-accepted clean tokens (causal among themselves) followed by
    `num_candidates` candidate queries, each seeing all clean context plus
    only itself (never a sibling candidate)."""
    C, K = num_clean, num_candidates
    clean_to_clean = torch.ones(C, C, dtype=torch.bool, device=device).tril()
    clean_to_cand = torch.zeros(C, K, dtype=torch.bool, device=device)
    cand_to_clean = torch.ones(K, C, dtype=torch.bool, device=device)
    cand_to_cand = torch.eye(K, dtype=torch.bool, device=device)
    top = torch.cat([clean_to_clean, clean_to_cand], dim=1)
    bottom = torch.cat([cand_to_clean, cand_to_cand], dim=1)
    return torch.cat([top, bottom], dim=0)


def assign_reveal_bins(T: torch.Tensor, num_bins: int) -> torch.LongTensor:
    """Section 6.1: forward reveal time `r = 1 - T`, binned into
    `floor(num_bins * r)` clipped to `[0, num_bins - 1]`."""
    r = 1.0 - T
    return (num_bins * r).floor().long().clamp(0, num_bins - 1)


def plan_ranked_first_hitting_grid(
    ranked_positions: list[int],
    bin_id: torch.LongTensor,
    max_window: int,
) -> list[list[int]]:
    """Section 6.1/6.2: groups `ranked_positions` (already sorted by
    descending T / ascending reveal order, context excluded) into candidate
    commit groups -- a bin's positions are chunked into pieces of at most
    `max_window`, and within a chunk only the CONTIGUOUS leading run sharing
    the first element's bin is accepted as one group (`n_accept` in Sec 6.2's
    pseudocode); a group of size 1 at a bin boundary is still a valid group.
    Pure index-level planning -- no model calls here.
    """
    groups: list[list[int]] = []
    k = 0
    n = len(ranked_positions)
    while k < n:
        candidate = ranked_positions[k : k + max_window]
        n_accept = 1
        while (
            n_accept < len(candidate)
            and bin_id[candidate[n_accept]] == bin_id[candidate[0]]
        ):
            n_accept += 1
        groups.append(candidate[:n_accept])
        k += n_accept
    return groups
