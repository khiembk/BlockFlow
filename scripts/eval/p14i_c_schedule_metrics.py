"""P14i Phase C: shared frontier-hit/offset metric definitions, used by both
`p14i_native_schedule_reference.py` and `p14i_schedule_simulator.py`.

Before each round, `U` is the unresolved-position set, `f = min(U)` is the
frontier, and `S` is this round's committed-position set. A frontier hit
occurs exactly when `f` belongs to `S`. For sorted adaptive candidates `E`
with `E[0] == f` (guaranteed by `mandatory_prefix`'s own invariant), this is
exactly `bool(mask[0])`. For native `ranked_first_hitting_grid` groups
(which have no `E`/mask structure -- just a list of positions in the
planner's own emitted order), the same membership test applies directly:
`f in group`.

The OLD metric (`all(mask)`, i.e. "every position in the eligible window
was committed this round") measures something different -- full-window
commitment, not frontier commitment -- and is preserved here under its own
name, `full_window_commit_hit`, rather than silently dropped.
"""
from typing import Iterable, List


def frontier_hit(f: int, committed_positions: Iterable[int]) -> bool:
    """`committed_positions` may be any iterable of the round's committed
    absolute positions (an adaptive mask-derived list, or a native group) --
    order does not matter for this test."""
    return f in committed_positions


def offsets_from_frontier(f: int, committed_positions_in_order: List[int]) -> List[int]:
    """Offsets are reported in the SAME order the positions are given --
    for adaptive candidates this is ascending `E` order; for a native group
    this is the planner's own emitted order (not re-sorted). Matches the
    spec example: group=[5,2], frontier=2 -> offsets=[3,0] (not [0,3])."""
    return [p - f for p in committed_positions_in_order]


def full_window_commit_hit(mask: List[bool]) -> bool:
    """The OLD (Phase A) metric: True iff every position in the eligible
    window was committed this round. Not a frontier-hit measurement --
    preserved under this explicit name so it can still be reported
    separately where useful, never conflated with `frontier_hit`."""
    return all(mask)
