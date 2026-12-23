"""P14c: exact feasible adaptive-mask support for the local-window candidate
region (spec section 3, "Exact feasible adaptive mask without enumerating
2^32 actions"). Pure index arithmetic -- no torch, no randomness -- fully
unit-testable on CPU and exhaustively checkable against brute-force search
over all legal actions for small canvases.

Unlike P14a's `local_window.sample_feasible_local_subset` (which samples a
FIXED cardinality `k=ceil(A/b)` uniformly at random, subject to a
retry-then-fallback feasibility guard), this module supports an agent that
may commit ANY feasible nonempty subset of the eligible window each round
(cardinality 1..n, no scheduled k). Feasibility is established in closed
form via a mandatory/optional partition of the eligible set, not by
sampling-and-rejecting candidate subsets:

  - `min_rounds(v, W)`: the minimum number of rounds needed to clear a
    sorted list of remaining positions `v` under window width `W`, computed
    by greedily consuming every element inside the leftmost width-`W`
    interval, then repeating from the first position not yet covered. This
    is optimal because any single legal round's committed set is entirely
    contained within ONE width-`W` interval anchored at the current
    frontier, and removing additional positions from `v` can never increase
    the number of such intervals needed to cover what remains (a superset
    of positions requires at least as many intervals as any of its
    subsets).

  - `mandatory_prefix(U, W, b)`: returns `(E, r)` where `E` is this round's
    eligible window (`local_window.eligible_positions(U, W)`, equivalently
    the sorted positions of `U` strictly before `min(U) + W`) and `r` is the
    size of the MANDATORY prefix of `E` -- the smallest number of the
    earliest eligible positions that MUST be committed this round for the
    remainder to stay completable within the `b-1` rounds left afterward.
    `r` is found by bisecting forward over how many of `E`'s positions (in
    ascending order, which is also a prefix of the full sorted `U` since `E`
    is itself `U`'s leading segment) would need to be removed before
    `min_rounds` on what remains drops to `b-1` or below.

    Correctness of "exactly the mandatory prefix, nothing more or less" as
    the feasibility boundary: consider any legal action that leaves the
    first UNCOMMITTED eligible position at (zero-based) index `j` within
    `E`. Every eligible position after index `j` lies within the SAME
    width-`W` interval as `E[j]` (since all of `E` lies within `[E[0],
    E[0]+W)` by construction), so leaving any of them uncommitted too can
    never shrink the number of future rounds needed below leaving just
    `E[j]` itself uncommitted -- i.e. the future feasibility of "stopped
    committing at index `j`" depends only on `j`, not on which specific
    later positions were additionally skipped. Therefore the legal actions
    are exactly characterized by `j >= r` (the smallest `j` whose
    resulting `min_rounds(remaining) <= b-1`): committing strictly fewer
    than `r` of the earliest eligible positions is infeasible (a smaller
    `j` would leave `min_rounds > b-1` by the minimality of `r`), while
    committing the first `r` plus ANY subset of `E[r:]` remains feasible
    (monotonicity: removing more elements cannot increase `min_rounds`, so
    once the mandatory prefix is removed, removing extra optional elements
    on top only helps or is neutral). This is why no retry/rejection loop
    or enumeration over 2^n candidate subsets is needed -- the policy is
    free to choose any nonempty subset of `E` that is a superset of the
    mandatory prefix `E[:r]`, full stop.
"""
from src.rl.local_window import eligible_positions

__all__ = ["min_rounds", "mandatory_prefix", "assert_initial_state_feasible_adaptive"]


def min_rounds(v: list, W: int) -> int:
    """`v` must be sorted ascending. Greedy interval-covering: the minimum
    number of width-`W` half-open intervals `[x, x+W)` needed to cover every
    element of `v`, where each interval's left edge is pinned to the first
    not-yet-covered element (never shifted earlier/later for a tighter fit
    -- the spec's own reference implementation, reproduced verbatim)."""
    count = 0
    end = -1
    for i in v:
        if i >= end:
            count += 1
            end = i + W
    return count


def mandatory_prefix(U: set, W: int, b: int) -> tuple:
    """Returns `(E, r)`: `E` is the current round's eligible window (sorted
    absolute positions), `r` is the size of its mandatory prefix. Raises
    `AssertionError` if `U` is not completable within `b` rounds at all --
    this should be unreachable if the previous round's mandatory-prefix
    commit was honored (see module docstring), exactly as P14a's local-
    window guard raises rather than silently patching around a violated
    invariant.
    """
    if b <= 0:
        raise ValueError(f"b must be >= 1, got {b}")
    if not U:
        return [], 0

    u = sorted(U)
    needed = min_rounds(u, W)
    if needed > b:
        raise AssertionError(
            f"Infeasible: min_rounds(U, W={W})={needed} exceeds remaining "
            f"rounds b={b} (U={u}). This indicates a feasibility violation "
            f"in an earlier round of this episode -- save the failing seed "
            f"and trace, fix the issue, and rerun rather than silently "
            f"widening W or patching the mask here."
        )

    E = eligible_positions(U, W)
    assert E == u[: len(E)], "eligible_positions must be a leading prefix of sorted(U)"

    r = next(j for j in range(len(E) + 1) if min_rounds(u[j:], W) <= b - 1)
    return E, r


def assert_initial_state_feasible_adaptive(length: int, H: int, W: int) -> None:
    """Preflight check run once before an episode starts: the full,
    hole-free unresolved set `{1, ..., length-1}` (position 0 is the fixed
    BOS/CLS seed, never a target) must itself satisfy `min_rounds(..., W) <=
    H` -- i.e. the window/budget combination is achievable at all before
    spending any generator calls on it. For `length=128`, `W=32`, this
    requires `H >= 4` (matches spec: "For the initial canvas g(U)=4")."""
    u = list(range(1, length))
    needed = min_rounds(u, W)
    if needed > H:
        raise AssertionError(
            f"Initial state is infeasible: length={length}, H={H}, W={W} -- "
            f"min_rounds={needed} exceeds H. Increase W or H, or do not run "
            f"this configuration."
        )
