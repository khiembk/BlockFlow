"""P14a: pure index-level logic for the local-window candidate-restriction
experiment (spec section 2, "Local rollout contract"). No model, no torch
tensors, no randomness beyond a caller-supplied `random.Random` -- fully
unit-testable on CPU, exactly as the spec requires ("Test the selector
across many seeds on CPU before using the GPU").

This module answers ONE question in isolation from generation: given the
current set of globally-unresolved absolute positions `U`, a window width
`W`, and rounds-remaining `b`, which `k = ceil(len(U)/b)` positions (drawn
only from the WINDOW-eligible subset of `U`, never ranked by token
identity/confidence/reward) should be committed this round, such that the
remaining positions can still be completed within the same window
constraint in the rounds that remain?

Does not touch `SetFlow.generate()`, `_solve_candidates`'s native/all-active
callers, or the existing random/confidence_topk/left_to_right baselines in
`scripts/eval/generate_samples_setflow_budget.py` -- this is a NEW,
separate, evaluation-only code path.
"""
import random


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def eligible_positions(U: set, W: int) -> list:
    """Sorted unresolved positions in `[f, f+W)` where `f = min(U)` --
    absolute indices, correct even when `U` has holes (does not assume
    contiguity)."""
    if not U:
        return []
    f = min(U)
    return sorted(p for p in U if f <= p < f + W)


def simulate_feasible_completion(U_after: set, b_after: int, W: int) -> bool:
    """Pure index-arithmetic simulation (no model calls, no randomness):
    starting from `(U_after, b_after)`, repeatedly commit the EARLIEST
    `k_next = ceil(len(U)/b)` unresolved positions each round (the
    canonical, always-feasible reference schedule -- see module docstring
    of `earliest_feasible_subset`) and check that each round's span
    (`max - min` of that round's committed set) stays `< W`. Returns
    whether this reference continuation exhausts `U_after` in exactly
    `b_after` rounds without ever violating the window constraint. This is
    the "one simple check" the spec describes -- it does not prove EVERY
    possible completion strategy is feasible, only that the specific
    always-feasible canonical one is, which is what `earliest_feasible_
    subset`'s fallback relies on."""
    U = set(U_after)
    b = b_after
    while b > 0:
        if not U:
            return True
        A = len(U)
        k_next = ceil_div(A, b)
        sorted_u = sorted(U)
        f = sorted_u[0]
        earliest = sorted_u[:k_next]
        if earliest[-1] - f >= W:
            return False
        U -= set(earliest)
        b -= 1
    return len(U) == 0


def earliest_feasible_subset(U: set, b: int) -> list:
    """The deterministic "always pick the smallest-k remaining" fallback.
    If every round of an episode used this rule exclusively, `U` would stay
    perfectly contiguous (never develops holes ahead of the current
    frontier, since only the smallest elements are ever removed), so
    `eligible_positions` trivially contains at least `k` positions every
    round for any `W >= k`, and `simulate_feasible_completion` starting
    from the result is guaranteed to succeed. This is why it is a safe,
    unconditional fallback when random sampling repeatedly fails the
    feasibility guard."""
    k = ceil_div(len(U), b)
    return sorted(U)[:k]


def sample_feasible_local_subset(
    U: set,
    W: int,
    b: int,
    rng: random.Random,
    max_retries: int = 50,
) -> tuple:
    """Returns `(committed_positions, stats)`. `committed_positions` is a
    sorted list of exactly `k = ceil(len(U)/b)` absolute positions, sampled
    UNIFORMLY WITHOUT REPLACEMENT from `eligible_positions(U, W)` (never
    ranked by anything generator-derived), subject to the feasibility
    guard: a sampled subset is accepted only if
    `simulate_feasible_completion` on the resulting `U_after` succeeds.
    Resamples up to `max_retries` times, then falls back to
    `earliest_feasible_subset` restricted to the eligible window (identical
    to the unrestricted canonical schedule whenever `len(eligible) >= k`,
    which is asserted below).

    `stats`: `{"rejections": int, "used_fallback": bool}` -- the spec
    requires logging rejection/fallback rates since they affect the actual
    order distribution realized by this arm.

    At `b == 1` (forced final round), ALL remaining positions in `U` MUST
    already be eligible -- this is an invariant that earlier rounds'
    feasibility guard is responsible for maintaining, not something this
    function silently repairs (spec: "Never silently expand W, leave
    positions unresolved, add a solve ... If an invariant fails, save the
    failing seed and trace, fix the issue and rerun that arm" -- so this
    raises `AssertionError`, it does not patch around a violation).
    """
    A = len(U)
    if b <= 0:
        raise ValueError(f"b must be >= 1, got {b}")

    if b == 1:
        elig = eligible_positions(U, W)
        if set(elig) != set(U):
            raise AssertionError(
                f"b=1 forced-final round requires ALL {A} remaining positions "
                f"to be eligible within window {W}, but only {len(elig)} are "
                f"(U={sorted(U)}, eligible={elig}). This indicates a "
                f"feasibility-guard failure in an earlier round of this episode."
            )
        return sorted(U), {"rejections": 0, "used_fallback": False}

    k = ceil_div(A, b)
    elig = eligible_positions(U, W)
    if len(elig) < k:
        raise AssertionError(
            f"Only {len(elig)} eligible positions in window W={W} but k={k} "
            f"is required (A={A}, b={b}); this should be unreachable if "
            f"feasibility was correctly maintained after the previous "
            f"round's commit (U={sorted(U)})."
        )

    rejections = 0
    for _ in range(max_retries):
        candidate = rng.sample(elig, k)
        U_after = U - set(candidate)
        if simulate_feasible_completion(U_after, b - 1, W):
            return sorted(candidate), {"rejections": rejections, "used_fallback": False}
        rejections += 1

    fallback = sorted(elig)[:k]
    U_after = U - set(fallback)
    if not simulate_feasible_completion(U_after, b - 1, W):
        raise AssertionError(
            f"Fallback subset {fallback} itself failed the feasibility check "
            f"(U={sorted(U)}, W={W}, b={b}) -- this is an implementation bug, "
            f"not an expected sampling outcome; save this seed/trace and fix "
            f"before rerunning this arm."
        )
    return fallback, {"rejections": rejections, "used_fallback": True}


def assert_initial_state_feasible(length: int, H: int, W: int) -> None:
    """Preflight check run once before an episode starts: the full,
    hole-free unresolved set `{1, ..., length-1}` (position 0 is the fixed
    BOS/CLS seed, never a target) must itself pass `simulate_feasible_
    completion` for the requested `(H, W)` -- i.e. the canonical schedule is
    achievable at all before spending any generator calls on it."""
    U0 = set(range(1, length))
    if not simulate_feasible_completion(U0, H, W):
        raise AssertionError(
            f"Initial state is infeasible: length={length}, H={H}, W={W} -- "
            f"the canonical earliest-k schedule itself cannot stay within "
            f"the window constraint. Increase W or H, or do not run this "
            f"arm combination."
        )
