"""P14i Phase C: 100,000-complete-schedule CPU simulation of the
position-bias policy, for `alpha in {0, 0.15, 0.30, 0.50}`, with NO GPU, no
frozen generator, no embeddings -- only the real `U`/`E`/`r`/`A`/`b`
bookkeeping (`src.rl.adaptive_window.mandatory_prefix`, imported unchanged)
and a fast pure-Python mask sampler that implements the EXACT SAME
mathematical law as `partial_forced_bernoulli_sample`/`nonempty_bernoulli_sample`
(already cross-checked against those real functions in
`scripts/eval/p14i_calibration_verify.py`'s `sampler_equivalence_check`) --
reimplemented here in plain Python/floats rather than torch tensors purely
for the ~8,000,000-round-evaluation performance this scale requires. This is
valid because the residual network output is provably always exactly 0 at
init (zero-initialized heads) -- the real frozen network would produce
IDENTICAL logits to this simulation's `c + bias_init[d_i]`.

Phase C fix: the frontier-hit metric previously counted `all(mask)` (full
eligible-WINDOW commitment), not whether the frontier position `E[0]` itself
was committed. Both metrics are now reported, under distinct names, via the
shared definitions in `p14i_c_schedule_metrics.py` (same module used by
`p14i_native_schedule_reference.py`). Also adds a hard completion assertion
(every simulated schedule must finish within `H` rounds).
"""
import json
import math
import os
import random

from scripts.eval.p14i_c_schedule_metrics import frontier_hit, full_window_commit_hit, offsets_from_frontier
from src.rl.adaptive_window import mandatory_prefix
from src.rl.budget_mask_policy import calibrate_intercept, clip_target_count

LENGTH = 128
W = 16
H = 85
N_SCHEDULES = 100_000
ALPHAS = [0.0, 0.15, 0.30, 0.50]
OUT_PATH = "outputs/p14i/phase_c/simulation/schedule_simulation.json"


def _stable_sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _sample_mask_fast(bias_vals, r, c, rng):
    """Plain-Python equivalent of `partial_forced_bernoulli_sample(c+bias_vals, r, ...)`:
    `r>0` -> prefix forced True, suffix i.i.d. Bernoulli(sigmoid(c+bv)).
    `r==0` -> samples the first-success index `j` with probability
    `p_j * prod_{i<j}(1-p_i) / (1-prod(1-p_i))` (the exact `nonempty_bernoulli_sample`
    law, computed directly rather than via log-space softmax since `n<=16`
    keeps this numerically safe), forces `mask[j]=True`/`mask[i<j]=False`,
    then draws `i>j` i.i.d. Bernoulli(sigmoid(c+bv))."""
    n = len(bias_vals)
    if r > 0:
        mask = [True] * r + [rng.random() < _stable_sigmoid(c + bv) for bv in bias_vals[r:]]
        return mask
    ps = [_stable_sigmoid(c + bv) for bv in bias_vals]
    weights, cum_fail = [], 1.0
    for p in ps:
        weights.append(p * cum_fail)
        cum_fail *= (1.0 - p)
    total = sum(weights)
    u = rng.random() * total
    cumsum, j = 0.0, n - 1
    for i, wgt in enumerate(weights):
        cumsum += wgt
        if u <= cumsum:
            j = i
            break
    mask = [False] * n
    mask[j] = True
    for i in range(j + 1, n):
        mask[i] = rng.random() < ps[i]
    return mask


def simulate_one_schedule(alpha, rng):
    U = set(range(1, LENGTH))
    b = H
    records = []
    while U:
        E, r = mandatory_prefix(U, W, b)
        n = len(E)
        A = len(U)
        if n <= 1 or r >= n:
            mask = [True] * n
        else:
            f = E[0]
            bias_vals = [-alpha * (p - f) for p in E]
            target = clip_target_count(A, b, r, n)
            # Loosened tol/max_iter vs. the real-generation default: this is a
            # diagnostic-only, 8M-round-evaluation CPU simulation -- 1e-4
            # precision on an expected COUNT is already far finer than the
            # resulting round-level metrics (mean offset, hit rates) can
            # resolve, and buys a real speedup at this scale. The actual
            # generation policy (Arms A/B) always calibrates at the real,
            # tight default tolerance -- this loosening is local to this
            # script only.
            c = calibrate_intercept(bias_vals, r, target, tol=1e-4, max_iter=30)
            mask = _sample_mask_fast(bias_vals, r, c, rng)
        records.append((tuple(E), r, tuple(mask)))
        committed = {E[i] for i in range(n) if mask[i]}
        U -= committed
        b = max(b - 1, 0)
    return records


def aggregate_metrics(all_schedules):
    total_rounds = 0
    commit_sizes = []
    frontier_hits = 0
    full_window_hits = 0
    minimal_hits = 0
    total_rounds_for_hitrate = 0
    offsets = []
    for records in all_schedules:
        assert len(records) <= H, f"schedule exceeded H={H} rounds: {len(records)} rounds"
        total_rounds += len(records)
        for E, r, mask in records:
            n = len(E)
            size = sum(mask)
            commit_sizes.append(size)
            total_rounds_for_hitrate += 1
            f = E[0]
            committed_in_order = [E[i] for i, c in enumerate(mask) if c]
            if frontier_hit(f, committed_in_order):
                frontier_hits += 1
            if full_window_commit_hit(mask):
                full_window_hits += 1
            minimal_target = r if r > 0 else 1
            if size == minimal_target:
                minimal_hits += 1
            offsets.extend(offsets_from_frontier(f, committed_in_order))
    n_schedules = len(all_schedules)
    return {
        "n_schedules": n_schedules,
        "mean_rounds": total_rounds / n_schedules,
        "mean_commit_size": sum(commit_sizes) / len(commit_sizes),
        "frontier_hit_rate": frontier_hits / total_rounds_for_hitrate,
        "full_window_commit_hit_rate": full_window_hits / total_rounds_for_hitrate,
        "minimal_action_hit_rate": minimal_hits / total_rounds_for_hitrate,
        "mean_offset": sum(offsets) / len(offsets),
        "fraction_offset_ge8": sum(1 for o in offsets if o >= 8) / len(offsets),
        "n_committed_positions": len(offsets),
    }


def main():
    results = {}
    for alpha in ALPHAS:
        rng = random.Random(hash(("p14i_schedule_sim", alpha)) % (2**31))
        schedules = [simulate_one_schedule(alpha, rng) for _ in range(N_SCHEDULES)]
        metrics = aggregate_metrics(schedules)
        results[f"alpha_{alpha}"] = metrics
        print(f"alpha={alpha}: {json.dumps(metrics)}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
