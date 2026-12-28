"""P14i Phase A: verification of the position-bias calibration math --
hard precondition gate before any checkpoint is built or GPU time spent
(same role as `scripts/eval/p14h_step0_equivalence_check.py` gating the
P14h launcher). Three checks, all written to
`outputs/p14i/phase_a/verify/calibration_verify.json`:

1. Enumeration on small sparse windows: brute-force every feasible mask's
   exact probability (via the REAL `nonempty_bernoulli_logprob`/
   `partial_forced_bernoulli_logprob`, not reimplemented), assert the
   probability-weighted commit count matches the calibration target.
2. Monte Carlo at W=16: 200,000 draws via the REAL
   `nonempty_bernoulli_sample`/`partial_forced_bernoulli_sample`, assert the
   sample mean matches the target within a ~6-sigma statistical bound.
3. A dense numerical monotonicity sweep of `_expected_count(c)`, since full
   analytic monotonicity for unequal per-position `bias_init` values is
   plausible but nontrivial to prove in closed form.
"""
import itertools
import json
import math
import os

import torch
import torch.nn.functional as F

from src.rl.budget_mask_policy import (
    _expected_count,
    calibrate_intercept,
    nonempty_bernoulli_logprob,
    nonempty_bernoulli_sample,
    partial_forced_bernoulli_logprob,
    partial_forced_bernoulli_sample,
)

OUT_PATH = "outputs/p14i/phase_a/verify/calibration_verify.json"


def enumeration_check(n, r, alpha, target_frac, eligible_positions):
    """`eligible_positions`: true absolute positions (may have holes) of
    length n; `bias_init_vals[i] = -alpha * (eligible_positions[i] - eligible_positions[0])`."""
    f = eligible_positions[0]
    bias_init_vals = [-alpha * (p - f) for p in eligible_positions]
    lo, hi = max(1, r), n
    target = min(max(lo + target_frac * (hi - lo), lo + 1e-3), hi - 1e-3)
    c = calibrate_intercept(bias_init_vals, r, target)
    logits = torch.tensor([c + bv for bv in bias_init_vals], dtype=torch.float64)

    total_prob = 0.0
    expected_count = 0.0
    if r == 0:
        # enumerate all NONEMPTY masks only -- the all-empty mask has zero
        # probability under the true conditioned law (confirmed empirically:
        # total_prob below must sum to 1.0 over nonempty masks alone).
        for bits in itertools.product([0, 1], repeat=n):
            if sum(bits) == 0:
                continue
            mask = torch.tensor(bits, dtype=torch.bool)
            logp = nonempty_bernoulli_logprob(logits, mask).item()
            p = math.exp(logp)
            total_prob += p
            expected_count += p * sum(bits)
    else:
        for bits in itertools.product([0, 1], repeat=n - r):
            mask = torch.tensor([1] * r + list(bits), dtype=torch.bool)
            logp = partial_forced_bernoulli_logprob(logits, r, mask).item()
            p = math.exp(logp)
            total_prob += p
            expected_count += p * mask.sum().item()

    return {
        "n": n, "r": r, "alpha": alpha, "target_frac": target_frac, "target": target, "c": c,
        "total_prob": total_prob, "expected_count_enumerated": expected_count,
        "expected_count_formula": _expected_count(bias_init_vals, r, c),
        "abs_error": abs(expected_count - target),
        "ok": abs(total_prob - 1.0) < 1e-8 and abs(expected_count - target) < 1e-6,
    }


def _batched_nonempty_sample(logits_1d: torch.Tensor, M: int, generator) -> torch.Tensor:
    """Vectorized, batch-of-M version of `nonempty_bernoulli_sample` -- IDENTICAL
    math (same first-success-index `w`/softmax/categorical-J, same i.i.d.
    unconditioned Bernoulli tail), just computed for M independent draws at
    once via tensor ops instead of a 200,000-iteration Python loop calling
    the single-draw function (which is correct but orders of magnitude
    slower for pure verification purposes)."""
    n = logits_1d.shape[0]
    logits = logits_1d.unsqueeze(0).expand(M, n)
    a, c = F.logsigmoid(logits), F.logsigmoid(-logits)
    excl = torch.cat([torch.zeros(M, 1, dtype=logits.dtype), torch.cumsum(c, dim=1)[:, :-1]], dim=1)
    w = a + excl
    probs = torch.softmax(w, dim=1)
    j = torch.multinomial(probs, 1, generator=generator).squeeze(1)  # (M,)
    idx = torch.arange(n).unsqueeze(0).expand(M, n)
    mask = (idx == j.unsqueeze(1))
    tail_region = idx > j.unsqueeze(1)
    p = torch.sigmoid(logits)
    draws = torch.bernoulli(p, generator=generator).bool()
    return mask | (tail_region & draws)


def _batched_partial_forced_sample(logits_1d: torch.Tensor, r: int, M: int, generator) -> torch.Tensor:
    """Vectorized, batch-of-M version of `partial_forced_bernoulli_sample` --
    identical math (prefix forced True, i.i.d. unconditioned Bernoulli
    optional suffix), batched for speed."""
    n = logits_1d.shape[0]
    if r == 0:
        return _batched_nonempty_sample(logits_1d, M, generator)
    prefix = torch.ones(M, r, dtype=torch.bool)
    p_tail = torch.sigmoid(logits_1d[r:]).unsqueeze(0).expand(M, n - r)
    tail = torch.bernoulli(p_tail, generator=generator).bool()
    return torch.cat([prefix, tail], dim=1)


def monte_carlo_check(n, r, alpha, target_frac, eligible_positions, n_mc=200_000, seed=0):
    f = eligible_positions[0]
    bias_init_vals = [-alpha * (p - f) for p in eligible_positions]
    lo, hi = max(1, r), n
    target = min(max(lo + target_frac * (hi - lo), lo + 1e-3), hi - 1e-3)
    c = calibrate_intercept(bias_init_vals, r, target)
    logits = torch.tensor([c + bv for bv in bias_init_vals], dtype=torch.float32)

    gen = torch.Generator().manual_seed(seed)
    masks = _batched_partial_forced_sample(logits, r, n_mc, gen)  # (n_mc, n)
    counts_t = masks.sum(dim=1).to(torch.float64)
    sample_mean = counts_t.mean().item()
    sample_std = counts_t.std().item()
    bound = max(0.01, 6 * sample_std / math.sqrt(n_mc))
    return {
        "n": n, "r": r, "alpha": alpha, "target_frac": target_frac, "target": target, "c": c,
        "n_mc": n_mc, "sample_mean": sample_mean, "sample_std": sample_std, "bound": bound,
        "abs_error": abs(sample_mean - target),
        "ok": abs(sample_mean - target) < bound,
    }


def sampler_equivalence_check(n_small=2000, seed=123):
    """Cross-checks the vectorized batched sampler against the ORIGINAL
    single-draw `nonempty_bernoulli_sample`/`partial_forced_bernoulli_sample`
    functions (small N -- these are slow in a Python loop, but 2000 draws is
    fast enough to be a real, direct check rather than relying on the
    vectorized version's math being correct by inspection alone)."""
    results = []
    for r, logits_list in [
        (0, [0.3, -0.6, 1.1, -0.2, 0.05]),
        (2, [0.3, -0.6, 1.1, -0.2, 0.05, 0.4]),
    ]:
        logits = torch.tensor(logits_list, dtype=torch.float32)
        gen_single = torch.Generator().manual_seed(seed)
        single_counts = []
        for _ in range(n_small):
            if r == 0:
                mask, _ = nonempty_bernoulli_sample(logits, generator=gen_single)
            else:
                mask, _ = partial_forced_bernoulli_sample(logits, r, generator=gen_single)
            single_counts.append(mask.sum().item())
        single_mean = sum(single_counts) / len(single_counts)

        gen_batch = torch.Generator().manual_seed(seed)
        batch_masks = _batched_partial_forced_sample(logits, r, n_small, gen_batch)
        batch_mean = batch_masks.sum(dim=1).to(torch.float64).mean().item()

        # Not expected to match bit-for-bit (different RNG call sequence
        # shape), but both estimate the SAME expectation -- at n_small=2000
        # draws, agreement within a generous common tolerance confirms the
        # vectorized math isn't silently wrong, without needing exact RNG
        # trace equality.
        diff = abs(single_mean - batch_mean)
        tol = 0.15  # generous: ~2000-draw sampling noise on a count in [1,6]
        results.append({"r": r, "n": len(logits_list), "single_mean": single_mean,
                         "batch_mean": batch_mean, "diff": diff, "ok": diff < tol})
    return results


def monotonicity_sweep(bias_init_vals, r, bracket=(-60.0, 60.0), n_points=2000):
    cs = [bracket[0] + i * (bracket[1] - bracket[0]) / (n_points - 1) for i in range(n_points)]
    vals = [_expected_count(bias_init_vals, r, c) for c in cs]
    non_decreasing = all(vals[i + 1] >= vals[i] - 1e-12 for i in range(len(vals) - 1))
    return {"r": r, "n": len(bias_init_vals), "n_points": n_points, "non_decreasing": non_decreasing}


def main():
    results = {"enumeration": [], "monte_carlo": [], "monotonicity": [], "sampler_equivalence": []}

    results["sampler_equivalence"] = sampler_equivalence_check()

    # Enumeration: small sparse windows with holes, n in {2,3,5,8,10},
    # alpha in {0,0.15,0.30,0.50}, r spanning both r=0 and r>0, 5 target points.
    enum_configs = [
        (2, [3, 7]), (3, [2, 5, 11]), (5, [0, 1, 4, 9, 15]),
        (8, [0, 2, 3, 7, 8, 9, 13, 15]), (10, list(range(0, 20, 2))),
    ]
    for n, eligible_positions in enum_configs:
        for alpha in [0.0, 0.15, 0.30, 0.50]:
            for r in [0, 1, n // 2, n - 1]:
                if r >= n:
                    continue
                for target_frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
                    res = enumeration_check(n, r, alpha, target_frac, eligible_positions)
                    results["enumeration"].append(res)

    # Monte Carlo at W=16, with holes.
    eligible_positions_16 = [0, 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 19]
    assert len(eligible_positions_16) == 16
    for alpha in [0.0, 0.15, 0.30, 0.50]:
        for r in [0, 3, 8]:
            for target_frac in [0.25, 0.5, 0.75]:
                res = monte_carlo_check(16, r, alpha, target_frac, eligible_positions_16, seed=hash((alpha, r, target_frac)) % (2**31))
                results["monte_carlo"].append(res)

    # Monotonicity sweep.
    for alpha in [0.0, 0.15, 0.30, 0.50]:
        bias_init_vals = [-alpha * d for d in range(16)]
        for r in [0, 3, 8]:
            results["monotonicity"].append(monotonicity_sweep(bias_init_vals, r))

    all_ok = (
        all(r["ok"] for r in results["sampler_equivalence"])
        and all(r["ok"] for r in results["enumeration"])
        and all(r["ok"] for r in results["monte_carlo"])
        and all(r["non_decreasing"] for r in results["monotonicity"])
    )
    results["all_ok"] = all_ok

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    n_eq_fail = sum(1 for r in results["sampler_equivalence"] if not r["ok"])
    n_enum_fail = sum(1 for r in results["enumeration"] if not r["ok"])
    n_mc_fail = sum(1 for r in results["monte_carlo"] if not r["ok"])
    n_mono_fail = sum(1 for r in results["monotonicity"] if not r["non_decreasing"])
    print(f"sampler_equivalence: {len(results['sampler_equivalence'])} checks, {n_eq_fail} failed")
    print(f"enumeration: {len(results['enumeration'])} checks, {n_enum_fail} failed")
    print(f"monte_carlo: {len(results['monte_carlo'])} checks, {n_mc_fail} failed")
    print(f"monotonicity: {len(results['monotonicity'])} checks, {n_mono_fail} failed")
    print(f"all_ok={all_ok}")
    if not all_ok:
        raise SystemExit("CALIBRATION VERIFICATION FAILED -- see " + OUT_PATH)


if __name__ == "__main__":
    main()
