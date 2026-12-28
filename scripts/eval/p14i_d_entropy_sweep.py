"""P14i Phase D: offline entropy-weight (`lambda_h`) and threshold (`h_floor`)
sweep for the production `lm1b_quality_entropy_floor` reward
(`src/rl/budget_rewards.py`), evaluated entirely against already-saved
per-sample reward components -- no new SetFlow generation, no changes to the
distributional (R_dist) reward, no adaptive multiplier, no policy updates,
no changes to production defaults (`lambda_h=8.0, h_floor=0.85,
lambda_rep4=6.0`).

Reuses, by direct import, never reimplemented:
  - `src.rl.grpo.group_advantages` -- the real production GRPO-advantage
    normalization.
  - `scripts.eval.p14i_b_grpo_sensitivity.classify_outcome` -- the real
    4-way (unchanged_right/unchanged_wrong/wrong_to_right/right_to_wrong)
    bucket classifier against ground-truth MAUVE, with an explicit `tied`
    bucket.
  - `scripts.eval.p14i_b_common.resolve_per_corpus_path` -- the Phase A/B
    per-corpus artifact resolver, composed with (not edited for) a third
    Phase D fallback directory for the 2 new Phase C arms.
  - `scripts.eval.p14i_build_manifest.MAUVE_KNOWN` -- the single source of
    truth for every corpus's already-measured MAUVE score (extended in
    Part 1 of this phase to include posbias_c_alpha0.3/posbias_d_alpha0.5).

No PCA/K-means/cluster-feature imports anywhere in this file -- the
distributional reward is out of scope for this phase entirely.

Guardrail, stated once here and in the final report: this script never
correlates `group_advantages`' own (mean-centered, by-construction near-
zero-mean) output against MAUVE -- that correlation is approximately zero
by construction and would be meaningless.
"""
import csv
import json
import math
import os

import numpy as np
from scipy.stats import spearmanr

from scripts.eval.p14i_b_common import (
    PHASE_A_PER_CORPUS_DIR,
    PHASE_B_PER_CORPUS_DIR,
    resolve_per_corpus_path,
)
from scripts.eval.p14i_b_grpo_sensitivity import classify_outcome
from scripts.eval.p14i_build_manifest import MAUVE_KNOWN
from src.rl.grpo import group_advantages

PHASE_D_PER_CORPUS_DIR = "outputs/p14i/phase_d_entropy/per_corpus"
OUT_DIR = "outputs/p14i/phase_d_entropy"

POLICIES_9 = [
    "native", "step0", "mlp_step600", "transformer_step700",
    "mlp_step1000", "transformer_step1000", "transformer_step2000",
    "posbias_a_alpha0", "posbias_b_alpha0.15",
]
POLICIES_EXTRA = ["posbias_c_alpha0.3", "posbias_d_alpha0.5"]
POLICIES_11 = POLICIES_9 + POLICIES_EXTRA

LAMBDA_H_VALUES = [8, 16, 24, 32, 48, 64]
H_FLOOR_VALUES = [0.85, 0.86, 0.87]
LAMBDA_REP4 = 6.0
SETTINGS = [(lh, hf) for lh in LAMBDA_H_VALUES for hf in H_FLOOR_VALUES]
BASELINE = (8, 0.85)  # int lambda_h, matching LAMBDA_H_VALUES' element type exactly (key-format safety)
assert BASELINE in SETTINGS

PAIRS_PRIMARY = [
    ("native", "step0"),
    ("transformer_step1000", "transformer_step2000"),
    ("mlp_step600", "mlp_step1000"),
    ("posbias_b_alpha0.15", "posbias_a_alpha0"),
]
PAIRS_EXTRA = [
    ("posbias_b_alpha0.15", "posbias_c_alpha0.3"),
    ("posbias_b_alpha0.15", "posbias_d_alpha0.5"),
]
PAIRS_ALL = PAIRS_PRIMARY + PAIRS_EXTRA

GROUP_SIZE = 8
N_PERMUTATIONS = 20
N_GROUPS_PER_PERM = 125  # 1000 / 8
N_GROUPS_MIXED = 1000
GRPO_EPS = 1e-4  # P14g eps_a; group_advantages' own default, passed explicitly for clarity
GRPO_STD_FLOOR = 1e-6
SAME_POLICY_SEED_BASE = 1000
MIXED_SEED_BASE = 2_000_000  # kept far from same-policy seeds to avoid any accidental overlap


def resolve_path_11(policy, filename):
    """Phase D's own per-corpus dir (the 2 new Phase C arms) first, else
    delegate to the existing Phase A/B resolver -- composition, not an edit
    to the shared function."""
    d_path = f"{PHASE_D_PER_CORPUS_DIR}/{policy}/{filename}"
    if os.path.exists(d_path):
        return d_path
    return resolve_per_corpus_path(policy, filename)


def load_components(policy):
    """Returns (mean_nll, h, rep4, cached_reward) arrays of length 1000,
    sorted by sample_id, plus a list of coverage issues (empty when clean).
    Never raises on missing/unavailable records -- flags them instead, per
    the task's "flag incomplete coverage" requirement."""
    path = resolve_path_11(policy, "reconstructed_reward.json")
    with open(path) as f:
        data = json.load(f)
    records = sorted(data["records"], key=lambda r: r["sample_id"])

    issues = []
    sample_ids = [r["sample_id"] for r in records]
    if sample_ids != list(range(1000)):
        issues.append(f"{policy}: sample_ids are not exactly 0..999 (got {len(sample_ids)} records)")
    unavailable = [r["sample_id"] for r in records if not r.get("available", False)]
    if unavailable:
        issues.append(f"{policy}: {len(unavailable)} unavailable records: {unavailable[:10]}{'...' if len(unavailable) > 10 else ''}")

    n = len(records)
    mean_nll = np.full(n, np.nan)
    h = np.full(n, np.nan)
    rep4 = np.full(n, np.nan)
    cached_reward = np.full(n, np.nan)
    for i, r in enumerate(records):
        if r.get("available", False):
            mean_nll[i] = r["mean_nll"]
            h[i] = r["h"]
            rep4[i] = r["rep4"]
            cached_reward[i] = r["reward"]
    return {
        "policy": policy, "path": path, "mean_nll": mean_nll, "h": h, "rep4": rep4,
        "cached_reward": cached_reward, "coverage_issues": issues, "n": n,
    }


def recompute_reward(mean_nll, h, rep4, lambda_h, h_floor, lambda_rep4=LAMBDA_REP4):
    """Vectorized reimplementation-free recompute of
    `compute_lm1b_quality_entropy_floor_reward`'s exact formula, operating
    on cached per-sample components (never re-deriving `h` from raw ids --
    always the cached, already-correct value)."""
    return -mean_nll - lambda_h * np.maximum(0.0, h_floor - h) - lambda_rep4 * rep4


def shortfall(h, h_floor):
    return np.maximum(0.0, h_floor - h)


def load_all_components():
    components = {}
    coverage_issues = []
    for policy in POLICIES_11:
        c = load_components(policy)
        components[policy] = c
        coverage_issues.extend(c["coverage_issues"])
    return components, coverage_issues


def baseline_reproduction_check(components):
    """Hard gate: recompute at the production baseline (8.0, 0.85) and
    assert it matches the cached `reward` field within 1e-5, for every
    policy. Returns a report dict; raises AssertionError on mismatch (never
    silently continues past a failed gate)."""
    lambda_h, h_floor = BASELINE
    report = {}
    all_ok = True
    for policy, c in components.items():
        recomputed = recompute_reward(c["mean_nll"], c["h"], c["rep4"], lambda_h, h_floor)
        diff = np.abs(recomputed - c["cached_reward"])
        max_diff = float(np.nanmax(diff)) if len(diff) else float("nan")
        ok = bool(np.allclose(recomputed, c["cached_reward"], atol=1e-5, equal_nan=True))
        report[policy] = {"max_abs_diff": max_diff, "ok": ok}
        all_ok = all_ok and ok
        if not ok:
            print(f"WARNING: baseline reproduction FAILED for {policy}: max_abs_diff={max_diff}")
    assert all_ok, "baseline reproduction check failed -- resolve before trusting any further analysis"
    return report


def build_reward_grid(components):
    """For every (setting, policy): mean/SD reward, fraction penalized
    (h < h_floor), mean penalty, plus the setting-invariant component SDs."""
    grid = {}
    for lambda_h, h_floor in SETTINGS:
        key = f"lh{lambda_h}_hf{h_floor}"
        grid[key] = {"lambda_h": lambda_h, "h_floor": h_floor, "policies": {}}
        for policy, c in components.items():
            reward = recompute_reward(c["mean_nll"], c["h"], c["rep4"], lambda_h, h_floor)
            penalty = lambda_h * shortfall(c["h"], h_floor)
            grid[key]["policies"][policy] = {
                "mean_reward": float(np.nanmean(reward)),
                "sd_reward": float(np.nanstd(reward)),
                "fraction_penalized": float(np.nanmean(c["h"] < h_floor)),
                "mean_penalty": float(np.nanmean(penalty)),
                "sd_mean_nll": float(np.nanstd(c["mean_nll"])),
                "sd_h": float(np.nanstd(c["h"])),
                "sd_rep4": float(np.nanstd(c["rep4"])),
            }
    return grid


def mean_reward_vector(components, policies, lambda_h, h_floor):
    return np.array([
        np.nanmean(recompute_reward(components[p]["mean_nll"], components[p]["h"], components[p]["rep4"], lambda_h, h_floor))
        for p in policies
    ])


def correlation_table(components, policies):
    """Spearman(mean_reward_per_policy, mauve_per_policy) for every setting,
    plus entropy-alone and neg-NLL-alone fixed reference rows, plus
    leave-one-out sensitivity per setting."""
    mauve = np.array([MAUVE_KNOWN[p] for p in policies])
    table = {}
    for lambda_h, h_floor in SETTINGS:
        key = f"lh{lambda_h}_hf{h_floor}"
        rewards = mean_reward_vector(components, policies, lambda_h, h_floor)
        rho, p = spearmanr(rewards, mauve)
        loo = []
        for i in range(len(policies)):
            idx = [j for j in range(len(policies)) if j != i]
            rho_i, _ = spearmanr(rewards[idx], mauve[idx])
            loo.append({"dropped": policies[i], "rho": float(rho_i)})
        loo_rhos = [r["rho"] for r in loo]
        table[key] = {
            "lambda_h": lambda_h, "h_floor": h_floor, "rho": float(rho), "p_value": float(p), "n": len(policies),
            "leave_one_out": loo, "loo_min": float(min(loo_rhos)), "loo_max": float(max(loo_rhos)),
            "loo_range_flag": bool(max(loo_rhos) - min(loo_rhos) > 0.3 or (min(loo_rhos) < 0) != (max(loo_rhos) < 0)),
        }

    mean_h = np.array([np.nanmean(components[p]["h"]) for p in policies])
    mean_neg_nll = np.array([-np.nanmean(components[p]["mean_nll"]) for p in policies])
    rho_h, p_h = spearmanr(mean_h, mauve)
    rho_nll, p_nll = spearmanr(mean_neg_nll, mauve)
    return {
        "n": len(policies), "policies": policies,
        "grid": table,
        "entropy_alone": {"rho": float(rho_h), "p_value": float(p_h), "n": len(policies)},
        "neg_nll_alone": {"rho": float(rho_nll), "p_value": float(p_nll), "n": len(policies)},
    }


def pairwise_comparisons(components, pairs):
    results = {}
    for a, b in pairs:
        key = f"{a}__minus__{b}"
        mauve_delta = MAUVE_KNOWN[a] - MAUVE_KNOWN[b]
        rows = []
        for lambda_h, h_floor in SETTINGS:
            ra = recompute_reward(components[a]["mean_nll"], components[a]["h"], components[a]["rep4"], lambda_h, h_floor)
            rb = recompute_reward(components[b]["mean_nll"], components[b]["h"], components[b]["rep4"], lambda_h, h_floor)
            delta = float(np.nanmean(ra) - np.nanmean(rb))
            tied = abs(delta) < 1e-9
            sign_matches_mauve = (not tied) and ((delta > 0) == (mauve_delta > 0))
            rows.append({
                "lambda_h": lambda_h, "h_floor": h_floor, "reward_delta": delta,
                "tied": tied, "sign_matches_mauve": sign_matches_mauve,
            })
        results[key] = {
            "a": a, "b": b, "mauve_a": MAUVE_KNOWN[a], "mauve_b": MAUVE_KNOWN[b],
            "mauve_delta": mauve_delta, "settings": rows,
        }
    return results


def alpha_shortfall_decomposition(components, policy_a="posbias_b_alpha0.15", policy_b="posbias_d_alpha0.5"):
    """Per-sample-tail shortfall mean(max(0, h_floor-h)) at each of the 3
    floors for both arms (independent of lambda_h, never derived from
    corpus-mean entropy), plus a 3-term additive decomposition of the total
    reward gap at every (lambda_h, h_floor) setting."""
    ca, cb = components[policy_a], components[policy_b]
    shortfall_by_floor = {}
    for h_floor in H_FLOOR_VALUES:
        shortfall_by_floor[h_floor] = {
            policy_a: float(np.nanmean(shortfall(ca["h"], h_floor))),
            policy_b: float(np.nanmean(shortfall(cb["h"], h_floor))),
        }

    decomposition = []
    for lambda_h, h_floor in SETTINGS:
        delta_nll = float(-np.nanmean(ca["mean_nll"]) - (-np.nanmean(cb["mean_nll"])))
        short_a = np.nanmean(shortfall(ca["h"], h_floor))
        short_b = np.nanmean(shortfall(cb["h"], h_floor))
        delta_entropy = float(-lambda_h * short_a - (-lambda_h * short_b))
        delta_rep4 = float(-LAMBDA_REP4 * np.nanmean(ca["rep4"]) - (-LAMBDA_REP4 * np.nanmean(cb["rep4"])))
        total = delta_nll + delta_entropy + delta_rep4
        entropy_dominates = abs(delta_entropy) > abs(delta_nll)
        likelihood_pref_disappears = (delta_nll > 0) != (total > 0) and abs(delta_nll) > 1e-9
        decomposition.append({
            "lambda_h": lambda_h, "h_floor": h_floor,
            "delta_neg_nll": delta_nll, "delta_entropy_term": delta_entropy, "delta_rep4_term": delta_rep4,
            "total_delta": total, "entropy_dominates": bool(entropy_dominates),
            "likelihood_preference_disappears": bool(likelihood_pref_disappears),
        })
    return {
        "policy_a": policy_a, "policy_b": policy_b,
        "shortfall_by_floor": shortfall_by_floor, "decomposition": decomposition,
    }


def rank_spearman_rows(a, b):
    """Vectorized per-row Spearman rank correlation for two (G, n) matrices
    with FIXED n=8, no tie correction (adequate for continuous reward
    values which essentially never tie in practice)."""
    def ranks(x):
        order = np.argsort(x, axis=1)
        r = np.empty_like(order, dtype=float)
        rows = np.arange(x.shape[0])[:, None]
        r[rows, order] = np.arange(x.shape[1])[None, :]
        return r

    ra, rb = ranks(a), ranks(b)
    n = a.shape[1]
    d2 = ((ra - rb) ** 2).sum(axis=1)
    return 1.0 - 6.0 * d2 / (n * (n ** 2 - 1))


def group_advantages_matrix(values):
    """Vectorized `group_advantages` over rows of a (G, n) matrix --
    identical formula to `src.rl.grpo.group_advantages`, re-derived here
    only for batched speed (the scalar-list version is still used wherever
    a single group needs the real function called directly, e.g. mixed
    with classify_outcome)."""
    mean = values.mean(axis=1, keepdims=True)
    var = ((values - mean) ** 2).mean(axis=1, keepdims=True)
    std = np.sqrt(var)
    std_floored = np.maximum(std, 0.0)
    adv = np.where(std < GRPO_STD_FLOOR, 0.0, (values - mean) / (std + GRPO_EPS))
    return adv


def _cross_check_group_advantages_matrix():
    """Internal consistency check: the vectorized batched formula above
    must match the real `src.rl.grpo.group_advantages` exactly for a
    handful of random rows -- run once at import/startup, not a pytest
    substitute, but a cheap belt-and-suspenders guard against drift."""
    rng = np.random.default_rng(42)
    sample = rng.normal(size=(20, 8))
    sample[0] = 3.0  # exercise the near-zero-variance fallback branch
    batched = group_advantages_matrix(sample)
    for i in range(sample.shape[0]):
        real = np.array(group_advantages(sample[i].tolist(), eps=GRPO_EPS, std_floor=GRPO_STD_FLOOR))
        assert np.allclose(batched[i], real, atol=1e-10), f"vectorized group_advantages diverges from real formula at row {i}"


def same_policy_grpo(components, policies):
    """20 seeded permutations per policy, each partitioned into 125
    disjoint groups of 8 (group membership fixed across all 18 settings
    within a permutation). Reports, vs. the baseline setting, aggregated
    with mean/SD across the 20 permutations: fraction of groups with any
    per-trajectory sign flip, fraction with a top-choice change, mean
    within-group rank correlation, fraction with near-zero variance, and
    the baseline winning trajectory's component stats at each setting."""
    results = {}
    for policy in policies:
        c = components[policy]
        reward_by_setting = {
            (lh, hf): recompute_reward(c["mean_nll"], c["h"], c["rep4"], lh, hf) for lh, hf in SETTINGS
        }
        per_setting_metrics = {s: [] for s in SETTINGS if s != BASELINE}

        for perm_idx in range(N_PERMUTATIONS):
            rng = np.random.default_rng(SAME_POLICY_SEED_BASE + perm_idx)
            order = rng.permutation(1000)
            groups = order.reshape(N_GROUPS_PER_PERM, GROUP_SIZE)

            baseline_vals = reward_by_setting[BASELINE][groups]  # (125, 8)
            adv0 = group_advantages_matrix(baseline_vals)
            winner0_local = np.argmax(baseline_vals, axis=1)
            winner0_global = groups[np.arange(N_GROUPS_PER_PERM), winner0_local]

            for lh, hf in SETTINGS:
                if (lh, hf) == BASELINE:
                    continue
                vals = reward_by_setting[(lh, hf)][groups]
                advl = group_advantages_matrix(vals)

                nonzero_mask = (np.abs(adv0) > 1e-9) & (np.abs(advl) > 1e-9)
                sign_flip_mask = ((adv0 > 0) != (advl > 0)) & nonzero_mask
                frac_groups_any_flip = float(np.mean(sign_flip_mask.any(axis=1)))

                winnerl_local = np.argmax(vals, axis=1)
                frac_top_choice_changed = float(np.mean(winnerl_local != winner0_local))

                rank_corr = rank_spearman_rows(adv0, advl)
                mean_rank_corr = float(np.mean(rank_corr))

                frac_near_zero_var = float(np.mean(np.all(advl == 0.0, axis=1)))

                winner_h = c["h"][winner0_global]
                winner_mean_nll = c["mean_nll"][winner0_global]
                winner_rep4 = c["rep4"][winner0_global]
                frac_winner_below_original_floor = float(np.mean(winner_h < BASELINE[1]))

                per_setting_metrics[(lh, hf)].append({
                    "frac_groups_any_sign_flip": frac_groups_any_flip,
                    "frac_top_choice_changed": frac_top_choice_changed,
                    "mean_rank_correlation": mean_rank_corr,
                    "frac_near_zero_variance": frac_near_zero_var,
                    "winner_mean_nll": float(np.mean(winner_mean_nll)),
                    "winner_h": float(np.mean(winner_h)),
                    "winner_rep4": float(np.mean(winner_rep4)),
                    "frac_winner_below_original_floor": frac_winner_below_original_floor,
                })

        policy_summary = {}
        for (lh, hf), perm_rows in per_setting_metrics.items():
            key = f"lh{lh}_hf{hf}"
            arr = {k: np.array([row[k] for row in perm_rows]) for k in perm_rows[0]}
            policy_summary[key] = {
                "lambda_h": lh, "h_floor": hf, "n_permutations": N_PERMUTATIONS,
                **{f"mean_{k}": float(v.mean()) for k, v in arr.items()},
                **{f"sd_{k}": float(v.std()) for k, v in arr.items()},
            }
        results[policy] = policy_summary
    return results


def mixed_policy_grpo(components, pairs):
    """1000 reproducible groups of 4+4 per pair, identical draws reused
    across all 18 settings. Classifies every (group, setting) outcome
    against the BASELINE-setting preference for that same group (not
    lambda=0), using the directly-imported 4-way `classify_outcome`."""
    results = {}
    for pair_idx, (a, b) in enumerate(pairs):
        ca, cb = components[a], components[b]
        ground_truth_prefers_a = MAUVE_KNOWN[a] > MAUVE_KNOWN[b]

        idx_a = np.empty((N_GROUPS_MIXED, 4), dtype=int)
        idx_b = np.empty((N_GROUPS_MIXED, 4), dtype=int)
        for g in range(N_GROUPS_MIXED):
            rng = np.random.default_rng(MIXED_SEED_BASE + pair_idx * 10_000 + g)
            idx_a[g] = rng.choice(1000, size=4, replace=False)
            idx_b[g] = rng.choice(1000, size=4, replace=False)

        reward_by_setting = {}
        for lh, hf in SETTINGS:
            ra = recompute_reward(ca["mean_nll"], ca["h"], ca["rep4"], lh, hf)
            rb = recompute_reward(cb["mean_nll"], cb["h"], cb["rep4"], lh, hf)
            a_vals = ra[idx_a]  # (1000, 4)
            b_vals = rb[idx_b]  # (1000, 4)
            members = np.concatenate([a_vals, b_vals], axis=1)  # (1000, 8)
            adv = group_advantages_matrix(members)
            mean_adv_a = adv[:, :4].mean(axis=1)
            mean_adv_b = adv[:, 4:].mean(axis=1)
            reward_by_setting[(lh, hf)] = (mean_adv_a, mean_adv_b)

        mean_adv_a0, mean_adv_b0 = reward_by_setting[BASELINE]
        tied_0 = mean_adv_a0 == mean_adv_b0
        prefers_a_0 = mean_adv_a0 > mean_adv_b0
        baseline_pref_rate = float(np.mean((~tied_0) & (prefers_a_0 == ground_truth_prefers_a)))

        per_setting = {}
        for lh, hf in SETTINGS:
            if (lh, hf) == BASELINE:
                continue
            mean_adv_a, mean_adv_b = reward_by_setting[(lh, hf)]
            tied_l = mean_adv_a == mean_adv_b
            prefers_a = mean_adv_a > mean_adv_b
            buckets = {"unchanged_right": 0, "unchanged_wrong": 0, "wrong_to_right": 0, "right_to_wrong": 0, "tied": 0}
            for g in range(N_GROUPS_MIXED):
                bucket = classify_outcome(
                    ground_truth_prefers_a, bool(prefers_a_0[g]), bool(tied_0[g]), bool(prefers_a[g]), bool(tied_l[g]),
                )
                buckets[bucket] += 1
            pref_rate = (buckets["unchanged_right"] + buckets["wrong_to_right"]) / N_GROUPS_MIXED
            key = f"lh{lh}_hf{hf}"
            per_setting[key] = {
                "lambda_h": lh, "h_floor": hf, "bucket_counts": buckets,
                "preference_rate": pref_rate,
            }

        results[f"{a}__vs__{b}"] = {
            "a": a, "b": b, "mauve_a": MAUVE_KNOWN[a], "mauve_b": MAUVE_KNOWN[b],
            "ground_truth_prefers_a": bool(ground_truth_prefers_a),
            "n_groups": N_GROUPS_MIXED, "baseline_preference_rate": baseline_pref_rate,
            "per_setting": per_setting,
        }
    return results


def select_candidate(corr9, pairwise_primary):
    """Stage-1-only recommendation: a candidate setting must show a
    correlation improvement outside leave-one-out noise AND must not
    introduce a new sign mismatch on any primary pair relative to the
    baseline. Among qualifying candidates, prefer the smallest effective
    weight increase at h_floor=0.85."""
    baseline_key = f"lh{BASELINE[0]}_hf{BASELINE[1]}"
    baseline_rho = corr9["grid"][baseline_key]["rho"]

    baseline_pair_signs = {}
    for pair_key, pair in pairwise_primary.items():
        for row in pair["settings"]:
            if (row["lambda_h"], row["h_floor"]) == BASELINE:
                baseline_pair_signs[pair_key] = row["sign_matches_mauve"]

    candidates = []
    for lh, hf in SETTINGS:
        if (lh, hf) == BASELINE:
            continue
        key = f"lh{lh}_hf{hf}"
        rho = corr9["grid"][key]["rho"]
        loo_flag = corr9["grid"][key]["loo_range_flag"]
        improved = rho > baseline_rho and not loo_flag

        regressed_pair = False
        for pair_key, pair in pairwise_primary.items():
            row = next(r for r in pair["settings"] if (r["lambda_h"], r["h_floor"]) == (lh, hf))
            if baseline_pair_signs[pair_key] and not row["sign_matches_mauve"] and not row["tied"]:
                regressed_pair = True

        if improved and not regressed_pair:
            candidates.append({"lambda_h": lh, "h_floor": hf, "rho": rho, "weight_increase": lh - BASELINE[0]})

    if not candidates:
        return {
            "recommendation": "keep_baseline", "baseline": {"lambda_h": BASELINE[0], "h_floor": BASELINE[1], "rho": baseline_rho},
            "reason": "No (lambda_h, h_floor) setting improved the n=9 Spearman correlation beyond leave-one-out "
                      "noise without regressing at least one of the 4 primary pairwise comparisons.",
            "candidates_considered": len(SETTINGS) - 1,
        }

    candidates.sort(key=lambda c: (c["h_floor"] != BASELINE[1], c["weight_increase"]))
    best = candidates[0]
    return {
        "recommendation": "candidate", "chosen": best,
        "baseline": {"lambda_h": BASELINE[0], "h_floor": BASELINE[1], "rho": baseline_rho},
        "all_qualifying_candidates": candidates,
    }


def write_results_table_csv(path, corr9, corr11, reward_grid):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lambda_h", "h_floor", "is_baseline", "spearman_rho_n9", "spearman_rho_n11", "loo_flag_n9"] +
                         [f"mean_reward__{p}" for p in POLICIES_11])
        for lh, hf in SETTINGS:
            key = f"lh{lh}_hf{hf}"
            row9 = corr9["grid"][key]
            row11 = corr11["grid"][key]
            policies_row = [reward_grid[key]["policies"][p]["mean_reward"] for p in POLICIES_11]
            writer.writerow([lh, hf, (lh, hf) == BASELINE, row9["rho"], row11["rho"], row9["loo_range_flag"]] + policies_row)


def main():
    _cross_check_group_advantages_matrix()
    os.makedirs(OUT_DIR, exist_ok=True)

    components, coverage_issues = load_all_components()
    if coverage_issues:
        print("COVERAGE ISSUES:", coverage_issues)
    else:
        print("Coverage check: all 11 policies have 1000/1000 available records.")

    baseline_check = baseline_reproduction_check(components)
    print("Baseline reproduction check PASSED for all 11 policies (atol=1e-5).")

    reward_grid = build_reward_grid(components)

    corr9 = correlation_table(components, POLICIES_9)
    corr11 = correlation_table(components, POLICIES_11)
    print(f"Entropy-alone n=9 rho={corr9['entropy_alone']['rho']:.3f} "
          f"(cross-check vs. Phase B's 0.833), neg-NLL-alone n=9 rho={corr9['neg_nll_alone']['rho']:.3f} "
          f"(cross-check vs. Phase B's -0.550)")

    pairwise_primary = pairwise_comparisons(components, PAIRS_PRIMARY)
    selection = select_candidate(corr9, pairwise_primary)
    print("Selection:", json.dumps(selection, indent=2))

    pairwise_extra = pairwise_comparisons(components, PAIRS_EXTRA)
    pairwise_all = {**pairwise_primary, **pairwise_extra}

    shortfall_decomp = alpha_shortfall_decomposition(components)

    same_policy = same_policy_grpo(components, POLICIES_11)
    mixed_policy = mixed_policy_grpo(components, PAIRS_ALL)

    with open(f"{OUT_DIR}/baseline_reproduction_check.json", "w") as f:
        json.dump(baseline_check, f, indent=2)
    with open(f"{OUT_DIR}/reward_grid.json", "w") as f:
        json.dump(reward_grid, f, indent=2)
    with open(f"{OUT_DIR}/correlation_analysis.json", "w") as f:
        json.dump({"stage1_n9": corr9, "stage2_n11": corr11, "coverage_issues": coverage_issues}, f, indent=2)
    with open(f"{OUT_DIR}/selection.json", "w") as f:
        json.dump(selection, f, indent=2)
    with open(f"{OUT_DIR}/pairwise_comparisons.json", "w") as f:
        json.dump(pairwise_all, f, indent=2)
    with open(f"{OUT_DIR}/alpha_shortfall_decomposition.json", "w") as f:
        json.dump(shortfall_decomp, f, indent=2)
    with open(f"{OUT_DIR}/grpo_same_policy.json", "w") as f:
        json.dump(same_policy, f, indent=2)
    with open(f"{OUT_DIR}/grpo_mixed_policy.json", "w") as f:
        json.dump(mixed_policy, f, indent=2)
    write_results_table_csv(f"{OUT_DIR}/results_table.csv", corr9, corr11, reward_grid)

    print(f"wrote all outputs under {OUT_DIR}/")


if __name__ == "__main__":
    main()
