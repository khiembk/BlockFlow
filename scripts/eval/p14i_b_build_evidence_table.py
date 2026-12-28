"""P14i Phase B: corrected evidence table, Spearman correlations, and
consistency checks across all 9 policies (the original 7 plus the 2
position-bias arms). Fixes Phase A's `consistency_check` bug (it used
UNCLIPPED `split_corpus_means` for its signed paired-difference analysis
while the headline correlation column was clip-then-average) by sourcing the
corrected, consistently-clipped `split_corpus_mean_clipped` from the
corrected two-fold scorer, and by directly asserting the paired-diff-equals-
diff-of-means identity on real data (not just in a unit test).

Reports Spearman TWICE: restricted to the original 7 policies (direct
comparison against Phase A's reported 0.179 two-fold-clipped correlation)
and separately across all 9. Adds the 4th, fresh consistency pair
(position-bias Arm B vs Arm A) using the exact same recipe as the other 3,
no special-casing.
"""
import json

import numpy as np
from scipy.stats import spearmanr

from scripts.eval.p14i_b_common import (
    PHASE_A_PER_CORPUS_DIR,
    PHASE_B_PER_CORPUS_DIR,
    POLICIES_7_ORIGINAL,
    POLICIES_9,
    resolve_per_corpus_path,
)
from scripts.eval.p14i_build_manifest import MAUVE_KNOWN

OUT_PATH = "outputs/p14i/phase_b_reward/evidence_table.json"

CONSISTENCY_PAIRS = [
    ("native", "step0", "planner_change"),
    ("transformer_step1000", "transformer_step2000", "training_drift"),
    ("mlp_step600", "mlp_step1000", "training_drift"),
    # Fresh, 4th pair -- same fixed recipe as the other 3, no special-casing.
    # B has higher real MAUVE (0.76948 vs 0.70756), listed first.
    ("posbias_b_alpha0.15", "posbias_a_alpha0", "position_bias"),
]

GROUP_SIZE = 8


def within_group_reward_spread(records, seed=0):
    rewards = [r["reward"] for r in records if r.get("available")]
    n = len(rewards)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    stds = []
    for start in range(0, n - n % GROUP_SIZE, GROUP_SIZE):
        group = [rewards[i] for i in order[start:start + GROUP_SIZE]]
        stds.append(float(np.std(group)))
    return float(np.mean(stds)) if stds else None


def load_policy_row(policy):
    with open(f"{PHASE_B_PER_CORPUS_DIR}/{policy}/twofold_summary.json") as f:
        tf = json.load(f)
    with open(f"{PHASE_B_PER_CORPUS_DIR}/{policy}/rolling_summary.json") as f:
        roll = json.load(f)
    with open(resolve_per_corpus_path(policy, "reconstructed_reward.json")) as f:
        rr = json.load(f)
    records = rr["records"]
    avail = [r for r in records if r.get("available")]
    mean_nll = float(np.mean([r["mean_nll"] for r in avail]))
    mean_h = float(np.mean([r["h"] for r in avail]))
    return {
        "policy": policy,
        "mauve": MAUVE_KNOWN[policy],
        "twofold_clipped": tf["mean_R_dist_clipped"],
        "twofold_raw": tf["mean_R_dist_raw"],
        "rolling_clipped": roll["mean_R_dist_clipped"],
        "rolling_raw": roll["mean_R_dist_raw"],
        "split_corpus_mean_clipped": tf["split_corpus_mean_clipped"],
        "split_mean_std_clipped": tf["split_mean_std_clipped"],
        "raw_cluster_kl_vs_real": tf["raw_cluster_kl_vs_real"],
        "negative_raw_cluster_kl": -tf["raw_cluster_kl_vs_real"],
        "fraction_clipped_twofold": tf["fraction_clipped"]["total"],
        "fraction_clipped_rolling": roll["fraction_clipped"]["total"],
        "gpt2_small_neg_nll": -mean_nll,
        "mean_entropy_h": mean_h,
        "reconstructed_p14g_reward": rr["mean_reward"],
        "within_group_reward_spread": within_group_reward_spread(records),
    }


def spearman_vs_mauve(rows, key):
    mauve_vals = [r["mauve"] for r in rows]
    key_vals = [r[key] for r in rows]
    rho, p = spearmanr(mauve_vals, key_vals)
    return {"rho": float(rho), "p_value": float(p), "n": len(rows)}


def consistency_check(rows_by_policy, policy_a, policy_b, tag):
    a_splits = rows_by_policy[policy_a]["split_corpus_mean_clipped"]
    b_splits = rows_by_policy[policy_b]["split_corpus_mean_clipped"]
    diffs = [a - b for a, b in zip(a_splits, b_splits)]

    mean_corpus_a = sum(a_splits) / len(a_splits)
    mean_corpus_b = sum(b_splits) / len(b_splits)
    mean_paired_diff = sum(diffs) / len(diffs)
    diff_of_corpus_means = mean_corpus_a - mean_corpus_b
    assert abs(mean_paired_diff - diff_of_corpus_means) < 1e-9, (
        f"{tag}: mean(paired diff)={mean_paired_diff} != diff(corpus means)={diff_of_corpus_means} "
        f"for {policy_a} vs {policy_b}"
    )

    return {
        "tag": tag, "policy_a": policy_a, "policy_b": policy_b,
        "mauve_a": MAUVE_KNOWN[policy_a], "mauve_b": MAUVE_KNOWN[policy_b],
        "diffs_per_split": diffs,
        "mean_diff": float(np.mean(diffs)), "std_diff": float(np.std(diffs)),
        "fraction_favorable_sign": float(np.mean([1.0 if d > 0 else 0.0 for d in diffs])),
        "mauve_favors_a": MAUVE_KNOWN[policy_a] > MAUVE_KNOWN[policy_b],
        "paired_diff_equals_mean_diff_check_passed": True,
    }


def main():
    rows = [load_policy_row(p) for p in POLICIES_9]
    rows_by_policy = {r["policy"]: r for r in rows}
    rows_7 = [r for r in rows if r["policy"] in POLICIES_7_ORIGINAL]

    score_keys = [
        "twofold_raw", "twofold_clipped", "rolling_raw", "rolling_clipped",
        "negative_raw_cluster_kl", "gpt2_small_neg_nll", "mean_entropy_h", "reconstructed_p14g_reward",
    ]
    spearman_7 = {k: spearman_vs_mauve(rows_7, k) for k in score_keys}
    spearman_9 = {k: spearman_vs_mauve(rows, k) for k in score_keys}

    consistency = [consistency_check(rows_by_policy, a, b, tag) for a, b, tag in CONSISTENCY_PAIRS]

    out = {
        "policies": rows,
        "spearman_vs_mauve_descriptive_n7_original": spearman_7,
        "spearman_vs_mauve_descriptive_n9_all": spearman_9,
        "consistency_checks": consistency,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {OUT_PATH}")

    print("\n{:22s} {:>8s} {:>10s} {:>10s} {:>10s} {:>10s} {:>8s} {:>10s}".format(
        "policy", "MAUVE", "2fold_clip", "2fold_raw", "roll_clip", "roll_raw", "-KL", "reward"))
    for r in rows:
        print("{:22s} {:8.3f} {:10.4f} {:10.4f} {:10.4f} {:10.4f} {:8.4f} {:10.4f}".format(
            r["policy"], r["mauve"], r["twofold_clipped"], r["twofold_raw"],
            r["rolling_clipped"], r["rolling_raw"], r["negative_raw_cluster_kl"], r["reconstructed_p14g_reward"]))

    print("\nSpearman vs MAUVE (descriptive, n=7 original, direct Phase A comparison -- was 0.179 for twofold_clipped):")
    for k, v in spearman_7.items():
        print(f"  {k}: rho={v['rho']:.3f} p={v['p_value']:.3f}")

    print("\nSpearman vs MAUVE (descriptive, n=9 all):")
    for k, v in spearman_9.items():
        print(f"  {k}: rho={v['rho']:.3f} p={v['p_value']:.3f}")

    print("\nConsistency checks (corrected, clipped split means):")
    for c in consistency:
        print(f"  [{c['tag']}] {c['policy_a']} vs {c['policy_b']}: mean_diff={c['mean_diff']:.4f} "
              f"frac_favorable={c['fraction_favorable_sign']:.2f} mauve_favors_a={c['mauve_favors_a']}")


if __name__ == "__main__":
    main()
