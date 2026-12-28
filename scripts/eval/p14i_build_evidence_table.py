"""P14i Phase A: build the per-policy evidence table, Spearman correlations
(descriptive only, n=7), and the 3 tagged consistency checks (1 planner-change,
2 training-drift) comparing R_dist's signed, paired, per-split behavior.
Never uses MAUVE to fit anything -- MAUVE values here are the already-known,
hardcoded figures from prior P14g/P14h evaluations, used only as a column to
correlate against, after the fact.
"""
import json

import numpy as np
from scipy.stats import spearmanr

from p14i_build_manifest import MAUVE_KNOWN

PER_CORPUS_DIR = "outputs/p14i/phase_a/per_corpus"
OUT_PATH = "outputs/p14i/phase_a/evidence_table.json"

POLICIES = [
    "native", "step0", "mlp_step600", "transformer_step700",
    "mlp_step1000", "transformer_step1000", "transformer_step2000",
]

CONSISTENCY_PAIRS = [
    ("native", "step0", "planner_change"),
    ("transformer_step1000", "transformer_step2000", "training_drift"),
    ("mlp_step600", "mlp_step1000", "training_drift"),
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
    with open(f"{PER_CORPUS_DIR}/{policy}/twofold_summary.json") as f:
        tf = json.load(f)
    with open(f"{PER_CORPUS_DIR}/{policy}/reconstructed_reward.json") as f:
        rr = json.load(f)
    records = rr["records"]
    avail = [r for r in records if r.get("available")]
    mean_nll = float(np.mean([r["mean_nll"] for r in avail]))
    mean_h = float(np.mean([r["h"] for r in avail]))
    return {
        "policy": policy,
        "mauve": MAUVE_KNOWN[policy],
        "mean_R_dist_clipped": tf["mean_R_dist_clipped"],
        "mean_R_dist_unclipped": tf["mean_R_dist_unclipped"],
        "raw_cluster_kl_vs_real": tf["raw_cluster_kl_vs_real"],
        "split_mean_std": tf["split_mean_std"],
        "split_corpus_means": tf["split_corpus_means"],
        "gpt2_small_neg_nll": -mean_nll,
        "mean_entropy_h": mean_h,
        "reconstructed_p14g_reward": rr["mean_reward"],
        "within_group_reward_spread": within_group_reward_spread(records),
        "n_unassigned_clusters": tf["n_unassigned"],
    }


def spearman_vs_mauve(rows, key):
    mauve_vals = [r["mauve"] for r in rows]
    key_vals = [r[key] for r in rows]
    rho, p = spearmanr(mauve_vals, key_vals)
    return {"rho": float(rho), "p_value": float(p), "n": len(rows)}


def consistency_check(rows_by_policy, policy_a, policy_b, tag):
    a_splits = rows_by_policy[policy_a]["split_corpus_means"]
    b_splits = rows_by_policy[policy_b]["split_corpus_means"]
    diffs = [a - b for a, b in zip(a_splits, b_splits)]
    return {
        "tag": tag, "policy_a": policy_a, "policy_b": policy_b,
        "mauve_a": MAUVE_KNOWN[policy_a], "mauve_b": MAUVE_KNOWN[policy_b],
        "diffs_per_split": diffs,
        "mean_diff": float(np.mean(diffs)), "std_diff": float(np.std(diffs)),
        "fraction_favorable_sign": float(np.mean([1.0 if d > 0 else 0.0 for d in diffs])),
        "mauve_favors_a": MAUVE_KNOWN[policy_a] > MAUVE_KNOWN[policy_b],
    }


def main():
    rows = [load_policy_row(p) for p in POLICIES]
    rows_by_policy = {r["policy"]: r for r in rows}

    score_keys = [
        "mean_R_dist_clipped", "raw_cluster_kl_vs_real", "gpt2_small_neg_nll",
        "mean_entropy_h", "reconstructed_p14g_reward",
    ]
    spearman = {k: spearman_vs_mauve(rows, k) for k in score_keys}

    consistency = [consistency_check(rows_by_policy, a, b, tag) for a, b, tag in CONSISTENCY_PAIRS]

    out = {"policies": rows, "spearman_vs_mauve_descriptive_n7": spearman, "consistency_checks": consistency}
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {OUT_PATH}")

    print("\n{:22s} {:>8s} {:>10s} {:>10s} {:>10s} {:>8s} {:>10s}".format(
        "policy", "MAUVE", "R_dist", "KL", "-NLL", "H", "reward"))
    for r in rows:
        print("{:22s} {:8.3f} {:10.4f} {:10.4f} {:10.4f} {:8.4f} {:10.4f}".format(
            r["policy"], r["mauve"], r["mean_R_dist_clipped"], r["raw_cluster_kl_vs_real"],
            r["gpt2_small_neg_nll"], r["mean_entropy_h"], r["reconstructed_p14g_reward"]))

    print("\nSpearman vs MAUVE (descriptive, n=7):")
    for k, v in spearman.items():
        print(f"  {k}: rho={v['rho']:.3f} p={v['p_value']:.3f}")

    print("\nConsistency checks:")
    for c in consistency:
        print(f"  [{c['tag']}] {c['policy_a']} vs {c['policy_b']}: mean_diff={c['mean_diff']:.4f} "
              f"frac_favorable={c['fraction_favorable_sign']:.2f} mauve_favors_a={c['mauve_favors_a']}")


if __name__ == "__main__":
    main()
