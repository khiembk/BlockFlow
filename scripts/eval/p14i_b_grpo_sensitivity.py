"""P14i Phase B: offline GRPO-advantage sensitivity analysis, corrected.

`same_policy_analysis` unchanged in mechanism from Phase A (sources the
corrected, consistently-clipped two-fold scores now). `mixed_policy_stress`
is rewritten per the task's explicit "direction bug" fix: Phase A's
`reversed_from_lambda0` only compared each lambda's preference against the
lambda=0 preference, conflating "the reward changed which policy wins" with
"the reward made the ranking WORSE" -- a sign flip toward the MAUVE-correct
answer is not a bug. Here, the "preferred" policy in a pair is defined by
its REAL, already-known MAUVE score (diagnostic ground truth only, never fit
against), and every group/lambda outcome is classified against both the
lambda=0 baseline AND this ground truth into exactly four buckets:
  - unchanged_right: correct at baseline, still correct with the reward
  - unchanged_wrong: wrong at baseline, still wrong with the reward
  - wrong_to_right:  wrong at baseline, reward makes it correct (BENEFICIAL)
  - right_to_wrong:  correct at baseline, reward makes it wrong (HARMFUL)
plus an explicit `tied` bucket when either comparison has an exact
mean-advantage tie (can occur when `group_advantages` returns all-zeros
under the near-zero-variance floor).

Imports `group_advantages` DIRECTLY from `src/rl/grpo.py` (the real
production formula) -- no reimplementation, unchanged from Phase A. The
centering-cancellation assertion (a constant R_dist, all 8 members in one
cluster, leaves group_advantages exactly unchanged) is also unchanged.
"""
import json
import math
from collections import Counter

import numpy as np

from scripts.eval.p14i_b_common import (
    N_CLUSTERS,
    PHASE_B_PER_CORPUS_DIR,
    PHASE_B_FEATURES_DIR,
    POLICIES_9,
    REAL_P_PATH,
    assign_clusters,
    load_cluster_model,
    resolve_per_corpus_path,
)
from scripts.eval.p14i_build_manifest import MAUVE_KNOWN
from src.rl.grpo import group_advantages

OUT_PATH = "outputs/p14i/phase_b_reward/grpo_sensitivity.json"
OUT_FULL_PATH = "outputs/p14i/phase_b_reward/grpo_sensitivity_full.json"

POLICIES = POLICIES_9
LOWER_MAUVE_POLICIES = [p for p in POLICIES if MAUVE_KNOWN[p] < MAUVE_KNOWN["native"]]
LAMBDAS = [0, 0.1, 0.25, 0.5, 1]
GROUP_SIZE = 8
N_GROUPS_SAME_POLICY = 50
N_GROUPS_MIXED = 50
HISTORY_HALF = 250


def load_rewards(policy):
    with open(resolve_per_corpus_path(policy, "reconstructed_reward.json")) as f:
        rr = json.load(f)
    records = sorted(rr["records"], key=lambda r: r["sample_id"])
    assert all(r["available"] for r in records), f"{policy}: missing reward records"
    return [r["reward"] for r in records]


def load_r_dist_twofold(policy):
    with open(f"{PHASE_B_PER_CORPUS_DIR}/{policy}/twofold_scores.json") as f:
        tf = json.load(f)
    return tf["per_sample_clipped"]


def load_clusters(policy, model):
    npz = np.load(f"{PHASE_B_FEATURES_DIR}/corpus_{policy}_n1000.npz")
    return assign_clusters(model, npz["features"])


def rank_order(vals):
    idx = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0] * len(vals)
    for rank, i in enumerate(idx):
        ranks[i] = rank
    return ranks


def same_policy_analysis(rewards, r_dist, seed_base=0):
    n = len(rewards)
    results = []
    for g in range(N_GROUPS_SAME_POLICY):
        rng = np.random.default_rng(seed_base + g)
        idx = rng.choice(n, size=GROUP_SIZE, replace=False)
        r_old = [rewards[i] for i in idx]
        r_d = [r_dist[i] for i in idx]
        adv0 = group_advantages(r_old)
        rank0 = rank_order(adv0)
        row = {"group": g, "adv_lambda0": adv0}
        for lam in LAMBDAS:
            if lam == 0:
                continue
            combined = [ro + lam * rd for ro, rd in zip(r_old, r_d)]
            advl = group_advantages(combined)
            rankl = rank_order(advl)
            sign_flips = sum(
                1 for a, b in zip(adv0, advl)
                if (a > 0) != (b > 0) and abs(a) > 1e-9 and abs(b) > 1e-9
            )
            row[f"lambda_{lam}"] = {
                "adv": advl, "rank_matches_lambda0": rankl == rank0,
                "n_sign_flips": sign_flips,
                "near_zero_variance": all(v == 0.0 for v in advl),
            }
        results.append(row)
    return results


def classify_outcome(ground_truth_prefers_a, prefers_a_0, tied_0, prefers_a_lam, tied_lam):
    if tied_0 or tied_lam:
        return "tied"
    correct_0 = prefers_a_0 == ground_truth_prefers_a
    correct_lam = prefers_a_lam == ground_truth_prefers_a
    if correct_0 and correct_lam:
        return "unchanged_right"
    if correct_0 and not correct_lam:
        return "right_to_wrong"  # harmful
    if not correct_0 and correct_lam:
        return "wrong_to_right"  # beneficial
    return "unchanged_wrong"


def mixed_policy_stress(policy_a, policy_b, clusters_a, clusters_b, rewards_a, rewards_b, P, seed_base=1000):
    n_a, n_b = len(clusters_a), len(clusters_b)
    ground_truth_prefers_a = MAUVE_KNOWN[policy_a] > MAUVE_KNOWN[policy_b]
    group_results = []
    bucket_counts_by_lambda = {lam: Counter() for lam in LAMBDAS if lam != 0}
    n_constant_cluster_groups = 0
    n_correct_at_baseline = 0

    for g in range(N_GROUPS_MIXED):
        rng = np.random.default_rng(seed_base + g)
        grp_a = rng.choice(n_a, size=4, replace=False)
        grp_b = rng.choice(n_b, size=4, replace=False)
        pool_a = np.array([i for i in range(n_a) if i not in set(grp_a.tolist())])
        pool_b = np.array([i for i in range(n_b) if i not in set(grp_b.tolist())])
        hist_a = rng.choice(pool_a, size=HISTORY_HALF, replace=False)
        hist_b = rng.choice(pool_b, size=HISTORY_HALF, replace=False)

        counts = Counter(clusters_a[hist_a].tolist()) + Counter(clusters_b[hist_b].tolist())
        N_hist = len(hist_a) + len(hist_b)
        Q = {k: (counts.get(k, 0) + 1) / (N_hist + N_CLUSTERS) for k in range(N_CLUSTERS)}

        members = [("a", int(i)) for i in grp_a] + [("b", int(i)) for i in grp_b]
        r_old = [rewards_a[i] if tag == "a" else rewards_b[i] for tag, i in members]
        member_clusters = [int(clusters_a[i]) if tag == "a" else int(clusters_b[i]) for tag, i in members]
        r_dist = [max(-2.0, min(2.0, math.log(P[k] / Q[k]))) for k in member_clusters]
        a_mask = [tag == "a" for tag, _ in members]

        def mean_adv_by_group(advs):
            a_vals = [v for v, is_a in zip(advs, a_mask) if is_a]
            b_vals = [v for v, is_a in zip(advs, a_mask) if not is_a]
            return float(np.mean(a_vals)), float(np.mean(b_vals))

        adv0 = group_advantages(r_old)
        mean_adv_a0, mean_adv_b0 = mean_adv_by_group(adv0)
        tied_0 = mean_adv_a0 == mean_adv_b0
        prefers_a_0 = mean_adv_a0 > mean_adv_b0
        if not tied_0 and prefers_a_0 == ground_truth_prefers_a:
            n_correct_at_baseline += 1

        is_constant_cluster = len(set(member_clusters)) == 1
        if is_constant_cluster:
            n_constant_cluster_groups += 1
            for lam in LAMBDAS:
                combined = [ro + lam * rd for ro, rd in zip(r_old, r_dist)]
                advl = group_advantages(combined)
                assert all(abs(a - b) < 1e-9 for a, b in zip(adv0, advl)), (
                    f"centering-cancellation assertion failed: group {g}, lambda {lam}"
                )

        row = {
            "group": g, "prefers_a_lambda0": bool(prefers_a_0), "tied_lambda0": bool(tied_0),
            "constant_cluster": is_constant_cluster,
        }
        for lam in LAMBDAS:
            if lam == 0:
                continue
            combined = [ro + lam * rd for ro, rd in zip(r_old, r_dist)]
            advl = group_advantages(combined)
            mean_adv_a, mean_adv_b = mean_adv_by_group(advl)
            tied_lam = mean_adv_a == mean_adv_b
            prefers_a = mean_adv_a > mean_adv_b
            bucket = classify_outcome(ground_truth_prefers_a, prefers_a_0, tied_0, prefers_a, tied_lam)
            bucket_counts_by_lambda[lam][bucket] += 1
            row[f"lambda_{lam}"] = {"prefers_a": bool(prefers_a), "tied": bool(tied_lam), "bucket": bucket}
        group_results.append(row)

    return {
        "policy_a": policy_a, "policy_b": policy_b,
        "mauve_a": MAUVE_KNOWN[policy_a], "mauve_b": MAUVE_KNOWN[policy_b],
        "ground_truth_prefers_a": ground_truth_prefers_a,
        "n_groups": N_GROUPS_MIXED, "n_constant_cluster_groups": n_constant_cluster_groups,
        "preference_rate_at_baseline": n_correct_at_baseline / N_GROUPS_MIXED,
        "bucket_counts_by_lambda": {
            str(lam): dict(bucket_counts_by_lambda[lam]) for lam in LAMBDAS if lam != 0
        },
        "preference_rate_by_lambda": {
            str(lam): (bucket_counts_by_lambda[lam]["unchanged_right"] + bucket_counts_by_lambda[lam]["wrong_to_right"]) / N_GROUPS_MIXED
            for lam in LAMBDAS if lam != 0
        },
        "group_results": group_results,
    }


def main():
    model = load_cluster_model()
    with open(REAL_P_PATH) as f:
        P = json.load(f)["P"]

    rewards = {p: load_rewards(p) for p in POLICIES}
    r_dist_twofold = {p: load_r_dist_twofold(p) for p in POLICIES}
    clusters = {p: load_clusters(p, model) for p in POLICIES}

    same_policy_results = {p: same_policy_analysis(rewards[p], r_dist_twofold[p]) for p in POLICIES}

    same_policy_summary = {}
    for p in POLICIES:
        summary = {}
        for lam in LAMBDAS:
            if lam == 0:
                continue
            key = f"lambda_{lam}"
            rows = same_policy_results[p]
            summary[key] = {
                "frac_groups_rank_changed": sum(1 for r in rows if not r[key]["rank_matches_lambda0"]) / N_GROUPS_SAME_POLICY,
                "frac_groups_with_sign_flip": sum(1 for r in rows if r[key]["n_sign_flips"] > 0) / N_GROUPS_SAME_POLICY,
                "frac_groups_near_zero_variance": sum(1 for r in rows if r[key]["near_zero_variance"]) / N_GROUPS_SAME_POLICY,
            }
        same_policy_summary[p] = summary

    mixed_results = [
        mixed_policy_stress("native", p, clusters["native"], clusters[p], rewards["native"], rewards[p], P)
        for p in LOWER_MAUVE_POLICIES
    ]

    out = {
        "lambdas": LAMBDAS, "n_groups_same_policy": N_GROUPS_SAME_POLICY, "n_groups_mixed": N_GROUPS_MIXED,
        "same_policy_summary": same_policy_summary,
        "mixed_policy_stress": [{k: v for k, v in r.items() if k != "group_results"} for r in mixed_results],
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    with open(OUT_FULL_PATH, "w") as f:
        json.dump({"same_policy_full": same_policy_results, "mixed_policy_full": mixed_results}, f, indent=2)
    print(f"wrote {OUT_PATH} and {OUT_FULL_PATH}")

    print("\nSame-policy sensitivity (frac of 50 groups):")
    for p in POLICIES:
        for lam in LAMBDAS:
            if lam == 0:
                continue
            s = same_policy_summary[p][f"lambda_{lam}"]
            print(f"  {p:22s} lambda={lam:<5} rank_changed={s['frac_groups_rank_changed']:.2f} "
                  f"sign_flip={s['frac_groups_with_sign_flip']:.2f} near_zero_var={s['frac_groups_near_zero_variance']:.2f}")

    print("\nMixed-policy (native vs lower-MAUVE) 4-way classification by lambda:")
    for r in mixed_results:
        print(f"  native(mauve={r['mauve_a']}) vs {r['policy_b']}(mauve={r['mauve_b']}): "
              f"baseline_pref_rate={r['preference_rate_at_baseline']:.2f} "
              f"constant_cluster_groups={r['n_constant_cluster_groups']}/{r['n_groups']}")
        for lam_str, buckets in r["bucket_counts_by_lambda"].items():
            print(f"    lambda={lam_str}: {buckets} pref_rate={r['preference_rate_by_lambda'][lam_str]:.2f}")


if __name__ == "__main__":
    main()
