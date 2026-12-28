"""P14i Phase A: offline GRPO-advantage sensitivity analysis for
`R_combined = R_old + lambda*R_dist`. Imports `group_advantages` DIRECTLY from
`src/rl/grpo.py` (the real production formula) -- no reimplementation. Two
analyses: (1) same-policy groups of 8 (50 seeded draws per corpus), reporting
rank changes / sign flips / near-zero-variance vs the lambda=0 baseline; (2)
mixed-policy stress test, pairing `native` against each lower-MAUVE policy,
4-from-each groups scored against one shared rolling-history pool (250+250,
excluding group members), checking whether lambda>0 reverses which policy's
members rank higher. Includes a runtime assertion that a constant R_dist
(all 8 members land in the same cluster) leaves group_advantages exactly
unchanged -- the "constant penalty cancels under centering" claim, checked
not just claimed. Zero new generation; purely offline.
"""
import json
import math
from collections import Counter

import numpy as np

from p14i_build_manifest import MAUVE_KNOWN
from p14i_score_corpus_twofold import N_CLUSTERS, assign_clusters, load_cluster_model
from src.rl.grpo import group_advantages

PER_CORPUS_DIR = "outputs/p14i/phase_a/per_corpus"
FEATURES_DIR = "outputs/p14i/phase_a/features"
REAL_P_PATH = "outputs/p14i/phase_a/pca_kmeans/real_cluster_frequencies_P.json"
OUT_PATH = "outputs/p14i/phase_a/grpo_sensitivity.json"
OUT_FULL_PATH = "outputs/p14i/phase_a/grpo_sensitivity_full.json"

POLICIES = [
    "native", "step0", "mlp_step600", "transformer_step700",
    "mlp_step1000", "transformer_step1000", "transformer_step2000",
]
LOWER_MAUVE_POLICIES = [p for p in POLICIES if p != "native"]
LAMBDAS = [0, 0.1, 0.25, 0.5, 1]
GROUP_SIZE = 8
N_GROUPS_SAME_POLICY = 50
N_GROUPS_MIXED = 50
HISTORY_HALF = 250


def load_rewards(policy):
    with open(f"{PER_CORPUS_DIR}/{policy}/reconstructed_reward.json") as f:
        rr = json.load(f)
    records = sorted(rr["records"], key=lambda r: r["sample_id"])
    assert all(r["available"] for r in records), f"{policy}: missing reward records"
    return [r["reward"] for r in records]


def load_r_dist_twofold(policy):
    with open(f"{PER_CORPUS_DIR}/{policy}/twofold_scores.json") as f:
        tf = json.load(f)
    return tf["per_sample_clipped"]


def load_clusters(policy, model):
    npz = np.load(f"{FEATURES_DIR}/corpus_{policy}_n1000.npz")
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


def mixed_policy_stress(policy_a, policy_b, clusters_a, clusters_b, rewards_a, rewards_b, P, seed_base=1000):
    n_a, n_b = len(clusters_a), len(clusters_b)
    group_results = []
    reversal_counts = {lam: 0 for lam in LAMBDAS if lam != 0}
    n_constant_cluster_groups = 0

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

        adv0 = group_advantages(r_old)
        mean_adv_a0 = float(np.mean([adv0[j] for j, (tag, _) in enumerate(members) if tag == "a"]))
        mean_adv_b0 = float(np.mean([adv0[j] for j, (tag, _) in enumerate(members) if tag == "b"]))
        prefers_a_lambda0 = mean_adv_a0 > mean_adv_b0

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
            "group": g, "prefers_a_lambda0": bool(prefers_a_lambda0),
            "constant_cluster": is_constant_cluster,
        }
        for lam in LAMBDAS:
            if lam == 0:
                continue
            combined = [ro + lam * rd for ro, rd in zip(r_old, r_dist)]
            advl = group_advantages(combined)
            mean_adv_a = float(np.mean([advl[j] for j, (tag, _) in enumerate(members) if tag == "a"]))
            mean_adv_b = float(np.mean([advl[j] for j, (tag, _) in enumerate(members) if tag == "b"]))
            prefers_a = mean_adv_a > mean_adv_b
            reversed_ = prefers_a != prefers_a_lambda0
            if reversed_:
                reversal_counts[lam] += 1
            row[f"lambda_{lam}"] = {"prefers_a": bool(prefers_a), "reversed_from_lambda0": bool(reversed_)}
        group_results.append(row)

    return {
        "policy_a": policy_a, "policy_b": policy_b,
        "mauve_a": MAUVE_KNOWN[policy_a], "mauve_b": MAUVE_KNOWN[policy_b],
        "n_groups": N_GROUPS_MIXED, "n_constant_cluster_groups": n_constant_cluster_groups,
        "reversal_fraction_by_lambda": {str(lam): reversal_counts[lam] / N_GROUPS_MIXED for lam in LAMBDAS if lam != 0},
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

    print("\nMixed-policy (native vs lower-MAUVE) reversal fraction by lambda:")
    for r in mixed_results:
        print(f"  native(mauve={r['mauve_a']}) vs {r['policy_b']}(mauve={r['mauve_b']}): "
              f"constant_cluster_groups={r['n_constant_cluster_groups']}/{r['n_groups']} "
              f"reversal={r['reversal_fraction_by_lambda']}")


if __name__ == "__main__":
    main()
