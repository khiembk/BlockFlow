"""P14i Phase B: two-fold cross-validated density-ratio scoring, corrected.

Fixes Phase A's clipping-order bug (`scripts/eval/p14i_score_corpus_twofold.py`):
there, `split_corpus_means` was built from RAW, UNCLIPPED `log(P[k]/Q[k])`
values while the headline `mean_R_dist_clipped` clipped each per-sample draw
before averaging -- two different quantities computed via diverging code
paths, silently inconsistent. Here, EVERY individual raw score is clipped
immediately after computing it, before any storage or averaging. Raw and
clipped aggregates are both kept, consistently, at every level (per-sample,
per-split, corpus).

Same 10-seeded-500/500-split mechanism as Phase A (confirmed correct): for
each seed, shuffle into two halves, each half's `Q` is estimated from the
OTHER half, each sample is scored exactly once per seed (whichever half it's
NOT the history for) -- 10 total scores per sample across the 10 seeds, not
20 (Phase A's docstring claim of "20" was simply wrong; the counting logic
itself needed no change).

Estimator unchanged (isolates the data correction, per the task):
  P[k] = (real_count[k]+1)/(N_real+64)
  Q[k] = (history_count[k]+1)/(N_history+64)
  raw(x) = log(P[cluster(x)]/Q[cluster(x)])
  R_dist(x) = clip(raw(x), -2, 2)
"""
import argparse
import json
import math
import os
from collections import Counter

import numpy as np

from scripts.eval.p14i_b_common import (
    MANIFEST_PATH,
    N_CLUSTERS,
    PHASE_B_FEATURES_DIR,
    REAL_P_PATH,
    assign_clusters,
    get_or_verify_features,
    load_cluster_model,
)
from src.rl.budget_rewards import Gpt2SmallScorer
from src.rl.density_features import extract_last_token_hidden_batch

N_SPLITS = 10
OUT_DIR = "outputs/p14i/phase_b_reward/per_corpus"
CLIP_LO, CLIP_HI = -2.0, 2.0


def clip(v):
    return max(CLIP_LO, min(CLIP_HI, v))


def two_fold_score(clusters, P, n_splits=N_SPLITS):
    n = len(clusters)
    assert n % 2 == 0
    half = n // 2
    per_sample_raw = [[] for _ in range(n)]
    per_sample_clipped = [[] for _ in range(n)]
    split_corpus_mean_raw = []
    split_corpus_mean_clipped = []
    occupancy_reports = []
    n_below_lo = n_above_hi = n_total_scores = 0

    for seed in range(n_splits):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        half_a, half_b = perm[:half], perm[half:]
        split_raw_vals, split_clipped_vals = [], []
        for hist_half, score_half in [(half_a, half_b), (half_b, half_a)]:
            hist_clusters = clusters[hist_half]
            counts = Counter(hist_clusters.tolist())
            Q = [(counts.get(k, 0) + 1) / (len(hist_half) + N_CLUSTERS) for k in range(N_CLUSTERS)]
            n_occupied = sum(1 for k in range(N_CLUSTERS) if counts.get(k, 0) > 0)
            occupancy_reports.append({"seed": seed, "n_occupied_of_64": n_occupied,
                                        "empty_cluster_fraction": 1 - n_occupied / N_CLUSTERS})
            for idx in score_half:
                k = int(clusters[idx])
                raw = math.log(P[k] / Q[k])
                clipped = clip(raw)
                per_sample_raw[idx].append(raw)
                per_sample_clipped[idx].append(clipped)
                split_raw_vals.append(raw)
                split_clipped_vals.append(clipped)
                n_total_scores += 1
                if raw < CLIP_LO:
                    n_below_lo += 1
                elif raw > CLIP_HI:
                    n_above_hi += 1
        split_corpus_mean_raw.append(sum(split_raw_vals) / len(split_raw_vals))
        split_corpus_mean_clipped.append(sum(split_clipped_vals) / len(split_clipped_vals))

    fraction_clipped = {
        "below_lo": n_below_lo / n_total_scores, "above_hi": n_above_hi / n_total_scores,
        "total": (n_below_lo + n_above_hi) / n_total_scores,
    }
    return {
        "per_sample_raw": per_sample_raw, "per_sample_clipped": per_sample_clipped,
        "split_corpus_mean_raw": split_corpus_mean_raw, "split_corpus_mean_clipped": split_corpus_mean_clipped,
        "occupancy_reports": occupancy_reports, "fraction_clipped": fraction_clipped,
    }


def raw_cluster_kl(clusters, P):
    n = len(clusters)
    counts = Counter(clusters.tolist())
    Q_full = [(counts.get(k, 0) + 1) / (n + N_CLUSTERS) for k in range(N_CLUSTERS)]
    kl = sum(q * math.log(q / p) for q, p in zip(Q_full, P) if q > 0)
    return kl, Q_full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    model = load_cluster_model()
    with open(REAL_P_PATH) as f:
        P = json.load(f)["P"]
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)["policies"]

    scorer = Gpt2SmallScorer(device=args.device, model_name="gpt2")
    policies = args.policies or list(manifest.keys())

    for policy in policies:
        entry = manifest[policy]
        if entry["format"] != "json":
            print(f"{policy}: SKIP (format={entry['format']})")
            continue
        features, _ = get_or_verify_features(policy, entry["path"], scorer, extract_last_token_hidden_batch)
        clusters = assign_clusters(model, features)
        n_unassigned = int((clusters < 0).sum())
        valid_mask = clusters >= 0
        clusters_valid = clusters[valid_mask]

        n_valid = len(clusters_valid)
        if n_valid % 2 == 1:
            clusters_valid = clusters_valid[:-1]
            n_valid -= 1

        result = two_fold_score(clusters_valid, P)
        kl, Q_full = raw_cluster_kl(clusters_valid, P)

        mean_per_sample_raw = [sum(s) / len(s) for s in result["per_sample_raw"]]
        mean_per_sample_clipped = [sum(s) / len(s) for s in result["per_sample_clipped"]]
        mean_R_dist_raw = sum(mean_per_sample_raw) / len(mean_per_sample_raw)
        mean_R_dist_clipped = sum(mean_per_sample_clipped) / len(mean_per_sample_clipped)

        # Consistency invariant: averaging per-sample (1000 means of 10 splits
        # each) must equal averaging per-split (10 means of 1000 samples
        # each) -- same 10,000 underlying clipped values, grouped two ways.
        mean_via_splits = sum(result["split_corpus_mean_clipped"]) / len(result["split_corpus_mean_clipped"])
        assert abs(mean_R_dist_clipped - mean_via_splits) < 1e-9, (
            f"{policy}: per-sample vs per-split clipped mean mismatch: "
            f"{mean_R_dist_clipped} vs {mean_via_splits}"
        )

        summary = {
            "policy": policy, "n_total_records": len(clusters), "n_unassigned": n_unassigned,
            "n_scored": n_valid,
            "mean_R_dist_clipped": mean_R_dist_clipped,
            "mean_R_dist_raw": mean_R_dist_raw,
            "split_corpus_mean_clipped": result["split_corpus_mean_clipped"],
            "split_corpus_mean_raw": result["split_corpus_mean_raw"],
            "split_mean_std_clipped": float(np.std(result["split_corpus_mean_clipped"])),
            "split_mean_std_raw": float(np.std(result["split_corpus_mean_raw"])),
            "fraction_clipped": result["fraction_clipped"],
            "raw_cluster_kl_vs_real": kl,
            "Q_full": Q_full,
            "occupancy_by_half": result["occupancy_reports"],
        }
        os.makedirs(f"{OUT_DIR}/{policy}", exist_ok=True)
        with open(f"{OUT_DIR}/{policy}/twofold_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(f"{OUT_DIR}/{policy}/twofold_scores.json", "w") as f:
            json.dump({"policy": policy, "per_sample_raw": mean_per_sample_raw,
                       "per_sample_clipped": mean_per_sample_clipped}, f, indent=2)
        print(f"{policy}: mean_R_dist(clipped)={mean_R_dist_clipped:.4f} raw={mean_R_dist_raw:.4f} "
              f"KL={kl:.4f} frac_clipped={result['fraction_clipped']['total']:.3f} unassigned={n_unassigned}")


if __name__ == "__main__":
    main()
