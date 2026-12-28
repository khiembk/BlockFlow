"""P14i Phase A: two-fold cross-validated density-ratio scoring, per corpus,
independently. For each of 10 seeded splits: shuffle the corpus's 1000
samples into two 500-sample halves, estimate `Q_k` from one half, score the
OTHER half's samples against the frozen real `P_k`/that half's `Q_k`, swap,
average. Every sample is scored exactly twice per seed (once per swap pass,
always from the half it is NOT a member of) -- 20 scored values total per
sample across the 10 seeds. Never uses MAUVE features/references/values.
"""
import argparse
import json
import math
import os
from collections import Counter

import numpy as np

from src.rl.budget_rewards import Gpt2SmallScorer
from src.rl.density_features import extract_last_token_hidden_batch

PCA_KMEANS_PATH = "outputs/p14i/phase_a/pca_kmeans/pca_kmeans_k64.npz"
REAL_P_PATH = "outputs/p14i/phase_a/pca_kmeans/real_cluster_frequencies_P.json"
MANIFEST_PATH = "outputs/p14i/phase_a/manifest.json"
N_CLUSTERS = 64
N_SPLITS = 10
OUT_DIR = "outputs/p14i/phase_a/per_corpus"


def load_cluster_model():
    npz = np.load(PCA_KMEANS_PATH)
    return {
        "scaler_mean_": npz["scaler_mean_"], "scaler_scale_": npz["scaler_scale_"],
        "pca_components_": npz["pca_components_"], "pca_mean_": npz["pca_mean_"],
        "kmeans_centroids_": npz["kmeans_centroids_"],
    }


def assign_clusters(model, features):
    valid = ~np.isnan(features).any(axis=1)
    clusters = np.full(features.shape[0], -1, dtype=int)
    if valid.any():
        scaled = (features[valid] - model["scaler_mean_"]) / model["scaler_scale_"]
        projected = (scaled - model["pca_mean_"]) @ model["pca_components_"].T
        centroids = model["kmeans_centroids_"]
        dists = ((projected[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        clusters[valid] = dists.argmin(axis=1)
    return clusters


def get_or_compute_features(path, scorer, cache_path):
    if os.path.exists(cache_path):
        npz = np.load(cache_path)
        return npz["features"]
    with open(path) as f:
        data = json.load(f)
    texts = data["samples"]
    feat = extract_last_token_hidden_batch(scorer, texts)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, features=feat["features"], is_empty=feat["is_empty"], is_truncated=feat["is_truncated"])
    return feat["features"]


def two_fold_score(clusters, P, n_splits=N_SPLITS):
    n = len(clusters)
    assert n % 2 == 0
    half = n // 2
    per_sample_scores = [[] for _ in range(n)]  # raw log(P/Q), unclipped
    split_corpus_means = []
    occupancy_reports = []

    for seed in range(n_splits):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        half_a, half_b = perm[:half], perm[half:]
        split_vals = []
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
                per_sample_scores[idx].append(raw)
                split_vals.append(raw)
        split_corpus_means.append(sum(split_vals) / len(split_vals))

    return per_sample_scores, split_corpus_means, occupancy_reports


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
        cache_path = f"outputs/p14i/phase_a/features/corpus_{policy}_n1000.npz"
        features = get_or_compute_features(entry["path"], scorer, cache_path)
        clusters = assign_clusters(model, features)
        n_unassigned = int((clusters < 0).sum())
        valid_mask = clusters >= 0
        clusters_valid = clusters[valid_mask]

        # clip to EVEN count for the two-fold split (drop at most 1 sample if odd after NaN exclusion)
        n_valid = len(clusters_valid)
        if n_valid % 2 == 1:
            clusters_valid = clusters_valid[:-1]
            n_valid -= 1

        per_sample_scores, split_means, occupancy = two_fold_score(clusters_valid, P)
        kl, Q_full = raw_cluster_kl(clusters_valid, P)

        mean_per_sample_raw = [sum(s) / len(s) for s in per_sample_scores]
        mean_per_sample_clipped = [sum(max(-2.0, min(2.0, v)) for v in s) / len(s) for s in per_sample_scores]

        summary = {
            "policy": policy, "n_total_records": len(clusters), "n_unassigned": n_unassigned,
            "n_scored": n_valid,
            "mean_R_dist_clipped": sum(mean_per_sample_clipped) / len(mean_per_sample_clipped),
            "mean_R_dist_unclipped": sum(mean_per_sample_raw) / len(mean_per_sample_raw),
            "split_corpus_means": split_means,
            "split_mean_std": float(np.std(split_means)),
            "raw_cluster_kl_vs_real": kl,
            "Q_full": Q_full,
            "occupancy_by_half": occupancy,
        }
        os.makedirs(f"{OUT_DIR}/{policy}", exist_ok=True)
        with open(f"{OUT_DIR}/{policy}/twofold_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(f"{OUT_DIR}/{policy}/twofold_scores.json", "w") as f:
            json.dump({"policy": policy, "per_sample_raw": mean_per_sample_raw,
                       "per_sample_clipped": mean_per_sample_clipped}, f, indent=2)
        print(f"{policy}: mean_R_dist(clipped)={summary['mean_R_dist_clipped']:.4f} "
              f"KL={kl:.4f} split_std={summary['split_mean_std']:.4f} unassigned={n_unassigned}")


if __name__ == "__main__":
    main()
