"""P14i Phase B: shared helpers for the corrected (packed-data) cluster model
and per-corpus artifact resolution, used by both the two-fold and rolling
scorers plus the evidence-table/GRPO-sensitivity builders. Centralizing this
here avoids duplicating the cluster-loading/assignment logic across scripts.
"""
import os

import numpy as np

N_CLUSTERS = 64
PCA_KMEANS_PATH = "outputs/p14i/phase_b_reward/pca_kmeans/pca_kmeans_k64.npz"
REAL_P_PATH = "outputs/p14i/phase_b_reward/pca_kmeans/real_cluster_frequencies_P.json"
MANIFEST_PATH = "outputs/p14i/phase_b_reward/manifest_9policy.json"
PHASE_B_PER_CORPUS_DIR = "outputs/p14i/phase_b_reward/per_corpus"
PHASE_A_PER_CORPUS_DIR = "outputs/p14i/phase_a/per_corpus"
PHASE_B_FEATURES_DIR = "outputs/p14i/phase_b_reward/features"
PHASE_A_FEATURES_DIR = "outputs/p14i/phase_a/features"

POLICIES_9 = [
    "native", "step0", "mlp_step600", "transformer_step700",
    "mlp_step1000", "transformer_step1000", "transformer_step2000",
    "posbias_a_alpha0", "posbias_b_alpha0.15",
]
POLICIES_7_ORIGINAL = POLICIES_9[:7]
POLICIES_2_NEW = POLICIES_9[7:]


def load_cluster_model(path=PCA_KMEANS_PATH):
    npz = np.load(path)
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


def resolve_per_corpus_path(policy, filename):
    """7 original policies: reuse Phase A's reconstructed_reward.json
    verbatim (nothing about reward reconstruction was buggy). 2 new arms:
    only exist under Phase B (reconstructed fresh there)."""
    b_path = f"{PHASE_B_PER_CORPUS_DIR}/{policy}/{filename}"
    if os.path.exists(b_path):
        return b_path
    a_path = f"{PHASE_A_PER_CORPUS_DIR}/{policy}/{filename}"
    if os.path.exists(a_path):
        return a_path
    raise FileNotFoundError(f"{filename} not found for policy={policy!r} under Phase A or Phase B")


def get_or_verify_features(policy, corpus_path, scorer, extract_fn):
    """Idempotent: if the Phase B feature cache already exists for this
    policy, loads and returns it directly (no re-extraction, no re-
    verification -- the verification is a one-time event at first
    extraction). Otherwise re-extracts GPT-2-small features fresh into the
    Phase B cache, first verifying (for the 7 original policies only -- the
    2 new arms have no Phase A cache to compare against) that Phase A's
    cached features are reproducible: re-extracts just row 0 and asserts
    np.allclose against the cached row 0, reporting the result either way
    (written to a sidecar JSON, not silently dropped). Cluster ASSIGNMENT is
    always recomputed fresh against the corrected model regardless -- only
    the expensive 768-dim feature extraction is ever candidate for reuse.
    """
    import json

    b_cache_path = f"{PHASE_B_FEATURES_DIR}/corpus_{policy}_n1000.npz"
    a_cache_path = f"{PHASE_A_FEATURES_DIR}/corpus_{policy}_n1000.npz"
    verify_path = f"{PHASE_B_FEATURES_DIR}/corpus_{policy}_verification.json"

    if os.path.exists(b_cache_path):
        cached = np.load(b_cache_path)
        verification = json.load(open(verify_path)) if os.path.exists(verify_path) else {"policy": policy, "cached": True}
        return cached["features"], verification

    with open(corpus_path) as f:
        data = json.load(f)
    texts = data["samples"]

    verification = {"policy": policy, "phase_a_cache_present": os.path.exists(a_cache_path)}
    if os.path.exists(a_cache_path):
        old = np.load(a_cache_path)
        fresh_row0 = extract_fn(scorer, texts[:1])["features"][0]
        old_row0 = old["features"][0]
        if np.all(np.isnan(fresh_row0)) and np.all(np.isnan(old_row0)):
            match = True
        else:
            match = bool(np.allclose(fresh_row0, old_row0, equal_nan=True, atol=1e-4))
        verification["row0_reproducible"] = match
        if not match:
            print(f"WARNING: {policy}: Phase A feature cache row 0 did NOT reproduce -- "
                  f"re-extracting fully regardless (already the default behavior)")

    feat = extract_fn(scorer, texts)
    os.makedirs(PHASE_B_FEATURES_DIR, exist_ok=True)
    np.savez(b_cache_path, features=feat["features"], is_empty=feat["is_empty"], is_truncated=feat["is_truncated"])
    with open(verify_path, "w") as f:
        json.dump(verification, f, indent=2)
    return feat["features"], verification
