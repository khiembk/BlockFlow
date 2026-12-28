"""P14i Phase A: build fresh, zero-init position-bias checkpoints for Arms A
(alpha=0) and B (alpha=selected), for both architectures -- used only for the
cross-architecture equivalence check (`p14i_posbias_equivalence_check.py`).
Production generation dispatches MLP-only once equivalence is confirmed (see
plan Part 2e). Copies P14g's exact hyperparameters, `use_budget_prior=False`,
`position_bias_enabled=True`. Asserts zero-init heads and
`position_bias == bias_init` before saving -- these checkpoints have never
been trained, so this must hold by construction.
"""
import argparse
import hashlib
import json
import os

import torch

from src.rl.budget_mask_policy import BudgetMaskPolicy

NUM_SCALAR_FEATURES = 15
FEATURE_NAMES = (
    "top1_prob", "normalized_entropy", "top_two_margin", "bounded_log_confidence",
    "absolute_position_norm", "position_relative_to_frontier_norm", "global_unresolved_fraction",
    "window_fill_fraction", "rounds_remaining_fraction", "budget_fraction", "remaining_budget_fraction",
    "mandatory_window_fraction", "early_confidence_call4", "early_confidence_call8", "early_confidence_call12",
)
TOKEN_EMBED_DIM = 768  # P11 LM1B 150M generator's vocab_embed dim (emb_off: zero-but-present slot for MLP)
GENERATOR_CKPT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
ARCH_HPARAMS = {
    "mlp": {"hidden_dim": 218, "residual_blocks": 2},
    "transformer": {"hidden_dim": 128, "transformer_blocks": 2, "transformer_heads": 4, "transformer_ffn_dim": 512},
}
OUT_DIR = "outputs/p14i"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_one(architecture: str, alpha: float, tag: str):
    hparams = ARCH_HPARAMS[architecture]
    policy = BudgetMaskPolicy(
        token_embed_dim=TOKEN_EMBED_DIM, num_scalar_features=NUM_SCALAR_FEATURES,
        architecture=architecture, use_budget_prior=False,
        position_bias_enabled=True, position_bias_init_alpha=alpha, position_bias_len=16,
        **hparams,
    )
    policy.eval()

    head = policy.head if architecture == "mlp" else policy.head_t
    assert torch.all(head.weight == 0.0) and torch.all(head.bias == 0.0), "head not zero-init"
    assert torch.equal(policy.position_bias, policy.bias_init), "position_bias != bias_init at init"

    feature_schema = {
        "num_scalar_features": NUM_SCALAR_FEATURES, "feature_names": FEATURE_NAMES,
        "length_norm": 127, "h_norm": 64.0, "embedding_enabled": False,
        "architecture": architecture, **hparams,
        "use_budget_prior": False, "position_bias_enabled": True,
        "position_bias_init_alpha": alpha, "position_bias_len": 16,
    }
    resolved_config = {
        "policy": {
            "architecture": architecture, "window": 16, "rollout_mode": "local_adaptive",
            "mask_distribution": "feasible_bernoulli", "embedding_enabled": False,
            "use_budget_prior": False, "position_bias_enabled": True, "position_bias_init_alpha": alpha,
            "use_extended_scalars": True, "dropout": 0.0, "num_heads": 4, "num_layers": 1, **hparams,
        }
    }
    ckpt = {
        "policy_state_dict": policy.state_dict(), "global_step": 0,
        "generator_checkpoint_path": GENERATOR_CKPT, "generator_checkpoint_sha256": sha256_file(GENERATOR_CKPT),
        "feature_schema": feature_schema, "resolved_config": resolved_config,
    }
    out_dir = f"{OUT_DIR}/{architecture}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/policy_posbias_{tag}.pt"
    torch.save(ckpt, out_path)
    print(f"wrote {out_path} (architecture={architecture}, alpha={alpha})")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha-b", type=float, required=True, help="selected positive alpha for Arm B")
    args = parser.parse_args()

    paths = {}
    for architecture in ["mlp", "transformer"]:
        paths[(architecture, "a_alpha0")] = build_one(architecture, 0.0, "a_alpha0")
        paths[(architecture, f"b_alpha{args.alpha_b}")] = build_one(architecture, args.alpha_b, f"b_alpha{args.alpha_b}")

    manifest = {f"{a}_{tag}": p for (a, tag), p in paths.items()}
    manifest["alpha_b"] = args.alpha_b
    with open(f"{OUT_DIR}/position_bias_checkpoints_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {OUT_DIR}/position_bias_checkpoints_manifest.json")


if __name__ == "__main__":
    main()
