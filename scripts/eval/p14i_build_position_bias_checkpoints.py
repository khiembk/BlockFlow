"""P14i Phase A: build fresh, zero-init position-bias checkpoints for Arms A
(alpha=0) and B (alpha=selected), for both architectures -- used only for the
cross-architecture equivalence check (`p14i_posbias_equivalence_check.py`).
Production generation dispatches MLP-only once equivalence is confirmed (see
plan Part 2e). Copies P14g's exact hyperparameters, `use_budget_prior=False`,
`position_bias_enabled=True`. Asserts zero-init heads and
`position_bias == bias_init` before saving -- these checkpoints have never
been trained, so this must hold by construction.

P14i Phase C reuses `build_one` unchanged to add stronger arms (alpha=0.30,
0.50) via `--extra-pairs`, without rebuilding/touching Arms A/B (which
already exist on disk and must be reused, not regenerated) -- `--alpha-b` is
now optional so a Phase-C-only invocation can omit it entirely.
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


def _parse_pairs(pairs):
    """Parses `"tag:alpha"` strings, e.g. `"c_alpha0.3:0.30"`."""
    parsed = []
    for item in pairs:
        tag, alpha_str = item.split(":", 1)
        parsed.append((tag, float(alpha_str)))
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha-b", type=float, default=None,
                         help="legacy Phase A behavior: (re)builds a_alpha0 + b_alpha<value>. "
                              "Omit for a Phase-C-only invocation that must not touch Arms A/B.")
    parser.add_argument("--extra-pairs", nargs="+", default=None,
                         help="tag:alpha pairs to build IN ADDITION, e.g. c_alpha0.3:0.30 d_alpha0.5:0.50")
    args = parser.parse_args()
    if args.alpha_b is None and not args.extra_pairs:
        parser.error("at least one of --alpha-b or --extra-pairs is required")

    manifest_path = f"{OUT_DIR}/position_bias_checkpoints_manifest.json"
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)

    pairs_to_build = []
    if args.alpha_b is not None:
        pairs_to_build.append(("a_alpha0", 0.0))
        pairs_to_build.append((f"b_alpha{args.alpha_b}", args.alpha_b))
        manifest["alpha_b"] = args.alpha_b
    if args.extra_pairs:
        pairs_to_build.extend(_parse_pairs(args.extra_pairs))

    for architecture in ["mlp", "transformer"]:
        for tag, alpha in pairs_to_build:
            path = build_one(architecture, alpha, tag)
            manifest[f"{architecture}_{tag}"] = path

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
