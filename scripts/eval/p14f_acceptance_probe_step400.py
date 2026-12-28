"""P14f: discretionary acceptance-rate-by-category probe (P14e methodology,
reused as-is) on the step400 emb_on/emb_off checkpoints, at their actual
training config (H=85, W=16)."""
import argparse
import json
import sys

import torch

sys.path.insert(0, ".")

from scripts.eval.p14d_proposal_commitment_analysis import finalize_stats, new_stats, process_round
from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.setflow_checkpoint import load_frozen_setflow_generator
from src.rl.setflow_rollout import run_local_adaptive_episode

GENERATOR_CHECKPOINT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
TOP100_PATH = "outputs/p14d/calibration/top100_concentration_list.json"
H = 85
W = 16
N_EPISODES = 40
BASE_SEED = 1500000


def load_policy(path, token_embed_dim):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    schema = ck["feature_schema"]
    policy_cfg = ck.get("resolved_config", {}).get("policy", {})
    # P14g: architecture-aware loading -- `hidden_dim`/`residual_blocks` were
    # previously hardcoded to P14f's MLP shape (218/2), which would silently
    # build the WRONG-shaped policy (and then fail `load_state_dict` with a
    # confusing shape-mismatch error) for any non-P14f checkpoint. Read
    # everything from the checkpoint's own `feature_schema` (falling back to
    # `resolved_config.policy`, then P14f's legacy defaults) instead.
    architecture = schema.get("architecture", policy_cfg.get("architecture", "mlp"))
    # P14i: was previously hardcoded `True` -- any checkpoint that opts into
    # `position_bias_enabled` sets `use_budget_prior=False` (the two are
    # mutually exclusive by `BudgetMaskPolicy.__init__`'s own assertion), so
    # this loader must read the checkpoint's actual value instead of forcing
    # the old default, exactly like every other field here already does.
    use_budget_prior = bool(schema.get("use_budget_prior", policy_cfg.get("use_budget_prior", True)))
    position_bias_enabled = bool(schema.get("position_bias_enabled", policy_cfg.get("position_bias_enabled", False)))
    position_bias_init_alpha = float(schema.get("position_bias_init_alpha", policy_cfg.get("position_bias_init_alpha", 0.0)))
    policy = BudgetMaskPolicy(
        token_embed_dim=token_embed_dim, num_scalar_features=schema["num_scalar_features"],
        hidden_dim=schema.get("hidden_dim", policy_cfg.get("hidden_dim", 218)),
        num_layers=1, num_heads=4, dropout=0.0, use_budget_prior=use_budget_prior,
        residual_blocks=int(policy_cfg.get("residual_blocks", 2)),
        architecture=architecture,
        transformer_blocks=int(schema.get("transformer_blocks", policy_cfg.get("transformer_blocks", 2))),
        transformer_heads=int(schema.get("transformer_heads", policy_cfg.get("transformer_heads", 4))),
        transformer_ffn_dim=int(schema.get("transformer_ffn_dim", policy_cfg.get("transformer_ffn_dim", 512))),
        position_bias_enabled=position_bias_enabled,
        position_bias_init_alpha=position_bias_init_alpha,
    )
    policy.load_state_dict(ck["policy_state_dict"])
    policy.eval()
    use_extended_scalars = schema["num_scalar_features"] > 12
    embedding_enabled = bool(schema.get("embedding_enabled", True))
    return policy, use_extended_scalars, embedding_enabled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-checkpoint", required=True)
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded = load_frozen_setflow_generator(
        checkpoint_path=GENERATOR_CHECKPOINT, config_path=None, expected_batch=130000, device=device,
    )
    model = loaded.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    policy, use_extended_scalars, embedding_enabled = load_policy(args.policy_checkpoint, token_embed_dim)
    print(f"use_extended_scalars={use_extended_scalars} embedding_enabled={embedding_enabled}")

    top100 = json.loads(open(TOP100_PATH).read())
    top100_set = set(top100["top_token_ids"])

    stats = new_stats()

    def action_fn(scalars, token_embeds, b, H_, A, r, n, rng, eligible_positions=None):
        return policy.sample_adaptive_action(
            scalars, token_embeds, b, H_, A, r, n, rng, eligible_positions=eligible_positions,
        )

    for i in range(N_EPISODES):
        seed = BASE_SEED + i
        trace = run_local_adaptive_episode(
            model, H=H, W=W, action_fn=action_fn, num_flow_steps=model.num_flow_steps,
            time_schedule="uniform_physical", device=device,
            generator_seed=seed, mask_seed=seed + 3_000_000,
            decode_fn=lambda ids: None, policy_version=0,
            use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
        )
        for rnd in trace.rounds:
            process_round(rnd, top100_set, W, stats)

    report = finalize_stats(stats, N_EPISODES, H, W, BASE_SEED)
    import os
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["descriptive_totals_all_positions"], indent=2))
    print(json.dumps(report["acceptance_rate_by_category_discretionary"], indent=2))


if __name__ == "__main__":
    main()
