"""P14d section 3: standalone H=85 validation check. Exercises the EXACT
same `_run_validation_sweep` function `train_grpo_setflow_budget.py` uses
during periodic/full checkpoint evals, called directly against frozen,
already-saved P14c policy checkpoints -- no optimizer, no gradient step, no
training loop entered. Confirms:
  (a) the VALIDATION_SMALL/FULL_BASE_SEED dict-indexing fix does not crash
      at H=85 (previously a bare KeyError for any H not in {32, 64});
  (b) the loaded checkpoint's `feature_schema` (length_norm, h_norm) is
      read and asserted, never silently overridden/rescaled for H=85
      extrapolation;
  (c) both "quick" (N=32) and "full" (N=150) validation tags run end-to-end
      at step0 (untrained policy) and step1500 (trained policy).
"""
import importlib.util
import sys

import torch

sys.path.insert(0, ".")

spec = importlib.util.spec_from_file_location("tgsb", "scripts/rl/train_grpo_setflow_budget.py")
tgsb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tgsb)

from scripts.eval.generate_samples_setflow import resolve_special_ids
from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.setflow_checkpoint import load_frozen_setflow_generator

GENERATOR_CHECKPOINT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
RUN_DIR = "outputs/p14c/adaptive_w32_h32h64_1500"
OUTPUT_DIR = "outputs/p14d/h85_validation"
H_TEST = 85
W = 32
EXPECTED_LENGTH_NORM = 127
EXPECTED_H_NORM = 64.0


def load_policy_checkpoint(path, token_embed_dim):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    schema = ck["feature_schema"]
    assert schema["length_norm"] == EXPECTED_LENGTH_NORM, schema
    assert schema["h_norm"] == EXPECTED_H_NORM, schema
    # Matches train_grpo_setflow_budget.py's own policy_kwargs exactly
    # (policy.hidden_dim=218, residual_blocks=2 per configs/rl/grpo_lm1b_local_adaptive.yaml).
    # The policy stays on CPU in training too -- see that script's comment on
    # why (rollout observations are already detached to CPU; the MLP is not
    # the compute bottleneck relative to the 147M-param GPU generator).
    policy = BudgetMaskPolicy(
        token_embed_dim=token_embed_dim,
        num_scalar_features=schema["num_scalar_features"],
        hidden_dim=218,
        num_layers=1,
        num_heads=4,
        dropout=0.0,
        use_budget_prior=True,
        residual_blocks=2,
    )
    policy.load_state_dict(ck["policy_state_dict"])
    policy.eval()
    return policy, schema, ck["seq_idx"]


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded = load_frozen_setflow_generator(
        checkpoint_path=GENERATOR_CHECKPOINT, config_path=None, expected_batch=130000, device=device,
    )
    model = loaded.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = loaded.tokenizer
    special_ids = resolve_special_ids(tokenizer)

    print(f"Generator loaded: sha256={loaded.checkpoint_sha256[:16]}... batch={loaded.batch}")
    print(f"Testing H={H_TEST} (not in legacy {{32, 64}}; requires the P14d seed-helper fix)")

    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]

    for tag_prefix, ckpt_name, step_label in [
        ("step0", "policy_step0.pt", 0),
        ("step1500", "policy_step1500.pt", 1500),
    ]:
        policy, schema, seq_idx = load_policy_checkpoint(f"{RUN_DIR}/{ckpt_name}", token_embed_dim)
        print(f"\n--- {ckpt_name}: feature_schema={schema}, seq_idx={seq_idx} ---")

        small_seeds = [tgsb._resolve_validation_base_seed(H_TEST, tgsb.VALIDATION_SMALL_BASE_SEED) + i for i in range(32)]
        full_seeds = [tgsb._resolve_validation_base_seed(H_TEST, tgsb.VALIDATION_FULL_BASE_SEED) + i for i in range(150)]
        print(f"small_seeds[:3]={small_seeds[:3]}  full_seeds[:3]={full_seeds[:3]}")

        quick_meta, quick_collapse = tgsb._run_validation_sweep(
            model, tokenizer, policy, H_TEST, W, small_seeds, special_ids,
            policy_version=step_label, output_dir=OUTPUT_DIR, tag=f"h85_quick_{tag_prefix}",
            pool=None, num_flow_steps=model.num_flow_steps,
        )
        print(f"quick (N=32): {quick_meta}  collapse_flag={quick_collapse}")

        full_meta, full_collapse = tgsb._run_validation_sweep(
            model, tokenizer, policy, H_TEST, W, full_seeds, special_ids,
            policy_version=step_label, output_dir=OUTPUT_DIR, tag=f"h85_full_{tag_prefix}",
            pool=None, num_flow_steps=model.num_flow_steps,
        )
        print(f"full  (N=150): {full_meta}  collapse_flag={full_collapse}")

        max_possible_nfe = model.num_flow_steps * H_TEST
        print(f"H85 permits at most {max_possible_nfe} calls; quick mean_nfe={quick_meta['mean_nfe']:.1f}, full mean_nfe={full_meta['mean_nfe']:.1f}")

    print("\nH=85 VALIDATION CHECK: NO CRASH, NO TRAINING STARTED.")


if __name__ == "__main__":
    main()
