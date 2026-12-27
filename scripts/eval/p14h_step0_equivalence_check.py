"""P14h Phase 1: formal step0 equivalence check between the MLP and
Transformer "untrained prior" checkpoints (`outputs/p14g/{mlp,transformer}/policy_step0.pt`).

Both checkpoints' policy heads are exactly zero-initialized (by design, so
the initial policy matches the budget-aware prior exactly regardless of
architecture -- see `BudgetMaskPolicy.__init__`). Decoded-text equivalence
at N=150 is already confirmed on disk; this check verifies the claim at the
tensor level -- identical `compute_adaptive_logits` output, identical
sampled masks, identical committed token IDs -- on 8 fixed seeds, rather
than inferring it from matching decoded text alone. Both full episodes
(one driven by each policy) are run independently so the check also
confirms neither architecture diverges once mask sampling is actually
driven by its own forward pass, not just that a single shared logits call
would agree.
"""
import json
import os
import sys

import torch

sys.path.insert(0, ".")

from scripts.eval.p14f_acceptance_probe_step400 import load_policy
from src.rl.setflow_checkpoint import load_frozen_setflow_generator
from src.rl.setflow_rollout import run_local_adaptive_episode

GENERATOR_CHECKPOINT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
MLP_STEP0 = "outputs/p14g/mlp/policy_step0.pt"
TRANSFORMER_STEP0 = "outputs/p14g/transformer/policy_step0.pt"
H = 85
W = 16
BASE_SEED = 2815860
N_SEEDS = 8
OUTPUT_PATH = "outputs/p14h/phase1/verify/step0_equivalence.json"


def _make_recording_action_fn(policy, trace_sink):
    def action_fn(scalars, token_embeds, b, H_, A, r, n, rng, eligible_positions=None):
        logits = policy.compute_adaptive_logits(
            token_embeds, scalars, b, H_, A, n, eligible_positions=eligible_positions,
        )
        mask, logprob = policy.sample_adaptive_action(
            scalars, token_embeds, b, H_, A, r, n, rng, eligible_positions=eligible_positions,
        )
        trace_sink.append({
            "r": r, "n": n, "A": A, "b": b,
            "eligible_positions": list(eligible_positions),
            "logits": logits.detach().clone(),
            "mask": mask.detach().clone(),
        })
        return mask, logprob

    return action_fn


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded = load_frozen_setflow_generator(
        checkpoint_path=GENERATOR_CHECKPOINT, config_path=None, expected_batch=130000, device=device,
    )
    model = loaded.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]

    policy_mlp, use_ext_mlp, emb_mlp = load_policy(MLP_STEP0, token_embed_dim)
    policy_t, use_ext_t, emb_t = load_policy(TRANSFORMER_STEP0, token_embed_dim)
    assert use_ext_mlp == use_ext_t, f"use_extended_scalars differs: mlp={use_ext_mlp} transformer={use_ext_t}"
    assert emb_mlp == emb_t, f"embedding_enabled differs: mlp={emb_mlp} transformer={emb_t}"

    # Zero-init precondition -- the mechanism that makes equivalence
    # expected in the first place. Fail loudly, before anything else, if
    # this is ever not true (e.g. a future checkpoint saved after one
    # optimizer step snuck in here by mistake).
    assert torch.all(policy_mlp.head.weight == 0) and torch.all(policy_mlp.head.bias == 0), (
        "mlp policy_step0.pt head is not zero-initialized -- not a valid 'untrained prior' checkpoint"
    )
    assert torch.all(policy_t.head_t.weight == 0) and torch.all(policy_t.head_t.bias == 0), (
        "transformer policy_step0.pt head_t is not zero-initialized -- not a valid 'untrained prior' checkpoint"
    )

    results = []
    all_ok = True
    for i in range(N_SEEDS):
        seed = BASE_SEED + i
        mask_seed = seed + 3_000_000
        trace_mlp, trace_t = [], []
        episode_mlp = run_local_adaptive_episode(
            model, H=H, W=W, action_fn=_make_recording_action_fn(policy_mlp, trace_mlp),
            num_flow_steps=model.num_flow_steps, time_schedule="uniform_physical", device=device,
            generator_seed=seed, mask_seed=mask_seed, decode_fn=lambda ids: None, policy_version=0,
            use_extended_scalars=use_ext_mlp, embedding_enabled=emb_mlp,
        )
        episode_t = run_local_adaptive_episode(
            model, H=H, W=W, action_fn=_make_recording_action_fn(policy_t, trace_t),
            num_flow_steps=model.num_flow_steps, time_schedule="uniform_physical", device=device,
            generator_seed=seed, mask_seed=mask_seed, decode_fn=lambda ids: None, policy_version=0,
            use_extended_scalars=use_ext_t, embedding_enabled=emb_t,
        )

        ids_match = episode_mlp.raw_full_ids == episode_t.raw_full_ids
        nfe_match = episode_mlp.actual_nfe == episode_t.actual_nfe
        rounds_match = len(trace_mlp) == len(trace_t)
        logits_match = True
        masks_match = True
        if rounds_match:
            for rm, rt in zip(trace_mlp, trace_t):
                if rm["eligible_positions"] != rt["eligible_positions"] or rm["r"] != rt["r"] or rm["n"] != rt["n"]:
                    rounds_match = False
                    break
                if not torch.equal(rm["logits"], rt["logits"]):
                    logits_match = False
                if not torch.equal(rm["mask"], rt["mask"]):
                    masks_match = False
        seed_ok = ids_match and nfe_match and rounds_match and logits_match and masks_match
        all_ok = all_ok and seed_ok
        results.append({
            "seed": seed, "raw_full_ids_match": ids_match, "nfe_match": nfe_match,
            "num_nondeterministic_rounds_mlp": len(trace_mlp),
            "num_nondeterministic_rounds_transformer": len(trace_t),
            "rounds_match": rounds_match, "logits_match": logits_match, "masks_match": masks_match, "ok": seed_ok,
        })
        print(f"seed={seed} ok={seed_ok} ids_match={ids_match} logits_match={logits_match} masks_match={masks_match}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    report = {
        "generator_checkpoint_path": GENERATOR_CHECKPOINT,
        "generator_checkpoint_sha256": loaded.checkpoint_sha256,
        "mlp_checkpoint": MLP_STEP0, "transformer_checkpoint": TRANSFORMER_STEP0,
        "H": H, "W": W, "base_seed": BASE_SEED, "n_seeds": N_SEEDS,
        "use_extended_scalars": use_ext_mlp, "embedding_enabled": emb_mlp,
        "all_ok": all_ok, "per_seed": results,
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"all_ok": all_ok}, indent=2))
    if not all_ok:
        raise SystemExit("STEP0 EQUIVALENCE CHECK FAILED -- see " + OUTPUT_PATH)


if __name__ == "__main__":
    main()
