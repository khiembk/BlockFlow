"""P14i Phase A: formal MLP-vs-Transformer equivalence check for position-bias
checkpoints, direct extension of `p14h_step0_equivalence_check.py`'s pattern
(same 8 fixed seeds, same recording closure, now also passing `r` through to
`compute_adaptive_logits`/`sample_adaptive_action` since position-bias
calibration needs it). Hard precondition before any bulk GPU dispatch: once
this passes, production generation for Arms A/B dispatches the MLP
architecture only (Transformer is proven redundant, not run), per the plan's
compute-saving consequence of this exact proof.

P14i Phase C reuses `check_pair` (already fully generic) unchanged to verify
2 new arms (alpha=0.30, 0.50) via `--pairs`, without re-checking Arms A/B
(whose checkpoints are unchanged, already verified in Phase A) -- `--alpha-b`
is now optional so a Phase-C-only invocation can omit it entirely.
"""
import argparse
import json
import os

import torch

from scripts.eval.p14f_acceptance_probe_step400 import load_policy
from src.rl.setflow_checkpoint import load_frozen_setflow_generator
from src.rl.setflow_rollout import run_local_adaptive_episode

GENERATOR_CHECKPOINT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
H = 85
W = 16
BASE_SEED = 2815860
N_SEEDS = 8


def _make_recording_action_fn(policy, trace_sink):
    def action_fn(scalars, token_embeds, b, H_, A, r, n, rng, eligible_positions=None):
        logits = policy.compute_adaptive_logits(
            token_embeds, scalars, b, H_, A, n, eligible_positions=eligible_positions, r=r,
        )
        mask, logprob = policy.sample_adaptive_action(
            scalars, token_embeds, b, H_, A, r, n, rng, eligible_positions=eligible_positions,
        )
        trace_sink.append({
            "r": r, "n": n, "A": A, "b": b,
            "eligible_positions": list(eligible_positions),
            "logits": logits.detach().clone(), "mask": mask.detach().clone(),
        })
        return mask, logprob

    return action_fn


def check_pair(mlp_ckpt, transformer_ckpt, device, model, token_embed_dim, tag, out_dir):
    policy_mlp, use_ext_mlp, emb_mlp = load_policy(mlp_ckpt, token_embed_dim)
    policy_t, use_ext_t, emb_t = load_policy(transformer_ckpt, token_embed_dim)
    assert use_ext_mlp == use_ext_t and emb_mlp == emb_t

    for p, head_attr in [(policy_mlp, "head"), (policy_t, "head_t")]:
        head = getattr(p, head_attr)
        assert torch.all(head.weight == 0) and torch.all(head.bias == 0), f"{tag}: {head_attr} not zero-init"
        assert torch.equal(p.position_bias, p.bias_init), f"{tag}: position_bias != bias_init at init"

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
        logits_match = masks_match = True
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
            "rounds_match": rounds_match, "logits_match": logits_match, "masks_match": masks_match, "ok": seed_ok,
        })
        print(f"[{tag}] seed={seed} ok={seed_ok}")

    report = {
        "tag": tag, "mlp_checkpoint": mlp_ckpt, "transformer_checkpoint": transformer_ckpt,
        "H": H, "W": W, "base_seed": BASE_SEED, "n_seeds": N_SEEDS, "all_ok": all_ok, "per_seed": results,
    }
    out_path = f"{out_dir}/posbias_equivalence_{tag}.json"
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[{tag}] all_ok={all_ok}, wrote {out_path}")
    return all_ok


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
                         help="legacy Phase A behavior: checks a_alpha0 + b_alpha<value>. "
                              "Omit for a Phase-C-only invocation that must not re-check Arms A/B.")
    parser.add_argument("--pairs", nargs="+", default=None,
                         help="tag:alpha pairs to check generically, e.g. c_alpha0.3:0.30 d_alpha0.5:0.50")
    parser.add_argument("--out-dir", default="outputs/p14i/phase_a/verify")
    args = parser.parse_args()
    if args.alpha_b is None and not args.pairs:
        parser.error("at least one of --alpha-b or --pairs is required")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded = load_frozen_setflow_generator(
        checkpoint_path=GENERATOR_CHECKPOINT, config_path=None, expected_batch=130000, device=device,
    )
    model = loaded.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]

    tags_to_check = []
    if args.alpha_b is not None:
        tags_to_check.append(("a_alpha0", 0.0))
        tags_to_check.append((f"b_alpha{args.alpha_b}", args.alpha_b))
    if args.pairs:
        tags_to_check.extend(_parse_pairs(args.pairs))

    all_ok = True
    for tag, alpha in tags_to_check:
        ok = check_pair(
            f"outputs/p14i/mlp/policy_posbias_{tag}.pt", f"outputs/p14i/transformer/policy_posbias_{tag}.pt",
            device, model, token_embed_dim, tag, args.out_dir,
        )
        all_ok = all_ok and ok
    if not all_ok:
        raise SystemExit("POSITION-BIAS EQUIVALENCE CHECK FAILED")
    print("ALL EQUIVALENCE CHECKS PASSED")


if __name__ == "__main__":
    main()
