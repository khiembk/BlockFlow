"""P14d section 3 (parity): compares the SERIAL rollout path
(`run_local_adaptive_episode` called directly against the main process's
own GPU-resident model) against the POOLED/worker path
(`ParallelRolloutPool.run_group`, the path actually used during real P14c
training whenever `num_gpus>1`) on the SAME saved H=64 seeds and the SAME
frozen policy checkpoint. Both paths return the raw `LocalAdaptiveEpisodeTrace`
(worker results are never pre-aggregated into the summary record), so every
field -- eligible positions, mandatory prefix r, proposed/argmax ids, masks,
final raw ids, actual NFE, and old_logprob -- is compared directly, round by
round. Traces the first divergence if anything differs.
"""
import sys

import torch

sys.path.insert(0, ".")

from scripts.eval.generate_samples_setflow import resolve_special_ids
from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.parallel_rollout import ParallelRolloutPool
from src.rl.setflow_checkpoint import load_frozen_setflow_generator
from src.rl.setflow_rollout import run_local_adaptive_episode

GENERATOR_CHECKPOINT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
POLICY_CHECKPOINT = "outputs/p14c/adaptive_w32_h32h64_1500/policy_step1500.pt"
H = 64
W = 32
SAVED_SEEDS = [950000, 950001]  # the first 2 of P14c's own saved VALIDATION_SMALL_BASE_SEED[64] seeds


def load_policy(token_embed_dim):
    ck = torch.load(POLICY_CHECKPOINT, map_location="cpu", weights_only=False)
    policy = BudgetMaskPolicy(
        token_embed_dim=token_embed_dim, num_scalar_features=ck["feature_schema"]["num_scalar_features"],
        hidden_dim=218, num_layers=1, num_heads=4, dropout=0.0, use_budget_prior=True, residual_blocks=2,
    )
    policy.load_state_dict(ck["policy_state_dict"])
    policy.eval()
    return policy


def run_serial(model, policy, seed):
    def action_fn(scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=None, _policy=policy):
        return _policy.sample_adaptive_action(
            scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=eligible_positions,
        )

    return run_local_adaptive_episode(
        model, H=H, W=W, action_fn=action_fn, num_flow_steps=model.num_flow_steps,
        time_schedule="uniform_physical", device=next(model.parameters()).device.type,
        generator_seed=seed, mask_seed=seed + 3_000_000,
        decode_fn=lambda ids: None,  # text decode is irrelevant to this trace-level parity check
        policy_version=1500,
    )


def compare_traces(tag, serial, pooled):
    mismatches = []
    if serial.raw_full_ids != pooled.raw_full_ids:
        mismatches.append("raw_full_ids differ")
    if serial.actual_nfe != pooled.actual_nfe:
        mismatches.append(f"actual_nfe differ: serial={serial.actual_nfe} pooled={pooled.actual_nfe}")
    if serial.actual_rounds != pooled.actual_rounds:
        mismatches.append(f"actual_rounds differ: serial={serial.actual_rounds} pooled={pooled.actual_rounds}")
    if len(serial.rounds) != len(pooled.rounds):
        mismatches.append(f"num rounds differ: serial={len(serial.rounds)} pooled={len(pooled.rounds)}")

    first_divergence = None
    for i, (rs, rp) in enumerate(zip(serial.rounds, pooled.rounds)):
        checks = {
            "eligible_positions": rs.eligible_positions == rp.eligible_positions,
            "r": rs.r == rp.r,
            "n": rs.n == rp.n,
            "A_before": rs.A_before == rp.A_before,
            "b_before": rs.b_before == rp.b_before,
            "argmax_ids": torch.equal(rs.argmax_ids, rp.argmax_ids),
            "mask": torch.equal(rs.mask, rp.mask),
            "committed_positions": rs.committed_positions == rp.committed_positions,
            "is_deterministic": rs.is_deterministic == rp.is_deterministic,
            "old_logprob": torch.allclose(rs.old_logprob, rp.old_logprob, atol=1e-6),
            "nfe_delta": rs.nfe_delta == rp.nfe_delta,
        }
        failed = [k for k, ok in checks.items() if not ok]
        if failed and first_divergence is None:
            first_divergence = (i, failed, rs, rp)
        if failed:
            mismatches.append(f"round {i}: {failed}")

    # 127 unique commits, no out-of-window selections, 16 calls/round invariants
    all_committed = [p for r in serial.rounds for p in r.committed_positions]
    assert len(all_committed) == len(set(all_committed)) == 127, f"serial: expected 127 unique commits, got {len(all_committed)} total / {len(set(all_committed))} unique"
    for r in serial.rounds:
        assert r.n <= W, f"round {r.round_idx}: eligible window size {r.n} > W={W}"
        assert r.nfe_delta == 16, f"round {r.round_idx}: nfe_delta={r.nfe_delta}, expected 16"

    print(f"=== {tag}: {'PASS' if not mismatches else 'FAIL'} ===")
    if mismatches:
        print(f"  first divergence: round {first_divergence[0] if first_divergence else '?'}, fields={first_divergence[1] if first_divergence else mismatches}")
        for m in mismatches[:10]:
            print(f"  - {m}")
    else:
        print(f"  {len(serial.rounds)} rounds, {serial.actual_nfe} NFE, 127 unique commits confirmed, all identical.")
    return not mismatches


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
    policy = load_policy(token_embed_dim)
    policy_kwargs = dict(
        token_embed_dim=token_embed_dim, num_scalar_features=12, hidden_dim=218,
        num_layers=1, num_heads=4, dropout=0.0, use_budget_prior=True, residual_blocks=2,
    )

    print("Running SERIAL traces...")
    serial_traces = [run_serial(model, policy, s) for s in SAVED_SEEDS]

    print("Starting pool (1 GPU, 1 worker) for POOLED traces...")
    pool = ParallelRolloutPool(
        num_gpus=1, checkpoint_path=GENERATOR_CHECKPOINT, config_path=None, expected_batch=130000,
        num_flow_steps=model.num_flow_steps, time_schedule="uniform_physical", policy_kwargs=policy_kwargs,
        num_workers=1, rollout_mode="local_adaptive", window=W,
    )
    try:
        policy_state_dict_cpu = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
        seed_pairs = [(s, s + 3_000_000) for s in SAVED_SEEDS]
        pooled_traces = pool.run_group(policy_state_dict_cpu, H, seed_pairs, policy_version=1500)
    finally:
        pool.shutdown()

    all_pass = True
    for seed, st, pt in zip(SAVED_SEEDS, serial_traces, pooled_traces):
        ok = compare_traces(f"seed={seed}", st, pt)
        all_pass = all_pass and ok

    print(f"\nOVERALL: {'ALL PARITY CHECKS PASSED' if all_pass else 'PARITY MISMATCH DETECTED'}")


if __name__ == "__main__":
    main()
