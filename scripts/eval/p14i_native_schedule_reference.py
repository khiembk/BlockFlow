"""P14i Phase A: GPU-backed, diagnostic-only instrumented replay of an
ALREADY-TRAINED checkpoint (`outputs/p14g/mlp/policy_step600.pt`, chosen
over transformer_step700 since P14h measured a larger training effect
there), to obtain the "actual checkpoint's native schedule" reference for
`scripts/eval/p14i_schedule_simulator.py`'s alpha-selection comparison.
Existing saved N=1000 corpora only store aggregate `action_size_per_round`,
not per-round absolute offsets, so this cannot be recovered from saved
data; simulating it on CPU is also wrong since it requires the real
(non-zero) trained weights the CPU harness deliberately excludes. This
replay is explicitly NOT counted against the 2000-new-sample production
budget -- no decoded text, no scoring, diagnostic only. N=200 seeds drawn
from the start of the already-exercised `BASE_SEED` range (the same seeds
already used to generate this checkpoint's own N=1000 corpus), so this
introduces no new, unvalidated generator behavior.
"""
import json
import os

import torch

from scripts.eval.p14f_acceptance_probe_step400 import load_policy
from src.rl.setflow_checkpoint import load_frozen_setflow_generator
from src.rl.setflow_rollout import run_local_adaptive_episode

CKPT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
POLICY_CKPT = "outputs/p14g/mlp/policy_step600.pt"
H = 85
W = 16
BASE_SEED = 2815860
N_SEEDS = 200
OUT_PATH = "outputs/p14i/phase_a/simulation/native_schedule_reference.json"


def _make_recording_action_fn(policy, trace_sink):
    def action_fn(scalars, token_embeds, b, H_, A, r, n, rng, eligible_positions=None):
        mask, logprob = policy.sample_adaptive_action(
            scalars, token_embeds, b, H_, A, r, n, rng, eligible_positions=eligible_positions,
        )
        trace_sink.append({"E": list(eligible_positions), "r": r, "mask": mask.tolist()})
        return mask, logprob

    return action_fn


def aggregate_metrics(all_schedules):
    total_rounds = 0
    commit_sizes = []
    frontier_hits = 0
    minimal_hits = 0
    total_rounds_for_hitrate = 0
    offsets = []
    for records in all_schedules:
        total_rounds += len(records)
        for rec in records:
            E, r, mask = rec["E"], rec["r"], rec["mask"]
            size = sum(mask)
            commit_sizes.append(size)
            total_rounds_for_hitrate += 1
            if all(mask):
                frontier_hits += 1
            minimal_target = r if r > 0 else 1
            if size == minimal_target:
                minimal_hits += 1
            f = E[0]
            for i, committed in enumerate(mask):
                if committed:
                    offsets.append(E[i] - f)
    n_schedules = len(all_schedules)
    return {
        "n_schedules": n_schedules,
        "mean_rounds": total_rounds / n_schedules,
        "mean_commit_size": sum(commit_sizes) / len(commit_sizes),
        "frontier_hit_rate_full_window": frontier_hits / total_rounds_for_hitrate,
        "minimal_action_hit_rate": minimal_hits / total_rounds_for_hitrate,
        "mean_offset": sum(offsets) / len(offsets),
        "fraction_offset_ge8": sum(1 for o in offsets if o >= 8) / len(offsets),
        "n_committed_positions": len(offsets),
    }


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded = load_frozen_setflow_generator(checkpoint_path=CKPT, config_path=None, expected_batch=130000, device=device)
    model = loaded.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    policy, use_ext, emb = load_policy(POLICY_CKPT, token_embed_dim)

    all_schedules = []
    for i in range(N_SEEDS):
        seed = BASE_SEED + i
        trace_sink = []
        run_local_adaptive_episode(
            model, H=H, W=W, action_fn=_make_recording_action_fn(policy, trace_sink),
            num_flow_steps=model.num_flow_steps, time_schedule="uniform_physical", device=device,
            generator_seed=seed, mask_seed=seed + 3_000_000, decode_fn=lambda ids: None, policy_version=0,
            use_extended_scalars=use_ext, embedding_enabled=emb,
        )
        all_schedules.append(trace_sink)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{N_SEEDS} episodes done")

    metrics = aggregate_metrics(all_schedules)
    print(json.dumps(metrics, indent=2))
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"policy_checkpoint": POLICY_CKPT, "n_seeds": N_SEEDS, "base_seed": BASE_SEED, "metrics": metrics}, f, indent=2)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
