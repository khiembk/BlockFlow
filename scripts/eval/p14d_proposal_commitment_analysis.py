"""P14d section 5 (proposal vs commitment): runs N episodes directly against
`run_local_adaptive_episode` (not through the summarizing CLI, so the full
per-round `LocalAdaptiveRoundRecord` -- eligible positions, proposed ids,
confidence/margin, mandatory status, policy logit, actual mask -- is kept)
and reports: common-token share among PROPOSED vs. COMMITTED tokens,
acceptance rate by proposed-token category (common vs. rare, using the
P14d top-100 concentration list), selection odds within matched
confidence/frontier-distance/budget bins, and per-sequence uncertainty.
Deterministic rounds (mandatory, no real policy decision) are excluded from
every preference-estimate statistic.
"""
import json
import statistics as st
import sys
from collections import defaultdict

import torch

sys.path.insert(0, ".")

from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.setflow_checkpoint import load_frozen_setflow_generator
from src.rl.setflow_rollout import run_local_adaptive_episode

GENERATOR_CHECKPOINT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
TOP100_PATH = "outputs/p14d/calibration/top100_concentration_list.json"
H = 64
W = 32
N_EPISODES = 40
BASE_SEED = 1200000


def load_policy(path, token_embed_dim):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    policy = BudgetMaskPolicy(
        token_embed_dim=token_embed_dim, num_scalar_features=ck["feature_schema"]["num_scalar_features"],
        hidden_dim=218, num_layers=1, num_heads=4, dropout=0.0, use_budget_prior=True, residual_blocks=2,
    )
    policy.load_state_dict(ck["policy_state_dict"])
    policy.eval()
    return policy


def confidence_bin(p):
    if p >= 0.99:
        return ">=0.99"
    if p >= 0.9:
        return "0.9-0.99"
    if p >= 0.5:
        return "0.5-0.9"
    return "<0.5"


def frontier_bin(offset, w):
    frac = offset / max(w - 1, 1)
    if frac < 0.25:
        return "near(0-25%)"
    if frac < 0.75:
        return "mid(25-75%)"
    return "far(75-100%)"


def budget_bin(b_over_a):
    if b_over_a >= 0.9:
        return "tight(b/A>=0.9)"
    if b_over_a >= 0.5:
        return "medium(0.5-0.9)"
    return "loose(<0.5)"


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
    policy = load_policy("outputs/p14c/adaptive_w32_h32h64_1500/policy_step1500.pt", token_embed_dim)

    top100 = json.loads(open(TOP100_PATH).read())
    top100_set = set(top100["top_token_ids"])

    proposed_common = 0
    proposed_total = 0
    committed_common = 0
    committed_total = 0

    # category x committed-or-not counts, for acceptance-rate-by-category
    category_counts = defaultdict(lambda: [0, 0])  # [num_committed, num_total]

    # (confidence_bin, frontier_bin, budget_bin) -> [num_committed, num_total], discretionary rounds only
    bin_counts = defaultdict(lambda: [0, 0])

    per_sequence_uncertainty = []  # mean normalized_entropy per episode, discretionary positions only

    def action_fn(scalars, token_embeds, b, H_, A, r, n, rng):
        return policy.sample_adaptive_action(scalars, token_embeds, b, H_, A, r, n, rng)

    for i in range(N_EPISODES):
        seed = BASE_SEED + i
        trace = run_local_adaptive_episode(
            model, H=H, W=W, action_fn=action_fn, num_flow_steps=model.num_flow_steps,
            time_schedule="uniform_physical", device=device,
            generator_seed=seed, mask_seed=seed + 3_000_000,
            decode_fn=lambda ids: None, policy_version=1500,
        )
        seq_entropies = []
        for rnd in trace.rounds:
            n = rnd.n
            top1_prob = rnd.scalars[:, 0]
            margin = rnd.scalars[:, 2]
            norm_entropy = rnd.scalars[:, 1]
            abs_pos_norm = rnd.scalars[:, 4]
            global_unresolved_frac = rnd.scalars[:, 6]  # A/length_norm, constant within round
            budget_frac = rnd.scalars[:, 9]  # H/h_norm -- not what we want; use b/A directly below

            A_before = rnd.A_before
            b_before = rnd.b_before
            r = rnd.r

            for idx in range(n):
                token_id = int(rnd.argmax_ids[idx].item())
                is_common = token_id in top100_set
                proposed_total += 1
                proposed_common += int(is_common)
                committed = bool(rnd.mask[idx].item())
                if committed:
                    committed_total += 1
                    committed_common += int(is_common)

                category_counts["common" if is_common else "rare"][1] += 1
                if committed:
                    category_counts["common" if is_common else "rare"][0] += 1

                if not rnd.is_deterministic and idx >= r:  # discretionary (non-mandatory, real decision) only
                    seq_entropies.append(float(norm_entropy[idx]))
                    cbin = confidence_bin(float(top1_prob[idx]))
                    fbin = frontier_bin(idx, W)
                    bbin = budget_bin(b_before / max(A_before, 1))
                    key = (cbin, fbin, bbin)
                    bin_counts[key][1] += 1
                    if committed:
                        bin_counts[key][0] += 1

        if seq_entropies:
            per_sequence_uncertainty.append(st.mean(seq_entropies))

    report = {
        "n_episodes": N_EPISODES, "H": H, "W": W, "base_seed": BASE_SEED,
        "proposed_common_fraction": proposed_common / proposed_total,
        "committed_common_fraction": committed_common / committed_total,
        "proposed_total": proposed_total, "committed_total": committed_total,
        "acceptance_rate_by_category": {
            cat: {"accepted": c, "total": t, "rate": c / t if t else None}
            for cat, (c, t) in category_counts.items()
        },
        "selection_odds_by_bin": {
            "|".join(k): {"accepted": c, "total": t, "rate": c / t if t else None}
            for k, (c, t) in sorted(bin_counts.items())
        },
        "per_sequence_uncertainty_mean": st.mean(per_sequence_uncertainty) if per_sequence_uncertainty else None,
        "per_sequence_uncertainty_std": st.pstdev(per_sequence_uncertainty) if len(per_sequence_uncertainty) > 1 else None,
    }

    import os
    os.makedirs("outputs/p14d/metrics", exist_ok=True)
    with open("outputs/p14d/metrics/proposal_commitment_analysis_step1500.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
