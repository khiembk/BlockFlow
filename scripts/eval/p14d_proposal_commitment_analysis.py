"""P14d/P14e section 5 (proposal vs commitment): runs N episodes directly
against `run_local_adaptive_episode` (not through the summarizing CLI, so
the full per-round `LocalAdaptiveRoundRecord` -- eligible positions,
proposed ids, confidence/margin, mandatory status, policy logit, actual
mask -- is kept) and reports common-token share among PROPOSED vs.
COMMITTED tokens, acceptance RATES by proposed-token category (top100 vs.
other, using the P14d top-100 concentration list) at ALL positions and at
DISCRETIONARY positions only, and selection rates within matched
confidence/frontier-distance/budget-ratio bins.

P14e fix (see docs/p14e_diagnostic_fixes.md): the P14d version's
`acceptance_rate_by_category` and its bin breakdown mixed MANDATORY
positions (idx < r, or every position in a fully-deterministic round --
always committed by construction, independent of token identity) into what
was presented as a measure of the policy's own preference. This inflated
the "accepted" count for whichever category happened to be more common
among mandatory-prefix tokens, which is not a policy decision at all. P14e
separates these:

- `*_all_positions`: the SAME all-inclusive counting P14d reported,
  kept as a purely DESCRIPTIVE statistic (now clearly labeled as including
  mandatory commits, not as a preference estimate).
- `*_discretionary`: counts ONLY positions where `idx >= r` in a round
  where `is_deterministic` is False -- i.e., a position the policy actually
  had a nonzero-probability choice over. This is the correct basis for any
  claim about what the policy "prefers."

P14e also fixes a second bug: the frontier-offset bin previously used the
candidate's INDEX within the per-round eligible array (`idx`) as if it were
a token-position offset from the window frontier. Because `eligible_
positions` can be SPARSE (gaps from already-committed positions), index and
absolute-position offset diverge -- e.g. eligible_positions=[2,5,11], r=1:
only indices 1 and 2 are discretionary, with TRUE offsets from the frontier
(eligible_positions[0]=2) of 5-2=3 and 11-2=9, not 1 and 2. The offset is
now computed as `eligible_positions[idx] - eligible_positions[0]`.

Category labels are `"top100"` (token id in the frequency list) and
`"other"` (everything else) -- `"other"` is NOT a claim that those tokens
are individually rare; the top-100 list itself is unchanged from P14d
(same disjoint LM1B TRAIN calibration shard, see
`outputs/p14d/calibration/top100_concentration_list.json`).

All `*_rate` fields are acceptance RATES (accepted / proposed), never
"odds". The budget-ratio bin label is the literal numeric `b/A` range
(`b`=rounds remaining, `A`=unresolved-position count) -- larger `b/A` means
MORE generation rounds remain per still-unresolved token, not a
loose/tight value judgment.
"""
import argparse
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
DEFAULT_OUTPUT_PATH = "outputs/p14e/metrics/proposal_commitment_analysis_step1500_corrected.json"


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


def budget_ratio_bin(b_over_a):
    """`b`=rounds remaining (inclusive of current), `A`=unresolved-position
    count. Larger `b/A` means more generation rounds remain per still-
    unresolved token -- a purely numeric label, not a tightness/looseness
    judgment (P14e: renamed from `budget_bin`'s loose/medium/tight labels)."""
    if b_over_a >= 0.9:
        return "b/A>=0.90"
    if b_over_a >= 0.5:
        return "b/A=[0.50,0.90)"
    return "b/A<0.50"


def new_stats():
    return {
        "proposed_total": 0,
        "proposed_top100": 0,
        "committed_total": 0,
        "committed_top100": 0,
        # category ("top100"/"other") -> [accepted, proposed], ALL positions (mandatory + discretionary)
        "category_counts_all_positions": defaultdict(lambda: [0, 0]),
        # category -> [accepted, proposed], DISCRETIONARY positions only
        "category_counts_discretionary": defaultdict(lambda: [0, 0]),
        # (confidence_bin, frontier_bin, budget_ratio_bin, category) -> [accepted, proposed], discretionary only
        "joint_bin_counts": defaultdict(lambda: [0, 0]),
        "per_sequence_uncertainty": [],
    }


def process_round(rnd, top100_set, W, stats):
    """Mutates `stats` in place with one round's worth of proposal/
    commitment observations. Pure function (no I/O, no model/GPU access) --
    testable directly against hand-constructed `LocalAdaptiveRoundRecord`
    instances."""
    n = rnd.n
    top1_prob = rnd.scalars[:, 0]
    norm_entropy = rnd.scalars[:, 1]
    A_before = rnd.A_before
    b_before = rnd.b_before
    r = rnd.r
    assert A_before > 0, f"A_before={A_before} must be positive for any round to have executed"

    seq_entropies = []
    for idx in range(n):
        token_id = int(rnd.argmax_ids[idx].item())
        is_top100 = token_id in top100_set
        category = "top100" if is_top100 else "other"
        committed = bool(rnd.mask[idx].item())

        # ---- descriptive totals + all-positions category table (mandatory + discretionary) ----
        stats["proposed_total"] += 1
        stats["proposed_top100"] += int(is_top100)
        if committed:
            stats["committed_total"] += 1
            stats["committed_top100"] += int(is_top100)
        stats["category_counts_all_positions"][category][1] += 1
        if committed:
            stats["category_counts_all_positions"][category][0] += 1

        # ---- discretionary-only policy-preference table ----
        if rnd.is_deterministic or idx < r:
            continue

        seq_entropies.append(float(norm_entropy[idx]))

        offset = rnd.eligible_positions[idx] - rnd.eligible_positions[0]
        key = (
            confidence_bin(float(top1_prob[idx])),
            frontier_bin(offset, W),
            budget_ratio_bin(b_before / A_before),
            category,
        )
        stats["category_counts_discretionary"][category][1] += 1
        stats["joint_bin_counts"][key][1] += 1
        if committed:
            stats["category_counts_discretionary"][category][0] += 1
            stats["joint_bin_counts"][key][0] += 1

    if seq_entropies:
        stats["per_sequence_uncertainty"].append(st.mean(seq_entropies))


def _rate_dict(accepted, proposed):
    return {"accepted": accepted, "proposed": proposed, "rate": accepted / proposed if proposed else None}


def finalize_stats(stats, n_episodes, H, W, base_seed):
    category_all = {cat: _rate_dict(c, t) for cat, (c, t) in stats["category_counts_all_positions"].items()}
    category_discretionary = {
        cat: _rate_dict(c, t) for cat, (c, t) in stats["category_counts_discretionary"].items()
    }

    # Nest joint bins by (confidence, frontier, budget) so the two categories sit side by side for direct comparison.
    nested_bins = defaultdict(dict)
    for (cbin, fbin, bbin, category), (c, t) in stats["joint_bin_counts"].items():
        nested_bins[(cbin, fbin, bbin)][category] = _rate_dict(c, t)
    num_bins_with_both_categories = sum(
        1 for v in nested_bins.values() if "top100" in v and v["top100"]["proposed"] > 0
        and "other" in v and v["other"]["proposed"] > 0
    )
    selection_rate_by_bin = {
        "|".join(k): v for k, v in sorted(nested_bins.items())
    }

    pu = stats["per_sequence_uncertainty"]
    return {
        "n_episodes": n_episodes, "H": H, "W": W, "base_seed": base_seed,
        "descriptive_totals_all_positions": {
            "proposed_top100_fraction": stats["proposed_top100"] / stats["proposed_total"] if stats["proposed_total"] else None,
            "committed_top100_fraction": stats["committed_top100"] / stats["committed_total"] if stats["committed_total"] else None,
            "proposed_total": stats["proposed_total"],
            "committed_total": stats["committed_total"],
        },
        "acceptance_rate_by_category_all_positions": category_all,
        "acceptance_rate_by_category_discretionary": category_discretionary,
        "selection_rate_by_bin_discretionary": selection_rate_by_bin,
        "num_bins_with_both_categories": num_bins_with_both_categories,
        "num_bins_total": len(nested_bins),
        "per_sequence_uncertainty_mean": st.mean(pu) if pu else None,
        "per_sequence_uncertainty_std": st.pstdev(pu) if len(pu) > 1 else None,
        "notes": {
            "rates_not_odds": "Every *_rate field is an acceptance RATE (accepted/proposed), never an odds ratio.",
            "top100_category": (
                "'top100' = token id is in the fixed top-100 non-special WordPiece frequency list built from a "
                "disjoint LM1B TRAIN calibration shard (P14d, outputs/p14d/calibration/top100_concentration_list.json; "
                "unchanged in P14e). 'other' denotes every token NOT in that list -- not a claim those tokens are rare."
            ),
            "budget_ratio": (
                "b = rounds remaining (inclusive of current round), A = count of still-unresolved canvas positions. "
                "Larger b/A means MORE generation rounds remain per unresolved token, a purely numeric label."
            ),
            "all_positions_vs_discretionary": (
                "*_all_positions include BOTH mandatory-prefix commits (idx < r, or every position in a fully-"
                "deterministic round -- always accepted by construction, independent of token identity) AND real "
                "policy choices. *_discretionary excludes every mandatory position and every fully-deterministic "
                "round -- this is the statistic that reflects the policy's actual preference (P14e fix; P14d's "
                "published acceptance_rate_by_category conflated the two)."
            ),
        },
    }


def load_policy(path, token_embed_dim):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    policy = BudgetMaskPolicy(
        token_embed_dim=token_embed_dim, num_scalar_features=ck["feature_schema"]["num_scalar_features"],
        hidden_dim=218, num_layers=1, num_heads=4, dropout=0.0, use_budget_prior=True, residual_blocks=2,
    )
    policy.load_state_dict(ck["policy_state_dict"])
    policy.eval()
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-checkpoint", default="outputs/p14c/adaptive_w32_h32h64_1500/policy_step1500.pt")
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH)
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
    policy = load_policy(args.policy_checkpoint, token_embed_dim)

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
            decode_fn=lambda ids: None, policy_version=1500,
        )
        for rnd in trace.rounds:
            process_round(rnd, top100_set, W, stats)

    report = finalize_stats(stats, N_EPISODES, H, W, BASE_SEED)

    import os
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
