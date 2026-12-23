"""P14e section 1: regression tests for the corrected acceptance-counting
logic in scripts/eval/p14d_proposal_commitment_analysis.py. Covers a fully
deterministic round, a partially mandatory round, a sparse eligible list
(the frontier-offset bug), joint-bin/category-total consistency, and
invariance of discretionary rates to changes in a forced (mandatory)
token's identity."""
import torch

from scripts.eval.p14d_proposal_commitment_analysis import (
    budget_ratio_bin,
    confidence_bin,
    finalize_stats,
    frontier_bin,
    new_stats,
    process_round,
)
from src.rl.setflow_rollout import LocalAdaptiveRoundRecord

W = 32


def make_round(eligible_positions, r, argmax_ids, mask, top1_probs=None, is_deterministic=None,
                A_before=100, b_before=50, round_idx=0, H=64):
    n = len(eligible_positions)
    if is_deterministic is None:
        is_deterministic = (r >= n) or (n <= 1)
    if top1_probs is None:
        top1_probs = [0.6] * n
    scalars = torch.zeros(n, 12)
    scalars[:, 0] = torch.tensor(top1_probs, dtype=torch.float32)  # top1_prob
    scalars[:, 1] = torch.full((n,), 0.5)  # normalized_entropy
    return LocalAdaptiveRoundRecord(
        round_idx=round_idx,
        eligible_positions=list(eligible_positions),
        r=r,
        n=n,
        A_before=A_before,
        b_before=b_before,
        H=H,
        scalars=scalars,
        token_embeds=torch.zeros(n, 4),
        endpoint_logp_all=torch.zeros(n),
        argmax_ids=torch.tensor(argmax_ids, dtype=torch.long),
        mask=torch.tensor(mask, dtype=torch.bool),
        committed_positions=[p for p, m in zip(eligible_positions, mask) if m],
        old_logprob=torch.tensor(0.0),
        is_deterministic=is_deterministic,
        policy_version=0,
        nfe_delta=16,
    )


TOP100 = {10, 11, 12}  # a small synthetic "top100" set for tests
OTHER = {20, 21, 22}


def test_fully_deterministic_round_excluded_from_discretionary():
    stats = new_stats()
    rnd = make_round(
        eligible_positions=[3, 4], r=0, argmax_ids=[10, 20], mask=[True, True],
        is_deterministic=True,
    )
    process_round(rnd, TOP100, W, stats)
    report = finalize_stats(stats, 1, 64, W, 0)
    assert report["acceptance_rate_by_category_discretionary"] == {}
    assert report["selection_rate_by_bin_discretionary"] == {}
    # all-positions table DOES see both commits (mandatory round, always committed by construction)
    all_pos = report["acceptance_rate_by_category_all_positions"]
    assert all_pos["top100"]["accepted"] == 1 and all_pos["top100"]["proposed"] == 1
    assert all_pos["other"]["accepted"] == 1 and all_pos["other"]["proposed"] == 1


def test_partially_mandatory_round_splits_correctly():
    # r=2, n=5: idx 0,1 mandatory (always committed); idx 2,3,4 discretionary.
    stats = new_stats()
    rnd = make_round(
        eligible_positions=[0, 1, 2, 3, 4], r=2,
        argmax_ids=[10, 20, 11, 21, 12],  # top100, other, top100, other, top100
        mask=[True, True, True, False, True],  # discretionary: idx2 accepted, idx3 rejected, idx4 accepted
        is_deterministic=False,
    )
    process_round(rnd, TOP100, W, stats)
    report = finalize_stats(stats, 1, 64, W, 0)

    disc = report["acceptance_rate_by_category_discretionary"]
    # discretionary top100: idx2 (accepted), idx4 (accepted) -> 2/2
    assert disc["top100"]["proposed"] == 2 and disc["top100"]["accepted"] == 2
    # discretionary other: idx3 (rejected) -> 0/1
    assert disc["other"]["proposed"] == 1 and disc["other"]["accepted"] == 0

    all_pos = report["acceptance_rate_by_category_all_positions"]
    # all positions top100: idx0(mandatory,accepted), idx2(accepted), idx4(accepted) -> 3/3
    assert all_pos["top100"]["proposed"] == 3 and all_pos["top100"]["accepted"] == 3
    # all positions other: idx1(mandatory,accepted), idx3(rejected) -> 1/2
    assert all_pos["other"]["proposed"] == 2 and all_pos["other"]["accepted"] == 1


def test_sparse_eligible_list_frontier_offset_fix():
    # eligible_positions=[2,5,11], r=1: idx0 mandatory; idx1,2 discretionary
    # with TRUE offsets from frontier (eligible_positions[0]=2) of 3 and 9,
    # not the naive index-based offsets of 1 and 2 (the P14d bug).
    stats = new_stats()
    rnd = make_round(
        eligible_positions=[2, 5, 11], r=1,
        argmax_ids=[10, 11, 12],  # all top100, so category never varies across the two discretionary slots
        mask=[True, True, False],
        is_deterministic=False,
        top1_probs=[0.6, 0.6, 0.6],  # same confidence bin for both, so only frontier differs
        A_before=20, b_before=10,
    )
    process_round(rnd, TOP100, W, stats)
    report = finalize_stats(stats, 1, 64, W, 0)

    bins = report["selection_rate_by_bin_discretionary"]
    cbin = confidence_bin(0.6)
    bbin = budget_ratio_bin(10 / 20)
    fbin_offset3 = frontier_bin(3, W)
    fbin_offset9 = frontier_bin(9, W)
    fbin_naive1 = frontier_bin(1, W)
    fbin_naive2 = frontier_bin(2, W)

    # The TRUE offsets (3, 9) must land in DIFFERENT frontier bins at W=32
    # (3/31=0.097 -> near; 9/31=0.290 -> mid), proving the fix is exercised
    # and not accidentally a no-op for this scenario.
    assert fbin_offset3 != fbin_offset9

    key3 = f"{cbin}|{fbin_offset3}|{bbin}"
    key9 = f"{cbin}|{fbin_offset9}|{bbin}"
    assert key3 in bins and key9 in bins
    # Each TRUE-offset bin holds exactly ONE discretionary candidate. Under
    # the P14d bug (naive index used as offset), BOTH idx1 (naive offset 1)
    # and idx2 (naive offset 2) would land in the same "near" bin as each
    # other (1/31 and 2/31 are both <0.25), giving that bin proposed=2 and
    # losing idx2's true "mid" bin membership entirely -- so a proposed
    # count of exactly 1 in each of the two true bins is the fix's signature.
    assert bins[key3]["top100"]["proposed"] == 1 and bins[key3]["top100"]["accepted"] == 1
    assert bins[key9]["top100"]["proposed"] == 1 and bins[key9]["top100"]["accepted"] == 0
    assert fbin_naive1 == "near(0-25%)" and fbin_naive2 == "near(0-25%)"  # sanity: both naive offsets WOULD collide


def test_joint_bin_totals_equal_discretionary_category_totals():
    stats = new_stats()
    rounds = [
        make_round([0, 1, 2, 3], 1, [10, 20, 11, 21], [True, True, False, True], is_deterministic=False,
                   top1_probs=[0.95, 0.6, 0.3, 0.99], A_before=30, b_before=15),
        make_round([5, 6, 7], 0, [20, 10, 21], [False, True, False], is_deterministic=False,
                   top1_probs=[0.4, 0.92, 0.1], A_before=10, b_before=9),
        make_round([8, 9], 0, [11, 22], [True, False], is_deterministic=True),  # fully deterministic -- excluded
    ]
    for rnd in rounds:
        process_round(rnd, TOP100, W, stats)
    report = finalize_stats(stats, 1, 64, W, 0)

    disc = report["acceptance_rate_by_category_discretionary"]
    bins = report["selection_rate_by_bin_discretionary"]

    for category in ("top100", "other"):
        if category not in disc:
            continue
        bin_accepted = sum(v[category]["accepted"] for v in bins.values() if category in v)
        bin_proposed = sum(v[category]["proposed"] for v in bins.values() if category in v)
        assert bin_accepted == disc[category]["accepted"]
        assert bin_proposed == disc[category]["proposed"]


def test_changing_forced_token_identity_leaves_discretionary_rates_unchanged():
    def build(mandatory_token_id):
        stats = new_stats()
        rnd = make_round(
            eligible_positions=[0, 1, 2, 3], r=1,
            argmax_ids=[mandatory_token_id, 20, 11, 21],
            mask=[True, True, False, True],
            is_deterministic=False,
            top1_probs=[0.9, 0.6, 0.3, 0.99], A_before=30, b_before=15,
        )
        process_round(rnd, TOP100, W, stats)
        return finalize_stats(stats, 1, 64, W, 0)

    report_top100_forced = build(10)   # mandatory idx0 is a top100 token
    report_other_forced = build(20)    # mandatory idx0 is an "other" token

    assert report_top100_forced["acceptance_rate_by_category_discretionary"] == \
        report_other_forced["acceptance_rate_by_category_discretionary"]
    assert report_top100_forced["selection_rate_by_bin_discretionary"] == \
        report_other_forced["selection_rate_by_bin_discretionary"]

    # but the all-positions table DOES change, since it includes the mandatory position
    assert report_top100_forced["acceptance_rate_by_category_all_positions"] != \
        report_other_forced["acceptance_rate_by_category_all_positions"]


def test_num_bins_with_both_categories():
    stats = new_stats()
    rnd = make_round(
        eligible_positions=[0, 1, 2, 3], r=0,
        argmax_ids=[10, 20, 11, 21],  # top100, other, top100, other -- same bin for all (same confidence/offset)
        mask=[True, False, True, False],
        is_deterministic=False,
        top1_probs=[0.6, 0.6, 0.6, 0.6], A_before=30, b_before=15,
    )
    process_round(rnd, TOP100, W, stats)
    report = finalize_stats(stats, 1, 64, W, 0)
    assert report["num_bins_total"] == 1  # all 4 discretionary candidates share one (confidence, frontier, budget) bin
    assert report["num_bins_with_both_categories"] == 1


def test_rate_fields_use_null_not_zero_for_empty_denominator():
    stats = new_stats()
    rnd = make_round(
        eligible_positions=[0, 1], r=0, argmax_ids=[10, 11], mask=[True, True],
        is_deterministic=False, top1_probs=[0.6, 0.6], A_before=5, b_before=3,
    )
    process_round(rnd, TOP100, W, stats)
    report = finalize_stats(stats, 1, 64, W, 0)
    # "other" category never appears -- must be absent (not a zero-rate placeholder) ...
    assert "other" not in report["acceptance_rate_by_category_discretionary"]
    # ... and every present rate must be a real float, never None, when proposed > 0
    for cat_stats in report["acceptance_rate_by_category_discretionary"].values():
        assert cat_stats["rate"] is not None
