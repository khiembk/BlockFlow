"""P14d/P14e section 5 (flow confidence): uses `SetFlow._solve_candidates`'s
confidence-probe instrumentation (no extra network calls, no full-vocab
tensors) against HELD-OUT packed LM1B ground truth to measure whether
intermediate/endpoint flow confidence (top-1 prob, margin, normalized
entropy) actually predicts correctness, and whether confidence saturates.

Protocol note (explicitly NOT the literal Stage-1 `ranked_first_hitting_grid`
reveal order -- that planner's exact schedule was not reimplemented here for
time reasons): clean_ids are the REAL held-out tokens at positions
`[0, k)` (left-to-right prefix reveal, a standard and well-defined
teacher-forced protocol), candidate_positions are the next `W=32` positions.
"Correctness" against the held-out reference token is explicitly a PROXY --
a valid alternative word can legitimately differ from the one reference
token in an unconditional LM, so an exact-match "wrong" answer is not
necessarily a bad one.

P14e fix (see docs/p14e_diagnostic_fixes.md): P14d's per-call "correct"
label compared EACH call's own top1_id against the held-out reference,
then split that SAME call's confidence by its OWN (call-varying) label.
This conflates two different questions -- "is call k already right" and
"does call k's confidence predict what the SOLVE will converge to" -- using
a different target at every call, which makes cross-call comparison
incoherent. P14e computes ONE fixed target per position, from the FINAL
call (`NUM_FLOW_STEPS`) only: `final_match = final_id == ground_truth`.
Every call's confidence is then ranked against this SAME `final_match`
label (AUROC, average precision, positive rate), so "does early confidence
predict the eventual within-this-solve outcome" is answered on a consistent
basis across calls. Per-call reference accuracy (the P14d metric) is kept
as its own, clearly separate field, and a new "stability" metric
(`entry.top1_id == final_id`, i.e. has this call already converged to what
the solve will finalize on, independent of whether that's correct) is
reported separately again -- three distinct questions, never mixed.

The repeated-noise-draw statistic is renamed `modal_vote_share` (P14e):
it measures the fraction of independent noise draws that agree with the
modal (most common) token at a position, not some abstract "agreement".
"""
import argparse
import json
import statistics as st
import sys

import torch
from datasets import load_from_disk

sys.path.insert(0, ".")

from src.rl.setflow_checkpoint import load_frozen_setflow_generator

GENERATOR_CHECKPOINT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
DATASET_PATH = "/scratch/khiem.tran@ad.wsu.edu/blockflow_p14_data/lm1b_test_bs128_packed_setflow.dat"
PROBE_CALLS = {4, 8, 12, 14, 16}
NUM_FLOW_STEPS = 16
W = 32
REVEAL_FRACTIONS = [0.1, 0.3, 0.5, 0.7, 0.9]
NUM_SEQUENCES = 20
NUM_NOISE_DRAWS = 8
NOISE_DRAW_SUBSET = 5  # first N sequences at reveal_fraction=0.5, for the repeated-draw agreement check
DEFAULT_OUTPUT_PATH = "outputs/p14e/metrics/flow_confidence_analysis_corrected.json"


def auroc_and_ap(scores, labels):
    """Rank-based AUROC (Mann-Whitney U, average ranks for ties) and
    average precision (standard step-function definition) of `scores`
    against binary `labels`. Returns `(None, None)` if `labels` is a single
    class (both metrics are UNDEFINED, not zero/one, in that case)."""
    n = len(scores)
    n_pos = sum(1 for lbl in labels if lbl)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None, None

    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # 1-indexed average rank for the tied block
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    rank_sum_pos = sum(ranks[i] for i in range(n) if labels[i])
    auroc = (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    # P14f fix: average precision must process every score TIED at a given
    # threshold together, not one sample at a time. The prior
    # one-at-a-time version updated precision/recall after each tied item
    # individually, making the result depend on the arbitrary order ties
    # happened to be sorted in (Python's stable sort preserves input order
    # within a tie) -- e.g. scores=[0.9,0.9,0.1], labels=[1,0,1] gave 5/6
    # processing the positive-tied item first, but should be 7/12 either
    # way. Batching ties into one threshold step (add all positives and
    # negatives tied at that score before computing precision/recall once)
    # makes AP deterministic and order-independent, matching the standard
    # step-function definition (equivalent to scikit-learn's
    # average_precision_score on tied scores).
    order_desc = sorted(range(n), key=lambda i: -scores[i])
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order_desc[j + 1]] == scores[order_desc[i]]:
            j += 1
        block_pos = sum(1 for k in range(i, j + 1) if labels[order_desc[k]])
        block_neg = (j - i + 1) - block_pos
        tp += block_pos
        fp += block_neg
        precision = tp / (tp + fp)
        recall = tp / n_pos
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j + 1
    return auroc, ap


def new_per_call_accumulators(probe_calls):
    return {
        c: {"top1_prob": [], "margin": [], "normalized_entropy": [], "final_match": [],
            "current_call_correct_proxy": [], "stable_vs_final": []}
        for c in probe_calls
    }


def accumulate_call_data(sink, ground_truth, per_call, num_flow_steps=NUM_FLOW_STEPS):
    """Pure function (no I/O, no model/GPU access): given one `sink` (the
    list of confidence-probe dicts from one `_solve_candidates` call) and
    the real held-out `ground_truth` ids for that solve's candidates,
    updates `per_call` in place with the P14e-corrected three-metric split.
    Testable directly against hand-constructed `sink` entries."""
    by_call = {e["call_idx"]: e for e in sink}
    final_entry = by_call[num_flow_steps]
    final_id = final_entry["top1_id"]
    ground_truth = torch.as_tensor(ground_truth)
    final_match = final_id.eq(ground_truth).tolist()

    for call_idx, entry in by_call.items():
        if call_idx not in per_call:
            continue
        # Assert matching position order across calls -- every call in one
        # `sink` originates from the SAME `_solve_candidates` invocation
        # over the SAME candidate_positions tensor, so this should always
        # hold; asserted rather than assumed.
        assert entry["top1_id"].shape == final_id.shape, (
            f"call {call_idx} has {entry['top1_id'].shape} positions, "
            f"final call {num_flow_steps} has {final_id.shape} -- position order mismatch"
        )

        current_call_correct_proxy = entry["top1_id"].eq(ground_truth).tolist()
        stable_vs_final = entry["top1_id"].eq(final_id).tolist()

        per_call[call_idx]["top1_prob"].extend(entry["top1_prob"].tolist())
        per_call[call_idx]["margin"].extend(entry["margin"].tolist())
        per_call[call_idx]["normalized_entropy"].extend(entry["normalized_entropy"].tolist())
        per_call[call_idx]["final_match"].extend(final_match)
        per_call[call_idx]["current_call_correct_proxy"].extend(current_call_correct_proxy)
        per_call[call_idx]["stable_vs_final"].extend(stable_vs_final)


def summarize_call(call_idx, data):
    probs = data["top1_prob"]
    final_match = data["final_match"]
    n = len(probs)
    auroc, ap = auroc_and_ap(probs, final_match)
    return {
        "call_idx": call_idx,
        "n": n,
        "current_call_reference_accuracy_proxy": (
            st.mean(data["current_call_correct_proxy"]) if data["current_call_correct_proxy"] else None
        ),
        "mean_stability_vs_final_call": st.mean(data["stable_vs_final"]) if data["stable_vs_final"] else None,
        "auroc_confidence_vs_final_match": auroc,
        "average_precision_confidence_vs_final_match": ap,
        "metrics_undefined_single_class": auroc is None,
        "positive_rate_final_match": st.mean(final_match) if final_match else None,
        "mean_top1_prob": st.mean(probs) if probs else None,
        "fraction_top1_prob_ge_0.99": sum(1 for p in probs if p >= 0.99) / n if n else None,
        "fraction_top1_prob_ge_0.999": sum(1 for p in probs if p >= 0.999) / n if n else None,
        "mean_margin": st.mean(data["margin"]) if data["margin"] else None,
        "mean_normalized_entropy": st.mean(data["normalized_entropy"]) if data["normalized_entropy"] else None,
    }


def main():
    parser = argparse.ArgumentParser()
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

    ds = load_from_disk(DATASET_PATH)
    # Rows at a fixed stride, far from index 0 (already used for MAUVE reference subsets), reserved purely for this analysis.
    rows = [ds[i]["input_ids"] for i in range(30000, 30000 + NUM_SEQUENCES * 7, 7)][:NUM_SEQUENCES]
    length = model.length
    assert all(len(r) == length for r in rows)

    per_call = new_per_call_accumulators(PROBE_CALLS)

    for row in rows:
        row_t = torch.tensor(row, device=device, dtype=torch.long)
        for frac in REVEAL_FRACTIONS:
            k = max(1, int(round(frac * (length - 1))))  # positions [0, k) revealed (position 0 is CLS/BOS)
            k = min(k, length - 1 - 1)  # leave at least 1 candidate
            num_candidates = min(W, length - 1 - k)
            if num_candidates <= 0:
                continue
            clean_positions = torch.arange(0, k + 1, device=device).unsqueeze(0)  # includes position 0 (CLS)
            clean_ids = row_t[: k + 1].unsqueeze(0)
            candidate_positions = torch.arange(k + 1, k + 1 + num_candidates, device=device).unsqueeze(0)
            ground_truth = row_t[k + 1 : k + 1 + num_candidates].cpu()

            sink = []
            with torch.no_grad():
                model._solve_candidates(
                    clean_ids, clean_positions, candidate_positions, NUM_FLOW_STEPS,
                    time_schedule="uniform_physical",
                    confidence_probe_calls=PROBE_CALLS, confidence_probe_sink=sink,
                )
            accumulate_call_data(sink, ground_truth, per_call)

    call_summaries = [summarize_call(c, per_call[c]) for c in sorted(PROBE_CALLS)]

    # --- repeated independent noise draws: endpoint confidence vs. modal vote share ---
    noise_results = []
    frac = 0.5
    for row in rows[:NOISE_DRAW_SUBSET]:
        row_t = torch.tensor(row, device=device, dtype=torch.long)
        k = max(1, int(round(frac * (length - 1))))
        num_candidates = min(W, length - 1 - k)
        clean_positions = torch.arange(0, k + 1, device=device).unsqueeze(0)
        clean_ids = row_t[: k + 1].unsqueeze(0)
        candidate_positions = torch.arange(k + 1, k + 1 + num_candidates, device=device).unsqueeze(0)
        ground_truth = row_t[k + 1 : k + 1 + num_candidates].cpu()

        draws = []  # list of (top1_id tensor, top1_prob tensor) at the FINAL call, one per noise draw
        for draw_idx in range(NUM_NOISE_DRAWS):
            torch.manual_seed(900_000 + draw_idx)
            sink = []
            with torch.no_grad():
                model._solve_candidates(
                    clean_ids, clean_positions, candidate_positions, NUM_FLOW_STEPS,
                    time_schedule="uniform_physical",
                    confidence_probe_calls={NUM_FLOW_STEPS}, confidence_probe_sink=sink,
                )
            draws.append((sink[0]["top1_id"], sink[0]["top1_prob"]))

        stacked_ids = torch.stack([d[0] for d in draws])  # (NUM_NOISE_DRAWS, num_candidates)
        stacked_probs = torch.stack([d[1] for d in draws])
        for pos_idx in range(num_candidates):
            votes = stacked_ids[:, pos_idx].tolist()
            modal_id = max(set(votes), key=votes.count)
            modal_vote_share = votes.count(modal_id) / len(votes)
            mean_conf = stacked_probs[:, pos_idx].mean().item()
            noise_results.append({
                "modal_vote_matches_reference_proxy": modal_id == int(ground_truth[pos_idx]),
                "modal_vote_share": modal_vote_share,
                "mean_endpoint_confidence": mean_conf,
            })

    modal_shares = [r["modal_vote_share"] for r in noise_results]
    mean_confs = [r["mean_endpoint_confidence"] for r in noise_results]
    noise_summary = {
        "num_positions_tested": len(noise_results),
        "num_draws_per_position": NUM_NOISE_DRAWS,
        "mean_modal_vote_share": st.mean(modal_shares) if modal_shares else None,
        "mean_endpoint_confidence": st.mean(mean_confs) if mean_confs else None,
        "fraction_where_modal_vote_matches_reference_proxy": (
            sum(r["modal_vote_matches_reference_proxy"] for r in noise_results) / len(noise_results)
            if noise_results else None
        ),
        "note": (
            "modal_vote_share = the fraction of independent noise draws at a position that "
            "agree with that position's MODAL (most common) token -- renamed from P14d's "
            "'draw_agreement_fraction' for precision (P14e). If mean_endpoint_confidence >> "
            "mean_modal_vote_share, the flow endpoint's own softmax probability OVERSTATES how "
            "often independent noise draws actually agree -- i.e. it does not estimate the true "
            "marginal probability over initial noise. 'reference_proxy' = exact match against "
            "the held-out token, an imperfect proxy since a valid alternative word can differ "
            "from the one reference token in an unconditional LM."
        ),
    }

    report = {
        "protocol_note": __doc__.strip().split("\n\n")[1],
        "p14e_fix_note": __doc__.strip().split("\n\n")[2],
        "num_sequences": NUM_SEQUENCES, "reveal_fractions": REVEAL_FRACTIONS, "window": W,
        "per_call_summary": call_summaries,
        "repeated_noise_draw_summary": noise_summary,
    }
    import os
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
