"""P14d section 5 (flow confidence): uses `SetFlow._solve_candidates`'s
confidence-probe instrumentation (no extra network calls, no full-vocab
tensors) against HELD-OUT packed LM1B ground truth to measure whether
intermediate/endpoint flow confidence (top-1 prob, margin, normalized
entropy) actually predicts final-token correctness, and whether confidence
saturates.

Protocol note (explicitly NOT the literal Stage-1 `ranked_first_hitting_grid`
reveal order -- that planner's exact schedule was not reimplemented here for
time reasons): clean_ids are the REAL held-out tokens at positions
`[0, k)` (left-to-right prefix reveal, a standard and well-defined
teacher-forced protocol), candidate_positions are the next `W=32` positions,
and correctness is checked against the REAL held-out token at each
candidate position -- NOT the model's own previously-generated tokens, so
this measures genuine solver accuracy against ground truth, independent of
that ordering-protocol caveat.
"""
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


def main():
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

    # call_idx -> list of (top1_prob, margin, normalized_entropy, correct: bool)
    per_call = {c: {"top1_prob": [], "margin": [], "normalized_entropy": [], "correct": []} for c in PROBE_CALLS}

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
            ground_truth = row_t[k + 1 : k + 1 + num_candidates]

            sink = []
            with torch.no_grad():
                model._solve_candidates(
                    clean_ids, clean_positions, candidate_positions, NUM_FLOW_STEPS,
                    time_schedule="uniform_physical",
                    confidence_probe_calls=PROBE_CALLS, confidence_probe_sink=sink,
                )
            for entry in sink:
                c = entry["call_idx"]
                correct = (entry["top1_id"] == ground_truth.cpu()).tolist()
                per_call[c]["top1_prob"].extend(entry["top1_prob"].tolist())
                per_call[c]["margin"].extend(entry["margin"].tolist())
                per_call[c]["normalized_entropy"].extend(entry["normalized_entropy"].tolist())
                per_call[c]["correct"].extend(correct)

    def summarize(call_idx, data):
        probs = data["top1_prob"]
        correct = data["correct"]
        n = len(probs)
        sorted_probs = sorted(probs)

        def quantile(q):
            idx = min(int(q * (n - 1)), n - 1)
            return sorted_probs[idx]

        # ranking power: mean confidence among correct vs incorrect predictions
        correct_probs = [p for p, c in zip(probs, correct) if c]
        incorrect_probs = [p for p, c in zip(probs, correct) if not c]
        return {
            "call_idx": call_idx,
            "n": n,
            "top1_accuracy": sum(correct) / n if n else None,
            "mean_top1_prob": st.mean(probs) if probs else None,
            "median_top1_prob": quantile(0.5),
            "p10_top1_prob": quantile(0.1),
            "p90_top1_prob": quantile(0.9),
            "fraction_above_0.99": sum(1 for p in probs if p >= 0.99) / n if n else None,
            "fraction_above_0.999": sum(1 for p in probs if p >= 0.999) / n if n else None,
            "mean_confidence_when_correct": st.mean(correct_probs) if correct_probs else None,
            "mean_confidence_when_incorrect": st.mean(incorrect_probs) if incorrect_probs else None,
            "mean_margin": st.mean(data["margin"]) if data["margin"] else None,
            "mean_normalized_entropy": st.mean(data["normalized_entropy"]) if data["normalized_entropy"] else None,
        }

    call_summaries = [summarize(c, per_call[c]) for c in sorted(PROBE_CALLS)]

    # --- repeated independent noise draws: endpoint confidence vs empirical agreement ---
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

        # per-candidate-position: does the mode across draws match ground truth? what fraction of draws agree with the mode?
        stacked_ids = torch.stack([d[0] for d in draws])  # (NUM_NOISE_DRAWS, num_candidates)
        stacked_probs = torch.stack([d[1] for d in draws])
        for pos_idx in range(num_candidates):
            votes = stacked_ids[:, pos_idx].tolist()
            mode_id = max(set(votes), key=votes.count)
            agreement_frac = votes.count(mode_id) / len(votes)
            mean_conf = stacked_probs[:, pos_idx].mean().item()
            noise_results.append({
                "mode_matches_ground_truth": mode_id == int(ground_truth[pos_idx]),
                "draw_agreement_fraction": agreement_frac,
                "mean_endpoint_confidence": mean_conf,
            })

    agreement_fracs = [r["draw_agreement_fraction"] for r in noise_results]
    mean_confs = [r["mean_endpoint_confidence"] for r in noise_results]
    noise_summary = {
        "num_positions_tested": len(noise_results),
        "num_draws_per_position": NUM_NOISE_DRAWS,
        "mean_draw_agreement_fraction": st.mean(agreement_fracs) if agreement_fracs else None,
        "mean_endpoint_confidence": st.mean(mean_confs) if mean_confs else None,
        "fraction_where_mode_matches_ground_truth": sum(r["mode_matches_ground_truth"] for r in noise_results) / len(noise_results) if noise_results else None,
        "note": (
            "If mean_endpoint_confidence >> mean_draw_agreement_fraction, the "
            "flow endpoint's own softmax probability OVERSTATES how often "
            "independent noise draws actually agree -- i.e. it does not "
            "estimate the true marginal probability over initial noise."
        ),
    }

    report = {
        "protocol_note": __doc__.strip().split("\n\n")[1],
        "num_sequences": NUM_SEQUENCES, "reveal_fractions": REVEAL_FRACTIONS, "window": W,
        "per_call_summary": call_summaries,
        "repeated_noise_draw_summary": noise_summary,
    }
    import os
    os.makedirs("outputs/p14d/metrics", exist_ok=True)
    with open("outputs/p14d/metrics/flow_confidence_analysis.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
