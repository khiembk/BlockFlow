"""P14e section 2: regression tests for the corrected confidence-target
logic in scripts/eval/p14d_flow_confidence_analysis.py -- a single
final-call target label used to rank every call's confidence, kept
distinct from per-call reference accuracy and from call-vs-final
stability. Also confirms the underlying confidence-probe instrumentation
still leaves terminal IDs and NFE (network call count) unchanged."""
import pytest
import torch

from scripts.eval.p14d_flow_confidence_analysis import (
    accumulate_call_data,
    auroc_and_ap,
    new_per_call_accumulators,
    summarize_call,
)
from tests._tiny_setflow import make_tiny_setflow
from tests.test_p14d_instrumentation import _make_inputs


def _entry(call_idx, top1_id, top1_prob, margin=None, normalized_entropy=None):
    n = len(top1_id)
    return {
        "call_idx": call_idx,
        "top1_id": torch.tensor(top1_id, dtype=torch.long),
        "top1_prob": torch.tensor(top1_prob, dtype=torch.float32),
        "margin": torch.tensor(margin or [0.1] * n, dtype=torch.float32),
        "normalized_entropy": torch.tensor(normalized_entropy or [0.5] * n, dtype=torch.float32),
    }


def test_call8_and_call16_disagree_every_confidence_column_uses_call16_labels():
    ground_truth = [1, 2, 3, 4]
    # call 8 and call 16 (final) disagree at every position.
    sink = [
        _entry(8, top1_id=[9, 9, 3, 9], top1_prob=[0.2, 0.85, 0.99, 0.1]),
        _entry(16, top1_id=[1, 2, 9, 9], top1_prob=[0.9, 0.3, 0.95, 0.4]),
    ]
    per_call = new_per_call_accumulators({8, 16})
    accumulate_call_data(sink, ground_truth, per_call, num_flow_steps=16)

    final_match = [True, True, False, False]  # [1,2,9,9] vs ground_truth [1,2,3,4]
    assert per_call[8]["final_match"] == final_match
    assert per_call[16]["final_match"] == final_match  # SAME label used for every call -- the P14e fix

    # Per-call reference accuracy and stability must stay DISTINCT from each other and from final_match.
    assert per_call[8]["current_call_correct_proxy"] == [False, False, True, False]  # [9,9,3,9] vs [1,2,3,4]
    assert per_call[8]["stable_vs_final"] == [False, False, False, True]  # [9,9,3,9] vs final [1,2,9,9]
    assert per_call[8]["current_call_correct_proxy"] != per_call[8]["final_match"]
    assert per_call[8]["stable_vs_final"] != per_call[8]["current_call_correct_proxy"]

    summary8 = summarize_call(8, per_call[8])
    summary16 = summarize_call(16, per_call[16])

    # Both calls are ranked against the IDENTICAL final_match label -> identical positive_rate.
    assert summary8["positive_rate_final_match"] == summary16["positive_rate_final_match"] == 0.5

    # For the FINAL call specifically, current-call accuracy collapses to the positive rate
    # (by construction: the final call's own top1_id IS final_id) and stability is trivially 1.0.
    assert summary16["current_call_reference_accuracy_proxy"] == summary16["positive_rate_final_match"]
    assert summary16["mean_stability_vs_final_call"] == 1.0

    # Call 8's accuracy/stability are genuinely different values from call 16's -- the whole
    # point of keeping these as separate metrics rather than collapsing them into one number.
    assert summary8["current_call_reference_accuracy_proxy"] == 0.25
    assert summary8["mean_stability_vs_final_call"] == 0.25
    assert summary8["current_call_reference_accuracy_proxy"] != summary16["current_call_reference_accuracy_proxy"]


def test_auroc_ranks_confidence_against_final_match_correctly():
    scores = [0.2, 0.85, 0.99, 0.1]
    labels = [True, True, False, False]
    auroc, ap = auroc_and_ap(scores, labels)
    # Hand-computed via Mann-Whitney pairs: (0.2,0.99)->0, (0.2,0.1)->1, (0.85,0.99)->0, (0.85,0.1)->1 => 2/4
    assert abs(auroc - 0.5) < 1e-9
    assert ap is not None


# --- P14f section 1: average-precision tie-handling fix -------------------


def test_two_tied_scores_opposite_labels_give_half_either_order():
    auroc1, ap1 = auroc_and_ap([0.5, 0.5], [True, False])
    auroc2, ap2 = auroc_and_ap([0.5, 0.5], [False, True])
    assert abs(auroc1 - 0.5) < 1e-9 and abs(ap1 - 0.5) < 1e-9
    assert abs(auroc2 - 0.5) < 1e-9 and abs(ap2 - 0.5) < 1e-9


def test_spec_tie_example_gives_seven_twelfths():
    # scores=[0.9, 0.9, 0.1], labels=[1, 0, 1] -- the P14d one-at-a-time
    # bug gave 5/6 (or another value) depending on tie-break order; the
    # correct tie-batched AP is 7/12 regardless of internal tie order.
    auroc, ap = auroc_and_ap([0.9, 0.9, 0.1], [True, False, True])
    assert abs(ap - 7 / 12) < 1e-9
    # Reordering the tied pair (same multiset of (score, label) pairs) must not change AP.
    _, ap_reordered = auroc_and_ap([0.9, 0.9, 0.1], [False, True, True])
    assert abs(ap_reordered - 7 / 12) < 1e-9


def test_mixed_ties_match_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    cases = [
        ([0.9, 0.9, 0.9, 0.1, 0.1], [1, 0, 1, 0, 1]),
        ([0.8, 0.6, 0.6, 0.6, 0.2], [1, 1, 0, 0, 0]),
        ([0.3, 0.3, 0.3, 0.3], [1, 0, 1, 0]),
    ]
    for scores, labels in cases:
        auroc, ap = auroc_and_ap(scores, [bool(l) for l in labels])
        sk_ap = sklearn_metrics.average_precision_score(labels, scores)
        sk_auroc = sklearn_metrics.roc_auc_score(labels, scores)
        assert abs(ap - sk_ap) < 1e-9, (scores, labels, ap, sk_ap)
        assert abs(auroc - sk_auroc) < 1e-9, (scores, labels, auroc, sk_auroc)


def test_untied_scores_match_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    scores = [0.95, 0.83, 0.71, 0.62, 0.55, 0.41, 0.33, 0.21, 0.12, 0.05]
    labels = [1, 0, 1, 1, 0, 0, 1, 0, 0, 1]
    auroc, ap = auroc_and_ap(scores, [bool(l) for l in labels])
    assert abs(ap - sklearn_metrics.average_precision_score(labels, scores)) < 1e-9
    assert abs(auroc - sklearn_metrics.roc_auc_score(labels, scores)) < 1e-9


def test_single_class_ap_still_undefined_after_fix():
    auroc, ap = auroc_and_ap([0.9, 0.9, 0.1], [True, True, True])
    assert auroc is None and ap is None


def test_single_class_metrics_are_undefined_not_zero():
    auroc, ap = auroc_and_ap([0.1, 0.5, 0.9], [True, True, True])
    assert auroc is None and ap is None

    per_call = new_per_call_accumulators({16})
    sink = [_entry(16, top1_id=[1, 2, 3], top1_prob=[0.3, 0.6, 0.9])]
    accumulate_call_data(sink, ground_truth=[1, 2, 3], per_call=per_call, num_flow_steps=16)  # all correct -> single class
    summary = summarize_call(16, per_call[16])
    assert summary["auroc_confidence_vs_final_match"] is None
    assert summary["average_precision_confidence_vs_final_match"] is None
    assert summary["metrics_undefined_single_class"] is True


def test_position_order_mismatch_is_asserted():
    per_call = new_per_call_accumulators({8, 16})
    sink = [
        _entry(8, top1_id=[1, 2], top1_prob=[0.5, 0.5]),  # only 2 positions
        _entry(16, top1_id=[1, 2, 3], top1_prob=[0.5, 0.5, 0.5]),  # 3 positions -- mismatched
    ]
    try:
        accumulate_call_data(sink, ground_truth=[1, 2, 3], per_call=per_call, num_flow_steps=16)
        assert False, "expected an AssertionError on position-count mismatch"
    except AssertionError as e:
        assert "position order mismatch" in str(e)


def test_instrumentation_leaves_terminal_ids_and_nfe_unchanged():
    model = make_tiny_setflow(seed=1)
    clean_ids, clean_positions, candidate_positions = _make_inputs(model, seed=2)

    call_count = {"n": 0}
    orig = model.backbone.run_mixed_hidden

    def counting_wrapper(*a, **kw):
        call_count["n"] += 1
        return orig(*a, **kw)

    model.backbone.run_mixed_hidden = counting_wrapper

    torch.manual_seed(42)
    q_disabled = model._solve_candidates(
        clean_ids, clean_positions, candidate_positions, num_flow_steps=4, time_schedule="uniform_physical",
    )
    count_disabled = call_count["n"]

    call_count["n"] = 0
    torch.manual_seed(42)
    sink = []
    q_enabled = model._solve_candidates(
        clean_ids, clean_positions, candidate_positions, num_flow_steps=4, time_schedule="uniform_physical",
        confidence_probe_calls={2, 4}, confidence_probe_sink=sink,
    )
    count_enabled = call_count["n"]

    assert count_disabled == count_enabled == 4, "NFE (network forward-call count) must be unchanged by the probe"
    assert torch.equal(q_disabled.argmax(dim=-1), q_enabled.argmax(dim=-1)), "terminal (argmax) ids must be unchanged by the probe"
    assert torch.equal(q_disabled, q_enabled)
