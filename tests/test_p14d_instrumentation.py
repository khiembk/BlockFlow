"""P14d section 5: `SetFlow._solve_candidates`'s optional confidence-probe
instrumentation must be (a) a strict no-op on the returned `q` when
disabled vs. enabled under identical RNG state, (b) never issue an extra
network call, (c) never store a full-vocabulary tensor, and (d) report
sensible per-candidate scalars at exactly the requested call indices."""
import math

import torch

from tests._tiny_setflow import make_tiny_setflow


def _make_inputs(model, seed=0):
    torch.manual_seed(seed)
    num_clean = 3
    num_candidates = 4
    clean_ids = torch.randint(3, model.vocab_size, (1, num_clean))
    clean_positions = torch.arange(num_clean).unsqueeze(0)
    candidate_positions = torch.arange(num_clean, num_clean + num_candidates).unsqueeze(0)
    return clean_ids, clean_positions, candidate_positions


def test_disabled_vs_enabled_identical_output():
    model = make_tiny_setflow(seed=1)
    clean_ids, clean_positions, candidate_positions = _make_inputs(model, seed=2)

    torch.manual_seed(42)
    q_disabled = model._solve_candidates(
        clean_ids, clean_positions, candidate_positions, num_flow_steps=4, time_schedule="uniform_physical",
    )

    torch.manual_seed(42)
    sink = []
    q_enabled = model._solve_candidates(
        clean_ids, clean_positions, candidate_positions, num_flow_steps=4, time_schedule="uniform_physical",
        confidence_probe_calls={2, 4}, confidence_probe_sink=sink,
    )

    assert torch.equal(q_disabled, q_enabled)
    assert len(sink) == 2, "expected exactly 2 probe entries for calls {2, 4}"


def test_probe_fires_at_exact_call_indices():
    model = make_tiny_setflow(seed=1)
    clean_ids, clean_positions, candidate_positions = _make_inputs(model, seed=2)

    sink = []
    model._solve_candidates(
        clean_ids, clean_positions, candidate_positions, num_flow_steps=4, time_schedule="uniform_physical",
        confidence_probe_calls={1, 3}, confidence_probe_sink=sink,
    )
    assert [entry["call_idx"] for entry in sink] == [1, 3]


def test_probe_never_fires_without_calls_arg():
    model = make_tiny_setflow(seed=1)
    clean_ids, clean_positions, candidate_positions = _make_inputs(model, seed=2)
    # confidence_probe_sink given but confidence_probe_calls omitted (None) -- must stay a no-op.
    sink = []
    model._solve_candidates(
        clean_ids, clean_positions, candidate_positions, num_flow_steps=4, time_schedule="uniform_physical",
        confidence_probe_sink=sink,
    )
    assert sink == []


def test_probe_contents_are_scalars_not_full_vocab():
    model = make_tiny_setflow(seed=1)
    clean_ids, clean_positions, candidate_positions = _make_inputs(model, seed=2)
    num_candidates = candidate_positions.shape[-1]

    sink = []
    model._solve_candidates(
        clean_ids, clean_positions, candidate_positions, num_flow_steps=4, time_schedule="uniform_physical",
        confidence_probe_calls={4}, confidence_probe_sink=sink,
    )
    assert len(sink) == 1
    entry = sink[0]
    for key in ("top1_prob", "normalized_entropy", "margin", "top1_id"):
        assert entry[key].shape == (num_candidates,), f"{key} shape {entry[key].shape} is not per-candidate scalar"
        assert entry[key].numel() == num_candidates  # explicitly NOT a (K, V) vocab-sized tensor

    assert (entry["top1_prob"] >= 0).all() and (entry["top1_prob"] <= 1).all()
    assert (entry["margin"] >= 0).all()
    assert (entry["normalized_entropy"] >= 0).all()
    max_normalized_entropy = math.log(model.vocab_size) / math.log(model.vocab_size)
    assert (entry["normalized_entropy"] <= max_normalized_entropy + 1e-5).all()


def test_last_call_probe_margin_consistent_with_returned_q():
    # NOTE: does not compare top1_id against a separately-called q.argmax()
    # -- an untrained toy backbone can produce an exactly-uniform q (every
    # vocab entry tied), where argmax()/topk() tie-breaking order is not
    # guaranteed to agree. Checking margin against the true top-2 gap from
    # the same returned `q` sidesteps that without weakening the check.
    model = make_tiny_setflow(seed=1)
    clean_ids, clean_positions, candidate_positions = _make_inputs(model, seed=2)

    torch.manual_seed(7)
    sink = []
    q = model._solve_candidates(
        clean_ids, clean_positions, candidate_positions, num_flow_steps=4, time_schedule="uniform_physical",
        confidence_probe_calls={4}, confidence_probe_sink=sink,
    )
    sorted_q, _ = torch.sort(q, dim=-1, descending=True)
    expected_margin = (sorted_q[..., 0] - sorted_q[..., 1]).squeeze(0)
    assert torch.allclose(sink[0]["margin"], expected_margin, atol=1e-6)
    assert torch.allclose(sink[0]["top1_prob"], q.max(dim=-1).values.squeeze(0), atol=1e-6)
