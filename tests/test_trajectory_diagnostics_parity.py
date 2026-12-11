"""P4-0B parity test: the `install_trajectory_diagnostics` hook in
`scripts/eval/trajectory_diagnostics.py` must not change `generate()`'s
output, RNG consumption, or NFE -- it only observes values as a side
effect. Uses the same tiny deterministic-backbone fixture pattern as
`tests/test_blockflow_generate_all_active.py`.
"""

import torch

from scripts.eval.trajectory_diagnostics import TrajectoryLog, install_trajectory_diagnostics
from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig

VOCAB_SIZE = 20
SOURCE_LEN = 3
COMMIT_SIZE = 4
MAX_NEW_TOKENS = COMMIT_SIZE * 3  # 3 full rounds


def _make_model(flow_scope: str, gaussian_logit_residual: bool, seed: int = 0):
    torch.manual_seed(seed)
    length = SOURCE_LEN + MAX_NEW_TOKENS
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": length,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": 16,
        "cond_dim": 16,
        "n_heads": 2,
        "num_layers": 2,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "vocab_size": VOCAB_SIZE,
        "block_size": COMMIT_SIZE,
        "attn_backend": "sdpa",
        "pretrained_model_name_or_path": None,
    }
    tokenization_config = {
        "vocab_size": VOCAB_SIZE,
        "mask_token_id": None,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": None,
        "pad_vocab_size_multiple": None,
    }
    config = AdaptiveBlockFlowConfig(
        commit_size=COMMIT_SIZE,
        sampling_eps=1e-3,
        length=length,
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=tokenization_config,
        attn_backend="sdpa",
        flow_scope=flow_scope,
        gaussian_logit_residual=gaussian_logit_residual,
        evidence_scale=1.0,
        evidence_max_coeff=50.0,
    )
    model = AdaptiveBlockFlow(config, tokenizer=object())
    model.eval()
    return model


def _generate(model, seed, do_sample):
    torch.manual_seed(seed)
    source = torch.randint(2, VOCAB_SIZE, (1, SOURCE_LEN))
    torch.manual_seed(seed)
    return model.generate(
        inputs=source, max_new_tokens=MAX_NEW_TOKENS, num_flow_steps=4, do_sample=do_sample
    )


def _run_case(flow_scope, gaussian_logit_residual, do_sample):
    model = _make_model(flow_scope, gaussian_logit_residual)
    baseline = _generate(model, seed=42, do_sample=do_sample)

    model2 = _make_model(flow_scope, gaussian_logit_residual)
    log = TrajectoryLog()
    with install_trajectory_diagnostics(model2, log):
        with_diag = _generate(model2, seed=42, do_sample=do_sample)

    assert torch.equal(baseline, with_diag), (
        f"diagnostics hook changed generate() output for "
        f"flow_scope={flow_scope!r} gaussian_logit_residual={gaussian_logit_residual} "
        f"do_sample={do_sample}"
    )
    return log


def test_parity_next_block_only_residual_off_greedy():
    _run_case("next_block_only", gaussian_logit_residual=False, do_sample=False)


def test_parity_next_block_only_residual_on_sampled():
    log = _run_case("next_block_only", gaussian_logit_residual=True, do_sample=True)
    # Residual enabled -> corrected should differ from raw at least sometimes.
    assert len(log.records) > 0
    assert any(r.relative_residual_magnitude > 0 for r in log.records)


def test_parity_all_remaining_residual_off_sampled():
    _run_case("all_remaining", gaussian_logit_residual=False, do_sample=True)


def test_diagnostics_off_is_true_noop_when_not_installed():
    """Sanity: without the context manager, `apply_gaussian_evidence_residual`
    is the untouched original -- confirms we aren't leaking a module-level
    patch across test cases."""
    import src.denoiser.blockflow as blockflow_module

    original = blockflow_module.apply_gaussian_evidence_residual
    model = _make_model("next_block_only", gaussian_logit_residual=False)
    log = TrajectoryLog()
    with install_trajectory_diagnostics(model, log):
        assert blockflow_module.apply_gaussian_evidence_residual is not original
    assert blockflow_module.apply_gaussian_evidence_residual is original


def test_rounds_to_record_filters_records():
    model = _make_model("next_block_only", gaussian_logit_residual=True)
    log = TrajectoryLog()
    with install_trajectory_diagnostics(model, log, rounds_to_record={0}):
        _generate(model, seed=42, do_sample=False)
    assert len(log.records) > 0
    assert all(r.round_idx == 0 for r in log.records)


def test_no_nonfinite_values_recorded_on_tiny_model():
    model = _make_model("next_block_only", gaussian_logit_residual=True)
    log = TrajectoryLog()
    with install_trajectory_diagnostics(model, log):
        _generate(model, seed=42, do_sample=True)
    assert len(log.records) > 0
    assert all(r.num_nonfinite == 0 for r in log.records)
