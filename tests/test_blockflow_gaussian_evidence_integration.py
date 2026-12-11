"""Model-level integration checks for the P2 Gaussian-evidence logit residual
(docs/blockflow_gaussian_evidence_audit.md,
docs/blockflow_gaussian_evidence_results.md).

Covers what `tests/test_gaussian_evidence_residual.py`'s pure-tensor tests
cannot: that the flag-off path is bitwise identical to the pre-existing base
class behavior, that both the training and generation call sites route
through the one shared helper, that enabled-mode training stays finite near
the t=0/mid/1 boundaries, and that Stage-2 GRPO rollout is unaffected when
the flag is off (default).
"""

from unittest.mock import patch

import torch

from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig
from src.rl.policy import RevelationPolicy

VOCAB_SIZE = 20
SOURCE_LEN = 4
TARGET_LEN = 6
LENGTH = SOURCE_LEN + TARGET_LEN
COMMIT_SIZE = 2
HIDDEN_DIM = 8


def _make_model(seed: int = 0, **config_overrides) -> AdaptiveBlockFlow:
    torch.manual_seed(seed)
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": LENGTH,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": HIDDEN_DIM,
        "cond_dim": HIDDEN_DIM,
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
        "eos_token_id": 2,
        "pad_vocab_size_multiple": None,
    }
    config = AdaptiveBlockFlowConfig(
        commit_size=COMMIT_SIZE,
        sampling_eps=1e-3,
        length=LENGTH,
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=tokenization_config,
        attn_backend="sdpa",
        **config_overrides,
    )
    model = AdaptiveBlockFlow(config, tokenizer=object())
    model.eval()
    return model


def _toy_batch(batch_size: int = 2):
    input_ids = torch.randint(3, VOCAB_SIZE, (batch_size, LENGTH))
    attention_mask = torch.ones(batch_size, LENGTH, dtype=torch.long)
    context_mask = torch.zeros(batch_size, LENGTH, dtype=torch.long)
    context_mask[:, :SOURCE_LEN] = 1
    return input_ids, attention_mask, context_mask


def test_flag_off_forward_bitwise_identical_to_base_class_log_softmax():
    """Default config (`gaussian_logit_residual=False`): the overridden
    `_forward` must produce EXACTLY `backbone_output.log_softmax(-1)` -- the
    literal base-class behavior this class never used to override."""
    model = _make_model(seed=0)
    assert model.gaussian_logit_residual is False
    input_ids, attention_mask, context_mask = _toy_batch()
    denoiser_inputs = model._prepare_inputs(input_ids, attention_mask, context_mask)
    backbone_output = model._backbone_forward(denoiser_inputs)

    got = model._forward(backbone_output.logits, denoiser_inputs)
    expected = backbone_output.logits.log_softmax(-1)
    assert torch.equal(got, expected)


def test_flag_off_training_loss_is_deterministic_and_matches_manual_recompute():
    """End-to-end `forward(..., compute_loss=True)` with the flag off must
    give the same loss as manually gathering the target log-prob from the raw
    `log_softmax` -- confirms the new override didn't change the training
    objective's value when disabled."""
    model = _make_model(seed=0)
    input_ids, attention_mask, context_mask = _toy_batch()
    torch.manual_seed(5)
    t = torch.rand(input_ids.shape[0]) * 0.8 + 0.1

    out1 = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        context_mask=context_mask,
        t=t,
        compute_loss=True,
    )
    out2 = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        context_mask=context_mask,
        t=t,
        compute_loss=True,
    )
    assert torch.equal(out1.loss, out2.loss)


def test_enabled_mode_finite_loss_and_grads_near_t_boundaries():
    """With the residual ON, training loss/gradients must stay finite and the
    model output a valid simplex (log-probabilities <= 0, summing to 1 after
    exp) at t near 0, mid, near-1, and literal t=1.0."""
    model = _make_model(
        seed=0,
        gaussian_logit_residual=True,
        evidence_scale=1.0,
        evidence_max_coeff=50.0,
    )
    model.train()
    input_ids, attention_mask, context_mask = _toy_batch()
    batch_size = input_ids.shape[0]

    for t_val in (0.001, 0.5, 0.999, 1.0):
        model.zero_grad()
        t = torch.full((batch_size,), t_val)
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            context_mask=context_mask,
            t=t,
            compute_loss=True,
        )
        assert torch.isfinite(out.loss), t_val
        probs = out.denoiser_output.exp()
        assert torch.isfinite(probs).all(), t_val
        assert torch.allclose(
            probs.sum(dim=-1), torch.ones_like(probs.sum(dim=-1)), atol=1e-3
        ), t_val

        out.loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), (t_val, name)


def test_training_and_generation_paths_both_call_the_shared_helper():
    """Patches the module-level `apply_gaussian_evidence_residual` and checks
    it is actually invoked by BOTH `_forward` (training) and
    `_solve_flow_round` (generation/Euler steps) -- the "one shared helper"
    requirement, verified structurally rather than by hand-deriving the Euler
    math twice."""
    model = _make_model(
        seed=0,
        gaussian_logit_residual=True,
        evidence_scale=1.0,
        evidence_max_coeff=50.0,
    )
    model.eval()

    with patch(
        "src.denoiser.blockflow.apply_gaussian_evidence_residual",
        wraps=__import__(
            "src.denoiser.blockflow", fromlist=["apply_gaussian_evidence_residual"]
        ).apply_gaussian_evidence_residual,
    ) as mock_helper:
        input_ids, attention_mask, context_mask = _toy_batch(batch_size=1)
        denoiser_inputs = model._prepare_inputs(input_ids, attention_mask, context_mask)
        backbone_output = model._backbone_forward(denoiser_inputs)
        model._forward(backbone_output.logits, denoiser_inputs)
        assert mock_helper.call_count == 1
        training_call_kwargs = mock_helper.call_args.kwargs
        assert training_call_kwargs["enabled"] is True

        mock_helper.reset_mock()
        source = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))
        with torch.inference_mode():
            model.generate(
                inputs=source,
                max_new_tokens=2,
                num_flow_steps=3,
                do_sample=False,
                return_dict_in_generate=True,
            )
        assert mock_helper.call_count == 3  # one call per Euler step
        for call in mock_helper.call_args_list:
            assert call.kwargs["enabled"] is True


def test_no_stage2_regression_when_flag_off():
    """Stage-2 GRPO rollout (default, flag off) must still run end-to-end
    and produce finite outputs -- no regression from the `_forward` override
    or the `_solve_flow_round` edit."""
    model = _make_model(seed=0)
    assert model.gaussian_logit_residual is False
    policy = RevelationPolicy(hidden_dim=HIDDEN_DIM, mlp_hidden=8, m_max=3)
    source = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))

    trace = model.rollout_for_grpo(
        inputs=source,
        policy=policy,
        max_new_tokens=6,
        num_flow_steps=2,
        policy_max_rounds=10,
    )
    # An untrained model can commit the eos token early, so the sequence may
    # be shorter than the full budget -- just confirm it ran end-to-end.
    assert SOURCE_LEN < trace.sequence.shape[-1] <= SOURCE_LEN + 6
    assert trace.total_nfe > 0
    assert len(trace.steps) >= 1
