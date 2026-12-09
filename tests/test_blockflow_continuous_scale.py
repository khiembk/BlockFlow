"""Empirical activation/gradient-scale diagnostics for `ContinuousEmbedding`
(src/backbone/dit_continuous.py, see docs/mypapers/main.tex Section 4 and
docs/blockflow_old_code_root_cause_audit.md, finding #4). The task brief
classifies the V->d projection as "plausible, not confirmed" risk -- these
tests measure and report the actual numbers rather than asserting the
projection is broken merely because V >> d.
"""

import torch
import torch.nn.functional as F

from src.backbone.dit_continuous import ContinuousEmbedding
from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig

VOCAB_SIZE = 20
SOURCE_LEN = 4
TARGET_LEN = 6
LENGTH = SOURCE_LEN + TARGET_LEN
COMMIT_SIZE = 2
HIDDEN = 16


def test_continuous_embedding_activation_scales_are_finite_and_reported():
    """Measures ||W . one_hot||, ||W . epsilon||, and post-MLP output norms on
    real one-hot and Gaussian inputs at this architecture's actual init
    convention. Reported via the assertion message so `pytest -s`/failure
    output always shows the measured numbers, not just pass/fail."""
    torch.manual_seed(0)
    embed = ContinuousEmbedding(dim=HIDDEN, vocab_dim=VOCAB_SIZE)

    batch = 256
    one_hot = F.one_hot(torch.randint(0, VOCAB_SIZE, (batch,)), VOCAB_SIZE).float()
    epsilon = torch.randn(batch, VOCAB_SIZE)

    first_linear_weight = embed.net[0].weight  # (dim, vocab_dim)
    one_hot_pre_mlp = one_hot @ first_linear_weight.T  # ||W . one_hot|| per-row
    epsilon_pre_mlp = epsilon @ first_linear_weight.T  # ||W . epsilon|| per-row

    post_mlp_one_hot = embed(one_hot)
    post_mlp_epsilon = embed(epsilon)

    stats = {
        "||W . one_hot|| (mean row norm)": one_hot_pre_mlp.norm(dim=-1).mean().item(),
        "||W . epsilon|| (mean row norm)": epsilon_pre_mlp.norm(dim=-1).mean().item(),
        "post-MLP norm (one_hot input)": post_mlp_one_hot.norm(dim=-1).mean().item(),
        "post-MLP norm (epsilon input)": post_mlp_epsilon.norm(dim=-1).mean().item(),
    }
    for name, value in stats.items():
        assert torch.isfinite(torch.tensor(value)), f"{name} is not finite: {value}"
        assert value > 0.0, f"{name} collapsed to zero: {value}"
    # Report (visible with `pytest -s` or on failure): these are OBSERVED
    # numbers for this init convention, not pass/fail thresholds -- the task
    # brief asks to compare against empirical scale, not assert brokenness.
    print("ContinuousEmbedding activation scales:", stats)


def test_continuous_embedding_gradients_are_finite_and_nonzero():
    """Gradients reach both linear layers for both one-hot-like (t~1) and
    Gaussian-like (t~0) inputs -- the two regimes the interpolant actually
    produces (spec Eq. 1)."""
    torch.manual_seed(0)
    embed = ContinuousEmbedding(dim=HIDDEN, vocab_dim=VOCAB_SIZE)
    batch = 32
    for z in (
        F.one_hot(torch.randint(0, VOCAB_SIZE, (batch,)), VOCAB_SIZE).float(),
        torch.randn(batch, VOCAB_SIZE),
    ):
        embed.zero_grad()
        out = embed(z)
        out.pow(2).mean().backward()
        for name, p in embed.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name
            assert p.grad.abs().sum().item() > 0.0, name


def _make_model(seed: int = 0) -> AdaptiveBlockFlow:
    torch.manual_seed(seed)
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": LENGTH,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": HIDDEN,
        "cond_dim": HIDDEN,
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
    )
    model = AdaptiveBlockFlow(config, tokenizer=object())
    return model


def test_clean_endpoint_decode_accuracy_improves_with_training():
    """Overfitting a handful of fixed (source, target) pairs at t=1 (the
    clean-endpoint teacher-forced case) should increase next-step argmax
    decode accuracy at those active positions -- a lightweight correctness
    signal that the categorical endpoint head actually learns identity at
    the collapsed interpolant, distinct from the full P1 overfit gate."""
    model = _make_model()
    model.train()
    torch.manual_seed(1)
    batch_size = 4
    input_ids = torch.randint(3, VOCAB_SIZE, (batch_size, LENGTH))
    attention_mask = torch.ones(batch_size, LENGTH, dtype=torch.long)
    context_mask = torch.zeros(batch_size, LENGTH, dtype=torch.long)
    context_mask[:, :SOURCE_LEN] = 1
    t_ones = torch.ones(batch_size)

    def decode_accuracy():
        with torch.no_grad():
            di = model._prepare_inputs(
                input_ids, attention_mask, context_mask, t=t_ones
            )
            logits = model._backbone_forward(di).logits
            preds = logits.argmax(dim=-1)
            active = di.active_mask
            return (preds[active] == input_ids[active]).float().mean().item()

    acc_before = decode_accuracy()

    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(200):
        optimizer.zero_grad()
        di = model._prepare_inputs(input_ids, attention_mask, context_mask, t=t_ones)
        backbone_output = model._backbone_forward(di)
        model_output = model._forward(backbone_output.logits, di)
        loss_and_nll = model._compute_loss(model_output, di)
        loss_and_nll.loss.backward()
        optimizer.step()

    acc_after = decode_accuracy()
    assert acc_after > acc_before
    assert acc_after > 0.9, f"expected near-perfect overfit accuracy, got {acc_after}"


def test_conditional_token_ce_and_logit_variance_across_timesteps():
    """Diagnostic sweep (task brief P1: 'logits/variance across several
    timesteps'): at several fixed `t` values spanning the interpolant's full
    range, measure the active-position conditional-token cross-entropy and
    the output logit variance on an UNTRAINED model. Reports the numbers
    (visible with `pytest -s`); this is a diagnostic, not a pass/fail
    threshold on any particular value.

    Observed (untrained model, this architecture's default init): CE and
    logit variance are IDENTICALLY flat across every t (CE == ln(vocab_size),
    variance == 0.0) -- this is expected, not a bug: `DDiTFinalLayer.linear`
    is zero-initialized (see `dit_continuous.py`'s own comment on this), so
    the model emits exactly uniform logits regardless of its input until
    trained, for any t. A meaningful t-dependent trend only appears after
    training (see `test_clean_endpoint_decode_accuracy_improves_with_training`
    above for the t=1 case); only finiteness and a loose sanity bound are
    asserted here, not a trend that an untrained model cannot show."""
    model = _make_model()
    model.eval()
    torch.manual_seed(2)
    batch_size = 8
    input_ids = torch.randint(3, VOCAB_SIZE, (batch_size, LENGTH))
    attention_mask = torch.ones(batch_size, LENGTH, dtype=torch.long)
    context_mask = torch.zeros(batch_size, LENGTH, dtype=torch.long)
    context_mask[:, :SOURCE_LEN] = 1

    report = {}
    for t_value in (0.01, 0.25, 0.5, 0.75, 0.99):
        t = torch.full((batch_size,), t_value)
        with torch.no_grad():
            di = model._prepare_inputs(input_ids, attention_mask, context_mask, t=t)
            backbone_output = model._backbone_forward(di)
            log_p = model._forward(backbone_output.logits, di)
            loss_and_nll = model._compute_loss(log_p, di)
        active = di.active_mask
        logits = backbone_output.logits[active]
        report[t_value] = {
            "conditional_token_ce": loss_and_nll.loss.item(),
            "logit_variance": logits.var().item(),
            "logit_mean": logits.mean().item(),
        }
        assert torch.isfinite(loss_and_nll.loss)
        assert torch.isfinite(logits).all()
        assert torch.isfinite(torch.tensor(report[t_value]["logit_variance"]))

    print("Conditional-token CE / logit variance across t (untrained model):", report)
    # Qualitative sanity, not a numeric threshold: CE at the near-clean
    # endpoint (t=0.99, interpolant almost exactly the one-hot target) should
    # not be worse than at the near-pure-noise end (t=0.01).
    ce_near_clean = report[0.99]["conditional_token_ce"]
    ce_near_noise = report[0.01]["conditional_token_ce"]
    assert ce_near_clean <= ce_near_noise + 5.0
