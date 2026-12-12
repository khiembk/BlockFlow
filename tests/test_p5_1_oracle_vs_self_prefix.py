"""P5-1 Part 2 focused tests: the entropy/top-1 helper and one-block solver
used by `scripts/eval/run_p5_1_oracle_vs_self_prefix.py`. CPU-only, no real
checkpoint required."""
import torch

from scripts.eval.run_p5_1_oracle_vs_self_prefix import entropy_and_top1, solve_one_block
from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig


def test_entropy_and_top1_on_known_distribution():
    # One-hot distribution: entropy 0, max_prob 1, argmax correct.
    p = torch.zeros(5)
    p[2] = 1.0
    ent, max_prob, argmax = entropy_and_top1(p)
    assert abs(ent) < 1e-6
    assert abs(max_prob - 1.0) < 1e-6
    assert argmax == 2


def test_entropy_and_top1_on_uniform_distribution():
    p = torch.full((4,), 0.25)
    ent, max_prob, _ = entropy_and_top1(p)
    assert abs(ent - torch.log(torch.tensor(4.0)).item()) < 1e-5
    assert abs(max_prob - 0.25) < 1e-6


def _tiny_model():
    config = AdaptiveBlockFlowConfig(
        commit_size=16,
        sampling_eps=1e-3,
        length=32,
        backbone_config={
            "_target_": "src.backbone.dit_continuous.ContinuousDIT",
            "length": 32,
            "causal_attention": False,
            "adaln": True,
            "hidden_size": 16,
            "cond_dim": 8,
            "n_heads": 2,
            "num_layers": 1,
            "dropout": 0.0,
            "tie_word_embeddings": True,
            "vocab_size": 12,
            "block_size": 16,
            "attn_backend": "sdpa",
            "pretrained_model_name_or_path": None,
            "pretrained_embedding_model": None,
            "freeze_pretrained_embeddings": True,
        },
        noise_config=None,
        tokenization_config={
            "vocab_size": 12,
            "mask_token_id": 3,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_vocab_size_multiple": 1,
        },
        attn_backend="sdpa",
        flow_scope="next_block_only",
        active_attention="isolated_blocks",
    )
    return AdaptiveBlockFlow(config, tokenizer=object())


def test_solve_one_block_deterministic_given_fixed_seed():
    model = _tiny_model()
    model.eval()
    device = torch.device("cpu")
    prefix = torch.tensor([[1, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8]], dtype=torch.long, device=device)

    torch.manual_seed(0)
    with torch.no_grad():
        probs_a, pred_a = solve_one_block(model, device, prefix)
    torch.manual_seed(0)
    with torch.no_grad():
        probs_b, pred_b = solve_one_block(model, device, prefix)

    assert torch.equal(pred_a, pred_b)
    assert torch.allclose(probs_a, probs_b)
    assert probs_a.shape == (16, 12)
    assert torch.isfinite(probs_a).all()


def test_solve_one_block_returns_valid_probability_rows():
    model = _tiny_model()
    model.eval()
    device = torch.device("cpu")
    prefix = torch.tensor([[1, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8]], dtype=torch.long, device=device)
    with torch.no_grad():
        probs, pred = solve_one_block(model, device, prefix)
    row_sums = probs.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)
    assert pred.shape == (16,)
