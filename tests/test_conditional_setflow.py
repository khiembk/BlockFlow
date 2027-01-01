import pytest
import torch

from src.denoiser.conditional_setflow import ConditionalSetFlow, ConditionalSetFlowConfig


def tiny():
    config = ConditionalSetFlowConfig(
        length=12, ordering_horizon=12, target_capacity=6, desired_window=2,
        max_window=4, order_grid_steps=6, num_flow_steps=2,
        vocab_size=32, bos_token_id=1, eos_token_id=1, pad_token_id=0, mask_token_id=31,
        backbone_config=dict(
            _target_="src.backbone.dit_continuous.ContinuousDIT", length=12,
            hidden_size=24, cond_dim=24, n_heads=4, num_layers=2, dropout=0.,
            vocab_size=32, block_size=12, continuous_embedding_type="shared_linear",
            causal_attention=False, adaln=True, tie_word_embeddings=True,
            attn_backend="sdpa", pretrained_model_name_or_path=None,
        ),
    )
    return ConditionalSetFlow(config, tokenizer=object()).eval()


def test_conditional_mask_and_backward():
    model = tiny()
    x = torch.tensor([[1, 7, 1, 9, 10, 1] + [0]*6, [1, 1, 5, 1] + [0]*8])
    ctx = torch.arange(12) < torch.tensor([[3], [2]])
    d = model._prepare_inputs(x, x.ne(0), ctx)
    assert d.tokens_mask.sum(1).tolist() == [3, 2]
    for b, (s, n) in enumerate([(3, 3), (2, 2)]):
        assert sorted(d.x0[b, :n].tolist()) == sorted(x[b, s:s+n].tolist())
        keep = d.attention_mask[b, 0].eq(0)
        assert not keep[:12, 12:].any()
        for j in range(n):
            assert keep[12+j].nonzero().flatten().tolist() == (
                list(range(s)) + list(range(6, 6+j)) + [12+j]
            )
    out = model(input_ids=x, attention_mask=x.ne(0), context_mask=ctx, compute_loss=True)
    assert out.loss.isfinite()
    out.loss.backward()
    assert model.backbone.vocab_embed.embedding.grad.isfinite().all()
    with pytest.raises(ValueError):
        model._prepare_inputs(x, x.ne(0), None)


def test_out_of_order_eos(monkeypatch):
    model = tiny()
    monkeypatch.setattr(model, "_times", lambda b, device: torch.tensor(
        [[.75, .74, .99, .98, .3, .1]]))
    calls = []

    def solve(ids, clean, cand, *args, **kwargs):
        calls.append((clean.tolist()[0], cand.tolist()[0]))
        tokens = torch.where(cand == 5, 1, 9)
        return torch.nn.functional.one_hot(tokens, 32).float()

    monkeypatch.setattr(model, "_solve_candidates", solve)
    out = model.generate(torch.tensor([[1, 7, 1]]), return_dict_in_generate=True)
    assert calls == [([0, 1, 2], [5, 6]), ([0, 1, 2, 5], [3, 4])]
    assert out.sequences.tolist() == [[1, 7, 1, 9, 9, 1]]
    assert (out.nfe, out.num_rounds) == (4, 2)


def test_real_solver_preserves_source():
    src = torch.tensor([[1, 7, 1]])
    result = tiny().generate(src, max_new_tokens=4, planner="singleton_replay")
    assert torch.equal(result[:, :3], src)
    assert 3 < result.size(1) <= 7


def test_source_affects_logits_but_future_target_does_not(monkeypatch):
    torch.manual_seed(42)
    model = tiny()
    # Break AdaLN-zero symmetry so this actually tests cross-token attention.
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    monkeypatch.setattr(model, "_times", lambda b, device: torch.tensor(
        [[.8, .9, .7, .6, .5, .4]]))
    ctx = torch.arange(12)[None] < 3

    def first(source, future):
        x = torch.tensor([[1, source, 1, future, 10, 1] + [0]*6])
        torch.manual_seed(12)
        d = model._prepare_inputs(x, x.ne(0), ctx)
        assert d.x0[0, 0] == 10
        return model._backbone_forward(d).logits[0, 0]

    baseline = first(7, 9)
    torch.testing.assert_close(baseline, first(7, 11))
    assert not torch.allclose(baseline, first(8, 9))
