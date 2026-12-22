"""Shared tiny-SetFlow fixture for P14 CPU unit tests -- mirrors
`tests/test_grpo_policy.py::_make_model`'s dummy-model construction pattern
(no real tokenizer/checkpoint, tiny backbone), adapted for `SetFlow`/
`SetFlowConfig` instead of `AdaptiveBlockFlow`.
"""
import torch

from src.denoiser.setflow import SetFlow, SetFlowConfig

VOCAB_SIZE = 24
LENGTH = 8
HIDDEN_DIM = 8


def make_tiny_setflow(seed: int = 0, length: int = LENGTH, vocab_size: int = VOCAB_SIZE) -> SetFlow:
    torch.manual_seed(seed)
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": length,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": HIDDEN_DIM,
        "cond_dim": HIDDEN_DIM,
        "n_heads": 2,
        "num_layers": 2,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "vocab_size": vocab_size,
        "block_size": length,
        "attn_backend": "sdpa",
        "continuous_embedding_type": "shared_linear",
        "pretrained_model_name_or_path": None,
    }
    tokenization_config = {
        "vocab_size": vocab_size,
        "mask_token_id": None,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_vocab_size_multiple": None,
    }
    config = SetFlowConfig(
        length=length,
        ordering_horizon=length,
        desired_window=2,
        max_window=4,
        order_grid_steps=length,
        num_flow_steps=4,
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=tokenization_config,
        attn_backend="sdpa",
    )
    model = SetFlow(config, tokenizer=object())
    model.eval()
    model.requires_grad_(False)
    return model
