"""P14i Phase A: GPT-2-small last-token hidden-state feature extraction, for
the offline feature-cluster density-ratio reward validation. A NEW module
(not an edit to `budget_rewards.py`) -- keeps this new, exploratory,
offline-only code separate from the file that feeds live GRPO training,
matching this codebase's established convention for every prior P14-series
addition. Takes an already-constructed `Gpt2SmallScorer` (never constructs
its own), so the frozen GPT-2-small weights are loaded exactly once per
process and shared between NLL scoring and feature extraction.
"""
from typing import List

import numpy as np
import torch

GPT2_HIDDEN_SIZE = 768


@torch.no_grad()
def extract_last_token_hidden_batch(
    scorer, texts: List[str], batch_size: int = 64, max_length: int = 512,
) -> dict:
    """Returns a dict with:
      `features`: `np.ndarray[N, 768]` float32 -- NaN-filled row for any
        text that is empty/whitespace-only (never fabricated as zeros,
        which would silently inject a fake point into a specific cluster).
      `is_empty`: `[bool]*N`
      `is_truncated`: `[bool]*N` -- True iff the text's full tokenization
        (no truncation) exceeds `max_length`.
      `valid_token_count`: `[int]*N`

    Uses `scorer.model(..., output_hidden_states=True)`, taking
    `hidden_states[-1]` -- the post-`ln_f` final-layer representation (HF
    appends this as the LAST element of the `hidden_states` tuple, after the
    embedding output at index 0) -- at `attention_mask.sum(dim=1)-1`, the
    last non-padding token per row under this repo's established
    right-padding convention (same as `Gpt2SmallScorer.mean_nll_batch`).
    Order-preserving: `features[i]` always corresponds to `texts[i]`.
    """
    n = len(texts)
    features = np.full((n, GPT2_HIDDEN_SIZE), np.nan, dtype=np.float32)
    is_empty = [not (t and t.strip()) for t in texts]
    is_truncated = [False] * n
    valid_token_count = [0] * n

    scorable_idx = [i for i in range(n) if not is_empty[i]]
    for start in range(0, len(scorable_idx), batch_size):
        batch_idx = scorable_idx[start:start + batch_size]
        batch_texts = [texts[i] for i in batch_idx]

        # Truncation logging: tokenize once without truncation to get the
        # true length, separately from the (possibly truncated) batch used
        # for the actual forward pass.
        full_lens = [len(scorer.tokenizer(t, truncation=False)["input_ids"]) for t in batch_texts]
        for local_i, global_i in enumerate(batch_idx):
            is_truncated[global_i] = full_lens[local_i] > max_length

        enc = scorer.tokenizer(
            batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length,
        ).to(scorer.device)
        input_ids, attn_mask = enc["input_ids"], enc["attention_mask"]
        out = scorer.model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        last_hidden = out.hidden_states[-1]  # (B, T, 768), post-ln_f
        last_idx = attn_mask.sum(dim=1) - 1  # (B,), last non-padding index per row
        batch_features = last_hidden[torch.arange(last_hidden.shape[0]), last_idx]  # (B, 768)

        for local_i, global_i in enumerate(batch_idx):
            features[global_i] = batch_features[local_i].float().cpu().numpy()
            valid_token_count[global_i] = int(attn_mask[local_i].sum().item())

    return {
        "features": features, "is_empty": is_empty,
        "is_truncated": is_truncated, "valid_token_count": valid_token_count,
    }


def decode_like_generation(bert_tokenizer, token_ids: List[int]) -> str:
    """Applies the IDENTICAL decode step already used for generated samples
    (`tokenizer.decode(ids, skip_special_tokens=True)`) to a raw real-LM1B
    row's BERT token ids, so real and generated text pass through the exact
    same BERT-decode-with-specials-stripped step before GPT-2 retokenization
    -- closing the apples-to-apples gap explicitly called out in the task
    spec ("identical preprocessing for real and generated texts")."""
    return bert_tokenizer.decode(token_ids, skip_special_tokens=True)
