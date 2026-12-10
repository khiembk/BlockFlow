"""Correctness checks for `scripts/eval/build_lm1b_mauve_reference.py`:
determinism given a fixed seed, correct schema, and that it actually uses
the passed-in tokenizer (not a hardcoded one) to decode -- the whole point
of this script is sidestepping `robust_mauve_bootstrap.py`'s own
GPT-2-tokenizer default, which would silently mis-decode BERT-tokenized
LM1B data.
"""

from transformers import AutoTokenizer

from datasets import Dataset
from scripts.eval.build_lm1b_mauve_reference import build_reference_payload

VOCAB_SIZE = 30522  # bert-base-uncased vocab size, for realistic token ids


def _make_synthetic_dataset(num_rows: int = 50, seq_len: int = 12) -> Dataset:
    import torch

    torch.manual_seed(0)
    rows = [
        {"input_ids": torch.randint(999, VOCAB_SIZE, (seq_len,)).tolist()}
        for _ in range(num_rows)
    ]
    return Dataset.from_list(rows)


def test_deterministic_given_fixed_seed():
    dataset = _make_synthetic_dataset()
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    payload_a = build_reference_payload(
        dataset=dataset,
        tokenizer=tokenizer,
        dataset_path="fake/path",
        reference_size=10,
        num_subsets=2,
        reference_seed=42,
        mauve_seed=7,
        skip_special_tokens=True,
    )
    payload_b = build_reference_payload(
        dataset=dataset,
        tokenizer=tokenizer,
        dataset_path="fake/path",
        reference_size=10,
        num_subsets=2,
        reference_seed=42,
        mauve_seed=7,
        skip_special_tokens=True,
    )
    assert payload_a["subsets"][0]["indices"] == payload_b["subsets"][0]["indices"]
    assert payload_a["subsets"][0]["texts"] == payload_b["subsets"][0]["texts"]
    assert payload_a["subsets"][1]["indices"] == payload_b["subsets"][1]["indices"]


def test_schema_matches_robust_mauve_bootstrap_expectations():
    dataset = _make_synthetic_dataset()
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    payload = build_reference_payload(
        dataset=dataset,
        tokenizer=tokenizer,
        dataset_path="fake/path",
        reference_size=5,
        num_subsets=3,
        reference_seed=1,
        mauve_seed=100,
        skip_special_tokens=True,
    )
    for key in (
        "dataset_path",
        "dataset_size",
        "reference_seed",
        "mauve_seed",
        "reference_size",
        "num_subsets",
        "subsets",
    ):
        assert key in payload
    assert len(payload["subsets"]) == 3
    for subset_id, subset in enumerate(payload["subsets"]):
        assert subset["subset_id"] == subset_id
        assert subset["mauve_seed"] == 100 + subset_id
        assert len(subset["indices"]) == 5
        assert len(subset["texts"]) == 5
        assert all(isinstance(t, str) and t.strip() for t in subset["texts"])


def test_uses_the_passed_tokenizer_not_a_hardcoded_default():
    """The whole point of this script: decode with whatever tokenizer the
    dataset was actually tokenized with, not a hardcoded default. Confirm a
    GPT-2 tokenizer decode of the same ids produces DIFFERENT text than a
    BERT tokenizer decode -- proving the tokenizer argument is load-bearing,
    not silently ignored."""
    dataset = _make_synthetic_dataset()
    bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    gpt2_tokenizer = AutoTokenizer.from_pretrained("gpt2")

    bert_payload = build_reference_payload(
        dataset=dataset,
        tokenizer=bert_tokenizer,
        dataset_path="fake/path",
        reference_size=5,
        num_subsets=1,
        reference_seed=1,
        mauve_seed=1,
        skip_special_tokens=True,
    )
    gpt2_payload = build_reference_payload(
        dataset=dataset,
        tokenizer=gpt2_tokenizer,
        dataset_path="fake/path",
        reference_size=5,
        num_subsets=1,
        reference_seed=1,
        mauve_seed=1,
        skip_special_tokens=True,
    )
    assert bert_payload["subsets"][0]["texts"] != gpt2_payload["subsets"][0]["texts"]
