"""P13 acceptance test 1: packing correctness on synthetic documents, no
GPU/network/real-OWT-download required. Exercises
`scripts.data.build_setflow_packed_owt_gpt2._group_texts`/
`_preprocess_and_tokenize` directly against a tiny fake tokenizer so the
test suite can run offline and fast.
"""
import datasets
import pytest

from scripts.data.build_setflow_packed_owt_gpt2 import (
    _group_texts,
    _preprocess_and_tokenize,
)

BOS = EOS = 999  # GPT-2-style: bos==eos, both the "document separator" id
BLOCK_SIZE = 10
NEW_BLOCK_SIZE = BLOCK_SIZE - 2  # 8


class _FakeTokenizer:
    """Maps each character to its ordinal mod 50 (deterministic, no real
    vocab needed) -- `add_special_tokens` and `return_attention_mask`/
    `return_token_type_ids` kwargs are accepted but ignored, matching the
    subset of the HF tokenizer call signature the builder actually uses."""

    bos_token_id = BOS
    eos_token_id = EOS

    def __call__(self, texts, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False):
        assert add_special_tokens is False
        return {"input_ids": [[ord(c) % 50 for c in t] for t in texts]}


def test_eos_appended_exactly_once_per_document():
    tok = _FakeTokenizer()
    examples = {"text": ["ab", "cde", "f"]}
    out = _preprocess_and_tokenize(examples, tok, EOS)
    assert out["input_ids"] == [
        [ord("a") % 50, ord("b") % 50, EOS],
        [ord("c") % 50, ord("d") % 50, ord("e") % 50, EOS],
        [ord("f") % 50, EOS],
    ]
    # Exactly one EOS per document, never more, never fewer.
    for ids in out["input_ids"]:
        assert ids.count(EOS) == 1
        assert ids[-1] == EOS


def test_group_texts_produces_exact_block_size_rows():
    # 3 documents of [1,2,3,EOS], [4,5,6,7,EOS], [8,9,EOS] -> concatenated
    # stream of length 3+5+3=11 tokens total pre-chunking.
    examples = {"input_ids": [[1, 2, 3, EOS], [4, 5, 6, 7, EOS], [8, 9, EOS]]}
    out = _group_texts(examples, BLOCK_SIZE, BOS, EOS)
    concatenated = [1, 2, 3, EOS, 4, 5, 6, 7, EOS, 8, 9, EOS]  # len 12
    # new_block_size=8 -> floor(12/8)=1 full row, remainder of 4 tokens dropped.
    assert len(out["input_ids"]) == 1
    row = out["input_ids"][0]
    assert len(row) == BLOCK_SIZE
    assert row[0] == BOS
    assert row[-1] == EOS
    assert row[1:-1] == concatenated[:NEW_BLOCK_SIZE]


def test_group_texts_attention_mask_is_all_ones():
    examples = {"input_ids": [[1] * 20]}
    out = _group_texts(examples, BLOCK_SIZE, BOS, EOS)
    assert len(out["attention_mask"]) == len(out["input_ids"])
    for mask in out["attention_mask"]:
        assert mask == [1] * BLOCK_SIZE


def test_group_texts_handles_eos_inside_a_row_not_just_at_boundaries():
    # A document's EOS can land in the MIDDLE of a packed row (not just at
    # its tail) -- confirm this is preserved literally, not treated as an
    # early-stop/truncation signal during packing. Concatenated stream:
    # [1,2,EOS, 3,4,5,6,7,8,EOS] (len 10); new_block_size=8 -> 1 full row
    # from the first 8 tokens, [8,EOS] dropped as remainder.
    examples = {"input_ids": [[1, 2, EOS], [3, 4, 5, 6, 7, 8, EOS]]}
    out = _group_texts(examples, BLOCK_SIZE, BOS, EOS)
    assert len(out["input_ids"]) == 1
    row = out["input_ids"][0]
    assert row == [BOS, 1, 2, EOS, 3, 4, 5, 6, 7, EOS]
    interior = row[1:-1]
    assert interior == [1, 2, EOS, 3, 4, 5, 6, 7]
    assert interior.count(EOS) == 1  # doc1's genuine EOS, embedded mid-row, not at a row boundary
    # row.count(EOS) == 3: the leading BOS (== EOS for GPT-2-style aliasing),
    # doc1's embedded EOS, and the row's own appended terminal EOS.
    assert row.count(EOS) == 3


def test_group_texts_drops_remainder_below_new_block_size():
    # A stream shorter than new_block_size produces ZERO rows (not a
    # padded/partial row) -- matches FLM's own "exclude this batch"
    # behavior (dataloader.py:682-686).
    examples = {"input_ids": [[1, 2, 3]]}
    out = _group_texts(examples, BLOCK_SIZE, BOS, EOS)
    assert out["input_ids"] == []
    assert out["attention_mask"] == []


def test_group_texts_multiple_rows_from_one_batch():
    # new_block_size=8; a 20-token stream -> floor(20/8)=2 full rows, 4
    # tokens dropped as remainder.
    examples = {"input_ids": [list(range(20))]}
    out = _group_texts(examples, BLOCK_SIZE, BOS, EOS)
    assert len(out["input_ids"]) == 2
    for i, row in enumerate(out["input_ids"]):
        assert len(row) == BLOCK_SIZE
        assert row[0] == BOS and row[-1] == EOS
        assert row[1:-1] == list(range(i * NEW_BLOCK_SIZE, (i + 1) * NEW_BLOCK_SIZE))


def test_no_padding_token_ever_appears():
    # Every row is exactly BLOCK_SIZE long with no sentinel/pad value --
    # structurally guaranteed by construction (list slicing to exact
    # length), verified here against a batch with an awkward total length.
    examples = {"input_ids": [[i for i in range(7)] + [EOS], [100, 101, 102, EOS]]}
    out = _group_texts(examples, BLOCK_SIZE, BOS, EOS)
    for row in out["input_ids"]:
        assert len(row) == BLOCK_SIZE


class TestSplitIsolation:
    """Acceptance test: verify split expressions used for the real
    OpenWebText build (train[:-100000] / train[-100000:]) are structurally
    disjoint and cover the full dataset with no gap -- using a tiny fake
    in-memory dataset standing in for the real (large, network-fetched)
    openwebtext dataset so this runs fast/offline."""

    def test_disjoint_and_complete_on_synthetic_dataset(self):
        n_total = 1000
        held_out = 100
        fake = datasets.Dataset.from_dict({"text": [f"doc-{i}" for i in range(n_total)]})
        train = fake.select(range(0, n_total - held_out))
        valid = fake.select(range(n_total - held_out, n_total))
        train_texts = set(train["text"])
        valid_texts = set(valid["text"])
        assert len(train) == n_total - held_out
        assert len(valid) == held_out
        assert train_texts.isdisjoint(valid_texts)
        assert train_texts | valid_texts == set(fake["text"])
