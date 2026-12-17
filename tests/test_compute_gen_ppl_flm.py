"""P10 gate: `compute_gen_ppl_flm_compatible` must match the OFFICIAL FLM
evaluator's own `Metrics.record_generative_perplexity` exactly (same
decode-with-specials, retokenize, shifted-CE, EOS-mask, and corpus-level
aggregate), modulo the deliberate floor-vs-ceiling batching difference
documented in `compute_gen_ppl_flm.py`'s module docstring. The official FLM
repo is a local clone used only to IMPORT its real, unmodified
`metrics.py` for this parity check -- never copied into this repo.
"""
import sys
from pathlib import Path

import pytest
import torch

FLM_REPO_PATH = Path("/home.na1/ad.wsu.edu/khiem.tran/pvt/flm")
pytestmark = pytest.mark.skipif(
    not (FLM_REPO_PATH / "metrics.py").exists(),
    reason="Official FLM repo clone not found at the expected local path; "
    "this parity check only runs on a machine with that clone present.",
)


def _make_bert_token_sequences(tokenizer, n: int, seed: int = 0) -> list[list[int]]:
    """n synthetic 'generated' BERT-token canvases: [CLS] + real words + [SEP]
    (+ trailing [PAD] for some, to exercise the EOS/pad-masking logic)."""
    import random

    rng = random.Random(seed)
    vocab_ids = [
        tokenizer.convert_tokens_to_ids(w)
        for w in [
            "the", "a", "cat", "dog", "ran", "said", "president", "year",
            "news", "company", "market", "government",
        ]
    ]
    sequences = []
    for i in range(n):
        length = rng.randint(5, 20)
        body = [rng.choice(vocab_ids) for _ in range(length)]
        ids = [tokenizer.cls_token_id] + body + [tokenizer.sep_token_id]
        # Pad about half of them past the real content, like a packed-canvas
        # generation would if it committed PAD after an early SEP.
        if i % 2 == 0:
            ids = ids + [tokenizer.pad_token_id] * 5
        sequences.append(ids)
    return sequences


@pytest.fixture(scope="module")
def flm_metrics_module():
    sys.path.insert(0, str(FLM_REPO_PATH))
    import metrics as flm_metrics  # noqa: F401 -- imported for its side effect

    yield flm_metrics
    sys.path.remove(str(FLM_REPO_PATH))


class TestParityWithOfficialFLM:
    def test_matches_official_flm_on_exact_multiple_of_batch_size(
        self, flm_metrics_module
    ):
        """16 samples, scoring_batch_size=8 -> exactly 2 full batches, so
        FLM's floor-division batching and our ceiling-division batching
        process the identical set of samples -- a clean, unconfounded
        numerical parity check of the actual loss/mask/aggregate formula."""
        from transformers import AutoTokenizer

        from scripts.eval.compute_gen_ppl_flm import compute_gen_ppl_flm_compatible

        bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        raw_full_ids_list = _make_bert_token_sequences(bert_tokenizer, n=16, seed=1)
        text_samples = [
            bert_tokenizer.decode(ids, skip_special_tokens=False)
            for ids in raw_full_ids_list
        ]

        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        flm_metrics_obj = flm_metrics_module.Metrics(
            gen_ppl_eval_model_name_or_path="gpt2", eval_ppl_batch_size=8
        )
        flm_metrics_obj.to(device)
        flm_metrics_obj.gen_ppl.reset()
        flm_metrics_obj.record_generative_perplexity(
            text_samples, max_length=128, device=device
        )
        official_gen_ppl = float(flm_metrics_obj.gen_ppl.compute().item())

        ours = compute_gen_ppl_flm_compatible(
            raw_full_ids_list,
            bert_tokenizer,
            eval_model_name="gpt2",
            max_length=128,
            reference_group_size=32,
            scoring_batch_size=8,
            device=device,
        )

        assert ours["num_samples_scored"] == 16
        torch.testing.assert_close(
            torch.tensor(ours["gen_ppl_flm_compatible"]),
            torch.tensor(official_gen_ppl),
            atol=1e-3,
            rtol=1e-4,
        )

    def test_differs_from_official_flm_only_by_dropped_remainder(
        self, flm_metrics_module
    ):
        """20 samples, batch_size=8 -> FLM's floor division does
        20 // 8 = 2 batches (16 samples, DROPS the last 4); ours does
        ceil(20/8) = 3 batches (all 20 samples). Confirm: (a) FLM really
        does score only 16 of the 20 (the known, deliberately-not-replicated
        behavior), (b) our own result over the SAME first 16 samples alone
        exactly matches FLM's, isolating the difference to purely the
        sample-count handled, not the formula."""
        from transformers import AutoTokenizer

        from scripts.eval.compute_gen_ppl_flm import compute_gen_ppl_flm_compatible

        bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        raw_full_ids_list = _make_bert_token_sequences(bert_tokenizer, n=20, seed=2)
        text_samples = [
            bert_tokenizer.decode(ids, skip_special_tokens=False)
            for ids in raw_full_ids_list
        ]
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        flm_metrics_obj = flm_metrics_module.Metrics(
            gen_ppl_eval_model_name_or_path="gpt2", eval_ppl_batch_size=8
        )
        flm_metrics_obj.to(device)
        flm_metrics_obj.gen_ppl.reset()
        flm_metrics_obj.record_generative_perplexity(
            text_samples, max_length=128, device=device
        )
        official_gen_ppl = float(flm_metrics_obj.gen_ppl.compute().item())

        ours_all_20 = compute_gen_ppl_flm_compatible(
            raw_full_ids_list, bert_tokenizer, eval_model_name="gpt2",
            max_length=128, reference_group_size=32, scoring_batch_size=8,
            device=device,
        )
        ours_first_16 = compute_gen_ppl_flm_compatible(
            raw_full_ids_list[:16], bert_tokenizer, eval_model_name="gpt2",
            max_length=128, reference_group_size=32, scoring_batch_size=8,
            device=device,
        )

        assert ours_all_20["num_samples_scored"] == 20  # we score everyone
        assert ours_first_16["num_samples_scored"] == 16
        # Our "first 16 only" run reproduces FLM's own (sample-dropping)
        # result exactly -- confirms the formula itself is unchanged, only
        # which samples get included differs.
        torch.testing.assert_close(
            torch.tensor(ours_first_16["gen_ppl_flm_compatible"]),
            torch.tensor(official_gen_ppl),
            atol=1e-3,
            rtol=1e-4,
        )
        # And the full-20 result is a genuinely different number (more data).
        assert ours_all_20["gen_ppl_flm_compatible"] != ours_first_16["gen_ppl_flm_compatible"]


class TestEosMaskLogic:
    """Pure-logic checks of the EOS/pad valid-token mask, independent of
    any real model -- matches FLM's `first_eos = (x==eos).cumsum(-1)==1`,
    `token_mask = x!=eos`, `valid = first_eos[...,1:] | token_mask[...,1:]`."""

    def test_counts_content_plus_exactly_one_terminal_eos(self):
        from scripts.eval.compute_gen_ppl_flm import _score_batch

        eos_id = 99
        # [content, content, content, EOS, EOS, EOS] -- 3 content + first EOS
        # should be valid (4 of the 6 raw positions), but predicted positions
        # are only 5 (shifted by one for next-token loss).
        sample_chunk = torch.tensor([[1, 2, 3, eos_id, eos_id, eos_id]])

        class _TinyModel:
            def __call__(self, x):
                vocab = 100
                logits = torch.zeros(x.shape[0], x.shape[1], vocab)

                class _Out:
                    pass

                out = _Out()
                out.logits = logits
                return out

        _weighted, valid_count = _score_batch(sample_chunk, _TinyModel(), eos_id)
        # Predicted positions 1..5 (0-indexed, 5 of them): targets are
        # [2,3,eos,eos,eos]. first_eos is true only at index 3 (the first
        # eos). token_mask true at indices 0,1 (content 2,3) and false at
        # 3,4,5 wait -- need positions 1..5 of the ORIGINAL 6-length array.
        # Just assert the count directly from the known construction:
        # content tokens at shifted-positions for targets 2,3 (2 valid) +
        # exactly one first-eos (1 valid) = 3 valid out of 5 predicted.
        assert valid_count == 3.0

    def test_no_eos_present_counts_all_predicted_tokens(self):
        from scripts.eval.compute_gen_ppl_flm import _score_batch

        eos_id = 99
        sample_chunk = torch.tensor([[1, 2, 3, 4]])

        class _TinyModel:
            def __call__(self, x):
                vocab = 100
                logits = torch.zeros(x.shape[0], x.shape[1], vocab)

                class _Out:
                    pass

                out = _Out()
                out.logits = logits
                return out

        _weighted, valid_count = _score_batch(sample_chunk, _TinyModel(), eos_id)
        assert valid_count == 3.0  # 4 tokens -> 3 predicted positions, all valid
