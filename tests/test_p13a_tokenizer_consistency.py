"""P13a acceptance test 1: training and eval tokenizers must agree,
including an explicit raw ID 50257 (SetFlow-on-GPT-2's mask_token_id)
round-trip test, and the GPT-2-large SCORING tokenizer/model must remain
completely unaffected by SetFlow's special-token registration. Covers both
`generate_samples_setflow.py` and `compute_gen_ppl_flm.py`'s tokenizer
resolution, and (structurally) both the serial and parallel generation
paths, which now share the exact same `resolve_and_validate_tokenizer`
helper (no separate/divergent logic to drift out of sync).
"""
import inspect

import pytest
from transformers import AutoTokenizer

from scripts.eval.compute_gen_ppl_flm import (
    _get_eval_tokenizer,
    resolve_and_validate_source_tokenizer,
)
from scripts.eval.generate_samples_setflow import (
    _worker_generate_shard,
    resolve_and_validate_tokenizer,
)
from scripts.utils import maybe_add_missing_special_tokens

GPT2_OWT_CONFIG = "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/setflow_p13_owt_gpt2_1024_150m_100k_seed1234/.hydra/config.yaml"
BERT_LM1B_CONFIG = "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/setflow_p11_lm1b_packed_150m_100k_seed1234/.hydra/config.yaml"

pytestmark = pytest.mark.skipif(
    not __import__("pathlib").Path(GPT2_OWT_CONFIG).exists(),
    reason="Requires the live P13 OWT run's saved config on this machine.",
)


class TestRawId50257:
    """The exact bug this task fixes: a raw, unregistered GPT-2 tokenizer
    silently DROPS id 50257 when decoding (empty string, no error)."""

    def test_raw_unregistered_tokenizer_silently_drops_id_50257(self):
        raw = AutoTokenizer.from_pretrained("gpt2")
        assert raw.decode([50257]) == ""  # the bug, confirmed present upstream

    def test_registered_tokenizer_correctly_decodes_id_50257(self):
        tok = maybe_add_missing_special_tokens(AutoTokenizer.from_pretrained("gpt2"))
        assert tok.mask_token_id == 50257
        assert tok.decode([50257], skip_special_tokens=False) == "<|fim_middle|>"
        # Clean (FLM "samples" / human-readable) convention strips it entirely.
        assert tok.decode([50257], skip_special_tokens=True) == ""

    def test_generate_samples_setflow_resolves_registered_tokenizer(self):
        tok, model_ids = resolve_and_validate_tokenizer("gpt2", GPT2_OWT_CONFIG)
        assert len(tok) == 50258
        assert tok.mask_token_id == 50257
        assert model_ids["vocab_size"] == 50258
        assert model_ids["bos_token_id"] == model_ids["eos_token_id"] == 50256
        assert model_ids["mask_token_id"] == 50257

    def test_compute_gen_ppl_flm_resolves_registered_tokenizer(self):
        tok = resolve_and_validate_source_tokenizer("gpt2", GPT2_OWT_CONFIG)
        assert len(tok) == 50258
        assert tok.mask_token_id == 50257
        # Sequence containing BOS/EOS, a real id, and MASK -- FLM-compatible
        # (specials-retained) decode must not silently vanish the MASK id.
        from scripts.eval.compute_gen_ppl_flm import decode_raw_ids_with_specials

        text = decode_raw_ids_with_specials([[50256, 1, 2, 50257, 3]], tok)[0]
        assert "<|fim_middle|>" in text


class TestMismatchDetection:
    def test_generate_samples_setflow_rejects_wrong_tokenizer_family(self):
        with pytest.raises(ValueError, match="does not match"):
            resolve_and_validate_tokenizer("bert-base-uncased", GPT2_OWT_CONFIG)

    def test_compute_gen_ppl_flm_rejects_wrong_tokenizer_family(self):
        with pytest.raises(ValueError, match="does not match"):
            resolve_and_validate_source_tokenizer("bert-base-uncased", GPT2_OWT_CONFIG)


class TestLegacyBertPathUnaffected:
    """Preserve legacy BERT/128 checkpoint behavior -- validate model/
    tokenizer compatibility instead of blindly assuming GPT-2 for every
    run."""

    @pytest.mark.skipif(
        not __import__("pathlib").Path(BERT_LM1B_CONFIG).exists(),
        reason="Requires the P11 LM1B run's saved config on this machine.",
    )
    def test_bert_tokenizer_still_resolves_correctly(self):
        tok, model_ids = resolve_and_validate_tokenizer("bert-base-uncased", BERT_LM1B_CONFIG)
        assert len(tok) == 30522
        assert model_ids["bos_token_id"] == 101  # CLS, not the generic 102-aliased value
        assert model_ids["eos_token_id"] == 102  # SEP


class TestScoringModelTokenizerUnchanged:
    """Do not add SetFlow's mask token to the evaluator's vocabulary."""

    def test_eval_tokenizer_is_not_special_token_registered(self):
        tok = _get_eval_tokenizer("gpt2-large")
        # Only pad=eos aliasing happens (FLM/ELF's own convention) -- no
        # vocabulary growth, no mask_token registration of any kind.
        assert len(tok) == 50257
        assert tok.pad_token_id == tok.eos_token_id == 50256
        assert tok.mask_token is None


class TestParallelPathSharesResolution:
    """Structural regression guard: `_worker_generate_shard` (the parallel
    generation path) must call the SAME validated-tokenizer-resolution
    helper as the serial path, not a separate/divergent
    `AutoTokenizer.from_pretrained` call that could silently drift out of
    sync with it."""

    def test_worker_generate_shard_calls_resolve_and_validate_tokenizer(self):
        source = inspect.getsource(_worker_generate_shard)
        assert "resolve_and_validate_tokenizer(" in source
        assert "AutoTokenizer.from_pretrained(" not in source
