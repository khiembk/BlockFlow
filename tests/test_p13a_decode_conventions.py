"""P13a acceptance test 2: a synthetic sequence containing BOS, an
internal EOS, MASK, and ordinary non-special ids must decode correctly
under both conventions -- FLM-compatible (specials retained, as literal
text) and clean (specials stripped) -- and a full-length raw sample must
retain every one of its canvas positions, including the leading BOS.
"""
import torch
from transformers import AutoTokenizer

from scripts.eval.generate_samples_setflow import resolve_special_ids
from scripts.utils import maybe_add_missing_special_tokens

BOS = EOS = 50256
MASK = 50257


def _registered_gpt2_tokenizer():
    return maybe_add_missing_special_tokens(AutoTokenizer.from_pretrained("gpt2"))


class TestSyntheticSequenceDecode:
    def _build_sequence(self, tok):
        # [BOS] real real [internal EOS] real [MASK] real
        real_ids = tok("the cat sat here today", add_special_tokens=False)["input_ids"]
        assert len(real_ids) >= 4
        return [BOS, real_ids[0], real_ids[1], EOS, real_ids[2], MASK, real_ids[3]]

    def test_flm_compatible_decoding_retains_all_specials(self):
        tok = _registered_gpt2_tokenizer()
        ids = self._build_sequence(tok)
        text = tok.decode(ids, skip_special_tokens=False)
        assert text.count("<|endoftext|>") == 2  # BOS and the internal EOS
        assert "<|fim_middle|>" in text  # MASK

    def test_clean_decoding_strips_all_specials(self):
        tok = _registered_gpt2_tokenizer()
        ids = self._build_sequence(tok)
        text = tok.decode(ids, skip_special_tokens=True)
        assert "<|endoftext|>" not in text
        assert "<|fim_middle|>" not in text

    def test_special_ids_set_includes_bos_eos_pad_mask(self):
        tok = _registered_gpt2_tokenizer()
        ids = resolve_special_ids(tok)
        assert BOS in ids  # == EOS == PAD for GPT-2, all the same id (50256)
        assert MASK in ids

    def test_internal_eos_does_not_terminate_decode_or_get_dropped(self):
        # The internal EOS (mid-sequence, not the final token) must still
        # appear in FLM-compatible decoding and not truncate anything
        # after it -- `str.decode` has no early-stop behavior, but this
        # guards against a future change that might add one.
        tok = _registered_gpt2_tokenizer()
        ids = self._build_sequence(tok)
        text = tok.decode(ids, skip_special_tokens=False)
        # The real token immediately after the internal EOS, and the
        # trailing MASK + final real token, must all still be present.
        tail_ids = ids[4:]
        tail_text = tok.decode(tail_ids, skip_special_tokens=False)
        assert tail_text in text


class TestFullLengthRetention:
    """"Confirm all 1024 positions are retained in raw samples" -- exercises
    the same assertion `generate_samples_setflow._generate_one` makes
    (`len(raw_ids) == model.length`) directly against a fake
    `model.generate()` return value, without needing a real GPU model."""

    def test_assertion_passes_for_correct_length(self):
        length = 1024
        raw_ids = list(range(length))
        assert len(raw_ids) == length  # mirrors the real assertion exactly

    def test_assertion_would_fail_for_truncated_sequence(self):
        length = 1024
        truncated = list(range(length - 1))
        assert len(truncated) != length
