"""P13a acceptance test 3: a MAUVE reference cache built against one
dataset/tokenizer/length/decoding-policy/seed must be REJECTED (not
silently reused) when a different invocation requests a mismatched one --
including the specific failure mode this task targets (an LM1B reference
silently reused for an OWT run), which the previous validation (only
reference_size/num_subsets/tokenizer/skip_special_tokens) could not catch.
"""
import argparse
import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from scripts.eval.robust_mauve_bootstrap import (
    build_or_load_reference_subsets,
    fingerprint_dataset_path,
    infer_split_label,
)
from scripts.utils import maybe_add_missing_special_tokens

OWT_VALID = "/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/owt_valid_bs1024_packed_setflow_gpt2.dat"
LM1B_TEST = "/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_test_bs128_packed_setflow.dat"

pytestmark = pytest.mark.skipif(
    not Path(OWT_VALID).exists() or not Path(LM1B_TEST).exists(),
    reason="Requires the real OWT valid and LM1B test packed caches on this machine.",
)


def _args(dataset_path, reference_subsets_json, **overrides):
    defaults = dict(
        dataset_path=dataset_path,
        reference_subsets_json=reference_subsets_json,
        reference_size=5,
        num_subsets=2,
        reference_seed=42,
        mauve_seed=1,
        tokenizer="gpt2",
        skip_special_tokens=True,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


@pytest.fixture
def gpt2_tok():
    return maybe_add_missing_special_tokens(AutoTokenizer.from_pretrained("gpt2"))


@pytest.fixture
def bert_tok():
    return maybe_add_missing_special_tokens(AutoTokenizer.from_pretrained("bert-base-uncased"))


class TestWrongDatasetRejected:
    def test_lm1b_reference_rejected_for_owt_invocation(self, tmp_path, gpt2_tok):
        ref_path = tmp_path / "ref.json"
        # Build against LM1B first...
        lm1b_args = _args(LM1B_TEST, str(ref_path), reference_size=5, tokenizer="bert-base-uncased")
        bert_tok = maybe_add_missing_special_tokens(AutoTokenizer.from_pretrained("bert-base-uncased"))
        build_or_load_reference_subsets(lm1b_args, bert_tok, 128)

        # ...then try to reuse it for an OWT invocation -- must reject,
        # not silently return the LM1B-built payload (the exact bug this
        # test targets: the OLD validation only checked reference_size/
        # num_subsets/tokenizer/skip_special_tokens, none of which differ
        # here in a way that would have caught this).
        owt_args = _args(OWT_VALID, str(ref_path), reference_size=5, tokenizer="bert-base-uncased")
        with pytest.raises(ValueError, match="does not match"):
            build_or_load_reference_subsets(owt_args, bert_tok, 1024)


class TestWrongFieldRejected:
    def test_wrong_sequence_length_rejected(self, tmp_path, gpt2_tok):
        ref_path = tmp_path / "ref.json"
        args = _args(OWT_VALID, str(ref_path))
        build_or_load_reference_subsets(args, gpt2_tok, 1024)
        with pytest.raises(ValueError, match="does not match"):
            build_or_load_reference_subsets(args, gpt2_tok, 128)  # wrong length

    def test_wrong_reference_seed_rejected(self, tmp_path, gpt2_tok):
        ref_path = tmp_path / "ref.json"
        args = _args(OWT_VALID, str(ref_path), reference_seed=42)
        build_or_load_reference_subsets(args, gpt2_tok, 1024)
        args2 = _args(OWT_VALID, str(ref_path), reference_seed=999)
        with pytest.raises(ValueError, match="does not match"):
            build_or_load_reference_subsets(args2, gpt2_tok, 1024)

    def test_wrong_mauve_seed_rejected(self, tmp_path, gpt2_tok):
        ref_path = tmp_path / "ref.json"
        args = _args(OWT_VALID, str(ref_path), mauve_seed=1)
        build_or_load_reference_subsets(args, gpt2_tok, 1024)
        args2 = _args(OWT_VALID, str(ref_path), mauve_seed=2)
        with pytest.raises(ValueError, match="does not match"):
            build_or_load_reference_subsets(args2, gpt2_tok, 1024)

    def test_wrong_reference_size_rejected(self, tmp_path, gpt2_tok):
        ref_path = tmp_path / "ref.json"
        args = _args(OWT_VALID, str(ref_path), reference_size=5)
        build_or_load_reference_subsets(args, gpt2_tok, 1024)
        args2 = _args(OWT_VALID, str(ref_path), reference_size=10)
        with pytest.raises(ValueError, match="does not match"):
            build_or_load_reference_subsets(args2, gpt2_tok, 1024)

    def test_wrong_skip_special_tokens_rejected(self, tmp_path, gpt2_tok):
        ref_path = tmp_path / "ref.json"
        args = _args(OWT_VALID, str(ref_path), skip_special_tokens=True)
        build_or_load_reference_subsets(args, gpt2_tok, 1024)
        args2 = _args(OWT_VALID, str(ref_path), skip_special_tokens=False)
        with pytest.raises(ValueError, match="does not match"):
            build_or_load_reference_subsets(args2, gpt2_tok, 1024)


class TestOwtNeverGrandfathered:
    """Do not grandfather missing identity metadata for new OWT runs."""

    def test_owt_reference_missing_new_fields_is_rejected_not_grandfathered(
        self, tmp_path, gpt2_tok
    ):
        ref_path = tmp_path / "ref.json"
        args = _args(OWT_VALID, str(ref_path))
        build_or_load_reference_subsets(args, gpt2_tok, 1024)

        # Simulate a pre-P13a reference file by stripping the new fields.
        payload = json.loads(ref_path.read_text())
        for field in ("dataset_fingerprint", "split_label", "sequence_length"):
            del payload[field]
        ref_path.write_text(json.dumps(payload))

        with pytest.raises(ValueError, match="does not match"):
            build_or_load_reference_subsets(args, gpt2_tok, 1024)


class TestLegacyStillGrandfathered:
    """Pre-existing LM1B reference files (built before this fix, missing
    the new fields) must keep working -- this is NOT an OWT dataset."""

    def test_lm1b_reference_missing_new_fields_is_grandfathered(self, tmp_path, bert_tok):
        ref_path = tmp_path / "ref.json"
        args = _args(LM1B_TEST, str(ref_path), tokenizer="bert-base-uncased")
        build_or_load_reference_subsets(args, bert_tok, 128)

        payload = json.loads(ref_path.read_text())
        for field in ("dataset_fingerprint", "split_label", "sequence_length"):
            del payload[field]
        ref_path.write_text(json.dumps(payload))

        # Should NOT raise -- missing fields on a non-OWT dataset are
        # grandfathered (backward compatibility with files built before
        # this fix existed).
        result = build_or_load_reference_subsets(args, bert_tok, 128)
        assert result is not None


class TestHelperFunctions:
    def test_fingerprint_changes_when_file_content_changes(self, tmp_path):
        f = tmp_path / "data.txt"
        f.write_text("hello")
        fp1 = fingerprint_dataset_path(str(f))
        f.write_text("hello world")
        fp2 = fingerprint_dataset_path(str(f))
        assert fp1 != fp2

    def test_split_label_inference(self):
        assert infer_split_label("owt_valid_bs1024_packed_setflow_gpt2.dat") == "validation"
        assert infer_split_label("lm1b_test_bs128_packed_setflow.dat") == "test"
        assert infer_split_label("owt_train_bs1024_packed_setflow_gpt2.dat") == "train"
