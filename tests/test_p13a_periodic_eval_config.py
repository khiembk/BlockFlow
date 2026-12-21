"""P13a acceptance test 4: the P13 periodic evaluator must resolve
max_length=1024 and the correct (GPT-2) source tokenizer for an OWT run,
and the existing BERT/128 LM1B evaluation path must still resolve
correctly and unchanged. Also covers the run-identity fingerprint (used to
decide whether a manifest's previously-"completed" results actually cover
the CURRENT invocation) and the run-specific (not shared results/p9/...)
manifest default.
"""
from pathlib import Path

import pytest

from scripts.eval.periodic_setflow_eval import compute_run_identity, resolve_run_config

GPT2_OWT_CONFIG = Path(
    "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
    "setflow_p13_owt_gpt2_1024_150m_100k_seed1234/.hydra/config.yaml"
)
BERT_LM1B_CONFIG = Path(
    "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
    "setflow_p11_lm1b_packed_150m_100k_seed1234/.hydra/config.yaml"
)

pytestmark = pytest.mark.skipif(
    not GPT2_OWT_CONFIG.exists() or not BERT_LM1B_CONFIG.exists(),
    reason="Requires the live P13 OWT and P11 LM1B runs' saved configs on this machine.",
)


class TestOwtRunResolvesCorrectly:
    def test_max_length_1024_and_gpt2_tokenizer(self):
        cfg = resolve_run_config(GPT2_OWT_CONFIG)
        assert cfg["model_length"] == 1024
        assert cfg["source_tokenizer"] == "gpt2"

    def test_eval_dataset_is_owt_validation_not_lm1b(self):
        cfg = resolve_run_config(GPT2_OWT_CONFIG)
        assert "owt" in cfg["eval_dataset_path"].lower()
        assert "lm1b" not in cfg["eval_dataset_path"].lower()


class TestLegacyBertRunStillWorks:
    def test_max_length_128_and_bert_tokenizer_unchanged(self):
        cfg = resolve_run_config(BERT_LM1B_CONFIG)
        assert cfg["model_length"] == 128
        assert cfg["source_tokenizer"] == "bert-base-uncased"
        assert "lm1b" in cfg["eval_dataset_path"].lower()


class TestRunIdentityFingerprint:
    def test_different_runs_get_different_identities(self):
        owt_cfg = resolve_run_config(GPT2_OWT_CONFIG)
        bert_cfg = resolve_run_config(BERT_LM1B_CONFIG)
        owt_identity = compute_run_identity(
            Path("/run/owt"), GPT2_OWT_CONFIG, 150, 1234, 16,
            "ranked_first_hitting_grid", "uniform_physical", owt_cfg,
        )
        bert_identity = compute_run_identity(
            Path("/run/bert"), BERT_LM1B_CONFIG, 150, 1234, 16,
            "ranked_first_hitting_grid", "uniform_physical", bert_cfg,
        )
        assert owt_identity != bert_identity
        assert owt_identity["source_tokenizer"] != bert_identity["source_tokenizer"]
        assert owt_identity["model_length"] != bert_identity["model_length"]

    def test_same_config_different_sample_count_differs(self):
        cfg = resolve_run_config(GPT2_OWT_CONFIG)
        identity_150 = compute_run_identity(
            Path("/run/owt"), GPT2_OWT_CONFIG, 150, 1234, 16,
            "ranked_first_hitting_grid", "uniform_physical", cfg,
        )
        identity_1000 = compute_run_identity(
            Path("/run/owt"), GPT2_OWT_CONFIG, 1000, 1234, 16,
            "ranked_first_hitting_grid", "uniform_physical", cfg,
        )
        assert identity_150 != identity_1000

    def test_identical_invocation_gives_identical_identity(self):
        cfg = resolve_run_config(GPT2_OWT_CONFIG)
        a = compute_run_identity(
            Path("/run/owt"), GPT2_OWT_CONFIG, 150, 1234, 16,
            "ranked_first_hitting_grid", "uniform_physical", cfg,
        )
        b = compute_run_identity(
            Path("/run/owt"), GPT2_OWT_CONFIG, 150, 1234, 16,
            "ranked_first_hitting_grid", "uniform_physical", cfg,
        )
        assert a == b


class TestManifestPathDefaultIsRunSpecific:
    def test_default_manifest_path_is_not_shared_p9_path(self):
        import argparse

        from scripts.eval import periodic_setflow_eval as m

        parser_source = __import__("inspect").getsource(m.main)
        # The old hardcoded default (`results/p9/manifest.json`) must be
        # gone; the new default is computed per-run-dir instead.
        assert 'default=str(REPO_ROOT / "results" / "p9"' not in parser_source
        assert "run_dir / \"eval\" / \"manifest.json\"" in parser_source
