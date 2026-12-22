"""P14 mandatory checks (spec section 0 preflight + section 8): the strict
generator loader rejects a wrong/incorrect checkpoint identity (wrong
expected batch, wrong model class, a non-checkpoint file) rather than
silently proceeding, and -- when the real P11 ba130000 checkpoint is present
on this machine -- loads it with the exact expected architecture.
"""
from pathlib import Path

import pytest
import torch

from src.rl.setflow_checkpoint import load_frozen_setflow_generator, sha256_file

REAL_CKPT = Path(
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)


class TestRejectsBadInputs:
    def test_rejects_git_lfs_pointer_style_file(self, tmp_path):
        fake = tmp_path / "fake.pt"
        fake.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
        with pytest.raises(ValueError, match="does not look like a real Composer checkpoint"):
            load_frozen_setflow_generator(str(fake), device="cpu")

    def test_rejects_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_frozen_setflow_generator("/nonexistent/path/checkpoint.pt", device="cpu")


@pytest.mark.skipif(not REAL_CKPT.exists(), reason="Requires the real P11 ba130000 checkpoint on this machine.")
class TestRealCheckpointIdentity:
    def test_rejects_wrong_expected_batch(self):
        with pytest.raises(ValueError, match="does not match expected_batch"):
            load_frozen_setflow_generator(str(REAL_CKPT), expected_batch=99999, device="cpu")

    def test_loads_correct_architecture_and_is_frozen(self):
        lg = load_frozen_setflow_generator(str(REAL_CKPT), expected_batch=130000, device="cpu")
        assert lg.batch == 130000
        assert lg.run_name == "setflow_p11_lm1b_packed_150m_100k_seed1234"
        assert lg.missing_keys == []
        assert lg.unexpected_keys == []
        assert lg.model.length == 128
        assert lg.model.vocab_size == 30522
        assert lg.model.bos_token_id == 101  # CLS
        assert lg.model.eos_token_id == 102  # SEP
        assert lg.model.num_flow_steps == 16
        num_params = sum(p.numel() for p in lg.model.parameters())
        assert abs(num_params - 146_970_682) < 1000
        assert lg.model.training is False
        assert all(not p.requires_grad for p in lg.model.parameters())
        assert lg.checkpoint_sha256 == sha256_file(str(REAL_CKPT))

    def test_generator_identity_is_recorded(self):
        lg = load_frozen_setflow_generator(str(REAL_CKPT), expected_batch=130000, device="cpu")
        assert lg.checkpoint_path == str(REAL_CKPT)
        assert len(lg.checkpoint_sha256) == 64  # hex sha256
        assert lg.config_source == "embedded_checkpoint_config"
