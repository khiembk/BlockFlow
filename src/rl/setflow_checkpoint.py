"""P14 Stage 2: strict loader for the frozen P11 SetFlow generator.

Supports two config sources, in priority order:
  1. An explicit `config_path` to a saved Hydra `.hydra/config.yaml` (the
     convention `scripts/eval/generate_samples_setflow.py` already uses).
  2. The config embedded INSIDE the Composer checkpoint itself
     (`state.integrations.huggingface.model.config.content`) -- Composer's
     HuggingFace integration serializes the exact resolved config dict at
     save time, so this is not a synthesized/default config, it is the
     literal dict Hydra produced for this run. This path exists because the
     P11 run's `.hydra/config.yaml` lives on the training host's local
     scratch filesystem and is not reachable from a different host that only
     shares the checkpoint file itself (e.g. this repo's A40 Stage 2 worker,
     which does not share `/scratch` with the H100 training host).

If both are available, their resolved `model.config` dicts are compared and
a mismatch raises loudly rather than silently preferring one.
"""
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import hydra.utils
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer, PreTrainedTokenizer

from src.denoiser.setflow import SetFlow, SetFlowConfig
from scripts.utils import maybe_add_missing_special_tokens


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_composer_model_prefix(raw_state_dict: dict) -> dict:
    """Composer prefixes every parameter key with `model.`; strip it before
    calling `Module.load_state_dict` (mirrors
    `generate_samples_blockflow.py::strip_composer_model_prefix`)."""
    return {
        k[len("model."):]: v
        for k, v in raw_state_dict.items()
        if k.startswith("model.")
    }


@dataclass
class LoadedGenerator:
    model: SetFlow
    tokenizer: PreTrainedTokenizer
    config_dict: dict
    config_source: str  # "config_path" | "embedded_checkpoint_config"
    checkpoint_path: str
    checkpoint_sha256: str
    config_path: Optional[str]
    config_sha256: Optional[str]
    batch: int
    run_name: str
    rank_zero_seed: Optional[int]
    missing_keys: list = field(default_factory=list)
    unexpected_keys: list = field(default_factory=list)


def _load_raw_checkpoint(checkpoint_path: str) -> dict:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    with open(path, "rb") as f:
        header = f.read(4)
    if header[:2] not in (b"PK", b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05"):
        # Not a zip archive and not a recognizable pickle protocol header --
        # most likely a Git LFS pointer file rather than real checkpoint data.
        raise ValueError(
            f"{checkpoint_path!r} does not look like a real Composer checkpoint "
            f"(unexpected file header {header!r}); refusing to load. Check for "
            f"an un-pulled Git LFS pointer."
        )
    return torch.load(str(path), map_location="cpu", weights_only=False)


def _embedded_config_dict(ckpt: dict) -> tuple[dict, str]:
    state = ckpt["state"]
    hf_cfg_payload = state["integrations"]["huggingface"]["model"]["config"]
    cls_path = hf_cfg_payload.get("class")
    if cls_path != "src.denoiser.setflow.SetFlow":
        raise ValueError(
            f"Checkpoint model class {cls_path!r} is not 'src.denoiser.setflow."
            f"SetFlow'; refusing to load an unrelated architecture as the P14 "
            f"generator."
        )
    return dict(hf_cfg_payload["content"]), state.get("run_name")


def _configs_agree(a: dict, b: dict) -> list[str]:
    mismatches = []
    keys = set(a.keys()) | set(b.keys())
    for k in keys:
        if k == "backbone_config":
            continue  # compared field-by-field below; nested dict equality is noisy to report
        if a.get(k) != b.get(k):
            mismatches.append(f"{k}: config_path={a.get(k)!r} embedded={b.get(k)!r}")
    a_bb, b_bb = a.get("backbone_config", {}), b.get("backbone_config", {})
    for k in set(a_bb.keys()) | set(b_bb.keys()):
        if a_bb.get(k) != b_bb.get(k):
            mismatches.append(f"backbone_config.{k}: config_path={a_bb.get(k)!r} embedded={b_bb.get(k)!r}")
    return mismatches


def resolve_generator_config(
    checkpoint_path: str,
    config_path: Optional[str] = None,
) -> tuple[dict, str, dict]:
    """Returns `(config_dict, source_label, raw_checkpoint)`. Loads the raw
    checkpoint exactly once."""
    ckpt = _load_raw_checkpoint(checkpoint_path)
    embedded_dict, _run_name = _embedded_config_dict(ckpt)

    if config_path is not None and Path(config_path).exists():
        file_cfg = OmegaConf.load(config_path)
        file_dict = OmegaConf.to_container(file_cfg.model.config, resolve=True)
        mismatches = _configs_agree(file_dict, embedded_dict)
        if mismatches:
            raise ValueError(
                f"config_path={config_path!r} and the checkpoint's embedded "
                f"config disagree: {'; '.join(mismatches)}. Refusing to pick "
                f"one silently -- verify which is the true paired config."
            )
        return file_dict, "config_path", ckpt

    return embedded_dict, "embedded_checkpoint_config", ckpt


def load_frozen_setflow_generator(
    checkpoint_path: str,
    config_path: Optional[str] = None,
    expected_batch: Optional[int] = None,
    device: str = "cuda",
) -> LoadedGenerator:
    """Strict loader for the frozen P14 generator.

    Verifies: checkpoint batch count (vs `expected_batch`), model class,
    missing/unexpected state_dict keys empty, and tokenizer/special-id
    agreement with the resolved config. Freezes the returned model
    (`eval()` + `requires_grad_(False)`) and moves it to `device`.
    """
    config_dict, config_source, ckpt = resolve_generator_config(checkpoint_path, config_path)
    state = ckpt["state"]

    run_name = state.get("run_name")
    timestamp = state.get("timestamp", {}).get("Timestamp", {})
    batch = timestamp.get("batch")
    if expected_batch is not None and batch != expected_batch:
        raise ValueError(
            f"Checkpoint batch={batch} does not match expected_batch="
            f"{expected_batch} (run_name={run_name!r}, checkpoint_path="
            f"{checkpoint_path!r}). Refusing to silently use the wrong "
            f"checkpoint identity."
        )

    # The embedded-checkpoint config is the model's own `.to_dict()`-style
    # serialization (via Composer's HuggingFace integration): it carries
    # `backbone_config._target_` but has no top-level `_target_` of its own
    # (unlike a real `.hydra/config.yaml`'s `cfg.model.config` node, which
    # Hydra always annotates). Inject it explicitly -- we already verified
    # `cls_path == "src.denoiser.setflow.SetFlow"` above, so the config class
    # is unambiguously `SetFlow.config_class`, not a synthesized guess.
    cfg_with_target = dict(config_dict)
    cfg_with_target.setdefault("_target_", f"{SetFlowConfig.__module__}.{SetFlowConfig.__qualname__}")
    cfg_node = OmegaConf.create(cfg_with_target)
    model_config = hydra.utils.instantiate(cfg_node, _recursive_=False)
    if not isinstance(model_config, SetFlowConfig):
        raise ValueError(
            f"Instantiated config is {type(model_config)}, expected SetFlowConfig."
        )
    # Some older checkpoints embed a `tokenization_config` sub-dict that
    # predates this repo adding `cls_token_id`/`sep_token_id` to it (see
    # `scripts/utils.py::_make_tokenization_config`) -- re-running
    # `SetFlowConfig.__init__`'s cls/sep override logic on that stale
    # sub-dict silently falls back to the lossy generic bos==eos==SEP
    # resolution. The embedded config's TOP-LEVEL `bos_token_id`/
    # `eos_token_id`/etc fields are the model's actual originally-resolved
    # values (captured from the already-constructed config object, not
    # re-derived), so they are authoritative -- re-apply them explicitly
    # rather than trusting a second pass through the override logic.
    for field_name in ("bos_token_id", "eos_token_id", "pad_token_id", "mask_token_id", "vocab_size"):
        if field_name in config_dict:
            setattr(model_config, field_name, config_dict[field_name])

    tokenizer_name = config_dict.get("tokenizer_name")
    if not tokenizer_name:
        raise ValueError("Resolved generator config has no tokenizer_name.")
    tokenizer = maybe_add_missing_special_tokens(AutoTokenizer.from_pretrained(tokenizer_name))

    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if cls_id is not None and sep_id is not None:
        expected_bos, expected_eos = cls_id, sep_id
    else:
        expected_bos, expected_eos = tokenizer.bos_token_id, tokenizer.eos_token_id

    mismatches = []
    if len(tokenizer) != model_config.vocab_size:
        mismatches.append(f"vocab_size: tokenizer={len(tokenizer)} model={model_config.vocab_size}")
    if expected_bos != model_config.bos_token_id:
        mismatches.append(f"bos_token_id: tokenizer={expected_bos} model={model_config.bos_token_id}")
    if expected_eos != model_config.eos_token_id:
        mismatches.append(f"eos_token_id: tokenizer={expected_eos} model={model_config.eos_token_id}")
    if tokenizer.pad_token_id != model_config.pad_token_id:
        mismatches.append(f"pad_token_id: tokenizer={tokenizer.pad_token_id} model={model_config.pad_token_id}")
    if mismatches:
        raise ValueError(
            f"Tokenizer {tokenizer_name!r} does not match checkpoint config: "
            f"{'; '.join(mismatches)}"
        )

    model = SetFlow(model_config, tokenizer=tokenizer)
    stripped_sd = strip_composer_model_prefix(state["model"])
    missing, unexpected = model.load_state_dict(stripped_sd, strict=False)
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint load had missing={missing} unexpected={unexpected}; "
            f"refusing to run with an incompletely-loaded generator."
        )

    model.eval()
    model.requires_grad_(False)
    model = model.to(device)

    return LoadedGenerator(
        model=model,
        tokenizer=tokenizer,
        config_dict=config_dict,
        config_source=config_source,
        checkpoint_path=str(Path(checkpoint_path)),
        checkpoint_sha256=sha256_file(checkpoint_path),
        config_path=config_path if (config_path and Path(config_path).exists()) else None,
        config_sha256=sha256_file(config_path) if (config_path and Path(config_path).exists()) else None,
        batch=batch,
        run_name=run_name,
        rank_zero_seed=state.get("rank_zero_seed"),
        missing_keys=list(missing),
        unexpected_keys=list(unexpected),
    )
