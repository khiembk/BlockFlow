#!/usr/bin/env python
"""Generates unconditional samples from a trained `AdaptiveBlockFlow` (one-hot
vocab-space Stage-1 VFM) composer checkpoint, for MAUVE evaluation.

Deliberately does NOT use `scripts/eval/model_loading.py::load_eval_model`:
that loader's legacy-denoiser fallback (`_load_legacy_denoiser`) only
dispatches on `"mdlm"`/`"ar-"`/`"setdlm"` substrings in the checkpoint path,
falling back to `BD3LM` (a structurally different backbone/denoiser) for
anything else -- including "blockflow". Calling it here would silently
reconstruct the wrong model. `load_blockflow_checkpoint` below is a small,
dedicated loader instead, built from the exact training config (see
`bash_scripts/run_train_blockflow_lm1b.sh`) and verified by
`tests/test_generate_samples_blockflow.py` to load with zero missing/
unexpected state-dict keys.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.eval.token_diversity import token_diversity_diagnostics
from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig

LM1B_BACKBONE_CONFIG = {
    "_target_": "src.backbone.dit_continuous.ContinuousDIT",
    "length": 128,
    "causal_attention": False,
    "adaln": True,
    "hidden_size": 512,
    "cond_dim": 128,
    "n_heads": 8,
    "num_layers": 24,
    "dropout": 0.0,
    "tie_word_embeddings": True,
    "vocab_size": 30522,
    "block_size": 16,
    "attn_backend": "sdpa",
    "pretrained_model_name_or_path": None,
    "pretrained_embedding_model": None,
    "freeze_pretrained_embeddings": True,
}
LM1B_TOKENIZATION_CONFIG = {
    "vocab_size": 30522,
    "mask_token_id": 103,
    "pad_token_id": 0,
    "bos_token_id": 102,
    "eos_token_id": 102,
    "pad_vocab_size_multiple": 1,
}


def build_lm1b_blockflow_model(
    tokenizer,
    commit_size: int = 16,
    flow_scope: str = "all_remaining",
    hidden_size: int = 512,
    num_layers: int = 24,
    n_heads: int = 8,
    gaussian_logit_residual: bool = False,
    evidence_scale: float = 1.0,
    evidence_max_coeff: float = 50.0,
    continuous_embedding_type: str = "mlp",
) -> AdaptiveBlockFlow:
    backbone_config = dict(LM1B_BACKBONE_CONFIG)
    backbone_config.update(
        hidden_size=hidden_size,
        num_layers=num_layers,
        n_heads=n_heads,
        continuous_embedding_type=continuous_embedding_type,
    )
    config = AdaptiveBlockFlowConfig(
        commit_size=commit_size,
        sampling_eps=1e-3,
        length=128,
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=dict(LM1B_TOKENIZATION_CONFIG),
        attn_backend="sdpa",
        flow_scope=flow_scope,
        active_attention="isolated_blocks",
        gaussian_logit_residual=gaussian_logit_residual,
        evidence_scale=evidence_scale,
        evidence_max_coeff=evidence_max_coeff,
    )
    return AdaptiveBlockFlow(config, tokenizer=tokenizer)


def strip_composer_model_prefix(raw_state_dict: dict) -> dict:
    """Composer's `HuggingFaceModel` wrapper saves the denoiser's state dict
    with every key prefixed `"model."` (e.g. `"model.backbone.vocab_embed..."`
    -> strip to `"backbone.vocab_embed..."`). Factored out so it can be unit
    tested independent of the (slow-to-construct) real LM1B-scale model."""
    return {
        k[len("model.") :]: v
        for k, v in raw_state_dict.items()
        if k.startswith("model.")
    }


def load_composer_checkpoint_into_model(
    model: AdaptiveBlockFlow, checkpoint_path: str
) -> tuple[AdaptiveBlockFlow, list, list]:
    """Loads a composer-native checkpoint's state dict into an already
    constructed `model` in place. Returns `(model, missing_keys,
    unexpected_keys)` -- callers should assert both are empty before trusting
    the loaded model."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    stripped_sd = strip_composer_model_prefix(ckpt["state"]["model"])
    missing, unexpected = model.load_state_dict(stripped_sd, strict=False)
    return model, list(missing), list(unexpected), ckpt


def load_blockflow_checkpoint(
    checkpoint_path: str,
    tokenizer,
    device: torch.device,
    hidden_size: int = 512,
    num_layers: int = 24,
    n_heads: int = 8,
    gaussian_logit_residual: bool = False,
    evidence_scale: float = 1.0,
    evidence_max_coeff: float = 50.0,
    continuous_embedding_type: str = "mlp",
) -> tuple[AdaptiveBlockFlow, dict]:
    """Loads a composer-native `AdaptiveBlockFlow` checkpoint (`ckpt["state"]
    ["model"]`, keys prefixed `"model."`). Returns the model (in eval mode,
    on `device`) and a small metadata dict (batch number if recoverable,
    checkpoint path, file mtime) for honest result reporting."""
    model = build_lm1b_blockflow_model(
        tokenizer,
        hidden_size=hidden_size,
        num_layers=num_layers,
        n_heads=n_heads,
        gaussian_logit_residual=gaussian_logit_residual,
        evidence_scale=evidence_scale,
        evidence_max_coeff=evidence_max_coeff,
        continuous_embedding_type=continuous_embedding_type,
    )
    model, missing, unexpected, ckpt = load_composer_checkpoint_into_model(
        model, checkpoint_path
    )
    model.eval()
    model = model.to(device)

    timestamp = ckpt["state"].get("timestamp", {})
    batch = None
    if hasattr(timestamp, "batch"):
        batch = (
            int(timestamp.batch.value)
            if hasattr(timestamp.batch, "value")
            else int(timestamp.batch)
        )
    metadata = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_mtime": Path(checkpoint_path).stat().st_mtime,
        "batch": batch,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }
    return model, metadata


def entropy_at_commit_positions(
    p_theta: torch.Tensor, active_mask: torch.Tensor, commit_size: int
) -> list[float]:
    """Replicates `AdaptiveBlockFlow.generate`'s own commit-selection logic
    (`active_positions = active_mask[0].nonzero(...); commit_positions =
    active_positions[:commit_size]`, see src/denoiser/blockflow.py) to
    compute the categorical entropy of `p_theta` (already softmax'd
    probabilities, per `_solve_flow_round`) at exactly the positions that
    get committed that round -- the real uncertainty the model had at the
    moment it decided, as opposed to a later teacher-forced re-scoring."""
    probs = _probs_at_commit_positions(p_theta, active_mask, commit_size)
    if probs is None:
        return []
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    return entropy.detach().cpu().tolist()


def _probs_at_commit_positions(
    p_theta: torch.Tensor, active_mask: torch.Tensor, commit_size: int
) -> torch.Tensor | None:
    active_positions = active_mask[0].nonzero(as_tuple=True)[0]
    commit_positions = active_positions[:commit_size]
    if commit_positions.numel() == 0:
        return None
    return p_theta[0, commit_positions]


def max_prob_at_commit_positions(
    p_theta: torch.Tensor, active_mask: torch.Tensor, commit_size: int
) -> list[float]:
    """Same commit-position selection as `entropy_at_commit_positions`
    (P4-0A: real, non-teacher-forced max-probability at the moment of
    commitment -- used for the `>0.9`/`>0.99` confidence-fraction metrics).
    Additive, does not change `entropy_at_commit_positions`'s existing
    return shape/semantics."""
    probs = _probs_at_commit_positions(p_theta, active_mask, commit_size)
    if probs is None:
        return []
    return probs.max(dim=-1).values.detach().cpu().tolist()


def seq_rep_4(samples: list[str], tokenizer) -> dict:
    """seq-rep-4 (Welleck et al. 2020, "Neural Text Degeneration with
    Unlikelihood Training", ICLR 2020, https://arxiv.org/abs/1908.04319),
    built specifically for the UNCONDITIONAL/open-ended generation setting
    this model is evaluated under (unconditional generation from a single
    BOS token, matching that paper's own task). Per sample:
    `seq-rep-4 = 1.0 - |unique 4-grams| / |total 4-grams|` -- the fraction
    of a sample's own 4-grams that are DUPLICATES of an earlier 4-gram in
    that same sample (0.0 = no repeated 4-grams at all, 1.0 would mean every
    4-gram is a repeat of some earlier one). Computed over the model's own
    tokenizer, `add_special_tokens=False`, matching `generated_text_entropy`
    above. The paper reports mean seq-rep-4 across generated samples (e.g.
    greedy decoding on GPT-2-scale models: ~0.442, vs. human text: ~0.006)
    -- this function returns that same per-sample-then-averaged mean.

    Samples with fewer than 4 tokens have no 4-grams to repeat and are
    excluded from the mean (not scored as 0.0, which would be an unearned
    "no repetition" result for a sequence too short to repeat anything)."""
    rates: list[float] = []
    for text in samples:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < 4:
            continue
        four_grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
        rates.append(1.0 - len(set(four_grams)) / len(four_grams))
    if not rates:
        return {"mean_seq_rep_4": 0.0, "num_samples_scored": 0}
    return {
        "mean_seq_rep_4": sum(rates) / len(rates),
        "num_samples_scored": len(rates),
    }


def generated_text_entropy(samples: list[str], tokenizer) -> dict:
    """Matches this project's actual reference implementation EXACTLY:
    `flm/metrics.py:306-312`'s `record_entropy` (the FLM paper this whole
    BlockFlow project is built on and compared against) and CorrFlow's
    `eval_genppl_entropy.py` independently agree on this same convention --
    per-sample entropy (nats, natural log) of that sample's own
    token-count distribution (`torch.unique` counts, `torch.special.entr`
    summed), averaged across samples via a mean -- NOT pooled across the
    whole corpus, and NOT normalized by sequence length. This deliberately
    replaced an earlier pooled-corpus-in-bits implementation ("Ent-n", Zhang
    et al. 2018) that, while a real literature metric, is not what this
    project's own actual reference codebases use -- do not reintroduce it.

    NOT to be confused with `entropy_at_commit_positions` above (the
    model's own predictive confidence at the moment it committed each
    token, a property of `p_theta`, not of the final decoded string)."""
    entropies: list[float] = []
    for text in samples:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        ids_t = torch.tensor(ids)
        _, counts = torch.unique(ids_t, return_counts=True, sorted=False)
        entropy = torch.special.entr(counts.float() / counts.sum()).sum().item()
        entropies.append(entropy)
    if not entropies:
        return {"mean_sample_entropy_nats": 0.0, "num_samples_scored": 0}
    return {
        "mean_sample_entropy_nats": sum(entropies) / len(entropies),
        "num_samples_scored": len(entropies),
    }


def generate_samples(
    model: AdaptiveBlockFlow,
    tokenizer,
    num_samples: int,
    max_new_tokens: int,
    num_flow_steps: int,
    base_seed: int,
    device: torch.device,
    skip_special_tokens: bool = True,
    log_every: int = 10,
    checkpoint_every: int = 20,
    partial_output_path: str | None = None,
    capture_entropy_at_commit: bool = False,
    do_sample: bool = False,
    fixed_length: bool = False,
) -> tuple[list[str], float, list[float], list[float], dict]:
    """Unconditional generation: seeds every sample from a single BOS token,
    matching this repo's own established convention in
    `scripts/eval/uncond_gen_ppl.py` (`input_ids =
    torch.tensor([model.tokenizer.bos_token_id])[None, :]`). Uses
    `model.bos_token_id` (from the denoiser config, 102 for this LM1B run --
    bert-base-uncased's own `tokenizer.bos_token_id` is unset since BERT has
    no native BOS concept) rather than the raw tokenizer attribute.

    Writes partial progress to `partial_output_path` every `checkpoint_every`
    samples (if given) so a crash/kill partway through a long run (observed
    once in practice -- cause undetermined, possibly transient GPU
    contention with another process) still leaves an honestly-labeled
    partial result on disk instead of losing all generated samples.

    If `capture_entropy_at_commit`, wraps `model._solve_flow_round` (same
    technique already used by `tests/test_blockflow_generate_all_active.py`'s
    `_generate_with_active_counts` helper -- not a change to
    `src/denoiser/blockflow.py` itself) to record the categorical entropy of
    each round's final `p_theta` at exactly the positions `generate` commits
    that round. Returns a flat list of per-committed-position entropy values
    across every sample (NOT teacher-forced entropy -- see
    `entropy_at_commit_positions`).

    `fixed_length=False` (default, "native" mode): `model.generate(...)` is
    called with its own default `stop_on_eos=True` -- EOS-triggered early
    stopping is preserved exactly as before this flag existed (P8 audit:
    "Keep default EOS stopping for variable-length tasks"). `fixed_length=
    True`: passes `stop_on_eos=False`, so every attempt runs the full
    `max_new_tokens` budget regardless of EOS appearing mid-generation --
    every raw sequence is exactly `1 + max_new_tokens` tokens, no padding or
    forced replacement needed (the commit loop keeps committing blocks
    until the budget is filled either way).

    Unlike before, EMPTY decoded strings are no longer silently dropped
    from the returned `samples` list without a trace -- `samples` still
    only contains non-empty decoded text (for compatibility with the
    existing gen_ppl/MAUVE scoring pipeline, which expects a flat list of
    scoreable strings), but every attempt's raw generated ids, decode
    length, and `token_diversity_diagnostics` (see
    `scripts/eval/token_diversity.py`) are recorded in the returned
    aggregate `diagnostics` dict regardless of whether that attempt's text
    was empty -- so `num_attempted != len(samples)` is now visible and
    explained rather than hidden."""
    samples = []
    all_entropies: list[float] = []
    all_max_probs: list[float] = []
    per_attempt_views: list[dict] = []
    num_empty_decoded = 0
    num_early_eos_stops = 0
    num_eos_anywhere_in_continuation = 0
    start = time.time()
    bos_id = model.bos_token_id
    assert bos_id is not None, "model.bos_token_id is not set -- cannot seed generation"
    special_ids = set(getattr(tokenizer, "all_special_ids", None) or [])
    if model.eos_token_id is not None:
        special_ids.add(model.eos_token_id)
    special_ids.add(bos_id)

    original_solve_flow_round = model._solve_flow_round

    def _wrapped_solve_flow_round(*args, **kwargs):
        p_theta, active_mask, hidden_state, nfe = original_solve_flow_round(
            *args, **kwargs
        )
        if capture_entropy_at_commit:
            all_entropies.extend(
                entropy_at_commit_positions(p_theta, active_mask, model.commit_size)
            )
            all_max_probs.extend(
                max_prob_at_commit_positions(p_theta, active_mask, model.commit_size)
            )
        return p_theta, active_mask, hidden_state, nfe

    if capture_entropy_at_commit:
        model._solve_flow_round = _wrapped_solve_flow_round

    try:
        for i in range(num_samples):
            torch.manual_seed(base_seed + i)
            inputs = torch.tensor([[bos_id]], dtype=torch.long, device=device)
            sequence = model.generate(
                inputs=inputs,
                max_new_tokens=max_new_tokens,
                num_flow_steps=num_flow_steps,
                do_sample=do_sample,
                stop_on_eos=not fixed_length,
            )
            raw_full_ids = sequence[0].tolist()
            text = tokenizer.decode(
                raw_full_ids, skip_special_tokens=skip_special_tokens
            )
            if text.strip():
                samples.append(text)
            else:
                num_empty_decoded += 1
            if len(raw_full_ids) < 1 + max_new_tokens:
                num_early_eos_stops += 1
            if (
                model.eos_token_id is not None
                and model.eos_token_id in raw_full_ids[1:]
            ):
                num_eos_anywhere_in_continuation += 1
            decoded_retokenized_ids = tokenizer(text, add_special_tokens=False)[
                "input_ids"
            ]
            per_attempt_views.append(
                token_diversity_diagnostics(
                    raw_full_ids=raw_full_ids,
                    seed_len=1,
                    special_ids=special_ids,
                    decoded_retokenized_ids=decoded_retokenized_ids,
                )
            )
            if (
                partial_output_path is not None
                and (i + 1) % checkpoint_every == 0
            ):
                Path(partial_output_path).write_text(
                    json.dumps({"samples": samples, "num_attempted": i + 1}, indent=2)
                    + "\n"
                )
            if (i + 1) % log_every == 0 or i == num_samples - 1:
                elapsed = time.time() - start
                print(
                    f"[{i + 1}/{num_samples}] generated, "
                    f"{elapsed:.1f}s elapsed, {elapsed / (i + 1):.2f}s/sample"
                )
    finally:
        model._solve_flow_round = original_solve_flow_round

    total_elapsed = time.time() - start

    def _mean(key_path):
        vals = [v["views"][key_path]["length"] for v in per_attempt_views]
        return sum(vals) / len(vals) if vals else 0.0

    def _mean_entropy(key_path):
        vals = [v["views"][key_path]["entropy_nats"] for v in per_attempt_views]
        return sum(vals) / len(vals) if vals else 0.0

    def _mean_deficit(key_path):
        vals = [v["views"][key_path]["deficit_nats"] for v in per_attempt_views]
        return sum(vals) / len(vals) if vals else 0.0

    diagnostics = {
        "fixed_length_mode": fixed_length,
        "num_attempted": num_samples,
        "num_samples_nonempty": len(samples),
        "num_empty_decoded": num_empty_decoded,
        "num_early_eos_stops": num_early_eos_stops,
        "num_eos_anywhere_in_continuation": num_eos_anywhere_in_continuation,
        "target_length_completion_fraction": (
            sum(
                1
                for v in per_attempt_views
                if v["views"]["raw_full_sequence"]["length"] == 1 + max_new_tokens
            )
            / len(per_attempt_views)
            if per_attempt_views
            else 0.0
        ),
        "mean_special_id_fraction_in_continuation": (
            sum(v["special_id_fraction_in_continuation"] for v in per_attempt_views)
            / len(per_attempt_views)
            if per_attempt_views
            else 0.0
        ),
        "mean_repeated_unigram_fraction_raw": (
            sum(v["repeated_unigram_fraction"] for v in per_attempt_views)
            / len(per_attempt_views)
            if per_attempt_views
            else 0.0
        ),
        "mean_repeated_bigram_fraction_raw": (
            sum(v["repeated_bigram_fraction"] for v in per_attempt_views)
            / len(per_attempt_views)
            if per_attempt_views
            else 0.0
        ),
        "mean_repeated_4gram_fraction_raw": (
            sum(v["repeated_4gram_fraction"] for v in per_attempt_views)
            / len(per_attempt_views)
            if per_attempt_views
            else 0.0
        ),
        "views": {
            view_name: {
                "mean_length": _mean(view_name),
                "mean_entropy_nats": _mean_entropy(view_name),
                "mean_deficit_nats": _mean_deficit(view_name),
            }
            for view_name in (
                "raw_full_sequence",
                "raw_continuation_only",
                "continuation_no_special_ids",
                "decoded_retokenized_text",
            )
        },
    }
    return samples, total_elapsed, all_entropies, all_max_probs, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=127)
    parser.add_argument("--num-flow-steps", type=int, default=16)
    parser.add_argument("--commit-size", type=int, default=16)
    parser.add_argument("--flow-scope", default="all_remaining")
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=24)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument(
        "--gaussian-logit-residual",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--evidence-scale", type=float, default=1.0)
    parser.add_argument("--evidence-max-coeff", type=float, default=50.0)
    parser.add_argument(
        "--continuous-embedding-type",
        choices=["mlp", "shared_linear", "shared_linear_normalized"],
        default="mlp",
    )
    parser.add_argument("--base-seed", type=int, default=1234)
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--skip-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--capture-entropy-at-commit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Record categorical entropy of p_theta at exactly the positions "
            "committed each round (real uncertainty at decision time), not "
            "teacher-forced entropy. Written to <output>.entropy.json."
        ),
    )
    parser.add_argument(
        "--do-sample",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "False (default): greedy, p_theta.argmax(-1). True: sample each "
            "commit token stochastically from p_theta via torch.multinomial. "
            "Greedy was measured to give a 3.3x lower gen_ppl than sampling "
            "on this model (1721.5 -> 517.3 at a matched checkpoint) with "
            "comparable entropy, so it is now the default."
        ),
    )
    parser.add_argument(
        "--fixed-length",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "P8 audit: False (default, 'native' mode) preserves default "
            "EOS-triggered early stopping exactly as before this flag "
            "existed. True ('fixed128' mode) passes stop_on_eos=False to "
            "generate(), so every attempt runs the full --max-new-tokens "
            "budget regardless of EOS -- used to separate 'low entropy "
            "because sequences are short due to early EOS stopping' from "
            "'low entropy even at full length' as two distinct hypotheses."
        ),
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    model, metadata = load_blockflow_checkpoint(
        args.checkpoint_path,
        tokenizer,
        device,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        n_heads=args.n_heads,
        gaussian_logit_residual=args.gaussian_logit_residual,
        evidence_scale=args.evidence_scale,
        evidence_max_coeff=args.evidence_max_coeff,
        continuous_embedding_type=args.continuous_embedding_type,
    )
    model.flow_scope = args.flow_scope
    metadata["flow_scope"] = args.flow_scope
    metadata["commit_size"] = args.commit_size
    metadata["hidden_size"] = args.hidden_size
    metadata["num_layers"] = args.num_layers
    metadata["n_heads"] = args.n_heads
    metadata["gaussian_logit_residual"] = args.gaussian_logit_residual
    metadata["evidence_scale"] = args.evidence_scale
    metadata["evidence_max_coeff"] = args.evidence_max_coeff
    metadata["continuous_embedding_type"] = args.continuous_embedding_type
    metadata["num_flow_steps"] = args.num_flow_steps
    metadata["max_new_tokens"] = args.max_new_tokens
    metadata["base_seed"] = args.base_seed
    metadata["do_sample"] = args.do_sample
    metadata["num_samples_requested"] = args.num_samples
    print("Checkpoint metadata:", json.dumps(metadata, indent=2))
    assert not metadata["missing_keys"] and not metadata["unexpected_keys"], (
        "Checkpoint did not load cleanly -- aborting rather than evaluating a "
        f"wrongly-loaded model. missing={metadata['missing_keys']} "
        f"unexpected={metadata['unexpected_keys']}"
    )

    partial_output_path = str(Path(args.output_path).with_suffix(".partial.json"))
    samples, elapsed, entropies, max_probs, token_diversity = generate_samples(
        model=model,
        tokenizer=tokenizer,
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        num_flow_steps=args.num_flow_steps,
        base_seed=args.base_seed,
        device=device,
        skip_special_tokens=args.skip_special_tokens,
        partial_output_path=partial_output_path,
        capture_entropy_at_commit=args.capture_entropy_at_commit,
        do_sample=args.do_sample,
        fixed_length=args.fixed_length,
    )
    metadata["num_samples_generated"] = len(samples)
    metadata["generation_wall_clock_seconds"] = elapsed
    metadata["seconds_per_sample"] = elapsed / max(1, args.num_samples)
    metadata["fixed_length_mode"] = args.fixed_length
    metadata["token_diversity_diagnostics"] = token_diversity
    # Lexical diversity of the generated TEXT itself -- distinct from
    # entropy_at_commit_positions below (the model's own predictive
    # confidence), see generated_text_entropy's docstring.
    metadata["generated_text_entropy"] = generated_text_entropy(samples, tokenizer)
    metadata["seq_rep_4"] = seq_rep_4(samples, tokenizer)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"samples": samples}, indent=2) + "\n")
    metadata_path = output_path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(samples)} samples to {output_path}")
    print(f"Wrote metadata to {metadata_path}")

    if args.capture_entropy_at_commit:
        entropy_path = output_path.with_suffix(".entropy.json")
        mean_entropy = (sum(entropies) / len(entropies)) if entropies else None
        frac_gt_90 = (
            sum(1 for p in max_probs if p > 0.9) / len(max_probs) if max_probs else None
        )
        frac_gt_99 = (
            sum(1 for p in max_probs if p > 0.99) / len(max_probs) if max_probs else None
        )
        entropy_payload = {
            "num_committed_positions": len(entropies),
            "mean_entropy_at_commit_nats": mean_entropy,
            "entropies": entropies,
            # P4-0A: max-probability at commit time -- additive field, does
            # not change the pre-existing keys above.
            "max_probs": max_probs,
            "mean_max_prob_at_commit": (
                sum(max_probs) / len(max_probs) if max_probs else None
            ),
            "frac_max_prob_gt_0.9": frac_gt_90,
            "frac_max_prob_gt_0.99": frac_gt_99,
        }
        entropy_path.write_text(json.dumps(entropy_payload, indent=2) + "\n")
        print(f"Wrote entropy-at-commit ({mean_entropy}) to {entropy_path}")

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
