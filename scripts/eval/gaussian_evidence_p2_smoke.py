#!/usr/bin/env python
"""P2 tiny CPU smoke test for the Gaussian-evidence logit residual
(docs/blockflow_gaussian_evidence_audit.md,
docs/blockflow_gaussian_evidence_results.md). NOT a substitute for P3's real
~30M arms A/B pilot -- this is a cheap, fast (CPU, seconds), tiny-model,
two-example overfit check whose only purpose is to (a) report how often
`evidence_max_coeff` actually binds for this model's vocab size, and (b)
observe -- not conclude -- how accuracy/loss-by-time-bin behaves across a
small `evidence_scale` sweep on a model this small overfitting two fixed
examples. Explicitly a tiny/non-definitive signal.
"""

import json

import torch

from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig

torch.set_num_threads(2)  # shared CPU machine -- don't hog cores for a smoke test

VOCAB_SIZE = 64
SOURCE_LEN = 4
TARGET_LEN = 8
LENGTH = SOURCE_LEN + TARGET_LEN
COMMIT_SIZE = 2
EVAL_TAUS = [0.1, 0.3, 0.5, 0.7, 0.9]
NUM_TRAIN_STEPS = 80
LR = 3e-3


def make_model(seed: int, **config_overrides) -> AdaptiveBlockFlow:
    torch.manual_seed(seed)
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": LENGTH,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": 32,
        "cond_dim": 32,
        "n_heads": 4,
        "num_layers": 2,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "vocab_size": VOCAB_SIZE,
        "block_size": COMMIT_SIZE,
        "attn_backend": "sdpa",
        "pretrained_model_name_or_path": None,
    }
    tokenization_config = {
        "vocab_size": VOCAB_SIZE,
        "mask_token_id": None,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": None,
        "pad_vocab_size_multiple": None,
    }
    config = AdaptiveBlockFlowConfig(
        commit_size=COMMIT_SIZE,
        sampling_eps=1e-3,
        length=LENGTH,
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=tokenization_config,
        attn_backend="sdpa",
        **config_overrides,
    )
    return AdaptiveBlockFlow(config, tokenizer=object())


def fixed_batch(seed: int = 7):
    torch.manual_seed(seed)
    batch_size = 2
    input_ids = torch.randint(3, VOCAB_SIZE, (batch_size, LENGTH))
    attention_mask = torch.ones(batch_size, LENGTH, dtype=torch.long)
    context_mask = torch.zeros(batch_size, LENGTH, dtype=torch.long)
    context_mask[:, :SOURCE_LEN] = 1
    return input_ids, attention_mask, context_mask


def cap_activation_frequency(model: AdaptiveBlockFlow) -> dict:
    """Over the real vocab-aware tau->t LUT this model uses, what fraction of
    `EVAL_TAUS` map to a `t` whose uncapped beta(t) exceeds
    `evidence_max_coeff`?"""
    taus = torch.tensor(EVAL_TAUS)
    ts = model._time_reparam.tau_to_t(taus)
    beta_uncapped = ts / (1 - ts) ** 2
    capped = (beta_uncapped > model.evidence_max_coeff).tolist()
    return {
        "taus": EVAL_TAUS,
        "t_mapped": ts.tolist(),
        "beta_uncapped": beta_uncapped.tolist(),
        "cap": model.evidence_max_coeff,
        "fraction_capped": sum(capped) / len(capped),
        "capped_per_tau": dict(zip(EVAL_TAUS, capped)),
    }


def eval_by_time_bin(
    model: AdaptiveBlockFlow, input_ids, attention_mask, context_mask
) -> dict:
    model.eval()
    results = {}
    with torch.no_grad():
        for tau in EVAL_TAUS:
            t_val = model._time_reparam.tau_to_t(torch.tensor([tau])).item()
            t = torch.full((input_ids.shape[0],), t_val)
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                context_mask=context_mask,
                t=t,
                compute_loss=True,
            )
            denoiser_inputs = model._prepare_inputs(
                input_ids, attention_mask, context_mask, t=t
            )
            preds = out.denoiser_output.argmax(dim=-1)
            active_mask = denoiser_inputs.active_mask
            correct = (preds == input_ids) & active_mask
            accuracy = correct.sum().item() / active_mask.sum().clamp(min=1).item()
            results[tau] = {
                "t": t_val,
                "loss": out.loss.item(),
                "accuracy": accuracy,
            }
    model.train()
    return results


def train_and_eval(
    label: str, seed: int, gaussian_logit_residual: bool, evidence_scale: float
):
    model = make_model(
        seed,
        gaussian_logit_residual=gaussian_logit_residual,
        evidence_scale=evidence_scale,
        evidence_max_coeff=50.0,
    )
    model.train()
    input_ids, attention_mask, context_mask = fixed_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    torch.manual_seed(123)  # same t-sampling trajectory across configs
    for _ in range(NUM_TRAIN_STEPS):
        optimizer.zero_grad()
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            context_mask=context_mask,
            compute_loss=True,
        )
        out.loss.backward()
        optimizer.step()

    by_bin = eval_by_time_bin(model, input_ids, attention_mask, context_mask)
    return {
        "label": label,
        "gaussian_logit_residual": gaussian_logit_residual,
        "evidence_scale": evidence_scale,
        "final_train_loss": out.loss.item(),
        "eval_by_time_bin": by_bin,
    }, model


def main():
    baseline, baseline_model = train_and_eval(
        "baseline_flag_off", seed=0, gaussian_logit_residual=False, evidence_scale=0.0
    )
    cap_report = cap_activation_frequency(baseline_model)

    sweep = [
        train_and_eval(
            f"residual_on_scale_{scale}", seed=0,
            gaussian_logit_residual=True, evidence_scale=scale,
        )[0]
        for scale in (0.0, 0.25, 0.5, 1.0)
    ]

    payload = {
        "note": (
            "Tiny (2-example, CPU, untrained-from-scratch) overfit smoke "
            "test. Observational only -- not a substitute for P3's real "
            "~30M arms A/B pilot. Do not pick a winning evidence_scale from "
            "this alone."
        ),
        "cap_activation_frequency_report": cap_report,
        "baseline_flag_off": baseline,
        "evidence_scale_sweep": sweep,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
