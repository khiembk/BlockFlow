#!/usr/bin/env python
"""Generation perplexity ("gen_ppl"): scores already-generated text under a
separate, external causal LM (default `gpt2-large` -- the same model
`mauve.compute_mauve`'s default featurizer uses, so no extra download beyond
what MAUVE already needs) to measure fluency without the trivial
self-referential inflation of scoring a model's samples under itself.

Investigated first whether this repo already has an established "gen_ppl"
convention to reuse (the name is used in `bash_scripts/run_train_blockflow_
lm1b.sh`'s comments, citing a historical "gen_ppl 900-1700" figure for a
prior, now-deleted LM1B run), by reading `scripts/eval/uncond_gen_ppl.py` in
full: as of this writing it computes `mauve` but contains NO perplexity/NLL/
likelihood computation of any kind (confirmed by exhaustive case-insensitive
search for "ppl"/"nll"/"likelihood"/"perplexity" -- zero matches in the
file body). Whatever process originally produced the historical "900-1700"
figure is not present as a reusable script in this repository. This script
is therefore a new, independently-documented implementation using the
standard external-LM-scoring convention from the diffusion-LM literature
(e.g. SSD-LM, MDLM gen_ppl tables) -- NOT confirmed to be numerically
identical to whatever produced the historical figure. Treat any comparison
to that number as directional only.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def score_samples_with_model(
    samples: list[str],
    model,
    tokenizer,
    device: str = "cuda:0",
    max_length: int = 1024,
) -> dict:
    """Core scoring loop, factored out so it's unit-testable against a tiny
    randomly-initialized model/tokenizer pair without downloading real
    `gpt2-large` weights (~3GB). Mean token-level NLL (and its exponential,
    perplexity), teacher-forced, one sample at a time (sample lengths vary --
    no padding-induced loss contamination). Returns per-sample NLLs too, for
    honest reporting of variance, not just a single aggregate."""
    model.eval()
    model.to(device)

    per_sample_nll = []
    total_nll_sum = 0.0
    total_token_count = 0
    skipped_empty_or_single_token = 0
    with torch.no_grad():
        for text in samples:
            encoding = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=max_length
            )
            input_ids = encoding["input_ids"].to(device)
            if input_ids.shape[-1] < 2:
                skipped_empty_or_single_token += 1
                continue
            output = model(input_ids, labels=input_ids)
            # HF's `labels=input_ids` already shifts internally; `loss` is
            # the mean per-token NLL over (seq_len - 1) predicted tokens.
            num_predicted_tokens = input_ids.shape[-1] - 1
            sample_nll = float(output.loss.item())
            per_sample_nll.append(sample_nll)
            total_nll_sum += sample_nll * num_predicted_tokens
            total_token_count += num_predicted_tokens

    if total_token_count == 0:
        return {
            "num_samples_scored": 0,
            "num_skipped_empty_or_single_token": skipped_empty_or_single_token,
            "gen_ppl": None,
            "mean_nll": None,
            "per_sample_nll": [],
        }

    mean_nll = total_nll_sum / total_token_count
    return {
        "num_samples_scored": len(per_sample_nll),
        "num_skipped_empty_or_single_token": skipped_empty_or_single_token,
        "gen_ppl": float(torch.exp(torch.tensor(mean_nll)).item()),
        "mean_nll": mean_nll,
        "per_sample_nll": per_sample_nll,
    }


def compute_gen_ppl(
    samples: list[str],
    model_name: str = "gpt2-large",
    device: str = "cuda:0",
    max_length: int = 1024,
) -> dict:
    """Loads `model_name` (real download for the default `gpt2-large`) and
    delegates to `score_samples_with_model`. See module docstring for why
    this is a new, independently-documented gen_ppl implementation rather
    than a reuse of an existing in-repo convention."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    result = score_samples_with_model(
        samples, model, tokenizer, device=device, max_length=max_length
    )
    result["model_name"] = model_name
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--model-name", default="gpt2-large")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    data = json.loads(Path(args.samples_path).read_text())
    samples = data["samples"] if isinstance(data, dict) else data

    device = args.device if torch.cuda.is_available() else "cpu"
    result = compute_gen_ppl(samples, model_name=args.model_name, device=device)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    summary = {k: v for k, v in result.items() if k != "per_sample_nll"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
