"""P14 Stage 2: reward modes (spec section 4).

LM1B is unconditional -- there is no single ground-truth target for a freely
generated sequence, so the original slides' `r_task = q(x_S) log p_theta(x_S
| x_<S)` cannot be computed without an author-supplied estimator for `q`.
This module implements exactly the three modes the spec allows, each
labeled with `is_proxy` and a `mode` string so no run can silently claim to
be the theoretical reward when it is not:

  - `original_task`: requires a caller-supplied `q_estimator` callback;
    fails loudly (not a silent substitute) if none is given.
  - `lm1b_quality_proxy`: negative mean teacher-forced token NLL under a
    frozen external GPT-2-small scorer. An explicit alternative quality
    proxy, not the theoretical reward.
  - `endpoint_confidence_debug`: mean selected endpoint log-probability
    over a fixed `L-1` denominator. Wiring/gradient-flow test mode only --
    high confidence is not evidence of generation quality.

No cost penalty term appears anywhere in this module (spec: "assert zero, do
not add any cost term").
"""
from typing import Callable, List, Optional

import torch
import torch.nn.functional as F

from src.rl.setflow_rollout import EpisodeTrace

REWARD_MODES = ("original_task", "lm1b_quality_proxy", "endpoint_confidence_debug")

# Teacher-forced NLL assigned to empty/unscorable generated text: finite,
# clearly very bad (so it is never confused with a real low-NLL score), and
# never simply discards the sample (spec: "Return finite low reward for
# empty/unscorable outputs; do not discard them").
UNSCORABLE_NLL = 50.0


def compute_original_task_reward(
    episode: EpisodeTrace, q_estimator: Optional[Callable] = None
) -> dict:
    if q_estimator is None:
        raise ValueError(
            "reward.mode='original_task' requires an author-supplied q "
            "estimator callback (signature: q_estimator(episode, round_record) "
            "-> float); none was provided. True q(x_S) is unavailable for "
            "unconditional LM1B generation -- this mode is deliberately NOT "
            "implemented with a silent substitute (chrF / GPT-2 perplexity / "
            "generator confidence). Use reward.mode='lm1b_quality_proxy' or "
            "'endpoint_confidence_debug' for a runnable (explicitly labeled "
            "proxy) alternative instead."
        )
    total = 0.0
    terms = []
    for round_rec in episode.rounds:
        if not bool(round_rec.mask.any()):
            continue
        committed_logp = round_rec.endpoint_logp_all[round_rec.mask].sum().item()
        q_weight = float(q_estimator(episode, round_rec))
        term = q_weight * committed_logp
        total += term
        terms.append(term)
    return {
        "reward": total,
        "terms": terms,
        "mode": "original_task",
        "is_proxy": False,
        "approximation_note": (
            "Uses the singleton-factorized endpoint score "
            "sum_{i in S} log q_endpoint[i, x_i] as the p_theta(x_S | x_<S) "
            "term -- an approximation to the true selection-conditioned "
            "likelihood, not the exact data mass."
        ),
    }


def compute_endpoint_confidence_debug_reward(episode: EpisodeTrace) -> dict:
    selected = [
        round_rec.endpoint_logp_all[round_rec.mask]
        for round_rec in episode.rounds
        if bool(round_rec.mask.any())
    ]
    denom = max(len(episode.raw_full_ids) - 1, 1)  # fixed L-1 denominator, per spec
    if not selected:
        return {"reward": 0.0, "mode": "endpoint_confidence_debug", "is_proxy": True}
    total_logp = torch.cat(selected).sum().item()
    reward = total_logp / denom
    return {
        "reward": reward,
        "mode": "endpoint_confidence_debug",
        "is_proxy": True,
        "warning": "debug/wiring-test mode only -- high confidence is not proof of quality",
    }


class Gpt2SmallScorer:
    """Frozen GPT-2-small teacher-forced NLL scorer for `lm1b_quality_proxy`.
    Loaded once per training run; never scores anything at deployment/
    inference time (this is a TRAINING cost, not generator NFE)."""

    def __init__(self, device: str = "cuda", model_name: str = "gpt2") -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def mean_nll_batch(self, texts: List[str]) -> List[float]:
        """Teacher-forced mean NLL per text, batched, with correct shifted
        labels and a padding mask over valid token counts. Deterministic
        (no sampling, `eval()`+`no_grad`). Empty/unscorable texts get
        `UNSCORABLE_NLL` without being dropped from the batch."""
        results = [UNSCORABLE_NLL] * len(texts)
        scorable_idx = [i for i, t in enumerate(texts) if t and t.strip()]
        if not scorable_idx:
            return results

        batch_texts = [texts[i] for i in scorable_idx]
        enc = self.tokenizer(
            batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(self.device)
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]
        if input_ids.shape[1] < 2:
            return results

        out = self.model(input_ids=input_ids, attention_mask=attn_mask)
        logits = out.logits[:, :-1, :].float()
        labels = input_ids[:, 1:]
        label_mask = attn_mask[:, 1:].float()

        log_probs = F.log_softmax(logits, dim=-1)
        token_logp = torch.gather(log_probs, -1, labels.unsqueeze(-1)).squeeze(-1)
        nll_per_token = -token_logp * label_mask
        valid_counts = label_mask.sum(dim=-1).clamp_min(1)
        mean_nll = nll_per_token.sum(dim=-1) / valid_counts

        for local_i, global_i in enumerate(scorable_idx):
            value = mean_nll[local_i].item()
            results[global_i] = value if (value == value and value not in (float("inf"), float("-inf"))) else UNSCORABLE_NLL
        return results


def compute_lm1b_quality_proxy_reward(decoded_text: str, scorer: Gpt2SmallScorer) -> dict:
    nll = scorer.mean_nll_batch([decoded_text])[0]
    reward = -nll  # optimize -NLL directly; never exp(NLL) (spec: numerical stability)
    return {
        "reward": reward,
        "mode": "lm1b_quality_proxy",
        "is_proxy": True,
        "mean_nll": nll,
    }
