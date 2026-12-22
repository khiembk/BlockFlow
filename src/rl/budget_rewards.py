"""P14 Stage 2: reward modes (spec section 4).

LM1B is unconditional -- there is no single ground-truth target for a freely
generated sequence, so the original slides' `r_task = q(x_S) log p_theta(x_S
| x_<S)` cannot be computed without an author-supplied estimator for `q`.
This module implements the modes the spec allows plus one post-hoc addition,
each labeled with `is_proxy` and a `mode` string so no run can silently claim
to be the theoretical reward when it is not:

  - `original_task`: requires a caller-supplied `q_estimator` callback;
    fails loudly (not a silent substitute) if none is given.
  - `lm1b_quality_proxy`: negative mean teacher-forced token NLL under a
    frozen external GPT-2-small scorer. An explicit alternative quality
    proxy, not the theoretical reward. CAUTION (observed empirically): pure
    -NLL optimization with no diversity term is exploitable -- a
    budget-constrained GRPO run on this reward alone collapsed to emitting a
    single highly-predictable repeated token ("- - - - ..."), which GPT-2
    scores as near-zero NLL despite being degenerate garbage. Prefer
    `lm1b_quality_entropy_proxy` for actual training.
  - `lm1b_quality_entropy_proxy` (LEGACY -- kept only for reproducibility of
    the P14 post-incident fix; prefer `lm1b_quality_entropy_floor` for new
    work, see P14a): `lm1b_quality_proxy` plus a weighted entropy bonus
    (`lambda_entropy * entropy_ratio`). `entropy_ratio` is
    `token_diversity_diagnostics`'s `ratio` field -- Shannon entropy (nats)
    of the token-COUNT distribution of the generator's own raw continuation
    (specials stripped) divided by `log(valid_length)` of THAT SAME
    (possibly-shrunk) continuation (a DYNAMIC, length-dependent ceiling, NOT
    `log(vocab_size)` -- correcting a documentation error in the original
    P14 fix), and defined as exactly `1.0` whenever the valid continuation
    has fewer than 2 tokens (nothing left to vary is reported as "maximally
    diverse" by this historical helper, not as degenerate -- this is a
    known quirk preserved here unchanged for reproducibility of the commit
    that fixed the original repeated-token collapse; `lm1b_quality_entropy_
    floor` below uses a FIXED ceiling specifically to close this loophole).
    Added originally because `lm1b_quality_proxy` alone is exploitable: a
    policy that emits one highly-predictable repeated token
    ("- - - - ...") scores near-zero NLL under GPT-2 despite being
    degenerate; that same text has entropy_ratio near 0, so a large enough
    `lambda_entropy` makes it strictly worse than genuinely diverse text
    with similar or even somewhat higher NLL.
  - `lm1b_quality_entropy_floor` (P14a): `-NLL - lambda_h*max(0, h_floor-h)
    - lambda_rep4*rep4`, where `h` is unigram entropy of the CLEAN
    continuation (initial CLS/BOS and every registered special id,
    INCLUDING UNK, stripped) divided by a FIXED `log(127)` -- unlike the
    legacy `ratio` above, this ceiling does NOT shrink with the valid
    token count, so a policy cannot inflate `h` by emitting mostly
    specials to shrink the view length; `h=0` (not 1) whenever fewer than
    2 valid ids remain, the opposite convention from the legacy helper,
    specifically because a near-empty valid view should score as
    degenerate here, not as "nothing to repeat". `rep4` is the repeated-
    4-gram fraction of that same clean continuation (0 when fewer than 4
    tokens). All three constants (`lambda_h`, `h_floor`, `lambda_rep4`) and
    a `min_valid_length` reporting threshold are configurable. Provisional
    coefficients -- not tuned on any sweep, never used to pick a "best"
    experimental arm.
  - `endpoint_confidence_debug`: mean selected endpoint log-probability
    over a fixed `L-1` denominator. Wiring/gradient-flow test mode only --
    high confidence is not evidence of generation quality.

No cost penalty term appears anywhere in this module (spec: "assert zero, do
not add any cost term").
"""
import math
from typing import Callable, List, Optional

import torch
import torch.nn.functional as F

from scripts.eval.token_diversity import repeated_ngram_fraction, token_diversity_diagnostics

from src.rl.setflow_rollout import EpisodeTrace

REWARD_MODES = (
    "original_task", "lm1b_quality_proxy", "lm1b_quality_entropy_proxy",
    "lm1b_quality_entropy_floor", "endpoint_confidence_debug",
)
# Calibrated against the empirically observed collapse: the degenerate
# repeated-token policy scored mean_reward=-0.19 under pure -NLL (entropy_
# ratio~0), while the healthy multi-budget checkpoint scored ~-5.6 (entropy_
# ratio~0.9-1.0 for real text). Offsetting that ~5.4-nat gap requires
# lambda_entropy > 5.4/1.0 ~= 5.4; 8.0 leaves comfortable margin so genuinely
# diverse text is unambiguously preferred over this specific collapse mode,
# without being so large it swamps the quality signal entirely.
DEFAULT_LAMBDA_ENTROPY = 8.0

# P14a `lm1b_quality_entropy_floor` defaults -- provisional, not tuned on
# any sweep (spec: "Do not tune on this sweep or use the proxy to choose
# the best arm").
DEFAULT_LAMBDA_H = 8.0
DEFAULT_H_FLOOR = 0.85
DEFAULT_LAMBDA_REP4 = 6.0
DEFAULT_MIN_VALID_LENGTH = 2
LM1B_CONTINUATION_LENGTH = 127  # L-1 for this generator's length=128 canvas; the fixed h-ceiling is log(127)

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
        `UNSCORABLE_NLL` without being dropped from the batch.

        P14a fix: a text that tokenizes to a single token has a fully-zero
        shifted `label_mask` row (nothing to predict) -- the PREVIOUS
        implementation only checked this via the BATCH-level padded shape
        (`input_ids.shape[1] < 2`), which is the padded MAX length across
        the whole batch, not this row's own length. A one-token row sitting
        in a batch alongside longer rows silently fell through with
        `valid_counts.clamp_min(1)` flooring its divisor to 1, giving a
        FALSE `mean_nll = 0/1 = 0.0` (an artificially excellent score) for a
        row with literally nothing scored -- exactly the kind of silent
        degenerate-favorable-score bug this module exists to prevent. Fixed
        by checking each row's OWN (unclamped) valid count and routing
        zero-valid-count rows to `UNSCORABLE_NLL` individually, regardless
        of what else is in the same batch."""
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
            # Fast path only: every row in the batch has <=1 token, so no
            # row could possibly have a valid shifted label either way --
            # this does NOT replace the per-row check below for the
            # general (mixed-length-batch) case.
            return results

        out = self.model(input_ids=input_ids, attention_mask=attn_mask)
        logits = out.logits[:, :-1, :].float()
        labels = input_ids[:, 1:]
        label_mask = attn_mask[:, 1:].float()

        log_probs = F.log_softmax(logits, dim=-1)
        token_logp = torch.gather(log_probs, -1, labels.unsqueeze(-1)).squeeze(-1)
        nll_per_token = -token_logp * label_mask
        valid_counts = label_mask.sum(dim=-1)  # UNCLAMPED -- needed to detect true per-row zero-valid-token rows
        mean_nll = nll_per_token.sum(dim=-1) / valid_counts.clamp_min(1)

        for local_i, global_i in enumerate(scorable_idx):
            value = mean_nll[local_i].item()
            v_count = valid_counts[local_i].item()
            is_finite = value == value and value not in (float("inf"), float("-inf"))
            results[global_i] = value if (v_count > 0 and is_finite) else UNSCORABLE_NLL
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


def compute_lm1b_quality_entropy_proxy_reward(
    episode: EpisodeTrace,
    scorer: Gpt2SmallScorer,
    special_ids: set,
    lambda_entropy: float = DEFAULT_LAMBDA_ENTROPY,
) -> dict:
    """LEGACY (see module docstring) -- preserved unchanged for
    reproducibility of the original P14 reward-hacking fix. `entropy_ratio`
    is `token_diversity_diagnostics`'s `ratio` field: Shannon entropy of the
    generator's own raw continuation (specials stripped) divided by
    `log(valid_length)` of that SAME continuation -- a dynamic ceiling that
    shrinks with the valid token count, and is defined as exactly `1.0`
    (not `0.0`) whenever fewer than 2 valid tokens remain. Prefer
    `lm1b_quality_entropy_floor` for new work, which uses a fixed ceiling
    specifically to avoid this shrink-to-inflate loophole."""
    decoded_text = episode.decoded_text if episode.decoded_text is not None else ""
    nll = scorer.mean_nll_batch([decoded_text])[0]
    diagnostics = token_diversity_diagnostics(
        raw_full_ids=episode.raw_full_ids, seed_len=1, special_ids=special_ids,
    )
    entropy_ratio = diagnostics["views"]["continuation_no_special_ids"]["ratio"]
    reward = -nll + lambda_entropy * entropy_ratio
    return {
        "reward": reward,
        "mode": "lm1b_quality_entropy_proxy",
        "is_proxy": True,
        "mean_nll": nll,
        "entropy_ratio": entropy_ratio,
        "lambda_entropy": lambda_entropy,
        "repeated_unigram_fraction": diagnostics["repeated_unigram_fraction"],
    }


def resolve_special_ids_including_unk(tokenizer, extra_ids: Optional[set] = None) -> set:
    """Union of the registered special ids (`resolve_special_ids` --
    CLS/SEP or BOS/EOS, PAD, MASK) and `unk_token_id`, plus any explicitly
    resolved extra ids the caller supplies. P14a: the entropy-floor reward's
    diversity view must exclude UNK too -- an unknown-token run is just as
    much a "not real diverse content" signal as a run of PAD/MASK would be,
    and `resolve_special_ids` deliberately does not include UNK (it is used
    elsewhere for diagnostics where UNK is itself an informative, distinct
    category)."""
    from scripts.eval.generate_samples_setflow import resolve_special_ids

    ids = set(resolve_special_ids(tokenizer))
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None:
        ids.add(unk_id)
    if extra_ids:
        ids |= set(extra_ids)
    return ids


def compute_lm1b_quality_entropy_floor_reward(
    episode: EpisodeTrace,
    scorer: Gpt2SmallScorer,
    special_ids: set,
    sep_id: Optional[int] = None,
    lambda_h: float = DEFAULT_LAMBDA_H,
    h_floor: float = DEFAULT_H_FLOOR,
    lambda_rep4: float = DEFAULT_LAMBDA_REP4,
    min_valid_length: int = DEFAULT_MIN_VALID_LENGTH,
) -> dict:
    """P14a opt-in reward: `R = -mean_GPT2_small_NLL - lambda_h*max(0,
    h_floor - h) - lambda_rep4*rep4`.

    `h`: unigram Shannon entropy (nats) of the CLEAN continuation (initial
    CLS/BOS at position 0 and every id in `special_ids`, which must include
    UNK -- see `resolve_special_ids_including_unk` -- stripped), divided by
    the FIXED ceiling `log(LM1B_CONTINUATION_LENGTH)` (not a dynamic,
    valid-length-dependent ceiling like the legacy helper) -- a policy
    cannot inflate `h` by shrinking the valid view via emitting more
    specials, because the denominator never shrinks with it. `h = 0`
    (the DEGENERATE value, opposite of the legacy helper's `1.0`) whenever
    fewer than 2 valid ids remain.

    `rep4`: repeated-4-gram fraction of the same clean continuation (0 if
    fewer than 4 valid tokens).

    `sep_id` (optional): if given, its count within the raw continuation is
    reported separately from the rest of `special_ids` (spec: "keep a count
    of SEP and other specials separately").

    `min_valid_length`: purely diagnostic here (reported in the result, not
    enforced as a hard reward cutoff) -- spec: "report its effect on held-
    out packed LM1B before choosing a training threshold," i.e. this is for
    offline analysis prior to committing to an enforced cutoff, not a
    silent behavior change baked into the reward yet.

    Returns the finite invalid/unscorable-output penalty (`-UNSCORABLE_NLL`)
    with NO entropy/rep4 bonus added on top for empty or unscorable
    `decoded_text` -- `h=0` for an empty continuation already makes the
    `lambda_h` term its full penalty value, not a bonus, so this falls out
    of the formula rather than requiring a special case.
    """
    decoded_text = episode.decoded_text if episode.decoded_text is not None else ""
    nll = scorer.mean_nll_batch([decoded_text])[0]

    raw_full_ids = episode.raw_full_ids
    raw_continuation = raw_full_ids[1:]  # strip the initial CLS/BOS seed position
    clean_continuation = [t for t in raw_continuation if t not in special_ids]
    num_special = len(raw_continuation) - len(clean_continuation)
    num_sep = sum(1 for t in raw_continuation if t == sep_id) if sep_id is not None else None

    valid_length = len(clean_continuation)
    if valid_length < 2:
        h = 0.0
        entropy_nats = 0.0
    else:
        from scripts.eval.token_diversity import shannon_entropy_from_ids

        entropy_nats = shannon_entropy_from_ids(clean_continuation)
        h = entropy_nats / math.log(LM1B_CONTINUATION_LENGTH)

    rep4 = repeated_ngram_fraction(clean_continuation, 4)

    reward = -nll - lambda_h * max(0.0, h_floor - h) - lambda_rep4 * rep4

    return {
        "reward": reward,
        "mode": "lm1b_quality_entropy_floor",
        "is_proxy": True,
        "mean_nll": nll,
        "h": h,
        "entropy_nats": entropy_nats,
        "rep4": rep4,
        "valid_length": valid_length,
        "below_min_valid_length": valid_length < min_valid_length,
        "min_valid_length": min_valid_length,
        "num_special_in_continuation": num_special,
        "num_sep_in_continuation": num_sep,
        "lambda_h": lambda_h,
        "h_floor": h_floor,
        "lambda_rep4": lambda_rep4,
    }
