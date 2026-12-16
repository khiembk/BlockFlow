"""Pure-Python (no torch/transformers import) token-diversity diagnostics
for the P8 entropy-evaluation-protocol audit.

Operates on plain lists of ints (token ids) and plain Python/stdlib math --
deliberately kept free of any ML-framework import so this module (and its
tests, `tests/test_token_diversity.py`) can run via
`python -m unittest discover` with no GPU/conda environment, before the
torch-dependent integration is exercised in `generate_samples_blockflow.py`.

For a sequence of length L with token counts c_j, the per-sequence Shannon
entropy H = -sum_j (c_j/L) * log(c_j/L) satisfies H <= log(L), with equality
only when every token in the sequence is distinct. Comparing raw entropy
across sequences/settings with different average length is therefore
unfair -- the "ceiling" itself shrinks with L. This module reports the
ceiling and the deficit (ceiling - entropy) explicitly alongside the raw
entropy, rather than silently comparing only the raw number.
"""

from __future__ import annotations

import math
from collections import Counter


def shannon_entropy_from_ids(ids: list[int]) -> float:
    """Shannon entropy (nats, natural log) of the token-COUNT distribution
    of a single sequence of ids -- matches `flm/metrics.py:306-312`'s
    `record_entropy` / CorrFlow's `eval_genppl_entropy.py` formula exactly
    (torch.special.entr(counts/total).sum(), here computed without torch).
    Returns 0.0 for an empty sequence."""
    if not ids:
        return 0.0
    counts = Counter(ids)
    total = len(ids)
    return -sum((c / total) * math.log(c / total) for c in counts.values())


def log_length_ceiling(length: int) -> float:
    """The maximum possible entropy for a sequence of `length` tokens,
    achieved only if every token is distinct: log(length). A length-0 or
    length-1 sequence has no possible entropy (nothing to vary), ceiling 0."""
    return math.log(length) if length > 1 else 0.0


def entropy_deficit(ids: list[int]) -> dict:
    """Entropy, its length-based ceiling, the deficit (ceiling - entropy,
    always >= 0), and the ratio entropy/ceiling (in [0, 1], 1.0 at a
    trivial length of 0 or 1 where there is nothing to repeat) for one
    sequence of ids."""
    length = len(ids)
    entropy = shannon_entropy_from_ids(ids)
    ceiling = log_length_ceiling(length)
    ratio = (entropy / ceiling) if ceiling > 0 else 1.0
    return {
        "length": length,
        "entropy_nats": entropy,
        "ceiling_nats": ceiling,
        "deficit_nats": ceiling - entropy,
        "ratio": ratio,
    }


def repeated_ngram_fraction(ids: list[int], n: int) -> float:
    """Fraction of a sequence's own n-grams that are duplicates of an
    earlier n-gram in that same sequence: `1 - |unique n-grams| / |total
    n-grams|`. Generalizes `seq_rep_4`'s convention (Welleck et al. 2020,
    https://arxiv.org/abs/1908.04319) to arbitrary n (n=1: repeated
    unigrams, n=2: repeated bigrams, n=4: repeated 4-grams). Returns 0.0 if
    the sequence is shorter than n (no n-grams exist -- not scored as
    "fully repetitive" or excluded here; callers needing the
    exclude-too-short convention, as `seq_rep_4` does for averaging across
    many samples, should check length themselves before calling)."""
    if len(ids) < n:
        return 0.0
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def token_diversity_diagnostics(
    raw_full_ids: list[int],
    seed_len: int,
    special_ids: set[int],
    decoded_retokenized_ids: list[int] | None = None,
) -> dict:
    """Compute diagnostics across the four distinct "token views" the P8
    audit requires, for ONE generated sample:

    1. raw_full_sequence: the complete raw generation output, including the
       fixed seed/BOS prefix (`raw_full_ids` as given).
    2. raw_continuation_only: `raw_full_ids[seed_len:]` -- excludes the
       seed, includes any special/EOS ids the model itself generated.
    3. continuation_no_special_ids: (2) with any id in `special_ids`
       stripped out.
    4. decoded_retokenized_text (optional): if the caller also decoded the
       continuation to text and re-tokenized it (e.g. with
       `add_special_tokens=False`), pass those ids here -- this is what
       `generated_text_entropy`/`seq_rep_4` in `generate_samples_blockflow.py`
       actually compute on, and decode/re-tokenize is NOT guaranteed to be
       an identity map (e.g. WordPiece `##`-continuation markers, stripped
       special tokens) -- reporting it as its own view makes any mismatch
       with the raw-id views visible rather than silently assumed away.

    Also reports: fraction of the continuation that is a special id, and
    repeated-1/2/4-gram fractions on the raw continuation (not on the
    decoded/re-tokenized text, which `seq_rep_4` already covers
    separately) -- these catch degenerate looping directly in what the
    model actually emitted, before any text round-trip."""
    raw_continuation = raw_full_ids[seed_len:]
    continuation_no_special = [t for t in raw_continuation if t not in special_ids]
    num_special_in_continuation = len(raw_continuation) - len(continuation_no_special)

    views = {
        "raw_full_sequence": entropy_deficit(raw_full_ids),
        "raw_continuation_only": entropy_deficit(raw_continuation),
        "continuation_no_special_ids": entropy_deficit(continuation_no_special),
    }
    if decoded_retokenized_ids is not None:
        views["decoded_retokenized_text"] = entropy_deficit(decoded_retokenized_ids)

    return {
        "views": views,
        "special_id_fraction_in_continuation": (
            num_special_in_continuation / len(raw_continuation)
            if raw_continuation
            else 0.0
        ),
        "repeated_unigram_fraction": repeated_ngram_fraction(raw_continuation, 1),
        "repeated_bigram_fraction": repeated_ngram_fraction(raw_continuation, 2),
        "repeated_4gram_fraction": repeated_ngram_fraction(raw_continuation, 4),
    }
