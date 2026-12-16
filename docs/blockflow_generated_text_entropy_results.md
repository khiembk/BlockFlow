# Generated-text entropy: metric and results

## Metric

`generated_text_entropy()` (`scripts/eval/generate_samples_blockflow.py`)
matches this project's own actual reference implementation exactly --
`flm/metrics.py:306-312`'s `record_entropy` (the FLM paper this whole
BlockFlow project is built on and compared against) and CorrFlow's
`eval_genppl_entropy.py` independently agree on this convention:

- Per-sample entropy (nats, natural log) of that sample's own token-count
  distribution: `torch.unique(ids, return_counts=True)` then
  `torch.special.entr(counts/counts.sum()).sum()`.
- Averaged across samples (mean), NOT pooled across the whole corpus.
- Computed via the model's own tokenizer, `add_special_tokens=False`.

A pooled-corpus, bits-based "Ent-n" variant (Zhang et al. 2018,
arxiv.org/abs/1809.05972) was tried and discarded -- it's a real literature
metric, but not what this project's own reference codebases (FLM, CorrFlow)
actually use, so it isn't reported here.

Distinct from `entropy_at_commit_positions` (the model's own predictive
confidence at the moment it commits each token, a property of `p_theta`,
not of the final decoded string) -- the two measure different things and
are not interchangeable.

## Results (real checkpoints, `mean_sample_entropy_nats`, N=100 samples each)

| checkpoint | Euler steps | mean sample entropy (nats) |
|---|---|---|
| 100k | 16 | 3.031 |
| 110k | 16 | 2.992 |
| 100k | 32 | 3.081 |
| 100k | 64 | 3.096 |

Consistent across checkpoints/step-counts (~3.0-3.1 nats) -- no evidence of
repetition or degenerate collapse at any of these settings (text samples
and 4-gram repetition checks elsewhere in this session's work confirm this
independently).
