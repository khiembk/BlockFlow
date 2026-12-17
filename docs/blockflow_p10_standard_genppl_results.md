# P10: standard (FLM/ELF-compatible) GenPPL -- evaluation-only addition

## 1. What this is

A second GenPPL implementation, `gen_ppl_flm_compatible`
(`scripts/eval/compute_gen_ppl_flm.py`), matching the official FLM
evaluator's exact protocol (arXiv:2602.16813, `metrics.py::Metrics.
record_generative_perplexity`, local clone of `david3684/flm` at
`024bb6a7571a25c8cdc45e5600bf7a7f7083fe74`) so SetFlow's numbers are
directly comparable to FLM/ELF/MDLM/Duo's own reported figures. This was
evaluation-only: no retraining, no architecture change, no change to
sampling, no change to the entropy metric, and no new diagnostics beyond
the one requested metric.

**Update from the original task framing:** P10 was specified as an
*additive* metric ("Keep the existing GenPPL implementation and values
unchanged"). After reviewing both metrics side by side, the user
explicitly decided to make `gen_ppl_flm_compatible` the ONLY/default
GenPPL for SetFlow going forward and retire the older,
differently-decoded metric from this pipeline. That is reflected here:
`results/p9/manifest.json` and `docs/blockflow_p9_setflow_packed_lm1b_
results.md` now carry only the FLM-compatible numbers (under the plain
`gen_ppl` key). The original `scripts/eval/compute_gen_ppl.py`
implementation itself is NOT deleted from the repo -- it is still used by
the unrelated `AdaptiveBlockFlow` pipeline (`periodic_real_checkpoint_
eval.py`), which this task does not touch.

## 2. Protocol (verified against the official FLM/ELF code directly)

1. **Decode with specials retained.** FLM's own sample-generation path
   calls `tokenizer.batch_decode(samples)` with no `skip_special_tokens`
   argument -- HF's default is `False`, so CLS/SEP survive as literal text
   in the decoded string. Our implementation decodes each milestone's
   already-saved raw 128-id canvas (`records[].raw_full_ids` in
   `samples.json`, not the separately-stored stripped-specials `"samples"`
   text) the same way.
2. **Retokenize with the frozen scoring model's own tokenizer**
   (gpt2-large), `truncation=True, padding=True, max_length=128` for LM1B
   (1024 for OWT) -- FLM's `_eval_retokenize`. The scoring tokenizer's pad
   token is set equal to its own eos token (GPT-2 has none by default),
   matching `Metrics.__init__` in both FLM and ELF.
3. **Shifted next-token cross-entropy**, per-token, no reduction.
4. **Valid-token mask**: `first_eos = (x == eos).cumsum(-1) == 1`;
   `token_mask = x != eos`; `valid = first_eos[...,1:] | token_mask[...,1:]`.
   This counts every real content token plus exactly one terminal eos/pad
   token, and ignores every eos/pad token after that -- byte-for-byte the
   same logic in both the official FLM (PyTorch) and ELF (JAX)
   implementations.
5. **Corpus-level aggregate**: `gen_ppl = exp(sum(nll * valid) /
   sum(valid))` over every sample and every batch -- FLM's
   `Perplexity(NLL)` torchmetrics accumulator, NOT a mean of per-sample
   perplexities.

**One deliberate, disclosed deviation.** FLM's own batching integer-divides
(`samples.shape[0] // batch_size`), which silently drops a final partial
batch -- confirmed by reading `metrics.py` directly (the LM1B config's
`perplexity_batch_size: 8`, matching the task's "scoring batches of 8").
ELF's independent implementation of the identical formula instead
ceiling-divides (`(n + batch_size - 1) // batch_size`), scoring every
sample. This implementation follows ELF's lossless batching, per the
task's own "process incomplete final batches without dropping samples"
instruction -- the scored loss FORMULA is identical either way, only
whether every sample contributes differs. Samples are grouped into
batches of 32 for the retokenize/pad step (bounding padding to each
group's own max length rather than the whole 150-sample corpus), then
sub-batched to 8 for the actual forward pass within each group.

## 3. Parity verification

`tests/test_compute_gen_ppl_flm.py` imports the REAL FLM repo's `Metrics`
class directly (not reimplemented, not mocked) and:
- Confirms exact numerical parity (atol 1e-3) on 16 synthetic samples
  (an exact multiple of batch_size=8, so FLM's floor-division and our
  ceiling-division process the identical sample set) -- this isolates the
  check to the loss/mask/aggregate formula itself.
- With 20 samples (not a multiple of 8), confirms our "first 16 only"
  result exactly reproduces FLM's own (sample-dropping) output, while our
  full-20 result is a genuinely different, higher-fidelity number --
  proving the only difference is which samples are included, not the
  formula.
- Two additional pure-logic unit tests pin the EOS/valid-token mask
  behavior independent of any real model.

All 4 tests pass; full existing suite remains green (230 passed, 0
regressions) after this change.

**ELF comparability note:** ELF (`/home.na1/.../pvt/ELF/src/utils/
metrics_utils.py`) uses the identical formula/masking (confirmed by direct
code inspection) and the same ceiling-division batching this
implementation follows, just in JAX/Flax rather than PyTorch -- no
protocol difference to disclose for GPT-2-Large-scored, matched-length
(128-token LM1B) comparisons. MDLM/Duo's own GenPPL conventions were not
independently re-verified against their source in this pass (out of
scope -- FLM/ELF were the two repos with local clones available); treat
comparisons to MDLM/Duo's reported numbers as directional unless their
exact protocol is separately confirmed to match.

## 4. Results -- old metric vs. new, all completed P9 milestones

Rescored from each milestone's already-saved raw sample ids -- no
regeneration.

| step | old GenPPL (retired) | GenPPL (FLM-compatible, now default) | sample count |
|---|---|---|---|
| 10000 | 147.23 | 147.86 | 150 |
| 20000 | 311.71 | 260.06 | 150 |
| 30000 | 266.65 | 195.05 | 150 |
| 40000 | 217.75 | 157.38 | 150 |
| 50000 | 194.34 | 139.49 | 150 |
| 60000 | 187.66 | 138.45 | 150 |
| 70000 | 189.86 | 137.92 | 150 |
| 80000 | 193.31 | 135.86 | 150 |
| 90000 | 186.95 | 131.08 | 150 |
| 100000 | 189.87 | 132.21 | 150 |

**Packed held-out human baseline** (150 real packed-LM1B rows, same
protocol): old metric 74.37 -> FLM-compatible **57.54**.

The FLM-compatible metric tracks a cleaner, more clearly monotonic
improving-then-plateauing trend (260 -> 195 -> 157 -> 139 -> ~132-138 from
50k on) than the old metric's noisier plateau (noisy within 185-195 from
50k on, including an increase at 80k). Both metrics agree on the broad
shape (sharp early improvement, plateau in the back half of training) and
on the final checkpoint being roughly 2.3-2.6x the human baseline; they
disagree on fine-grained ranking between adjacent middle milestones,
which is expected given the different decode/masking/aggregate
conventions.

## 5. What changed where

- New: `scripts/eval/compute_gen_ppl_flm.py` (the metric),
  `scripts/eval/rescore_p9_flm_compatible.py` (one-off rescoring of
  already-completed milestones), `tests/test_compute_gen_ppl_flm.py`.
- Changed: `scripts/eval/periodic_setflow_eval.py` -- the milestone
  watcher now calls `compute_gen_ppl_flm.py` instead of
  `compute_gen_ppl.py`; future milestones (there are none pending after
  ba100000 for this run) get only the FLM-compatible metric, stored under
  the plain `gen_ppl` key.
- Changed: `results/p9/manifest.json` -- old `gen_ppl`/`ppl_summary`
  fields replaced in place by the FLM-compatible numbers; nothing else
  (MAUVE, entropy/repeat diagnostics, samples, raw ids) touched.
- Unchanged: `scripts/eval/compute_gen_ppl.py` itself (still used by the
  unrelated `AdaptiveBlockFlow`/`periodic_real_checkpoint_eval.py`
  pipeline), the entropy metric, the sampling/generation algorithm, the
  model architecture, and all training code.
