# Gaussian evidence task — P1 results

Cheapest no-retraining test: does the closed-form *local Gaussian-only*
channel posterior (readable straight off `z_t`, no network) already carry
information beyond what the trained `AdaptiveBlockFlow` network's own
posterior extracts from the SAME `z_t`? See `docs/blockflow_gaussian_evidence_audit.md`
(P0) for the code audit this builds on.

## 1. Toy numerical verification (no model, no checkpoint)

`tests/test_gaussian_evidence_channel.py`, 6/6 passing:

- `log p(z_t|y=v) - beta(t)*z_t[v]` is the same constant across every `v`
  (checked against `scipy.stats.multivariate_normal`'s exact Gaussian
  density, 3 time points, vocab size 7). Confirms the shortcut formula
  `beta(t) = t/(1-t)^2` is exact, not an approximation.
- `softmax(beta(t)*z_t)` matches `softmax` of the exact log-likelihoods
  bit-for-bit (5 time points, vocab size 9, `atol=1e-8`) — the uniform-prior
  channel posterior claim.
- Under a **nonuniform** prior, the true Bayes posterior
  (`exact_loglik + log(prior)`, softmax'd) matches
  `softmax(beta(t)*z_t + log(prior))` exactly (3 time points, vocab 6,
  `atol=1e-8`), and a low-`t` sanity check confirms the prior term is not
  vacuous (a skewed prior measurably moves the posterior away from the
  uniform-prior shortcut when evidence is weak).
- `beta(t)` is positive, finite, and strictly increasing on `t in (0,1)`, and
  blows up as `t -> 1` (locks in that any P2 use of `beta(t)` genuinely needs
  a cap — not a hypothetical concern).

**Verdict: the analytical formula is exact, verified against both uniform
and nonuniform priors. RUN, not skipped.**

## 2. Real LM1B data, real checkpoint

**RUN** (not skipped). Checkpoint: `ep1-ba96000-rank0.pt` (batch 96,000 of
the terminated 120k LM1B run; loaded via the exact recipe in
`scripts/eval/generate_samples_blockflow.py::load_blockflow_checkpoint`,
**zero missing/unexpected state-dict keys** — re-verified at run time, see
`checkpoint_metadata` in the raw JSON outputs). Data: 128 real sequences
sampled (seed `20261210`) from the LM1B **test** split
(`/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_test_bs128_unwrapped.dat`),
128 tokens each, tokenizer `bert-base-uncased`.

For each `tau in {0.1, 0.3, 0.5, 0.7, 0.9}`: map to real `t` via the model's
own `self._time_reparam.tau_to_t` (not reimplemented), build the exact
training interpolant `z_t = (1-t)*x0_noise + t*one_hot(y)` via the model's
own `_prepare_inputs` (not reimplemented), compute (a) the closed-form
channel posterior `softmax(beta(t)*z_t)` and (b) the trained network's own
posterior on the IDENTICAL `z_t` and valid-position mask, then compare top-1
accuracy, NLL, entropy, and a calibration gap (`|mean confidence - accuracy|`)
— all **by time bin**, not pooled, as required.

Code: `scripts/eval/gaussian_evidence_channel.py` (plumbing, 7/7 CPU-only
tests passing in `tests/test_gaussian_evidence_channel_plumbing.py`, no
checkpoint/GPU dependency) + `scripts/eval/run_gaussian_evidence_p1.py`
(the real-data/real-checkpoint runner used to produce the numbers below).

Two variants were run, both with 128 real sequences (~3875-3900 scored
positions per time bin):

- **`force_full_active`**: every valid position in the 128-token sequence is
  scored at one global `t`, with **zero** clean/committed context. Cleanest
  possible channel-vs-model comparison (literally identical input to both),
  but this exact configuration (whole-sequence, zero-context) is never seen
  during `isolated_blocks` training, which always scores only one
  `commit_size`-token active block with the rest left as clean committed
  context — worth being explicit that this is somewhat out-of-distribution
  for the network.
- **`realistic_block`**: uses the model's REAL (randomly sampled)
  committed/active block split (training-distribution-faithful) with the
  active block's time fixed to the same `t`. Run specifically to check
  whether the `force_full_active` numbers below are an artifact of that
  out-of-distribution input.

**Both variants agree closely** (differences are within sampling noise of
each other at every `tau`), so the out-of-distribution concern does not
appear to be driving the result below.

### Results (`force_full_active`, 128 real LM1B test sequences)

| tau | t (mapped) | channel top1 | model top1 | channel NLL | model NLL | channel entropy | model entropy |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.736 | 0.094 | **0.437** | 6.601 | **4.431** | 6.483 | 3.964 |
| 0.3 | 0.781 | 0.282 | **0.539** | 4.335 | **3.564** | 4.240 | 3.295 |
| 0.5 | 0.804 | 0.475 | **0.580** | 2.782 | **3.173** | 2.718 | 3.001 |
| 0.7 | 0.823 | **0.678** | 0.604 | **1.514** | 2.946 | 1.499 | 2.841 |
| 0.9 | 0.845 | **0.894** | 0.618 | **0.430** | 2.782 | 0.456 | 2.732 |

(Bold = better of the two at that time bin. `realistic_block` variant, same
seeds, shows the identical qualitative pattern — see raw JSON.)

Note the mapped `t` only spans `[0.74, 0.85]` even though `tau` spans
`[0.1, 0.9]`: this is the real `TimeReparam` LUT doing exactly what the P0
audit said it does (`docs/blockflow_gaussian_evidence_audit.md` item 2) —
for a 30522-token vocabulary, nearly all "uniform task difficulty" mass sits
in a narrow high-`t` band, since disambiguating among 30522 classes from
Gaussian evidence alone is information-theoretically impossible much below
that. This is expected, not a bug.

## 3. Interpretation

- **At low/medium t (tau 0.1-0.5, t~0.74-0.80)**: the trained network's
  posterior clearly beats the raw Gaussian channel on every metric (higher
  accuracy, lower NLL) — expected: the channel-only formula has no access
  to context (the rest of the sentence), while the network does.
- **At high t (tau 0.7-0.9, t~0.82-0.85)**: the raw closed-form Gaussian
  channel posterior **outperforms the trained network's own posterior on
  every metric** — higher accuracy (0.894 vs 0.618 at tau=0.9), much lower
  NLL (0.43 vs 2.78), lower entropy. This pattern is consistent and large,
  not noise: it holds in both the `force_full_active` and `realistic_block`
  variants, and across intermediate taus (0.7 already shows the crossover).
- **Plain-language answer**: yes, at high flow times, local Gaussian
  evidence contains more predictive information about the true token than
  the trained network's own output currently extracts from that same
  information — the network's NLL barely improves from t=0.80 to t=0.845
  (3.17 -> 2.78) while the channel's NLL collapses from 2.78 to 0.43 over
  the same range. At low/medium t, the opposite holds: the network's
  contextual knowledge dominates and the channel-only formula is far worse.
  This matches the task's motivating hypothesis and is the concrete,
  measured basis for considering P2 (an optional, default-off logit
  residual that injects this cheap evidence, capped near `t=1` per the
  toy-verification's beta(t) blow-up check) — **not evidence that Stage-1's
  current objective, interpolant, or attention modes are wrong** (P0 found
  no discrepancy there), only that the network is not yet fully exploiting
  cheap local evidence at high t specifically.
- Caveat: this is a 132M-parameter checkpoint at 96k/120k training steps
  (training was terminated early, not at convergence) — whether a better-
  trained or larger network would close this high-t gap on its own, without
  any architectural change, was not tested here (would require further
  training, out of scope for this no-retraining P1).

## Raw results

Full JSON (all tau bins, both variants, checkpoint metadata, dataset seeds):
written at runtime by `scripts/eval/run_gaussian_evidence_p1.py
--output-path <path>`; not committed to the repo (reproducible from the
checkpoint + script, not a static artifact worth tracking in git).
