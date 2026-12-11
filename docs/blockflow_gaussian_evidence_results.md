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

## 4. P2 — optional Gaussian logit residual (code + tests, default OFF)

Implements the motivating diagnostic from section 3 above as an opt-in,
default-off inference-time nudge: inject the same closed-form Gaussian
evidence `beta(t)*z_t` that the P1 channel used, directly into the network's
own logits, so the network's posterior can use it too instead of only its
learned context. Does **not** change Stage-1's algorithm, interpolant, CE
objective, time reparameterization, attention modes, Stage-2 controller, or
pretrained weights -- strictly additive and bit-identical when disabled.

### Formula as implemented

```
effective_logits = backbone_logits + evidence_scale * clip(t/(1-t)**2, max=evidence_max_coeff) * z_t
```

applied only where `active_mask` is True (never to clean/committed
positions), computed in FP32 regardless of ambient autocast, with `(1-t)`
clamped away from exact zero *before* squaring (so the denominator itself
never divides by zero even at literal `t=1.0`) in addition to the
`evidence_max_coeff` cap on `beta(t)` itself (shown in P1's toy tests to be
genuinely unbounded as `t -> 1`, not a hypothetical concern).

New `AdaptiveBlockFlowConfig` fields (`src/denoiser/blockflow.py`), all
opt-in, default reproduces every existing config/checkpoint exactly:
`gaussian_logit_residual: bool = False`, `evidence_scale: float = 1.0`,
`evidence_max_coeff: float = 50.0`.

### Design decisions

- **One shared helper**, `apply_gaussian_evidence_residual`
  (`src/denoiser/blockflow.py`), called from exactly the two injection
  points the P0 audit identified:
  - Training: `AdaptiveBlockFlow._forward` (new override of the base
    class's default `_forward`) applies the residual to raw backbone logits
    *before* `log_softmax`.
  - Generation/rollout: inside `_solve_flow_round`'s Euler loop, applied to
    raw logits *before* `softmax`, immediately upstream of
    `p_theta = logits.softmax(dim=-1)`. Both `generate` and
    `rollout_for_grpo` share this one method, so both get the residual for
    free with no duplicated code.
  - `tests/test_blockflow_gaussian_evidence_integration.py::test_training_and_generation_paths_both_call_the_shared_helper`
    verifies structurally (via a wrapped mock) that both call sites actually
    invoke the same function object, rather than re-deriving the Euler math
    by hand.
- **`enabled=False` is a true no-op**: the helper's first line is
  `if not enabled: return logits` -- the exact same tensor object comes
  back, zero extra compute, not "residual computed then zeroed."
  `test_flag_off_forward_bitwise_identical_to_base_class_log_softmax`
  confirms the override reproduces `backbone_output.log_softmax(-1)`
  (the literal pre-P2 base-class behavior) via `torch.equal`, not just
  `allclose`.
- **`evidence_scale=0.0` with the flag ON is a distinct, testable
  configuration from flag OFF**, per the task brief: it runs the full
  tensor computation (returns a new tensor, not the same object) but lands
  on numerically identical values, since the residual itself is exactly
  zero (`test_scale_zero_with_flag_on_is_distinct_codepath_but_numerically_equivalent`).
  Confirmed again empirically in the P2 smoke run below: `residual_on_scale_0.0`'s
  numbers are identical to `baseline_flag_off`'s.
- **Masking uses `torch.where`, not multiply-by-mask**: `torch.where`
  does not evaluate or propagate whatever value sits in the unselected
  branch, so even if `t` at non-active positions is extreme or edge-valued,
  clean/committed logits come back byte-for-byte unchanged
  (`test_inactive_positions_never_modified_even_when_enabled`).
- Shape handling: `t` is accepted as `(B,)` (shared time,
  `active_attention="joint_bidirectional"`, and the single global time
  generation always uses) or `(B, L)` (per-position time,
  `"isolated_blocks"`/`"block_causal"` training) -- both broadcast correctly
  against `(B, L, V)` logits/`z_t`.

### Tests

`tests/test_gaussian_evidence_residual.py` (7 tests, pure-tensor, no model):
disabled-is-a-true-no-op, enabled output matches the P1 toy nonuniform-prior
Bayes posterior through the actual production helper (not a reimplementation),
`(B,)` and `(B,L)` shape handling with mixed active/padding masks, no
NaN/Inf at `t=0.999/0.9999/1.0`, the cap provably binds (applied coefficient
equals the cap exactly, not the uncapped value), inactive positions never
modified, and the scale=0-vs-flag-off distinction above.

`tests/test_blockflow_gaussian_evidence_integration.py` (5 tests, tiny
CPU model, same fixture pattern as `tests/test_blockflow_smoke.py`):
flag-off bitwise identity to the base class, flag-off training-loss
determinism, enabled-mode finite loss/gradients/valid simplex at
t=0.001/0.5/0.999/1.0, both call sites sharing the one helper (structural
check via a wrapped mock), and no Stage-2 GRPO rollout regression when the
flag is off (default).

Full suite: **118/118 passing** (106 pre-P2 + 7 + 5), zero regressions.
`ruff check` on every touched file: zero *new* errors
(blockflow.py carries the same 9 pre-existing `E501` long-line violations it
had at P1's HEAD, none introduced by this change; both new test files are
fully clean).

### Cap-activation frequency

`scripts/eval/gaussian_evidence_p2_smoke.py` computes, for a grid of
`tau in {0.1, 0.3, 0.5, 0.7, 0.9}`, whether the *uncapped* `beta(t)` would
have exceeded `evidence_max_coeff=50.0` after mapping through the model's
real vocab-aware `TimeReparam`:

- **Tiny smoke model (`vocab_size=64`)**: t only reaches `~0.79` at
  `tau=0.9`, `beta_uncapped` tops out at `~17.9` -- **the cap never binds**
  (`fraction_capped = 0.0`) anywhere in this tau grid, for this vocab size.
- **Real deployed vocab size (`vocab_size=30522`, the actual LM1B config)**,
  computed analytically via `TimeReparam(vocab_size=30522).tau_to_t` directly
  (no model needed):

  | tau | t | beta(t) uncapped | capped at 50? |
  |---|---|---|---|
  | 0.10 | 0.7359 | 10.55 | no |
  | 0.30 | 0.7812 | 16.32 | no |
  | 0.50 | 0.8045 | 21.04 | no |
  | 0.70 | 0.8233 | 26.38 | no |
  | 0.90 | 0.8450 | 35.18 | no |
  | 0.95 | 0.8537 | 39.87 | no |
  | 0.99 | 0.8676 | 49.51 | no (just under) |
  | 0.999 | 0.8805 | 61.66 | **yes** |
  | 0.9999 | 0.8895 | 72.79 | **yes** |

  With the default `sampling_eps=1e-3` (training samples `tau` in
  `[0.001, 0.999]`), the cap only binds in roughly the top ~0.1% tail of the
  tau range -- for the real 30522-vocab model, `evidence_max_coeff=50.0` is
  mostly inactive and only guards the extreme edge near `t->1`, exactly the
  regime P1 showed the channel posterior becomes most informative (and where
  `beta(t)` is mathematically guaranteed to blow up). This is a fact about
  this exact config, not a general claim -- a smaller or larger vocab size
  would shift the LUT and change these numbers.

### `evidence_scale` sweep (tiny CPU smoke test, observational only)

Two fixed training examples, a freshly-initialized tiny model
(`hidden_size=32`, 2 layers, `vocab_size=64`), 80 Adam steps overfitting that
fixed batch, then loss/accuracy measured by forcing `t` to each of
`tau in {0.1,...,0.9}`'s mapped value at eval time. **This is a 2-example,
80-step, from-scratch CPU toy -- explicitly not a substitute for P3's real
~30M arms A/B pilot, and no winner is being declared from it.**

| config | final train loss | loss @ tau=0.1 | loss @ tau=0.5 | loss @ tau=0.9 | acc @ tau=0.1 | acc @ tau=0.9 |
|---|---|---|---|---|---|---|
| flag off (baseline) | 0.632 | 1.013 | 0.532 | 0.309 | 0.625 | 0.750 |
| on, scale=0.0 | 0.632 | 1.013 | 0.532 | 0.309 | 0.625 | 0.750 |
| on, scale=0.25 | 0.337 | 2.116 | 0.803 | 0.058 | 0.500 | 0.625 |
| on, scale=0.5 | 0.076 | 1.162 | 0.303 | 0.005 | 0.875 | 0.750 |
| on, scale=1.0 | 0.123 | 1.590 | 0.750 | 0.002 | 0.500 | 0.500 |

Observations (not conclusions): `scale=0.0` with the flag on reproduces the
flag-off row exactly (both design claims above hold numerically, as
expected). Every nonzero `evidence_scale` reaches a much lower high-`t`
(`tau=0.9`) loss than the flag-off baseline on this tiny overfit task --
consistent with, but far too small a signal to confirm, the P1 finding that
high-t is where the channel's extra evidence helps most. The low-`t`
(`tau=0.1`) loss gets *worse* for every nonzero scale tested here, and
`scale=0.5` (not `1.0`) gives the lowest final training loss and best
low-`t` accuracy in this run -- i.e., **`evidence_scale=1.0` is not
automatically the best setting even in this tiny regime**, consistent with
the task brief's explicit instruction not to assume it. With only 2 training
examples and ~7-8 active positions per time bin at eval, none of these
per-bin numbers are statistically meaningful; they are reported as the
required raw observation, not as a recommendation. The real comparison is
P3's job.

