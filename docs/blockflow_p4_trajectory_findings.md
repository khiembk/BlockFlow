# P4-0A / P4-0B: inference-only residual sweep + Euler-trajectory diagnostics

No training was performed to produce this document. All numbers below are
measured directly from the real P3 24k checkpoints
(`blockflow_p3_30M_commit16_residualOFF_24k`,
`blockflow_p3_30M_commit16_residualON_scale1_24k`), hidden_size=256,
num_layers=8, n_heads=8, vocab_size=30522, commit_size=16. Primary
`flow_scope="next_block_only"` throughout (matches training -- see
`docs/blockflow_p4_config_audit.md` section 5 for why the prior P3
evaluation accidentally used `all_remaining` instead); a separate,
explicitly-labeled `all_remaining` comparison is included per the task
brief's instruction. Code: `scripts/eval/run_p4_0a_residual_sweep.py`,
`scripts/eval/run_p4_0b_trajectory_and_control.py`,
`scripts/eval/trajectory_diagnostics.py` (new, opt-in, default-off,
external to `src/denoiser/blockflow.py` -- not modified).

## 0. Headline finding first

**The `flow_scope` mismatch flagged in the config audit turns out to be
harmless, and this is now proven, not just suspected.** Under
`active_attention="isolated_blocks"` (both P3 checkpoints' actual setting),
active-to-active attention is restricted to the *same block only*
(`_build_attention_mask`, `src/denoiser/blockflow.py:494-497`:
`same_block = block_idx[:,:,None] == block_idx[:,None,:]`), so whatever
other blocks are simultaneously "active" under `all_remaining` are
literally invisible to the block actually being committed this round.
Combined with `_solve_flow_round`'s `z = torch.randn(1, canvas_length,
vocab_size, ...)` always drawing the same shape regardless of
`max_active_positions`, this means `flow_scope` cannot change the
generated output at all under `isolated_blocks` -- confirmed empirically
below (Section 2, the `DEVIATIONCHECK_allremaining_*` rows are bit-identical
to their `next_block_only` counterparts across every reported statistic).
**The prior P3 generation numbers are not compromised by the flow_scope
mismatch.**

## 1. P4-0A: inference-only residual-strength (lambda=`evidence_scale`) sweep

13 settings, 40 samples each, matched `base_seed=7777` across all settings
so differences are attributable to lambda/checkpoint, not RNG.
`evidence_max_coeff=50` fixed throughout. MAUVE deliberately not computed
(task brief forbids ranking at N=40). `gen_ppl` not computed in this pass
(omitted under time budget for this short pilot -- entropy/confidence/
repetition were prioritized as the directly diagnostic metrics; flagged as
a limitation, not silently dropped).

| setting | entropy@commit (nats) | frac max-prob>0.9 | frac max-prob>0.99 | 4-gram repeat rate | looping frac | mean len (words) |
|---|---|---|---|---|---|---|
| OFF ckpt, residual OFF (flag) | 6.058 | 0.276 | 0.207 | 0.000 | 0.000 | 44.6 |
| OFF ckpt, residual ON, lambda=0 | 6.058 | 0.276 | 0.207 | 0.000 | 0.000 | 44.6 |
| OFF ckpt, residual ON, lambda=0.1 | 4.571 | 0.427 | 0.374 | 0.000 | 0.000 | 44.8 |
| OFF ckpt, residual ON, lambda=0.25 | 2.795 | 0.594 | 0.558 | 0.000 | 0.000 | 43.0 |
| OFF ckpt, residual ON, lambda=0.5 | 1.108 | 0.748 | 0.716 | 0.000 | 0.000 | 45.2 |
| OFF ckpt, residual ON, lambda=1.0 | 0.091 | 0.940 | 0.900 | 0.000 | 0.000 | 49.6 |
| ON ckpt, residual OFF (flag) | 7.567 | 0.008 | 0.004 | 0.000 | 0.000 | 88.1 |
| ON ckpt, residual ON, lambda=0 | 7.567 | 0.008 | 0.004 | 0.000 | 0.000 | 88.1 |
| ON ckpt, residual ON, lambda=0.25 | 6.056 | 0.029 | 0.014 | 0.000 | 0.000 | 62.6 |
| ON ckpt, residual ON, lambda=0.5 | 3.189 | 0.234 | 0.122 | 0.000 | 0.000 | 61.6 |
| ON ckpt, residual ON, lambda=1.0 (natural) | 0.238 | 0.846 | 0.743 | 0.000 | 0.000 | 82.5 |
| DEVIATION CHECK, `all_remaining`, OFF ckpt, residual OFF | 6.058 | 0.276 | 0.207 | 0.000 | 0.000 | 44.6 |
| DEVIATION CHECK, `all_remaining`, ON ckpt, lambda=1.0 | 0.238 | 0.846 | 0.743 | 0.000 | 0.000 | 82.5 |

Confirmed exactly equal, as the formula predicts: "residual OFF (flag)" and
"residual ON, lambda=0" rows are bit-identical for both checkpoints --
`evidence_scale=0` with the flag on is numerically equivalent to the flag
being off, as P2's own tests already established, now re-confirmed at
inference time on real checkpoints too. The two `DEVIATION CHECK` rows are
also bit-identical to their `next_block_only` counterparts (Section 0).

No 4-gram repetition or looping was detected at any lambda for either
checkpoint at this sample size (40 samples, max 127 tokens) -- reported
honestly as a null result, not a sign the metric is broken (manual
inspection of samples below shows this is because both models produce
non-repeating but largely incoherent word-salad, not polished text, at
every lambda).

**Representative examples** (first ~150 chars, `skip_special_tokens=True`):

- OFF ckpt, residual OFF (baseline): `', troupe theyering senior of beginning in small spots to some equality.'`
- OFF ckpt, residual ON, lambda=1.0: `', with they room " of work in s -s to not - is'` / `'so - an intelligent two and www with all up decide to about woo a 67 the in santiago in on ; believe they say centres were at to two aircraft and detect by the forestry, ...'`
- ON ckpt, residual ON, lambda=1.0 (natural): `', both should chi " gov work in which -s to anti - is friend in tell decisions everyday attack operatingd, ...'` / `'so kevin an co parade and www looking all eric decide tonti woo october still the inlight44 on ; believe they clubs centres * fractured gal signed aircraft peace detect calls el forestry palestinian b...'`
- ON ckpt, residual OFF (flag) -- i.e. the ON-trained backbone's own raw generation, no residual at all: `'and troupe messingering senior herd beginning register small spot at status that and public his team youth photographers which trim,...'`

**A striking qualitative finding, not just a metric**: at lambda=1.0, the
*OFF-trained* backbone (with the residual force-enabled as a diagnostic
intervention) and the *ON-trained* backbone (its own natural setting)
produce text sharing large stretches of vocabulary and word order --
`"so"..."an"..."www"..."decide"..."woo"..."on ; believe they"..."centres"
..."aircraft"..."forestry"` appear in both, from two differently-trained
backbones. Under matched seeds, once the residual dominates, the generated
sequence is substantially driven by the shared random `z_t` noise rather
than by what each backbone separately learned -- direct textual evidence,
not just aggregate statistics, for hypothesis 1 (direct evidence
dominates/locks in decisions).

Also notable, not part of the core research question: the ON checkpoint's
own raw (residual-off) generation is *much* less confident than OFF's raw
generation (entropy 7.57 vs 6.06, frac>0.9 0.008 vs 0.276) and produces
nearly double the output length (88.1 vs 44.6 words) -- consistent with
Section 3's teacher-forced finding that the ON backbone's standalone
(no-residual) predictive quality degraded during training.

## 2. P4-0B: free-running Euler-trajectory diagnostics

10 unconditional generations per checkpoint (seeds 20261211-20261220),
`flow_scope="next_block_only"`, diagnostics recorded only at rounds 0
(early), 3 (middle), 7 (late) of the 8 rounds needed for 127 tokens at
commit_size=16 -- opt-in hook, confirmed byte-identical output with/without
the hook installed under fixed RNG
(`tests/test_trajectory_diagnostics_parity.py`, 6/6 passing, including a
test that a nonzero residual is actually observed when enabled and that
zero non-finite values appear in every tiny-model configuration tested).

| checkpoint | round | mean t | mean beta(t) | mean relative residual magnitude | mean top-1 disagreement (raw vs corrected) | mean commit entropy | mean commit max-prob | mean commit top-1 flip frac (vs prior Euler step) |
|---|---|---|---|---|---|---|---|---|
| OFF (residual off, natural) | 0 (early) | 0.749 | 20.46 | 0.000 | 0.000 | 6.998 | 0.221 | 0.082 |
| OFF (residual off, natural) | 3 (middle) | 0.749 | 20.46 | 0.000 | 0.000 | 6.667 | 0.258 | 0.088 |
| OFF (residual off, natural) | 7 (late) | 0.749 | 20.46 | 0.000 | 0.000 | 5.459 | 0.403 | 0.067 |
| ON (residual on, lambda=1, natural) | 0 (early) | 0.749 | 20.46 | 0.941 | 0.914 | 2.581 | 0.554 | 0.101 |
| ON (residual on, lambda=1, natural) | 3 (middle) | 0.749 | 20.46 | 1.189 | 0.870 | 2.550 | 0.567 | 0.091 |
| ON (residual on, lambda=1, natural) | 7 (late) | 0.749 | 20.46 | 1.238 | 0.801 | 2.473 | 0.578 | 0.082 |

(`t`/`beta(t)` are identical across rows because every Euler step within a
round uses the same `tau_steps` LUT regardless of round index -- this
reflects `_solve_flow_round`'s fixed per-round time schedule, not a bug in
the diagnostic; what varies round-to-round is which canvas positions are
active/committed, not the time grid itself.)

**Observed**: for OFF, `relative_residual_magnitude` and
`top1_disagreement_frac` are exactly 0 (expected -- residual disabled,
confirms the hook is measuring what it claims to). For ON, the residual's
magnitude is *comparable to or exceeding* the raw logits' own magnitude
(0.94-1.24x) and it **flips the argmax decision on 80-91% of active
positions at every recorded step** -- not a small nudge, a dominant,
frequently decision-reversing term. OFF's commit entropy falls steadily
from early to late rounds (6.998 -> 6.667 -> 5.459) as committed context
accumulates -- the backbone is using growing context normally. ON's commit
entropy is already far lower at round 0 (2.581) than OFF ever reaches, and
barely moves across rounds (2.581 -> 2.550 -> 2.473) -- it is not "getting
more informed" with context the way OFF is; it is locked onto the
residual's signal from the very first round, consistent with hypothesis 1.
Commit top-1 flip fraction across Euler steps (whether a high-confidence
in-round choice gets revised before the round ends) is similar for both
(~0.07-0.10) -- this one sub-metric does *not* show ON being more
"locked-in" than OFF within a round; the lock-in effect is across rounds
(context-independence), not within a round's own Euler steps.

## 3. Teacher-forced control (on-distribution, real LM1B tokens)

32 real held-out LM1B test sequences, `force_full_active=True` (every
valid position scored at the same global `t`, zero clean context -- see
`scripts/eval/gaussian_evidence_channel.py`'s own docstring for why this is
the cleanest channel-vs-model comparison but not the training-distribution
block structure), 5 tau bins. "raw" = residual forced off on that
checkpoint; "corrected" = residual forced on. For OFF, "corrected" is a
diagnostic intervention (OFF was never trained with the residual on). For
ON, "raw" is the diagnostic intervention (ON's natural state is
"corrected"). Both computed from the *same* loaded weights via
`model.gaussian_logit_residual` toggling (confirmed safe: a plain instance
attribute read directly by `_forward`/`_solve_flow_round`, no
reconstruction needed).

| checkpoint | tau | t (mapped) | raw top-1 acc | raw NLL | corrected top-1 acc | corrected NLL | channel top-1 acc | channel NLL |
|---|---|---|---|---|---|---|---|---|
| OFF | 0.1 | 0.736 | 0.356 | 5.357 | 0.429 | 3.607 | 0.103 | 6.467 |
| OFF | 0.3 | 0.781 | 0.413 | 4.834 | 0.634 | 1.953 | 0.297 | 4.200 |
| OFF | 0.5 | 0.804 | 0.446 | 4.588 | 0.783 | 1.073 | 0.494 | 2.669 |
| OFF | 0.7 | 0.823 | 0.461 | 4.418 | 0.894 | 0.517 | 0.709 | 1.438 |
| OFF | 0.9 | 0.845 | **0.474** | 4.276 | 0.967 | 0.151 | 0.895 | 0.450 |
| ON | 0.1 | 0.736 | 0.152 | 6.627 | 0.424 | 3.432 | 0.103 | 6.467 |
| ON | 0.3 | 0.781 | 0.161 | 6.500 | 0.636 | 1.898 | 0.297 | 4.200 |
| ON | 0.5 | 0.804 | 0.167 | 6.428 | 0.777 | 1.074 | 0.494 | 2.669 |
| ON | 0.7 | 0.823 | 0.175 | 6.375 | 0.884 | 0.535 | 0.709 | 1.438 |
| ON | 0.9 | 0.845 | **0.175** | 6.325 | 0.965 | 0.161 | 0.895 | 0.450 |

**This is the single clearest, most direct confirmation of hypothesis 1 in
this document.** At every tau, ON's raw (no-residual) backbone is *far*
worse than OFF's raw backbone -- e.g. at tau=0.9, ON's own standalone
prediction gets 17.5% top-1 accuracy vs. OFF's 47.4%, nearly 3x worse, with
NLL roughly 50% higher (6.33 vs 4.28). Both checkpoints' *corrected*
accuracy is almost identical at every tau (e.g. 0.967 vs 0.965 at tau=0.9)
-- **once the residual is applied, training history barely matters; the
closed-form evidence does almost all the work for both checkpoints**.
Training with the residual on did not just fail to improve the backbone's
own predictive ability -- it measurably degraded it relative to training
without the residual, on the identical real-data teacher-forced task.
Explicitly: this teacher-forced, on-distribution result is a different
regime from Section 2's free-running numerical trajectory and is not
claimed to validate the latter's calibration -- they measure different
things (true-target-conditioned corruption vs. self-generated, possibly
wrong, iterative refinement) and are reported separately for that reason.

## 4. Observed vs. hypothesized (task brief Section 0)

1. **"Direct Gaussian evidence dominates and locks early flow decisions
   during free-running ODE sampling."** **Observed, not just hypothesized**:
   Section 2's 80-91% top-1 disagreement and residual magnitude exceeding
   raw-logit magnitude; Section 1's cross-checkpoint text overlap at
   lambda=1.0; Section 3's teacher-forced backbone degradation. All three
   independent measurements point the same direction. Not fully isolated to
   "free-running" specifically, though -- the teacher-forced control shows
   the same backbone-degradation effect even off the free-running
   trajectory, suggesting the root mechanism is a training-time shortcut
   (the backbone learned to lean on the residual and atrophied its own
   context-based prediction), which then *also* manifests during
   free-running generation, rather than being a free-running-specific
   pathology.
2. **"The current continuous-input two-layer MLP makes learning of the
   Gaussian observation unnecessarily difficult; shared linear embedding
   may be better."** Not testable by this phase -- this is P4-1/P4-2's job.
   Nothing in this document's measurements bears on the embedding question.
3. **"A separate, still-unverified training/inference scope or evaluation
   configuration difference may be influencing the reported generation
   results."** **Investigated and substantially resolved**: the one real
   scope difference found (`flow_scope` mismatch between P3 training and
   P3's prior evaluation) is proven harmless under `isolated_blocks`
   (Section 0). No other configuration discrepancy was found in this phase
   (the `--commit-size` CLI no-op bug noted in the config audit did not
   affect anything here since every P4 setting uses commit_size=16, both
   the flag's default and the correct value).

## 5. Limitations

- `gen_ppl` (external gpt2-large scoring) was not computed for the P4-0A
  sweep in this pass -- a real time-budget tradeoff for a "short debugging
  pilot," not a silent omission. The entropy/confidence/repetition metrics
  already paint a clear, consistent picture; gen_ppl could be added as a
  follow-up if finer-grained fluency ranking across the lambda grid is
  wanted.
- P4-0A used 40 samples/setting, P4-0B used 10 generations/checkpoint with
  3 recorded rounds each -- both explicitly the "short pilot" scale the
  task brief calls for, not large enough for tight confidence intervals.
  The effect sizes measured (e.g. 80-91% disagreement, 3x accuracy gap)
  are large enough that this sample size is not the limiting factor for the
  qualitative conclusions drawn, but exact numbers would move somewhat with
  more samples.
- The teacher-forced control used `force_full_active=True` (every position
  scored at one global `t`, zero clean context) -- an input configuration
  the model never saw during `isolated_blocks` training (which always
  scores one block at a time with real clean context). This is the same
  tradeoff P1 already made and documented; `force_full_active=False` would
  be more training-distribution-faithful at the cost of scoring far fewer
  positions per call.
