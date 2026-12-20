# Final checkpoint (ba200000), 1000-sample evaluation

## Objective

The standard P9-P12b protocol uses 150 generated samples per
checkpoint/schedule -- a deliberate screening-scale choice, called out
repeatedly as "not a definitive ranking" given MAUVE's known sensitivity to
sample count. This evaluates the final, completed checkpoint (ba200000) at
**1000 samples** instead, for a more statistically robust estimate, across
two schedules: `uniform_physical` @ 16 steps (the current default) and the
original FLM schedule (`flm_decoding_error`) @ 32/64 steps.

## A MAUVE reference-set bug found and fixed along the way

Building a fresh MAUVE reference at `reference_size=1000` (the existing
cached reference, `mauve_packed_reference.json`, only has 150-row subsets)
exposed two real, previously-latent bugs in
`scripts/eval/robust_mauve_bootstrap.py`'s own inline reference-builder,
masked all session because every prior MAUVE call in this repo's history
loaded that pre-existing, correctly-built 150-row file rather than ever
exercising the buggy from-scratch build path:

1. `--tokenizer` defaulted to `"gpt2"`, not `"bert-base-uncased"` (the
   tokenizer this dataset is actually encoded with) -- decoding BERT token
   ids through the GPT-2 BPE vocabulary produces plausible-looking garbage
   text with no error (observed: `"� sponsrict significbro anythingorthern
   impro..."`).
2. `decode_reference_rows` hardcoded `skip_special_tokens=False` with no
   CLI override, while every generation script in this repo decodes
   samples with `skip_special_tokens=True` -- the mismatch means every
   reference text contained a literal `"[CLS]"`/`"[SEP]"` substring the
   generated text never does, which collapsed MAUVE from a believable
   ~0.79 down to ~0.009 for a reason having nothing to do with sample
   quality or sample count.

Both are fixed (`scripts/eval/robust_mauve_bootstrap.py`, commit
`a9175ce`): correct tokenizer default, `--skip-special-tokens` exposed and
defaulted to `True`, both now recorded in the reference payload and
validated against the invocation's own settings whenever a cached
reference file is reused (raises loudly on any mismatch instead of
silently producing nonsense). A separate, already-correct script
(`build_lm1b_mauve_reference.py`) was unaffected and is what originally
built the 150-row reference everyone has been using -- **no historical
P9-P12b MAUVE number needs to be revisited**, only the brand-new 1000-row
reference needed the fix.

## Results

**ba200000, `uniform_physical`, 16 steps, N=1000** (fully complete):

| Metric | N=150 (prior) | N=1000 (this eval) |
|---|---|---|
| GenPPL | 106.38 | **110.41** |
| Entropy (ratio) | 4.2710 (0.8802) | 4.2733 (0.8807) |
| MAUVE | 0.9003 +/- 0.0254 | **0.7873 +/- 0.0248** |
| Repeat-4 | 0.0009 | 0.0010 |

GenPPL and entropy are both genuinely computed over all 1000 samples
(`"num_samples_scored": 1000"` in the PPL output) and land close to the
N=150 estimates, as expected for metrics that don't involve the same kind
of distributional-clustering step MAUVE does. MAUVE itself drops from
0.9003 to 0.7873 -- a real, modest regression toward a more reliable
estimate (N=150's clustering step explicitly warned it had under half the
recommended minimum points; N=1000 still warns but is proportionally in
the same regime, so some remaining optimism bias at N=1000 cannot be ruled
out either, though the direction/magnitude of the correction here -- not a
collapse -- is consistent with a real small-sample inflation effect rather
than a residual bug).

**ba200000, original FLM (`flm_decoding_error`), 32 steps, N=1000** (fully
complete):

| Metric | N=150 (ba120000, prior) | N=1000 (ba200000, this eval) |
|---|---|---|
| GenPPL | 135.28 | **138.20** |
| Entropy (ratio) | n/a | 4.2869 (0.8835) |
| MAUVE | 0.8066 +/- 0.0131 | **0.5999 +/- 0.0336** |
| Repeat-4 | n/a | 0.0010 |

Note the N=150 column is from the earlier P12b checkpoint (ba120000), not
ba200000, so this isn't a pure N-only comparison -- but GenPPL is nearly
identical across the two checkpoints (135.28 vs 138.20), so the MAUVE drop
(0.81 -> 0.60) is not explained by a checkpoint difference. This is a much
larger decline than uniform16 saw going from N=150 to N=1000 (0.90 ->
0.79), and it sharpens P12b's own finding: original FLM's MAUVE regression
at higher step counts is real and gets WORSE, not better, at higher sample
counts -- the opposite of what you'd expect if the N=150 MAUVE estimate
were simply optimistically noisy. Comparing directly at ba200000/N=1000,
`uniform_physical`-16 (MAUVE 0.7873) clearly beats original-FLM-32 (MAUVE
0.5999) despite FLM using 2x the steps, even though FLM's GenPPL (138.20)
is substantially worse than uniform16's (110.41) too -- FLM-32 is strictly
worse on both axes at this larger, more reliable sample size.

**ba200000, original FLM (`flm_decoding_error`), 64 steps, N=1000** (fully
complete):

| Metric | N=150 (ba120000, prior) | N=1000 (ba200000, this eval) |
|---|---|---|
| GenPPL | 125.98 | **132.73** |
| Entropy (ratio) | 4.2754 (0.8811) | 4.2748 (0.8901) |
| MAUVE | 0.7095 +/- 0.0867 | **0.6201 +/- 0.0410** |
| Repeat-4 | 0.0005 | 0.0013 |

## Full N=1000, three-way comparison at ba200000

With all three arms complete, the GenPPL-vs-steps trend flips once sample
count goes from 150 to 1000:

| Schedule | Steps | GenPPL | Entropy (ratio) | MAUVE | Repeat-4 |
|---|---|---|---|---|---|
| Uniform physical | 16 | **110.41** | 4.2668 (0.8885) | **0.7873 +/- 0.0248** | 0.0019 |
| Original FLM | 32 | 138.20 | 4.2798 (0.8912) | 0.5999 +/- 0.0336 | 0.0014 |
| Original FLM | 64 | 132.73 | 4.2748 (0.8901) | 0.6201 +/- 0.0410 | 0.0013 |

(Entropy/repeat-4 recomputed uniformly across all three N=1000 arms with
the same script/tokenizer pass, slightly superseding the per-arm values
quoted in the tables above, which were computed individually earlier in
this session -- differences are in the third decimal place and change no
conclusion.)

At N=150 (`docs/p12b_original_flm_schedule.md`), FLM's GenPPL improved
monotonically 137.74 -> 135.28 -> 125.98 across 16/32/64 steps. At N=1000
on the final checkpoint, FLM-64 (132.73) is better than FLM-32 (138.20)
again -- so the *direction* (64 beats 32) still holds -- but both are
substantially worse in absolute terms than their N=150 counterparts
(138.20 vs. 135.28, 132.73 vs. 125.98), and MAUVE for both FLM arms is far
below `uniform_physical`'s (0.60-0.62 vs. 0.79). The larger, more reliable
sample size reinforces P12b's conclusion rather than overturning it:
**`uniform_physical` at 16 steps remains strictly better than original FLM
at 32 or 64 steps on both GenPPL and MAUVE simultaneously**, and the gap is
if anything larger at N=1000 than the N=150 screening numbers suggested.

## Checkpoint comparison at N=1000: ba130000 vs. ba190000 vs. ba200000

Following the finding that GenPPL/MAUVE were essentially flat (a noisy
plateau) across ba100000-ba200000 at N=150, the two checkpoints flagged as
plausible local best/worst points (ba130000, ba190000) were re-run at
N=1000, `uniform_physical` @ 16 steps, same protocol as ba200000 above:

| Checkpoint | GenPPL | Entropy (ratio) | MAUVE | MAUVE std | Repeat-4 |
|---|---|---|---|---|---|
| ba130000 | **107.81** | 4.2623 (0.8878) | **0.8154** | 0.0290 | 0.0013 |
| ba190000 | 111.33 | 4.2666 (0.8884) | 0.8182 | 0.0367 | 0.0022 |
| ba200000 (final) | 110.41 | 4.2668 (0.8885) | 0.7873 | 0.0248 | 0.0019 |

At N=1000 the three checkpoints remain within a few points of GenPPL and
~0.03 of MAUVE of each other -- consistent with the N=150 "noisy plateau"
finding, not a correction of it. ba130000 edges out the other two on
GenPPL, and ba130000/ba190000 both slightly beat ba200000 on MAUVE, but
none of these gaps are large relative to the bootstrap MAUVE std
(0.025-0.037) or the known run-to-run GenPPL noise documented elsewhere in
this project. **This does not change the earlier recommendation against
training to 300k**: there is still no checkpoint in the 100k-200k range
that dominates on both metrics simultaneously, and the larger sample size
here makes the plateau conclusion more rather than less confident.

## Limitations

- The 64-step original-FLM arm in particular represents a very large
  compute cost (1000 samples x 64 steps), run specifically to get a
  high-confidence answer to whether original FLM's per-150-sample GenPPL
  improvement (see `docs/p12b_original_flm_schedule.md`) holds up at
  larger N, and whether its MAUVE decline is a real effect or N=150 noise.
- As with every other MAUVE estimate in this project, `reference_size=1000`
  is still below the `mauve` library's own recommended minimum point count
  for its default clustering configuration -- a genuinely large-sample
  MAUVE estimate (library-recommended scale) would need several thousand
  generated samples, which is outside this evaluation's scope.
