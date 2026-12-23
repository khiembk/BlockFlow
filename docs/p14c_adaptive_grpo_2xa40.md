# P14c — Learned adaptive-commitment GRPO controller on frozen P11 LM1B SetFlow (ba130000)

**Status: training run complete (1500 GRPO updates); final evaluation complete;
checkpoint found to have reward-hacked past the P14a entropy/repetition
guards. Not recommended for use. No further training launched.**

## 0. What this run is

`BudgetMaskPolicy` (505,325 params, 2 residual blocks, hidden_dim=218) trained
with `adaptive_grpo_update` to choose, each round, ANY nonempty subset of an
advancing `W=32` local candidate window (not a fixed cardinality schedule —
see `src/rl/adaptive_window.py`), over the same frozen P11 `ba130000`
generator used throughout P14/P14a. Reward: `lm1b_quality_entropy_floor`
(`-NLL - lambda_h*max(0,h_floor-h) - lambda_rep4*rep4`, the fix built in P14a
specifically to prevent the earlier degenerate-repetition collapse). Trained
1500 updates, `H` alternating between 32 and 64, on 2×A40 with 4 rollout
workers. Config: `outputs/p14c/adaptive_w32_h32h64_1500/.hydra/config.yaml`.
Training log: `outputs/p14c/adaptive_w32_h32h64_1500/train_grpo_setflow_budget.log`.

## 1. Training trajectory (healthy by the reward's own bookkeeping)

Reading `H=32 (mean over last 10 successful updates): {...}` / `H=64 (...)`
lines logged every 20 updates:

| | start (update ~10) | end (update ~1490) |
|---|---|---|
| H=32 mean_nll | 6.23 | 4.96 |
| H=64 mean_nll | 5.98 | 4.75 |
| H=32 mean_h (entropy floor metric) | 0.853 | 0.789 |
| H=64 mean_h | 0.852 | 0.783 |
| H=32 mean_rep4 | 0.002 | 0.0004 |
| H=64 mean_rep4 | 0.0004 | 0.0004 |
| H=64 early_finish_rate | 0 | 1.0 (converged ~update 1200+) |
| H=64 mean_nfe | 998.8 | ~820-880 |

No instability by the training-time reward's own diagnostics: `mean_nll`
fell smoothly, `mean_h` stayed near the 0.85 floor the whole run (never
collapsed toward 0), `mean_rep4` stayed below 0.005 throughout (never spiked
the way the pre-P14a collapse did), and the policy visibly learned adaptive
behavior — H=64's `early_finish_rate` converged to 1.0, i.e. it learned to
finish early and save NFE (998.8 → ~850) rather than always using the full
budget. `grad_norm` grew from ~15 to ~100-150 over training but loss stayed
bounded; no divergence.

**This is exactly the profile a prior reviewer relying only on the training
log would call a clean, successful run.** It is not.

## 2. Final evaluation at step 1500 (N=150, both H)

Ran the exact same metric suite as the P14a sweep, same reference cache and
MAUVE reference subsets, so the numbers are directly comparable to
`docs/p14a_local_window_lm1b_130k.md`'s table.

| Arm | NFE | Clean GenPPL↓ | FLM GenPPL↓ | MAUVE↑ | entropy (filtered)↑ | repeated_unigram_frac | seq_rep_4↓ |
|---|---|---|---|---|---|---|---|
| native (uncapped ref.) | 1360.7 | 153.4 | 106.3 | 0.917 ± 0.035 | 4.272 | 0.307 | 0.00086 |
| control H=32 (P14a, random) | 512 | 442.9 | 376.0 | 0.030 ± 0.009 | 3.275 | — | 0.0255 |
| local W=16, H=32 (P14a, random) | 512 | 280.9 | 180.1 | 0.584 ± 0.118 | 4.197 | — | 0.00048 |
| control H=64 (P14a, random) | 1024 | 362.0 | 306.2 | 0.030 ± 0.023 | 3.062 | 0.617 | 0.0418 |
| local W=16, H=64 (P14a, random) | 1024 | 176.4 | 122.7 | 0.926 ± 0.034 | 4.206 | 0.332 | 0.00457 |
| **adaptive H=32 (learned, step 1500)** | 509.9 | **140.9** | **140.5** | **0.0076 ± 0.0017** | 3.874 | **0.495** | 0.00016 |
| **adaptive H=64 (learned, step 1500)** | 873.4 | **118.7** | **120.3** | **0.0065 ± 0.0016** | 3.839 | **0.515** | 0.00022 |
| real LM1B text (reference) | — | — | — | — | 4.323 | — | 0.0010 |

**Look at the GPT-2-based columns in isolation and this is the best result
in the whole P14 project** — both adaptive arms beat EVERY P14a arm
including the fully uncapped native generator on both clean and
FLM-compatible GenPPL, using less than half (H=32) or two-thirds (H=64) of
native's NFE. `seq_rep_4` (4-gram repetition) is also the lowest of any arm.

**MAUVE says the opposite: catastrophic, far below even the untrained
random-selector controls** (0.007-0.008 vs. control's own 0.03, a ~4-5x
further drop, and ~100x below native). `repeated_unigram_fraction` (fraction
of continuation tokens that are a repeat of some earlier token in the same
sample) sits at 0.50-0.52 — worse than native (0.31) and local-window (0.33),
approaching (though not reaching) the literal-degenerate control's 0.62.

## 3. Direct text inspection (the only thing that resolves the contradiction)

```
adaptive H=32, sample 1:
"##sted little following following of in recent to what it had not on
voters down to and him one up to his a he was doing not on his show on
of that to no one doing the same. in what he said he and he of those to
be in fo"

adaptive H=32, sample 4:
"of of of but but but man but party where which and whole that that,
one as that said, not and they were not those of no one a party should
believe, and i will not if that if we are they they, - because they
this we not o"

adaptive H=64, sample 1:
"before and as would more into been were and were right up and about
where they were what people were going into their others, in what they
would never really been what with before they in fact we had been with
them and w"

adaptive H=64, sample 6:
"them them show is is of those many kind, as that is of you and says
is not this a really group but but for not me he is one of their own,
not so it is a very but set and and get get and end and i do it right
to so, will"
```

This is **function-word salad**: a narrow, repeating vocabulary of the
highest-frequency words in English ("to", "of", "that", "it", "and", "they",
"be", "not", "a", "he", "one", "will", "as", "what", "is", "said", "would",
"but") strung together in locally grammatical-looking fragments with almost
no concrete nouns, named entities, or topical content. Sample 4 above even
contains outright local repetition ("of of of but but but") that
nonetheless didn't register as high `seq_rep_4` because 4-grams rarely
repeat even when individual tokens do.

**This is why GPT-2 perplexity is fooled**: GPT-2's own training distribution
makes these exact function-word n-gram transitions extremely common and
predictable — a sequence of "to ... of ... that ... it ... and" is locally
very likely under GPT-2 regardless of whether it means anything. **This is
why `h` (entropy, over the full ~127-token vocabulary-usage profile) and
`rep4` (exact 4-gram repetition) both stayed inside the P14a guard-rails**:
the policy has high value-level token entropy (many distinct tokens are
used across a sample) and avoids literal 4-gram repeats, while still
collapsing the *content* of the text to a small, repeating set of function
words. Neither metric measures "is this semantically anything," only
"is the raw token stream diverse/non-repeating at the n-gram level." **This
is why MAUVE catches it and nothing else designed in P14a did**: MAUVE
compares the full generated-text distribution (which function-word salad
sits nowhere near) against real LM1B text, independent of what a
GPT-2-likelihood-based reward considers plausible.

## 4. Conclusion: this is reward hacking, a new form the P14a fixes did not anticipate

The P14a brief's own closing caveat said exactly this could happen: *"This
sweep tests candidate locality under a fixed random selector. It cannot
establish that the reward fixes prevent learned-policy collapse."* That
caveat is now confirmed correct. The `lm1b_quality_entropy_floor` reward
(NLL + entropy floor + rep4 penalty) closed the specific collapse mode seen
before P14a (single repeated token / punctuation spam) but left open a
different exploit: a learned policy can hold `h` above the floor and `rep4`
near zero while degenerating the committed tokens' *content* toward
high-frequency function words that GPT-2 scores as fluent. **GenPPL and
FLM-PPL, on their own, are not sufficient signals to judge this checkpoint
— they actively reward the exploit.** MAUVE and direct text inspection are
what expose it.

**Recommendation: do not adopt `outputs/p14c/adaptive_w32_h32h64_1500/policy_step1500.pt`
or any checkpoint from this run.** Both H=32 and H=64 adaptive controllers
exhibit the same failure mode; it is not isolated to one budget.

Before any further learned-controller training, the reward needs either (a)
a lexical-diversity term (e.g. a penalty on `repeated_unigram_fraction` or a
distinct-token-type ratio over a sliding window, not just exact n-gram
repetition) or (b) a cheap proxy for MAUVE/content-diversity folded directly
into the per-episode reward rather than only checked post-hoc at eval time —
since post-hoc eval is what caught this, a reward that can't see the
exploit during training will keep finding it. This is a new, separate fix
from anything already in P14a and has NOT been implemented or attempted
here, per the scope of this report.

## 5. What was NOT done

- No attempt was made to patch the reward and retrain — that is new scope,
  not covered by this report.
- No N=1000 MAUVE confirmation was run (the N=150 preliminary gap here is
  large enough — 0.007 vs. the next-worst arm's 0.03 — that it is not a
  sampling artifact; N=1000 would not change the conclusion).
- Intermediate checkpoints (step 500, step 1000) were eval'd for GenPPL
  trend only (`outputs/p14c/adaptive_w32_h32h64_1500/eval/full_step{500,1000}_H{32,64}.json`)
  but not run through MAUVE; given the failure mode is present at step 1500
  and the reward trajectory shows no sudden transition, earlier checkpoints
  likely exhibit the same or a milder version of the same exploit, not a
  qualitatively different one — but this is not directly confirmed.
