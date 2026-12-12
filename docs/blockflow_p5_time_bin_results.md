# P5 Part B: matched denoising diagnostic by flow time

Script: `scripts/eval/compare_embedding_time_bins.py`. 32 real LM1B test
sequences, `dataset_seed=20261211`, `base_seed=20261211`,
`variant=force_full_active` (every valid position scored at the same global
physical `tau`, zero clean context -- the cleanest channel-vs-model
comparison). One `_prepare_inputs()` call per (tau, model) pair; the channel
(Gaussian-only) diagnostics were cross-checked to match EXACTLY across all
three models at every tau (`sanity_channel_matches_across_models: true`),
confirming `z_tau` was truly identical across the three model comparisons,
not three different random draws.

All three checkpoints loaded with zero missing/unexpected keys under their
correct `continuous_embedding_type`.

## Per-tau accuracy / NLL / entropy

| tau | t | Gaussian-only channel acc / nll | **mlp_8k** acc / nll | **shared_linear_8k** acc / nll | mlp_24k (context, NOT step-matched) acc / nll |
|---|---|---|---|---|---|
| 0.1 | 0.736 | 0.099 / 6.588 | **0.184** / 8.181 | 0.133 / 8.501 | 0.353 / 5.422 |
| 0.3 | 0.781 | 0.282 / 4.326 | **0.248** / 8.052 | 0.195 / 8.280 | 0.422 / 4.825 |
| 0.5 | 0.804 | 0.479 / 2.773 | **0.291** / 7.972 | 0.236 / 8.143 | 0.449 / 4.569 |
| 0.7 | 0.823 | 0.692 / 1.513 | **0.331** / 7.901 | 0.271 / 8.019 | 0.466 / 4.395 |
| 0.9 | 0.845 | 0.882 / 0.471 | **0.361** / 7.813 | 0.302 / 7.863 | 0.483 / 4.244 |

(entropy for both 8k models stays flat near 9.9-10.0 nats across every tau
-- essentially uniform-random over the 30522-vocab, `ln(30522)=10.33` --
consistent with both 8k checkpoints being very early in training; mlp_24k's
entropy is much lower, 4.76-6.13, consistent with 3x more training.)

## Headline finding

**Shared-linear is uniformly WORSE than the step-matched MLP baseline at
every tau bin tested, both low and high.** This is not the "better
high-tau evidence recovery, worse low-tau context" pattern hypothesized in
the task brief's three candidate explanations -- it is neither. At tau=0.9
(where the Gaussian signal in `z_tau` is sharpest and easiest to exploit),
`shared_linear_8k` gets 30.2% top-1 accuracy vs. `mlp_8k`'s 36.1% -- shared-
linear is *worse* even in the regime where its direct-evidence structural
advantage (reusing the same matrix as the lookup table) would most plausibly
help. At tau=0.1 (context-dependent, low-evidence regime) shared-linear is
also worse (13.3% vs 18.4%).

Both 8k models are dramatically behind the (non-step-matched) 24k MLP
checkpoint at every tau -- expected, reported only as directional context,
not as a conclusion about the embedding type.

## Revelation-round grouping

Not applicable in this teacher-forced, single-fixed-tau setup (every valid
position scored once at one global tau per call) -- teacher forcing has no
"early/middle/late revelation round" concept; that only exists in the
free-running multi-round generation loop, which a prior phase this session's
trajectory diagnostic (`scripts/eval/trajectory_diagnostics.py`,
`docs/blockflow_p4_trajectory_findings.md`) already covers separately under
free-running sampling. Stated explicitly here rather than fabricating a
grouping that doesn't exist in this evaluation regime.

## Interpretation

At 8k steps, step-matched, shared-linear is not showing an advantage at
either end of the tau range -- it is behind the existing MLP baseline
everywhere measured. This is the single most load-bearing number for the
P5 decision: it does not support continuing shared-linear to 24k on the
hypothesis that it has an evidence-recovery advantage waiting to show up:
no such advantage is visible yet at 8k, in either direction the task brief's
hypotheses predicted. Whether more training would change this ranking is
not established by this measurement (8k is early for both); see
`docs/blockflow_p5_decision.md` for how this combines with the scale
diagnostic and sampling results.
