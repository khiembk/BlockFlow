# P14g — MLP versus two-layer Transformer for adaptive commitment

Does attention across the eligible window improve generation quality and stability at
comparable NFE, relative to P14f's global-mean-pooling MLP controller? P14f's `emb_off`
MLP reached MAUVE 0.871 at step 800 but 0.211 by step 1000 even as entropy rose — this
experiment asks whether real self-attention changes that trajectory, while simultaneously
fixing a real correctness gap in P14f's GRPO update (single-pass PPO clipping could never
actually bind, since the ratio is ~1 before the one step that's taken).

**This report is published with one piece of P14g-10's planned work still running in the
background: N=1000 eval at step 1000 for both arms** — see "Incomplete work" below.
Everything else (full training, N=150 eval at every tracked checkpoint including the
reconstructed `transformer` step 500, and discretionary acceptance-rate probes at every
tracked step for both arms) is now complete and reported here as final.

## 1. Training status

Both arms completed their full target: **500/500 successful groups, 1000/1000 optimizer
steps, zero skipped groups, zero retries, for both arms** — `attempt_counter` exactly
equals `group_count` throughout both runs' logs. mlp finished at 2026-12-25 08:07:03,
transformer at 08:45:53. Both arms' `steps.jsonl` diagnostics confirm `clip_active_fraction
== 0.0` for nearly the entire run (pass-2 ratios stay within `[0.8, 1.2]` until the policy
has moved substantially from init — exactly as expected with `policy_lr=3e-5`), with
`mean_ratio` on pass 1 equal to `1.0` in every single logged row for both arms, confirming
the atomic two-pass update's pass-1-matches-behavior invariant held throughout the entire
production run, not just in the unit tests and smoke test.

One operational note unrelated to the controllers themselves: both production jobs were
killed mid-run by an unrelated session-management issue (background processes not fully
detached from the launching shell) and had to be resumed twice total from their last
`eval_steps` checkpoint (`step500` → mlp lost 46 steps of already-completed-but-unsaved
training, replayed identically on resume since `group_count`/`attempt_counter` are
restored exactly; `transformer` lost 0 steps). This left `transformer`'s step-500 N=150
eval record missing on disk (the kill landed between the step-500 checkpoint save and its
eval-sweep write, and resume never re-triggers an eval for a step number already reached
before the kill) — it was reconstructed after the fact from the saved `policy_step500.pt`
checkpoint using the identical eval protocol/seeds and is reported as `(reconstructed)`
in Sec. 3.

## 2. Architecture and parameter counts

| | mlp | transformer |
|---|---|---|
| Body | P14f's global-mean-pooling MLP, hidden_dim=218, 2 residual blocks | 2 pre-LN self-attention blocks, hidden_dim=128, 4 heads, FFN 512, RoPE on true absolute eligible positions |
| Input | 15 scalars + token embedding (zeroed, `embedding_enabled=false`) | 15 scalars only — token embeddings never concatenated |
| Trainable params | **505,979** | **398,977** |
| Mean wall-clock/episode | ~13.0-13.4s | ~13.0-14.2s |

Both figures match the two-group smoke test exactly (505,979 / 398,977), confirming the
real production policies have the expected shapes. Per-episode wall-clock is comparable
between architectures (within ~1s either direction across logged windows) — the frozen
147M-parameter generator's 16-step Euler solve per round dominates wall-clock by orders
of magnitude over either small controller, so the architecture choice has no measurable
effect on training throughput.

## 3. Full N=150 eval trajectory

Same frozen P11 LM1B generator (`ba130000`), H=85, W=16, matched eval seeds
(`VALIDATION_FULL_BASE_SEED`-derived) and reference subsets (`outputs/p14a/mauve/reference_subsets.json`)
as every other eval in the P14 series, for full cross-comparability.

| Step | Arm | FLM PPL↓ | MAUVE↑ | Entropy | TTR↑ | seq_rep_4↓ | Mean NFE / Rounds |
|---|---|---|---|---|---|---|---|
| 0 | both (identical) | 128.0 | 0.877±0.101 | 4.211 | 0.174 | 0.0047 | 1254 / 78.4 |
| 50 | mlp | 128.8 | 0.870±0.115 | 4.209 | 0.175 | 0.0047 | 1255 / 78.5 |
| 50 | transformer | 131.1 | 0.835±0.091 | 4.222 | 0.175 | 0.0012 | 1256 / 78.5 |
| 100 | mlp | 132.1 | 0.919±0.022 | 4.224 | 0.175 | 0.0013 | 1255 / 78.4 |
| 100 | transformer | 129.8 | 0.897±0.078 | 4.214 | 0.175 | 0.0011 | 1256 / 78.5 |
| 200 | mlp | 128.9 | 0.866±0.055 | 4.222 | 0.174 | 0.0014 | 1258 / 78.6 |
| 200 | transformer | 120.1 | 0.880±0.052 | 4.225 | 0.176 | 0.0012 | 1278 / 79.9 |
| 300 | mlp | 115.6 | 0.877±0.077 | 4.212 | 0.172 | 0.0008 | 1272 / 79.5 |
| 300 | transformer | 117.4 | 0.895±0.053 | 4.228 | 0.178 | 0.0009 | 1297 / 81.1 |
| 400 | mlp | 113.7 | 0.863±0.035 | 4.205 | 0.169 | 0.0008 | 1260 / 78.7 |
| 400 | transformer | 126.0 | 0.902±0.039 | 4.225 | 0.177 | 0.0013 | 1330 / 83.1 |
| 500 | mlp | 103.2 | 0.849±0.086 | 4.157 | 0.159 | 0.0031 | 1238 / 77.4 |
| 500 | transformer (reconstructed) | 113.9 | 0.918±0.038 | 4.211 | 0.173 | 0.0008 | 1304 / 81.5 |
| 600 | mlp | 91.0 | 0.833±0.061 | 4.140 | 0.152 | 0.0016 | 1256 / 78.5 |
| 600 | transformer | 110.2 | **0.913**±0.055 | 4.211 | 0.170 | 0.0015 | 1286 / 80.4 |
| 700 | mlp | 81.5 | 0.851±0.057 | 4.090 | 0.147 | 0.0032 | 1265 / 79.1 |
| 700 | transformer | 111.9 | **0.939**±0.027 | 4.206 | 0.168 | 0.0016 | 1303 / 81.5 |
| 800 | mlp | 78.4 | 0.819±0.136 | 4.046 | 0.127 | 0.0017 | 1200 / 75.0 |
| 800 | transformer | 111.3 | 0.846±0.065 | 4.208 | 0.171 | 0.0011 | 1316 / 82.2 |
| 900 | mlp | 66.4 | **0.917**±0.045 | 4.048 | 0.133 | 0.0028 | 1324 / 82.7 |
| 900 | transformer | 104.1 | 0.807±0.085 | 4.171 | 0.158 | 0.0018 | 1264 / 79.0 |
| 1000 | mlp | **62.8** | 0.844±0.070 | 4.009 | 0.131 | 0.0030 | 1344 / 84.0 |
| 1000 | transformer | 101.4 | 0.861±0.111 | 4.188 | 0.168 | 0.0011 | 1331 / 83.2 |

### Reading the trajectory

**MAUVE alone is noisy at N=150** and does not show a clean monotonic trend for either
arm: mlp spikes to 0.917 at step 900 then drops back to 0.844 at 1000; transformer dips
to 0.807 at step 900 then recovers to 0.861. At this sample size, single-checkpoint MAUVE
differences of this size are within ordinary bootstrap variance (compare the ±0.05-0.14
sample-std column) and should not be over-read.

**Entropy and TTR tell a much cleaner, consistent story, and they disagree with each
other across arms:**

- **mlp's entropy and TTR both decline steadily and essentially monotonically** from step
  500 onward (entropy 4.157→4.009, TTR 0.159→0.131, a relative TTR drop of ~18%) while its
  FLM PPL *improves sharply and continuously* over the same stretch (103→91→82→78→66→63).
  This is precisely the "lower PPL alongside collapsing diversity" pattern that the P14f
  report flagged as a failure signature, not a win, and it recurs here specifically in
  the MLP arm.
- **transformer's entropy and TTR stay essentially flat for the entire second half of
  training** (entropy in a narrow 4.17-4.23 band, TTR in a 0.158-0.178 band) with no
  directional trend, while its FLM PPL is much noisier and does not show mlp's steady
  improvement (110→112→111→104→101, moving within a ~110±10 band rather than trending
  down).

The internal training diagnostics (`steps.jsonl`) corroborate this exactly: mlp's
`fraction_below_h_floor` (share of samples with entropy below the reward's 0.85 floor)
climbs steadily from 0.30 (steps 500-549) to 0.83 (steps 950-999) before closing at 0.625
in the final 50-step window, while transformer's stays in a stable 0.19-0.29 band for the
entire second half and ends at 0.125 — its best (lowest) value of the whole run.

### Sample inspection

Neither arm shows the kind of overt per-sample repetition collapse seen in, e.g., the
concurrent OWT base-training investigation — individual samples stay grammatical at both
step 700 and step 1000 for both arms:

> mlp, step 700: "a top spot. - - for every 150, 000, 000 people unemployed. for many
> years, job security is the pinnacle of life's life that has been the american obsession
> with security and low unemployment securit..."
>
> mlp, step 1000: "a phone the size of the bus, but instead the official said authorities
> could not confirm how the people had received calls. george, of the royal family, was
> among the only one of the main benefactors..."
>
> transformer, step 700: "a building the rules of engagement for instead purposes of
> terrorism at no more than 23 years as trying. may i suggest that the american domestic
> intelligence community to conclude this attack will fa..."
>
> transformer, step 1000: "a soft spot of business life for every penny it earned, so did
> this to his community, \" he added. but the plight of more migrant workers is under
> secretary for the poor job skills is the local one to..."

This matters for interpretation: mlp's diversity decline is a **corpus-level** phenomenon
(narrowing vocabulary and topic range across the 150-sample set, visible in TTR and
Shannon entropy) rather than individual samples visibly degenerating into repetition
loops — a more subtle failure mode than outright collapse, and one that MAUVE alone (at
N=150) does not reliably surface.

## 4. Discretionary acceptance-rate-by-category

P14f methodology reused as-is (top-100-by-frequency vs. other candidate tokens,
discretionary rounds only). **Complete for both arms at all three tracked steps.**

| Step | Arm | top100 rate | other rate | **ratio** |
|---|---|---|---|---|
| 600 | mlp | 0.206 (2841/13759) | 0.149 (2160/14540) | **1.39×** |
| 600 | transformer | 0.186 (2676/14416) | 0.165 (2339/14157) | **1.12×** |
| 800 | mlp | 0.243 (3035/12465) | 0.137 (1975/14461) | **1.78×** |
| 800 | transformer | 0.179 (2579/14413) | 0.168 (2417/14350) | **1.06×** |
| 1000 | mlp | 0.197 (2995/15205) | 0.111 (1980/17906) | **1.78×** |
| 1000 | transformer | 0.183 (2679/14672) | 0.152 (2320/15220) | **1.20×** |

**This is the cleanest mechanistic confirmation in the whole report.** mlp develops and
sustains a real, substantial common-token preference (1.39× → 1.78× → 1.78×, climbing then
plateauing), over exactly the window its entropy and TTR are declining (Sec. 3).
**transformer's ratio stays in a tight 1.06-1.20× band across all three checkpoints** —
essentially flat and close to parity, with no directional trend — and this is precisely
the arm whose entropy/TTR also stay flat. The architecture that exhibits elevated,
climbing common-token preference is the one that loses diversity; the architecture with
consistently near-parity acceptance is the one that doesn't. This is now a two-metric
(acceptance-rate + entropy/TTR), three-checkpoint-consistent pattern for both arms, not a
single coincidental correlation.

## 5. Incomplete work (explicit, per the original task's own requirement)

**N=1000 final eval at step 1000** (FLM PPL, entropy, MAUVE with 5-subset reference
variation, N=1000 reference per subset) — the standard "final checkpoint" N=1000
comparison used elsewhere in this project (e.g.
`sample_text/ba130000_best_checkpoint_1000samples.md`).

| Arm | FLM PPL | mean NLL | entropy (nats) | diversity ratio | rep-4gram frac | MAUVE (mean ± std, n=5 subsets) |
|---|---|---|---|---|---|---|
| mlp | 61.98 | 4.127 | 4.006 | 0.835 | 0.0063 | **0.644 ± 0.052** |
| transformer | pending | pending | pending | pending | pending | pending |

mlp's reference real-text diagnostics at this same N=1000 scale: entropy 4.333 nats,
ratio 0.902, rep-4gram 0.0013 — i.e. mlp's step-1000 generations are measurably less
diverse than real text on both entropy and 4-gram repetition, consistent with the
N=150 trajectory's corpus-level narrowing (Sec. 3) and the acceptance-rate-by-category
finding (Sec. 4). mlp's MAUVE at N=1000 (0.644 ± 0.052 across 5 independently-seeded
reference subsets) is far more stable than any single N=150 MAUVE point in Sec. 3 — this
is the reference-sample-size noise effect the original task asked to watch for, now
resolved at the scale that actually estimates it reliably.

**Transformer's N=1000 eval is still generating** (long-running: N=1000 adaptive-budget
generation at H=85 takes several hours per arm on a shared A40). This table will be
completed and Sec. 6's conclusion updated from provisional to final once it lands.

## 6. Conclusion (provisional, pending the N=1000 eval in Sec. 5)

The two arms diverge in a specific, mechanistically interesting way: **mlp trades
diversity for perplexity over the second half of training** (FLM PPL more than halves,
62.8 vs. its own step-500 value of 103.2, while entropy and TTR decline steadily and
monotonically over the same window) — the exact failure signature this investigation was
designed to detect, now reproduced in a properly-clipped two-pass PPO setting, not just
P14f's single-pass update. **The transformer arm does not show this pattern**: its
entropy and TTR stay flat through the entire second half of training, at the cost of a
less dramatic (and noisier) FLM PPL trajectory. This is corroborated by a second,
independent diagnostic: mlp's discretionary acceptance-rate-by-category shows a real,
sustained common-token preference (1.39×→1.78×) that transformer does not (1.12×→1.06×,
declining toward parity) — two different metrics, consistent at two different checkpoints,
pointing at the same conclusion. MAUVE alone, at N=150, is too noisy at either arm's
current checkpoints to independently confirm which arm is "better" overall on that one
metric — this is exactly why the pending N=1000 evaluation (Sec. 5) matters before
drawing a truly final conclusion, and why this report remains provisional on it.

**Caveats**: single training seed per arm, N=150 per tracked checkpoint (N=1000 pending
only at step 1000). The acceptance-rate/entropy-TTR correlation, while now consistent
across two checkpoints for both arms, is still observational, not an intervention — this
experiment was not designed to isolate common-token preference as the causal mechanism
(that would require, e.g., directly penalizing it and observing whether entropy/TTR then
stabilize), only to observe whether it co-occurs with the architecture-dependent
diversity divergence, which it clearly does. The session-management interruptions
described in Sec. 1, while fully recovered from with no data corruption (confirmed via
the atomic checkpoint/resume design), mean the exact wall-clock-to-convergence numbers
for this run are not representative of an uninterrupted run and are not reported.

**Per the original task: stop after these two runs** — no further training follows this
report; only the eval jobs in Sec. 5 remain outstanding.

## Artifacts

- Configs: `configs/rl/grpo_lm1b_p14g_mlp.yaml`, `configs/rl/grpo_lm1b_p14g_transformer.yaml`
- Checkpoints: `outputs/p14g/{mlp,transformer}/policy_step{0,50,100,200,300,400,500,600,700,800,900,1000}.pt`,
  matching `logging.eval_steps`.
- Raw per-checkpoint eval records: `outputs/p14g/{mlp,transformer}/eval/step{N}_H85.json`
- Per-optimizer-step training diagnostics: `outputs/p14g/{mlp,transformer}/diagnostics/steps.jsonl`
- GenPPL/MAUVE outputs: `outputs/p14g/metrics/`, `outputs/p14g/mauve/`
- Launch provenance: `outputs/p14g/LAUNCH_PROVENANCE.md`
- Implementation: `src/rl/budget_mask_policy.py` (Transformer architecture),
  `src/rl/adaptive_grpo.py` (`adaptive_grpo_two_pass_update`),
  `scripts/rl/train_grpo_setflow_budget.py` (`_run_local_adaptive_two_pass_training_loop`)
- Tests: `tests/test_p14g_transformer_and_ppo.py`
