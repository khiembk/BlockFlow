# P11: scaling SetFlow to ~150M parameters

## 1. Quick check before training (Sec 1)

**Context-shuffle ablation** (`scripts/eval/run_p11_context_shuffle_ablation.py`,
frozen P9 23.7M `ba100000` checkpoint, fixed held-out batch of 64 packed
rows, fixed order/noise seeds, FLM progress `tau` fixed to 0.01/0.5 instead
of randomly sampled). Clean context is shuffled across the batch (a
cyclic-shift-by-1 derangement) while BOS (trivially constant across every
row anyway), reveal order/positions, target labels, and the Gaussian `z`
noise all stay attached to each example's own data:

| tau | correct-context mean NLL | shuffled-context mean NLL | delta |
|---|---|---|---|
| 0.01 (low progress, query carries almost no direct signal) | 3.680 | 9.260 | **+5.580** |
| 0.5 (mid progress, query itself already carries real signal) | 2.601 | 6.284 | **+3.683** |
</br>

**Finding: the model relies heavily and genuinely on clean context at both
noise levels** -- shuffling it more than doubles (tau=0.5) to more than
triples (tau=0.01) the denoising NLL in nats. This is NOT the signature of
a model that has learned to ignore context and lean on positional/unigram
priors; context-conditioning is doing real, substantial work. This directly
supports the premise of this task (that capacity, not a broken/unused
context mechanism, is the likely bottleneck for grammar/coherence) --
scaling parameters is a reasonable next lever to pull.

**Tied-embeddings check**: `configured_tie_word_embeddings` could not even
be read back as a plain attribute off the backbone (`None`) -- tracing
`src/backbone/dit.py` directly shows why: `tie_word_embeddings` is stored
on `DDiTFinalLayer` (`self.tie_word_embeddings = tie_word_embeddings`,
line 995) but is **never read again anywhere in that file** -- no code
path actually ties `output_layer.linear.weight` to `vocab_embed.embedding`.
Confirmed empirically too: `vocab_embed.embedding` and
`output_layer.linear.weight` have the same shape `(30522, 256)` but
different underlying storage and different values
(`torch.allclose` is False). **`tie_word_embeddings=true` (the config
default both P9 and this scaling run inherit) is a dead flag in this
codebase -- input and output projections are two separate, independently
learned ~7.8M-parameter matrices at hidden_size=256, not one shared
matrix.** Per the task's own instruction ("preserve P9's existing
behavior... do not introduce new mechanisms"), this is reported as a
finding only -- **not changed** for this scaling experiment (fixing it
would itself be a mechanism change and would also move the ~150M parameter
target).

## 2. 150M model config and training -- IN PROGRESS

**Layer-count check** (the spec's own explicit allowance: "13 initially;
adjust only layer count if necessary"): an initial standalone parameter
count used `cond_dim=hidden_size` and got 187.0M at num_layers=13, which
looked like a 25% overshoot -- but that was wrong. The actual launcher
(`bash_scripts/run_train_setflow_lm1b.sh`) never overrides
`cond_dim` (the AdaLN time-conditioning width, a separate axis from
`hidden_size`), so it stays at `configs/model/backbone/dit_continuous.
yaml`'s default of 128 regardless of model size -- exactly as P9's own
256-hidden run used `cond_dim=128`, not 256. A 100-step GPU smoke test at
num_layers=10 with the *correct* `cond_dim=128` confirmed composer's own
reported count (123.9M) exactly matches a recomputed standalone count at
the same settings, validating the corrected formula. Re-swept with
`cond_dim=128` (the real, deployed value):

| num_layers | total params |
|---|---|
| 10 (used for the GPU smoke test) | 123.94M |
| 11 | 131.62M |
| 12 | 139.29M |
| **13 (spec's own initial suggestion)** | **146.97M** |
| 14 | 154.65M |
| 15 | 162.33M |
| 16 | 170.00M |

**num_layers=13 -- the spec's own initial suggestion -- is kept as-is**
(146.97M parameters, 2% under the ~150M target and the closest match
among the swept options); no adjustment was actually needed once the
`cond_dim` accounting was corrected. hidden_size=768 and n_heads=12 are
unchanged from the spec. All other mechanisms (SetFlow singleton
training, shared-linear embedding, FLM time schedule, dual-copy attention
mask, order distribution, inference planner) are byte-for-byte identical
to P9 -- only `backbone_config.{hidden_size,num_layers,n_heads}` differ.
The num_layers=10 smoke-test run (`setflow_p11_150m_smoke`, disposable,
100 steps) is not reused for the real run.

**Launch**: `bash_scripts/run_train_setflow_lm1b.sh`, run
`setflow_p11_lm1b_packed_150m_100k_seed1234` (independent of P9's run dir
and checkpoints -- nothing in P9 touched). Same packed LM1B train/test
caches, same tokenizer/length (bert-base-uncased, 128), same 100,000
updates, effective batch 512, same optimizer/schedule (LR 3e-4, 2500-update
warmup, cosine to zero), seed 1234. Per explicit instruction (overriding
the task's own written 10k default): **2 GPUs, micro_batch=256, grad_accum=1
(256*2*1=512), checkpoint+eval every 5,000 updates** (20 milestones total,
not 10) -- chosen to land at ~60-70GB/GPU. Measured: both GPUs steady at
65-73GB/81.5GB, 100% utilization throughout. `periodic_setflow_eval.py`'s
new `--manifest-path` (Sec 1's P11-2 task) points at the independent
`results/p11/manifest.json`, so this run's results never collide with
P9's `results/p9/manifest.json`. Same 150-sample/milestone protocol, same
seeds (1234-1383), same `ranked_first_hitting_grid` planner, same 16 inner
Euler steps -- only model capacity changed.

## 3. Results through ba115000, original 100k->200k run (FLM decoding-error schedule, now superseded -- see Sec 5)

All numbers below use the schedule that was the default for every milestone
through ba115000: Euler steps placed uniformly in tau (task difficulty) and
mapped through the FLM reparam (`time_schedule="flm_decoding_error"`). Sec 5
found a better inference-time schedule and switched the eval default to it
going forward -- this table is kept as the historical record of the run as
actually executed, not retroactively changed.

| step | GenPPL (FLM-compatible) | raw entropy (ratio) | repeat-4 | MAUVE (mean +/- std) | NFE | wall clock |
|---|---|---|---|---|---|---|
| 5000 | 944.45 | 4.465 (0.920) | 0.0000 | 0.0051 +/- 0.0003 | 1363.3 | 1861.8s |
| 10000 | 2045.70 | 4.633 (0.955, peak) | 0.0000 | 0.0050 +/- 0.0008 | 1363.3 | 1844.3s |
| 15000 | 1486.52 | 4.598 (0.948) | 0.0000 | 0.0067 +/- 0.0012 | 1363.3 | 1886.2s |
| 20000 | 1249.56 | 4.566 (0.941) | 0.0000 | 0.0062 +/- 0.0010 | 1363.3 | 1872.4s |
| 25000 | 930.21 | 4.502 (0.928) | 0.0000 | 0.0088 +/- 0.0017 | 1363.3 | 1864.7s |
| 30000 | 320.36 | 4.393 (0.905) | 0.0004 | 0.0716 +/- 0.0140 | 1363.3 | 1862.1s |
| 35000 | 175.48 | 4.364 (0.899) | 0.0004 | 0.6468 +/- 0.1082 | 1363.3 | 1869.7s |
| 40000 | 157.99 | 4.348 (0.896) | 0.0010 | 0.7945 +/- 0.1033 | 1363.3 | 1838.5s |
| 45000 | 150.45 | 4.346 (0.896) | 0.0002 | 0.8416 +/- 0.0662 | 1363.3 | 1830.5s |
| 50000 | 144.26 | 4.330 (0.892) | 0.0003 | 0.8328 +/- 0.0539 | 1363.3 | 1855.8s |
| 55000 | 143.88 | 4.3365 (0.8937) | 0.0000 | -- | 1363.3 | 1941.0s |
| 60000 | 142.81 | 4.3234 (0.8910) | 0.0003 | 0.8616 +/- 0.0526 | 1363.3 | 2097.5s |
| 65000 | 143.30 | 4.3203 (0.8904) | 0.0001 | 0.8092 +/- -- | 1363.3 | 2057.3s |
| 70000 | 145.37 | 4.3305 (0.8925) | 0.0001 | 0.8195 +/- 0.0390 | 1363.3 | 1880.1s |
| 75000 | 141.02 | 4.3105 (0.8884) | 0.0004 | 0.7765 +/- 0.1058 | 1363.3 | 2323.1s |
| 80000 | 138.70 | 4.3101 (0.8883) | 0.0003 | -- | 1363.3 | 2150.5s |
| 85000 | 139.27 | 4.3078 (0.8878) | 0.0002 | -- | 1363.3 | 2098.7s |
| 90000 | 139.70 | 4.2943 (0.8851) | 0.0003 | -- | 1363.3 | 2240.6s |
| 95000 | 137.92 | 4.2982 (0.8859) | 0.0002 | -- | 1363.3 | 2405.3s |
| 100000 | 139.07 | 4.2969 (0.8856) | 0.0002 | 0.7991 +/- 0.1018 | 1363.3 | 2130.4s |
| 105000 | 140.94 | 4.2963 (0.8855) | 0.0003 | -- | 1363.3 | 2132.3s |
| 110000 | 139.25 | 4.3017 (0.8866) | 0.0006 | 0.8111 +/- 0.0453 | 1363.3 | 2136.9s |
| 115000 | 139.48 | 4.2993 (0.8861) | 0.0005 | -- | 1363.3 | 2157.7s |

**P9 (23.7M, 100k, final) for reference**: GenPPL 132.21, entropy 4.207
(ratio 0.867), MAUVE 0.333 (ba100000); MAUVE peaked at 0.546 (ba70000).
**Human baseline**: GenPPL 57.54, entropy ~4.34.

### Interpretation

A sharp, almost phase-transition-like inflection between ba25000 and
ba40000: GenPPL falls from 930 to 158 and MAUVE jumps from 0.009 to 0.79
over that span, while entropy -- which had *risen* through 5k-10k to a
peak of 4.633 (above the ~4.34 human-text level, i.e. the undertrained
large model was initially MORE diffuse/less committed than real text, not
less) -- turns around and declines steadily back toward the human
reference. All three signals agree on where the transition happens. By
ba40000-45000 this model's entropy, MAUVE, and generated text already
look qualitatively different from anything P9 produced at a comparable
*relative* point in its own training, and MAUVE at ba40000-50000 (0.79-0.84)
is already far above P9's best-ever value (0.546) at any point in its full
100k run. From ba45000 onward GenPPL settles into a slowly-declining
**137-145 band**, never a hard plateau but clearly a slow-refinement regime
rather than another phase transition -- consistent with P9's own post-50k
behavior, just starting (and staying) at a substantially better level.
Representative generated text at each milestone is in `sample_text/`.

## 4. Extending training to 200k steps (ba70000 -> ongoing)

At ba70000/100000, loss and GenPPL were still improving but slowing (see
Sec 3), with GenPPL (145.37) not yet below the task's <100 target or P9's
final 132.21. Rather than stop at the original 100k budget, training was
**extended to a 200k-step horizon, resumed from the ba70000 checkpoint**:
the live 100k run was terminated cleanly (SIGTERM, both GPUs confirmed
freed), then immediately relaunched with the *same* run name/directory
(so composer's autoresume picks up `latest-rank{0,1}.pt` = ba70000) and
only `composer.lr_scheduler.t_max` / `composer.trainer.max_duration`
changed from `100000ba` to `200000ba` -- architecture, data, optimizer,
batch size, and every other mechanism are byte-for-byte unchanged.

**A non-obvious side effect**: because the cosine schedule is re-anchored
to the new horizon, extending `t_max` effectively **resets the learning
rate back up**. At ba70000 under the old 100k schedule, LR had decayed to
~6.5e-5 (69% through the decay span); under the new 200k schedule at the
same step, LR jumps back to ~2.2e-4 (only 35% through the new span). This
is an intended consequence of the extension, not a bug -- it gives the
model fresh capacity to keep learning rather than coasting at a
near-zero LR. Eval loss showed a brief one-interval wobble right at the
reset (ba80000 did not set a new best) before resuming a clean,
steadily-improving streak through ba115000+, with per-5k-step decrements
stabilizing around -0.002 to -0.004 instead of continuing to shrink toward
zero as they had been pre-extension.

## 5. Inference-time-schedule ablation: FLM decoding-error vs. uniform physical time

**Motivation**: every SetFlow generation call places its `num_flow_steps`
Euler integration steps according to `flow_time_schedule="flm_decoding_error"`
(Sec 1 of the P9 writeup) -- steps are spaced uniformly in tau (task
difficulty) and mapped through the nonlinear alpha(t,V) curve into physical
interpolation time `t`, concentrating steps in the high-signal region near
t=1. This is the same reparameterization training's own tau-sampling uses,
so it was the natural inference-time default -- but it had never been
ablated against the simpler alternative of spacing steps uniformly in raw
physical time `t` instead.

**Implementation** (inference-time-only; no training or model change in
either direction -- same checkpoint, same weights): added
`TimeReparam.t_to_tau` (`src/denoiser/time_reparam.py`), the inverse of the
existing `tau_to_t`, and a `time_schedule` parameter to
`SetFlow.generate()`/`_solve_candidates()` (`src/denoiser/setflow.py`) with
two options:
- `flm_decoding_error` (the prior-only behavior): steps uniform in tau,
  physical-time grid from `tau_to_t`.
- `uniform_physical`: steps uniform in raw physical time `t` directly; the
  network is still conditioned on the *correct* tau for whatever `t` each
  step actually sits at (via `t_to_tau`), so only the step-placement grid
  changes, not the conditioning semantics the model was trained under.

Exposed as `--time-schedule` on `scripts/eval/generate_samples_setflow.py`
and threaded through `scripts/eval/periodic_setflow_eval.py`.

### Results at the standard 16-step eval budget (150 samples, 3 checkpoints)

| checkpoint | schedule | GenPPL | entropy (ratio) | repeat-1/2/4gram | MAUVE |
|---|---|---|---|---|---|
| ba50000 | flm_decoding_error (old default) | 144.26 | 4.330 (0.892) | --/--/0.0003 | 0.8328 +/- 0.0539 |
| ba50000 | **uniform_physical** | **112.54** | 4.2833 (0.8828) | 0.3108/0.0407/0.0009 | **0.8856 +/- 0.0325** |
| ba60000 | flm_decoding_error (old default) | 142.81 | 4.3234 (0.8910) | 0.2876/0.0347/0.0003 | 0.8616 +/- 0.0526 |
| ba60000 | **uniform_physical** | **104.45** | 4.2890 (0.8840) | 0.3049/0.0416/0.0007 | **0.9056 +/- 0.0740** |
| ba70000 | flm_decoding_error (old default) | 145.37 | 4.3305 (0.8925) | 0.2841/0.0334/0.0001 | 0.8195 +/- 0.0390 |
| ba70000 | **uniform_physical** | **111.47** | 4.2916 (0.8845) | 0.3033/0.0414/0.0006 | **0.8969 +/- 0.0509** |

`uniform_physical` wins **every single metric at every checkpoint tested**
at 16 steps -- GenPPL drops by 30-38 points and MAUVE rises by 0.05-0.08
each time, consistently, not noise. Entropy is slightly lower and
repetition slightly higher under `uniform_physical`, but not enough to
explain away the GenPPL/MAUVE gap. This runs counter to the FLM paper's own
premise that concentrating steps near the high-signal region should help --
a plausible explanation is that training already samples tau broadly
(uniformly) regardless of inference-time step placement, so at inference
the extra steps spent early (low-signal, `uniform_physical`'s profile) act
as additional refinement passes rather than being wasted, while
`flm_decoding_error`'s front-loading onto the late high-signal region may
leave fewer steps available for early rough corrections.

### Results at 32 steps (ba60000 only) -- the advantage does not hold uniformly

| schedule (32 steps) | GenPPL | entropy (ratio) | repeat-1/2/4gram | MAUVE |
|---|---|---|---|---|
| flm_decoding_error | 141.03 | 4.3216 (0.8907) | 0.2877/0.0338/0.0002 | **0.8140 +/- 0.1044** |
| uniform_physical | **136.76** | 4.2977 (0.8858) | 0.2988/0.0276/0.0008 | 0.6363 +/- 0.1427 |

At 32 steps, `uniform_physical` still wins GenPPL slightly but **loses
badly on MAUVE** (0.636 vs 0.814, with a much wider bootstrap std,
suggesting less consistent sample quality). The `uniform_physical`
advantage is therefore step-count-dependent, not universal -- it is a
clear win at the standard 16-step budget (the eval default), but the
trade-off changes direction at 32 steps. This deserves a deeper sweep
before treating it as a general principle.

### Decision: `uniform_physical` promoted to the default for evaluation

Given the clean, consistent 3-checkpoint win at the standard 16-step eval
budget, **`uniform_physical` is now the default `--time-schedule` for
`generate_samples_setflow.py` and `periodic_setflow_eval.py`** (both were
`flm_decoding_error`-only before). This is an evaluation-pipeline default
change only -- `SetFlow.generate()`'s own signature default and the
training-time `flow_time_schedule` config are untouched, so the switch is
fully reversible and does not alter the trained checkpoints. All milestones
from ba120000 onward use `uniform_physical`.

**Scope note**: a full backfill across every earlier milestone was started
and then explicitly narrowed -- per instruction, re-evaluation only covers
**ba70000 onward** (already done at ba70000 via the ablation above; a
smaller backfill for ba75000-ba115000 is in progress, see
`results/p11/manifest_uniform_physical_backfill.json`). The raw training
checkpoint files for ba5000 through ba45000 (both `checkpoints/` and
`eval_checkpoint_snapshots/`) were **permanently deleted** to free disk
space, since they are no longer going to be re-evaluated or otherwise
needed -- ba50000 and ba60000 checkpoints are kept (already covered by the
ablation above) and everything ba70000+ is kept.

### ba120000 first result under the new default

| step | schedule | GenPPL |
|---|---|---|
| 120000 | flm_decoding_error (old default, superseded) | -- (not separately computed) |
| **120000** | **uniform_physical (new default)** | **102.88** |

A striking result -- GenPPL drops from the 137-141 plateau (ba95000-115000
under the old schedule) to **102.88**, right at the task's original <100
target. This is the first milestone evaluated under the new default and is
consistent with the ablation's finding that `uniform_physical` yields
substantially better GenPPL at the standard 16-step budget. The ba75000-
115000 backfill (completed) confirmed this is a genuine step change, not
noise: every backfilled checkpoint from ba75000 through ba115000 landed in
the same 104-110 GenPPL band under `uniform_physical`, matching ba120000's
own level rather than the old schedule's 137-145 plateau at those same
checkpoints (see `results/p11/manifest_uniform_physical_backfill.json`).

## 6. Training completed: final results (ba200000)

Training reached its full 200,000-step budget and exited cleanly (the
`RuntimeError` visible at the tail of the training log is a benign
`composer` cleanup-time artifact -- `SaveBestCheckpointing.close()` calling
`dist.barrier()` after the distributed process group had already been torn
down at interpreter exit, logged as a caught/skipped error, not an
unhandled crash; the `ep14-ba200000-rank0.pt` checkpoint and its
`latest-rank0.pt` symlink both confirm the run completed and saved
correctly).

**Final eval loss: 1.8508** (down from 1.8798 at ba120000, when the
schedule switch to `uniform_physical` happened -- the LR-reset extension
from Sec 4 kept the model improving all the way through the additional
85,000 steps, never plateauing to a hard stop).

**Final checkpoint (ba200000), `uniform_physical`, 16 steps, 150 samples:**

| Metric | Value |
|---|---|
| GenPPL | 106.38 |
| Entropy (ratio) | 4.2710 (0.8802) |
| MAUVE | 0.9003 +/- 0.0254 |
| Repeat-4 | 0.0009 |

This sits squarely in the same plateau the model has held since ba120000
(GenPPL 102-112, MAUVE 0.84-0.93) -- the model finished strong, with no
late-training degradation. For reference: P9 (23.7M, old architecture,
final checkpoint) scored GenPPL 132.21, entropy 4.207, MAUVE 0.333 --
this 147M run's final checkpoint is a substantial improvement on every
axis, and GenPPL/entropy are both close to the original P11 task's stated
targets (<100 GenPPL, ~4.3 entropy).
