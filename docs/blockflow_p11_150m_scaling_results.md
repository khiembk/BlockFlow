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

## 3. Results (10k through 50k so far; run in progress)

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
| **50000** | **144.26** | 4.330 (0.892) | 0.0003 | **0.8328 +/- 0.0539** | 1363.3 | 1855.8s |

**P9 (23.7M, 100k, final) for reference**: GenPPL 132.21, entropy 4.207
(ratio 0.867), MAUVE 0.333 (ba100000); MAUVE peaked at 0.546 (ba70000).
**Human baseline**: GenPPL 57.54, entropy ~4.34.

### Interpretation so far (halfway through the run)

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
100k run. From ba45000 to ba50000 all three metrics have slowed down
sharply (GenPPL 150.5->144.3, entropy 4.346->4.330, MAUVE statistically
flat at 0.83-0.84) -- consistent with the model entering the same kind of
slow-refinement plateau P9 showed from ~ba50000 onward, just starting from
a substantially better place. GenPPL has not yet passed P9's final 132.21
or the task's <100 target, but the trend through 30k-50k and the
still-declining-but-slowing trajectory make both plausible, not
guaranteed, outcomes by ba100000. Representative generated text at
ba50000 is in `sample_text/`.
