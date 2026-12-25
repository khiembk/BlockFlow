# P14f — does candidate token identity drive Stage 2 collapse?

P14d traced the P14c adaptive-commitment controller's reward-hacking collapse to the
policy's candidate-embedding input: the policy sees the frozen generator's own
embedding of each candidate token's current argmax and appears to use that to prefer
easy/common tokens over difficult/rare ones, driving the generator toward diversity
collapse. This experiment isolates that mechanism with a direct ablation: train two
otherwise-identical GRPO controllers, one that receives the real candidate embedding
(`emb_on`) and one that receives a zeroed vector of the same shape (`emb_off`), and
compare their full training trajectories.

**Both arms completed their full 1000/1000 GRPO updates successfully, with zero
training-time errors.** Per the original instruction for this investigation, no further
training follows this report.

## 1. Average-precision fix (`p14d_flow_confidence_analysis.py`)

`auroc_and_ap`'s AP computation previously processed tied scores one at a time, which
is order-dependent and does not match the standard definition (or `sklearn`'s
`average_precision_score`). Fixed by batching all samples tied at the same score into
one threshold step before accumulating precision/recall:

```python
order_desc = sorted(range(n), key=lambda i: -scores[i])
tp = fp = 0
ap = 0.0
prev_recall = 0.0
i = 0
while i < n:
    j = i
    while j + 1 < n and scores[order_desc[j + 1]] == scores[order_desc[i]]:
        j += 1
    block_pos = sum(1 for k in range(i, j + 1) if labels[order_desc[k]])
    block_neg = (j - i + 1) - block_pos
    tp += block_pos
    fp += block_neg
    precision = tp / (tp + fp)
    recall = tp / n_pos
    ap += (recall - prev_recall) * precision
    prev_recall = recall
    i = j + 1
```

AUROC's tie-averaged-rank computation and the single-class `(None, None)` return were
left unchanged.

**New tests** (`tests/test_p14e_flow_confidence.py`, 6 added, 10/10 pass):
- `[1, 0]` tied scores → AP = AUROC = 0.5, either input order
- `[0.9, 0.9, 0.1]` scores / `[1, 0, 1]` labels → AP = 7/12 exactly, order-invariant (the
  spec's worked example)
- mixed-tie and fully-untied cases cross-checked against `sklearn.metrics.average_precision_score`
- single-class input still returns `(None, None)` (undefined, unchanged)

**Recomputed P14e AP** (fresh GPU run — raw per-position scores/labels were never
persisted in P14e, so this is regenerated data, not a recomputation from saved
intermediates; saved to `outputs/p14f/metrics/flow_confidence_analysis_ap_fixed.json`):

| Call | AUROC | AP (fixed) |
|---|---|---|
| 4 | 0.885 | 0.585 |
| 8 | 0.888 | 0.593 |
| 12 | 0.854 | 0.487 |
| 14 | — | 0.244 |
| 16 | — | 0.029 |

Same qualitative trend as P14e: strong early-call confidence → final-outcome signal,
decaying to chance level by call 16. The AP fix changes point estimates by a few
hundredths but not the conclusion.

## 2. Implementation: 15-scalar observation + embedding gate

- **3 new scalars**: `early_confidence_call{4,8,12}`, the detached per-position top-1
  softmax probability captured via the existing confidence-probe instrumentation
  inside the *same* `_solve_candidates` call used for the rollout (no extra generator
  calls). Legacy 12-feature path is preserved exactly when the new scalars are not
  requested — `NUM_SCALAR_FEATURES_EXTENDED = NUM_SCALAR_FEATURES + 3 = 15`.
- **Embedding gate**: in `run_local_adaptive_episode`, immediately after the real
  embedding lookup, `token_embeds` is zeroed in place when `embedding_enabled=False`.
  This same (possibly-zeroed) tensor is what gets passed to `action_fn` *and* what is
  stored in the round record used later for GRPO replay — rollout/replay consistency by
  construction, no separate replay-side logic. Committed token identities and the
  generator's own internal embeddings are completely unaffected; only the policy's
  input is gated.
- Wired through `parallel_rollout.py`, `train_grpo_setflow_budget.py` (checkpoint
  `feature_schema` records `num_scalar_features` and `embedding_enabled`), and
  `generate_samples_setflow_budget.py` (eval now reads both flags from the checkpoint
  itself rather than guessing via CLI flag — this also fixed a latent bug where
  `num_scalar_features` was never passed to `BudgetMaskPolicy` at all, which would have
  crashed on any 15-feature checkpoint).

**New tests** (`tests/test_p14f_embedding_and_scalars.py`, 10/10 pass): legacy-12 vs
extended-15 shapes, shape-mismatch assertion, no-op probe (identical committed
tokens/NFE/rounds with/without the probe under fixed seeds), H=85/W=16 budget
completion, `embedding_enabled=False` zeros what `action_fn` sees, `embedding_enabled=True`
passes the real vocab-embedding lookup, stored round record matches what `action_fn`
saw (replay consistency), permuting real embeddings changes a (non-zero-initialized)
policy's logits while permuting the zeroed `emb_off` substitute does not, and replayed
log-probabilities match rollout log-probabilities on discretionary rounds for both
embedding settings.

**Full regression suite**: 505 passed, 0 failed, 26 skipped before launching training
(no call-site regressions — both new flags default to legacy behavior everywhere).

## 3. Training configuration

Two independent single-GPU jobs, frozen P11 LM1B generator
(`setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt`, 147.0M params, `ba130000`),
W=16, H=85, 1000 GRPO updates, identical fresh policy init and matched seed
(`seed: 1234`), no gradient sharing. Everything except `policy.embedding_enabled` is
byte-identical between arms and unchanged from P14c (group_size=4, GPT-2 Small scorer,
`lm1b_quality_entropy_floor` reward with `h_floor=0.85, lambda_h=8.0, lambda_rep4=6.0`,
`policy_lr=1e-4`, `clip_eps=0.2`, `hidden_dim=218, residual_blocks=2`).

| | emb_on | emb_off |
|---|---|---|
| Config | `configs/rl/grpo_lm1b_p14f_emb_on.yaml` | `configs/rl/grpo_lm1b_p14f_emb_off.yaml` |
| GPU | 0 | 1 |
| `policy.embedding_enabled` | `true` | `false` |
| Output dir | `outputs/p14f/emb_on/` | `outputs/p14f/emb_off/` |
| Policy params | 505,979 | 505,979 |

(505,979 = P14c's 505,325 + 654 = exactly 3×hidden_dim=218 extra input-layer weights
for the 3 new scalars.)

Checkpoints + N=150 eval sweeps saved at steps 0, 25, 50, 75, 100, 200, 300, 400, 500,
600, 700, 800, 900, 1000 (`logging.eval_steps`, both arms). Step 0 is confirmed
byte-identical between arms (NFE=1253.9, rounds=78.37 for both) — expected, since
`BudgetMaskPolicy.head` is zero-initialized by design, so embedding content is
irrelevant until the first gradient step.

## 4. Verification before launch

- A short 4-update smoke test (`outputs/p14f_smoke/`) ran cleanly for both arms with
  zero errors, correct `feature_schema` recorded per arm.
- `num_workers` was tested at 2 vs 4 on a single A40: 4 workers made
  `mean_wall_sec_per_episode` nearly double (13.2s → 22.9s), because the GPU was
  already compute-saturated (97-98%) at 2 workers for this small sequential
  `batch_size=1` workload — more workers caused contention, not parallelism. Kept
  `num_workers=2`.

## 5. Full training-time eval trajectory (N=150 per checkpoint, both arms)

| Step | Arm | Clean PPL↓ | FLM PPL↓ | Entropy | TTR↑ | seq_rep_4↓ | **MAUVE↑** | Mean NFE / Rounds |
|---|---|---|---|---|---|---|---|---|
| 200 | emb_on | 176.2 | 126.0 | 4.201 | 0.174 | 0.0010 | 0.822±0.060 | 1286 / 80.4 |
| 200 | emb_off | 177.4 | 119.8 | 4.240 | 0.172 | 0.0005 | 0.898±0.053 | 1299 / 81.2 |
| 300 | emb_on | 166.0 | 126.1 | 4.146 | 0.165 | 0.0010 | 0.886±0.082 | 1295 / 81.0 |
| 300 | emb_off | 125.6 | 85.3 | 4.088 | 0.125 | 0.0029 | 0.777±0.107 | 1258 / 78.6 |
| 400 (N=250) | emb_on | 188.7 | 133.4 | 4.215 | 0.170 | 0.0006 | 0.839±0.032 | 1167 / 73.0 |
| 400 (N=250) | emb_off | 114.4 | 73.2 | 4.077 | 0.156 | 0.0091 | 0.745±0.120 | 1357 / 84.8 |
| 500 | emb_on | 125.4 | 100.6 | 3.997 | 0.154 | 0.0016 | 0.894±0.032 | 1357 / 84.8 |
| 500 | emb_off | 120.7 | 77.5 | 3.953 | 0.095 | 0.0016 | 0.725±0.065 | 998 / 62.4 |
| 600 | emb_on | 118.6 | 93.7 | 3.992 | 0.144 | 0.0007 | **0.514±0.115** | 1360 / 85.0 |
| 600 | emb_off | 146.1 | 98.0 | 4.081 | 0.102 | 0.0011 | 0.812±0.076 | 1040 / 65.0 |
| 700 | emb_on | 91.1 | 80.3 | 3.889 | 0.111 | 0.0010 | **0.129±0.079** | 1360 / 85.0 |
| 700 | emb_off | 85.9 | 56.4 | 3.937 | 0.113 | 0.0052 | 0.826±0.097 | 1356 / 84.8 |
| 800 | emb_on | 118.8 | 109.2 | 4.130 | 0.120 | 0.0003 | 0.288±0.127 | 1309 / 81.8 |
| 800 | emb_off | 157.9 | 106.6 | 4.149 | 0.128 | 0.0006 | 0.871±0.104 | 1193 / 74.5 |
| 900 | emb_on | 119.1 | 114.4 | 4.151 | 0.102 | 0.0001 | 0.341±0.090 | 1315 / 82.2 |
| 900 | emb_off | 148.7 | 98.7 | 4.114 | 0.101 | 0.0013 | 0.759±0.192 | 1114 / 69.6 |
| 1000 | emb_on | **85.2** | **82.5** | 3.962 | **0.078** | 0.0009 | **0.058±0.006** | 1354 / 84.7 |
| 1000 | emb_off | 219.7 | 116.7 | 4.209 | **0.163** | 0.0011 | **0.211±0.097** | 1360 / 85.0 |

(Steps 0/25/50/75/100 are omitted from the GenPPL/MAUVE table — they were never scored,
since at that point the policy is still dominated by the zero-initialized residual head
and both arms are, as noted above, byte-identical; raw NFE/rounds are nonetheless saved
for every step.)

**Comparison to each arm's own step 0** (NFE=1253.9, rounds=78.4 for both; no
GenPPL/MAUVE baseline since the policy hadn't diverged from the shared prior yet): both
arms grow in round usage and NFE through training (approaching the H=85 cap at various
points) as the policy learns to use more of its budget, then both end near the cap
(NFE≈1354-1360, rounds≈84.7-85.0) at step 1000.

**Comparison between arms at step 1000**: `emb_on` has *better*-looking GenPPL (85.2/82.5
vs. 219.7/116.7) but has *collapsed* on every diversity metric — MAUVE 0.058 (chance-level,
on par with the original P14c collapse this whole investigation was built to diagnose),
TTR 0.078 (lowest of either arm at any checkpoint ≥200). `emb_off` is worse on GenPPL but
clearly healthier on MAUVE (0.211) and TTR (0.163). **Per the stated evaluation criterion,
`emb_on`'s low GenPPL alongside its collapsed MAUVE/TTR is treated as a failure, not an
improvement** — it is the textbook reward-hacking signature (fluent-looking, generic text
that scores well on perplexity while losing corpus diversity).

### The trajectory is not monotonic, and the conclusion flips over training

- **`emb_on` collapses early and stays collapsed.** Its MAUVE is healthy through step
  500 (0.894) but falls off a cliff between 500 and 600 (0.514), craters at 700 (0.129),
  partially recovers to 0.29-0.34 at 800-900, then crashes again to 0.058 by 1000. It
  never returns to a healthy MAUVE after step 500.
- **`emb_off` stays healthy far longer, then drops late.** MAUVE is 0.72-0.90 at every
  checkpoint from 200 through 900 — including the entire 600-900 window where `emb_on`
  is already collapsed — then falls sharply to 0.211 specifically in the 900→1000
  window, the very end of training.
- At steps 400-500, if the investigation had stopped there, the conclusion would have
  been "`emb_off` shows more common-token preference and is doing *worse*" (see below).
  At steps 600-900, the conclusion would have been "`emb_on` is clearly worse — it
  already collapsed." By step 1000, the picture has flipped a third time: `emb_on` is
  catastrophically collapsed, `emb_off` is degraded but meaningfully healthier.
  **Any single-checkpoint snapshot of this experiment would have supported a different,
  partially contradictory story** — this is the central reason the full trajectory
  matters more than any one eval point.

## 6. Discretionary acceptance-rate-by-category (top100 vs. other)

P14e methodology reused as-is (`scripts/eval/p14f_acceptance_probe_step400.py`,
N=40 episodes, H=85/W=16, discretionary rounds only — forced prefixes/mandatory
commits excluded). Ratio = top100 accept-rate ÷ other accept-rate; ratio > 1 means the
policy accepts common (top-100-frequency) candidate tokens disproportionately more
often than other candidates when it has an actual discretionary choice.

| Step | emb_on top100 rate (n) | emb_on other rate (n) | **emb_on ratio** | emb_off top100 rate (n) | emb_off other rate (n) | **emb_off ratio** |
|---|---|---|---|---|---|---|
| 400 | 0.206 (2598/12626) | 0.205 (2395/11706) | **1.01×** | 0.175 (2819/16150) | 0.116 (2004/17270) | **1.50×** |
| 500 | 0.226 (2893/12822) | 0.129 (2025/15670) | **1.75×** | 0.334 (3316/9927) | 0.141 (1700/12044) | **2.37×** |
| 600 | 0.235 (3033/12884) | 0.110 (1738/15843) | **2.15×** | 0.301 (3108/10344) | 0.158 (1893/11975) | **1.90×** |
| 700 | 0.263 (3330/12676) | 0.088 (1358/15415) | **2.98×** | 0.211 (3128/14815) | 0.096 (1773/18438) | **2.20×** |
| 800 | 0.220 (2987/13609) | 0.146 (1982/13596) | **1.51×** | 0.237 (2915/12286) | 0.152 (2094/13750) | **1.56×** |
| 900 | 0.211 (2998/14205) | 0.148 (1965/13244) | **1.42×** | 0.279 (3068/10981) | 0.153 (1932/12614) | **1.82×** |
| 1000 | 0.236 (3310/14015) | 0.107 (1537/14360) | **2.21×** | 0.131 (2098/16036) | 0.122 (1895/15593) | **1.08×** |

(Step 900's probe completed after the initial version of this report was written; the
row above is the final, complete value, not an estimate.)

**This does not cleanly support "common-token preference causes the collapse."**
`emb_on` holds a persistent, roughly stable 1.4-3.0× common-token preference from step
400 onward, including at step 1000 where it is catastrophically collapsed. `emb_off`'s
preference ratio moves non-monotonically — it rises from step 400 (1.50×) to a peak at
step 500 (2.37×, while MAUVE is only moderately degraded at 0.725), dips back to
1.56-1.90× through 600-800 (while MAUVE stays healthy, 0.81-0.87), *rises again* to
1.82× at step 900 (MAUVE still healthy at 0.759), and then *collapses toward parity*
at step 1000 (1.08×) in the same window its MAUVE also crashes to 0.211. So `emb_off`'s
common-token preference is *lower*, not higher, right when its diversity finally drops —
the opposite of what a simple "more common-token preference → more collapse" story
predicts. The acceptance-rate signal and the MAUVE/TTR signal are not moving together
in either arm in a way that supports a clean causal story from this data alone.

## 7. Sample inspection

At step 700 (`emb_on` already deep in its MAUVE trough at 0.129; `emb_off` still
healthy at 0.826 — see `sample_text/p14f_emb_off_step700_150samples.md` for the full
`emb_off` set):

> `emb_on`, step 1000 (MAUVE 0.058): "to dead two children and 10 people have been found
> at the homes and its six british employees had been evacuated and what friends, the
> british press association reported there have..." / "no one is of not with a company (
> with no means of other than, or do not, seem to care of ) most an employee of a name, /
> or buy an idea, we can, t, for, who lives with them mother" — fragmented,
> function-word-heavy, loses coherent reference across clauses; reads as a sequence of
> locally-plausible n-grams rather than connected meaning.
>
> `emb_off`, step 1000 (MAUVE 0.211, still degraded relative to its own step-700/800
> peak): "had 20 points and marcus thornton added 17 points to 11 rebounds. indeed some
> of those who give a lot that way the books have a shameful case of gross exaggeration,
> or whatever." / "decisions for more of decision makers in a crisis which last longer
> than difficult, " geithner said. this, the uk business finance minister is quoted as
> saying he would make it bac..." — individual clauses stay more grammatical and
> referentially coherent than `emb_on`'s step-1000 samples, consistent with its higher
> MAUVE/TTR at the same checkpoint, though it is also visibly worse than its own
> step-700 output (see the linked sample file).

## 8. Conclusion

**The embedding ablation does not support a clean "removing candidate-embedding input
prevents collapse" story**, but it does show the two arms collapse on different
schedules and via what looks like a different mechanism, which is itself informative:

- `emb_on` (real embeddings) collapses early (between steps 500-700) and stays
  collapsed, with a stable, large common-token preference (1.5-3.0×) throughout —
  consistent with the P14d hypothesis that embedding content drives easy/common-token
  exploitation, though the acceptance-rate ratio does not track its MAUVE trajectory
  checkpoint-to-checkpoint.
- `emb_off` (zeroed embeddings) stays healthy far longer (MAUVE ≥0.72 through step 900)
  and only degrades in the final 100 updates, by which point its common-token
  preference ratio has fallen toward parity (1.08×) rather than risen — the opposite of
  what caused `emb_on`'s collapse, if the embedding-driven story were the whole
  explanation.
- Both arms end step 1000 in a degraded state by at least one diversity metric, but
  `emb_off` is substantially less collapsed (MAUVE 0.211 vs. 0.058; TTR 0.163 vs. 0.078).
  Treating `emb_on`'s low GenPPL (85.2/82.5) alongside its MAUVE/TTR collapse as a
  failure (per the stated evaluation criterion), **`emb_off` is the healthier arm at the
  matched final checkpoint**, and removing the candidate-embedding input delayed — and,
  at the step-1000 snapshot, reduced the severity of — the collapse, without preventing
  it outright over 1000 updates.
- The two anomalies noted during training are unexplained and should be treated as open
  questions rather than resolved findings: `emb_off`'s late-training log shows
  `early_finish_rate` dropping from ~1.0 to 0.0 and `mean_action_size` locking to
  exactly `1.4941176470588236` for 7+ consecutive logged windows near steps 950-1000,
  with elevated gradient norm (155-318) throughout; `emb_on`'s late-training log shows
  `early_finish_rate` oscillating wildly (swinging between ~0 and ~1) in its final ~15
  logged windows, with comparatively stable but still nontrivial gradient norm
  (105-140). Neither pattern reads as smooth convergence.

**Both arms use the new 15-scalar observation, including the intermediate
early-confidence features — this experiment cannot isolate the independent effect of
those features from the embedding ablation.** Any difference (or lack of difference)
between the arms reflects embedding content alone, holding the confidence features
fixed; a clean read on what the confidence features themselves contribute would require
a separate ablation.

**Uncertainty**: single training seed per arm (no repeated runs), N=150 at each
tracked eval checkpoint (N=250 only at step 400, N=40 for the acceptance-rate probes).
The non-monotonic trajectory documented in Section 5 — three different "which arm looks
better" conclusions depending on which checkpoint window is inspected — is itself
evidence that a single seed/run is not sufficient to make a confident general claim
about embedding ablation as a fix; what can be said with more confidence is that the
two arms clearly *behave differently* over training, not collapsing via an identical
mechanism on an identical schedule.

**Per the original instruction: no further training runs follow this report.**

## Artifacts

- Configs: `configs/rl/grpo_lm1b_p14f_emb_on.yaml`, `configs/rl/grpo_lm1b_p14f_emb_off.yaml`
- Checkpoints: `outputs/p14f/{emb_on,emb_off}/policy_step{0,25,50,75,100,200,...,1000}.pt`
- Raw per-checkpoint eval records: `outputs/p14f/{emb_on,emb_off}/eval/step{N}_H85.json`
- GenPPL/MAUVE/acceptance-probe outputs: `outputs/p14f/metrics/`, `outputs/p14f/mauve/`
- AP-fix output: `outputs/p14f/metrics/flow_confidence_analysis_ap_fixed.json`
- New code: `src/rl/setflow_rollout.py`, `src/rl/parallel_rollout.py`,
  `scripts/rl/train_grpo_setflow_budget.py`, `scripts/eval/generate_samples_setflow_budget.py`,
  `scripts/eval/p14d_flow_confidence_analysis.py`,
  `scripts/eval/p14f_acceptance_probe_step400.py`
- New tests: `tests/test_p14f_embedding_and_scalars.py`, additions to
  `tests/test_p14e_flow_confidence.py`
- Sample text: `sample_text/p14f_emb_off_step700_150samples.md`
