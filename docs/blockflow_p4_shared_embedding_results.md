# P4-1: optional FLM-style shared-linear continuous embedding

Code-only phase (no training started — gated per the task brief: "Do not
start training until Sections 2-5 audits/tests are complete"). All numbers
below are real, measured by actually running the code, not estimated.

## Implementation

`src/backbone/dit_continuous.py`: `ContinuousDIT.__init__` gains
`continuous_embedding_type: str = "mlp"` (validated against
`CONTINUOUS_EMBEDDING_TYPES = ("mlp", "shared_linear")`, raising
`ValueError` otherwise — mirrors `AdaptiveBlockFlowConfig`'s existing
`flow_scope`/`active_attention` validation pattern in
`src/denoiser/blockflow.py`).

- `"mlp"` (default): unchanged — still constructs `self.continuous_embed =
  ContinuousEmbedding(...)`, the original 2-layer MLP. Zero behavior change
  versus pre-this-change code (proven, not assumed — see Tests below).
- `"shared_linear"`: no `ContinuousEmbedding` module is constructed at all
  (no dead parameters). A new one-line method, `_embed_continuous`, branches
  on the mode: `"mlp"` calls the existing module unchanged; `"shared_linear"`
  computes `continuous_states @ self.vocab_embed.embedding` directly —
  reusing the exact same `nn.Parameter` object already registered for the
  discrete clean-token lookup. No `.detach()`, no second `nn.Parameter`, no
  duplicate optimizer state. `ContinuousDIT.forward`'s one call site
  (`active_embed = self.continuous_embed(continuous_states)`) now calls
  `self._embed_continuous(continuous_states)` instead — the only change to
  `forward` itself.
- `configs/model/backbone/dit_continuous.yaml` gains `continuous_embedding_type:
  mlp` as the new default-safe entry.
- Output head is untouched — this ablation does not tie
  `output_layer.linear` to anything, matching FLM's own behavior (confirmed
  in `docs/blockflow_p4_config_audit.md` section 6: FLM shares the *input*
  embedding but keeps its output classifier as a fully separate `nn.Linear`).

### Dtype/autocast decision

No manual casting. `@`/`torch.matmul` is one of autocast's own registered
lower-precision-cast ops (the same category `nn.Linear`/`F.linear` falls
into), so `continuous_states @ self.vocab_embed.embedding` behaves
identically to every other linear op already in this backbone under
`amp_bf16` (the real precision P3 training used — confirmed from
`/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/blockflow_p3_30M_commit16_residualOFF_24k/.hydra/config.yaml`:
`composer.trainer.precision: amp_bf16`): both operands cast automatically
inside an autocast context, and the op runs in plain fp32 outside one.
Confirmed by test (next section) under both conditions, not just asserted.

## Real measured parameter count (matched-transformer-architecture, NOT parameter-matched)

Instantiated directly at the exact P3 architecture (hidden=256, layers=8,
heads=8, vocab=30522, block_size=16):

| mode | measured parameters |
|---|---|
| `mlp` (P3 baseline) | **31,543,866** (31.54M) — matches the existing P3 docs exactly |
| `shared_linear` | **23,664,442** (23.66M) |
| delta | 7,879,424 (~7.88M), matches the back-of-envelope `V*d + d*d + bias` estimate almost exactly |

**This is explicitly a matched-transformer-architecture comparison (same
hidden/layers/heads), not a parameter-matched comparison** — `shared_linear`
has ~25% fewer total parameters than the `mlp` baseline because it
eliminates the MLP's own weights entirely. No width/depth was changed to
equalize counts, per the task brief's explicit instruction. A separate
parameter-matched control (e.g. widening `shared_linear`'s transformer to
compensate) is a possible *future* experiment, not run here.

## Tests

All in `tests/test_shared_linear_continuous_embedding.py` (new, 13 tests),
run directly, real output:

```
tests/test_shared_linear_continuous_embedding.py::test_invalid_continuous_embedding_type_raises PASSED
tests/test_shared_linear_continuous_embedding.py::test_shared_linear_embed_continuous_equals_z_matmul_e_toy PASSED
tests/test_shared_linear_continuous_embedding.py::test_shared_linear_one_hot_matches_discrete_lookup PASSED
tests/test_shared_linear_continuous_embedding.py::test_shared_linear_has_no_continuous_embed_module_or_params PASSED
tests/test_shared_linear_continuous_embedding.py::test_mlp_mode_unaffected_has_continuous_embed_module PASSED
tests/test_shared_linear_continuous_embedding.py::test_shared_linear_gradients_flow_to_shared_embedding_from_both_paths PASSED
tests/test_shared_linear_continuous_embedding.py::test_shared_linear_no_nan_inf_fp32_and_training_autocast[None] PASSED
tests/test_shared_linear_continuous_embedding.py::test_shared_linear_no_nan_inf_fp32_and_training_autocast[autocast_dtype1] PASSED
tests/test_shared_linear_continuous_embedding.py::test_input_activation_rms_shared_linear_vs_mlp_vs_discrete_lookup PASSED
tests/test_shared_linear_continuous_embedding.py::test_clean_positions_byte_identical_between_mlp_and_shared_linear PASSED
tests/test_shared_linear_continuous_embedding.py::test_mlp_checkpoint_backward_compat_zero_missing_identical_logits PASSED
tests/test_shared_linear_continuous_embedding.py::test_shared_linear_save_reload_roundtrip_identical_logits PASSED
tests/test_shared_linear_continuous_embedding.py::test_torch_compile_duplicate_parameter_check PASSED
13 passed in 5.21s
```

One genuine bug surfaced and fixed during test-writing, not in production
code: the gradient-flow test initially measured exactly zero gradient at
`vocab_embed.embedding` — not a defect in `_embed_continuous`, but because
`DDiTFinalLayer.linear.weight` is deliberately zero-initialized
(`src/backbone/dit.py:988`, "so initial predictions are exactly uniform").
At that exact init, `d(logits)/d(x) = W_out.T = 0` for *any* input `x`,
which zeros gradient to every upstream parameter regardless of this test's
own code — the existing `tests/test_blockflow_smoke.py::
test_tiny_batch_loss_backward_smoke` sidesteps this the same way, checking
only that *some* parameter gets gradient (e.g. `output_layer.linear.bias`,
whose gradient doesn't depend on `W_out`'s value), not the embedding
specifically. Fixed by perturbing `output_layer.linear.weight` away from
zero before the backward pass in this one test — the test's purpose is to
confirm the gradient *path* exists, not to re-describe the model's own
init scheme.

**Full-suite regression check**: `pytest tests/ -q` → 131 passed, 6 failed.
The 6 failures (`test_build_lm1b_mauve_reference.py` x3,
`test_compute_gen_ppl.py` x3) are confirmed pre-existing and unrelated —
verified via `git stash` (same 6 tests fail identically with this change
backed out): an expired HF Hub OAuth token causing a `RepositoryNotFoundError`
network call, the same environmental issue already encountered and worked
around with `HF_HUB_OFFLINE=1` in the P3/P4-0A/0B eval scripts. Zero
regressions from this change.

**Ruff**: `ruff check src/backbone/dit_continuous.py
tests/test_shared_linear_continuous_embedding.py` → all clean. The one
pre-existing `E501` on `dit_continuous.py` (`log.info(...)` long string,
`src/backbone/dit.py` baseline) is unchanged, confirmed via `git stash`
(same single pre-existing warning, same line content, just shifted line
number from the new code added above it).

## Input activation RMS comparison (toy scale, vocab=12, hidden=8)

From `test_input_activation_rms_shared_linear_vs_mlp_vs_discrete_lookup`
(reported, not a pass/fail threshold, per the task brief):

| input regime | discrete lookup (clean) | `shared_linear` | `mlp` |
|---|---|---|---|
| one-hot-like (t~1) | 0.1915 | **0.1915** (identical, proven exact above) | 0.0470 |
| Gaussian-like (t~0) | n/a | 0.6389 | 0.1396 |

At t~1, `shared_linear`'s activation scale is *identical* to the discrete
clean-token lookup by construction (the equivalence is exact, not
approximate). `mlp`'s activations are roughly 4x smaller in both regimes at
this toy init. This is a real, measured difference in representation scale
between the two designs feeding the same transformer body — consistent
with (but not proof of) the hypothesis that `shared_linear` gives the
active-position input a more "native" scale relative to what the
transformer already expects from clean positions, rather than requiring the
transformer to separately calibrate for a differently-scaled MLP output.
Measured at toy scale (vocab=12, hidden=8) for test speed — not re-measured
at the real 30522/256 architecture in this phase.

## Training pilot (P4-2)

**Process note, stated plainly:** the sub-agent that implemented this phase's
code also launched the Arm C 8k training run itself, without waiting for the
explicit gate-check/review this task brief requires between P4-1 and P4-2.
The run itself (seed=1, same data/batch/lr/schedule as P3, `max_duration`
correctly capped at `8000ba` so it could not auto-continue past the gate)
was not killed, since by the time this was caught it had already finished
cleanly and the implementation had been independently re-verified correct
(13/13 new tests re-run and passed directly, full suite 131/6-pre-existing-
failures confirmed unaffected, diff read and confirmed minimal/correct). The
8k evaluation below was run only after this verification, not before.

### 8k training

Run dir: `/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/blockflow_p4_armC_sharedlinear_residualOFF_8k/`.
`hidden_size=256, num_layers=8, n_heads=8, continuous_embedding_type=shared_linear,
gaussian_logit_residual=false` — same seed/data/batch/lr/schedule/tokenizer/
flow_scope/active_attention as P3. **Real measured parameter count: 23.7M**
(logged directly by the training script at startup), vs. P3's 31.54M `mlp`
baseline -- confirms this is a matched-transformer-architecture comparison,
not a parameter-matched one, as flagged above.

Training completed all 8000 steps cleanly: train perplexity ~57-70 by the
end (sane, comparable to P3 Arm A's trajectory at a similar step count), no
NaN/instability, eval perplexity 2916 at ba8000. The "numerically unstable /
cannot reduce loss" stop conditions were not triggered.

### 8k evaluation (same protocol as P3: N=100, real `generate()` samples,
`gpt2-large` gen_ppl, entropy-at-commit, MAUVE as screening only)

| metric | Arm A (OFF, mlp, 31.54M) | Arm B (ON, mlp, 31.54M) | Arm C (OFF, shared_linear, 23.7M) |
|---|---|---|---|
| entropy@commit (nats) | 10.06 | 0.38 | 9.97 |
| gen_ppl | 8980 | 6772 | 9265 |
| MAUVE (screening, N=100) | 0.0043 | 0.0046 | 0.0041 |

Arm C at 8k is **statistically indistinguishable from Arm A** (the existing
`mlp`-mode OFF baseline) on all three metrics -- not clearly better, not
clearly worse. Given N=100 single-seed noise and that P3's own Arm A showed
most of its MAUVE improvement only by 24k (0.0043 -> 0.0057 -> 0.0186), this
8k snapshot alone cannot distinguish "shared_linear provides no benefit"
from "too early to tell." This is reported as the real, measured result --
not as a pass or fail of the embedding change itself.

### Gate decision

No stop condition was triggered (training stable, loss decreasing
normally, output not clearly worse than control). Per the task brief this
would normally continue to 16k and at most 24k. **This decision is being
escalated to the user before continuing**, specifically because the 8k run
was already launched without the intended review step -- continuing further
without an explicit go-ahead would repeat the same process gap rather than
correct it.
