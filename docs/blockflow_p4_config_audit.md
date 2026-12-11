# P4-0 config audit: what was actually trained and evaluated in P3

Read-only audit at HEAD `5f29486`. No production code modified. Scope:
nail down exactly what P3's two checkpoints were trained under and exactly
what settings the eval scripts actually used (not what they claim to
default to), before any new P4 diagnostics are built on top of them.

## 1. Exact P3 config, Arm A vs Arm B

Source: `.hydra/overrides.yaml` and `.hydra/config.yaml` under each run's
output dir (quoted directly, not from memory):

| field | Arm A (`residualOFF`) | Arm B (`residualON`) | source |
|---|---|---|---|
| `flow_scope` | `next_block_only` | `next_block_only` | `.hydra/config.yaml:164` both dirs |
| `active_attention` | `isolated_blocks` | `isolated_blocks` | `.hydra/config.yaml:165` both dirs |
| `commit_size` / `block_size` | 16 | 16 | overrides.yaml `block_size=16` |
| `hidden_size` | 256 | 256 | overrides.yaml |
| `num_layers` | 8 | 8 | overrides.yaml |
| `n_heads` | 8 | 8 | overrides.yaml |
| `vocab_size` | 30522 | 30522 | overrides.yaml |
| `gaussian_logit_residual` | false (not set) | **true** | overrides.yaml: Arm B only adds `+model.config.gaussian_logit_residual=true` |
| `evidence_scale` | n/a | 1.0 | overrides.yaml: `+model.config.evidence_scale=1.0` |
| `evidence_max_coeff` | n/a | 50.0 | overrides.yaml: `+model.config.evidence_max_coeff=50.0` |
| `seed` | 1 | 1 | overrides.yaml |
| `lr` | 3e-4 | 3e-4 | overrides.yaml |
| `global_batch_size` | 544 | 544 | overrides.yaml |
| `max_duration` | 24000ba | 24000ba | overrides.yaml |

Both arms' `.hydra/overrides.yaml` files are otherwise byte-identical except
`run_name`, `composer.loggers.name`, and Arm B's three `+model.config.*`
additions. This is a clean single-variable A/B — confirmed, not assumed.

### Where `flow_scope`/`active_attention` actually came from

Neither override list sets `flow_scope` or `active_attention` explicitly —
both inherited them from `configs/model/blockflow.yaml`:

```yaml
# configs/model/blockflow.yaml
  # Pinned explicitly for exact reproducibility of prior launched results.
  # `flow_scope`'s class default is "all_remaining" (spec-compliant); this
  # run was historically launched (and its reported metrics obtained) under
  # the legacy one-block-at-a-time generation cap.
  flow_scope: next_block_only
  # Matches this class's original/legacy training regime (per-block
  # independent flow times, active-to-active attention isolated per block).
  active_attention: isolated_blocks
```

**This comment is about the original 135M LM1B run, not P3.** P3 reused the
same config file and silently inherited this pin without a fresh decision
being made for the 30M pilot. Both P3 arms used the *identical* value, so
this is not a cross-arm inconsistency — but it **is** a real deviation from
the Stage-1 contract this new task's hard constraints describe as the
target ("each round predicts all remaining active positions, then commits
only the next 16"). `next_block_only` instead narrows the active span each
round to just the next 16 positions — a materially different training (and,
as found below, evaluation) regime than `all_remaining`. **Per the task
brief's explicit instruction, this is reported visibly here and a separate
`all_remaining` evaluation is needed — that evaluation is P4-0A's job, not
done in this doc.**

## 2. Checkpoints — verified to exist, not assumed

```
/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/blockflow_p3_30M_commit16_residualOFF_24k/checkpoints/
  ep0-ba8000-rank0.pt    518562180 bytes   2026-12-10 21:14
  ep0-ba16000-rank0.pt   518562564 bytes   2026-12-10 22:35
  ep0-ba24000-rank0.pt   518562948 bytes   2026-12-11 00:01
  best-rank0.pt          518562628 bytes   2026-12-11 00:01
  latest-rank0.pt -> ep0-ba24000-rank0.pt

/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/blockflow_p3_30M_commit16_residualON_scale1_24k/checkpoints/
  ep0-ba8000-rank0.pt    518562244 bytes   2026-12-10 21:29
  ep0-ba16000-rank0.pt   518562564 bytes   2026-12-10 23:05
  ep0-ba24000-rank0.pt   518562948 bytes   2026-12-11 00:45
  best-rank0.pt          518562692 bytes   2026-12-11 00:45
  latest-rank0.pt -> ep0-ba24000-rank0.pt
```

All 10 files present and readable, sizes consistent (~518.5MB each,
matching a ~31.5M-parameter fp32 model + optimizer state in a composer
checkpoint). Both runs' launch commands are otherwise undocumented as a
saved shell script (unlike the original 135M run — see below) — they were
launched via direct `python -m scripts.composer_scripts.train_discrete_denoiser`
invocations with the override lists quoted above; `.hydra/overrides.yaml`
is the authoritative record.

## 3. Re-verified parameter count

Re-derived by direct instantiation (not trusted from memory):

```python
ContinuousDIT(length=128, causal_attention=False, adaln=True,
    hidden_size=256, cond_dim=128, n_heads=8, num_layers=8, dropout=0.1,
    tie_word_embeddings=True, attn_backend="sdpa", vocab_size=30522,
    block_size=16, pretrained_model_name_or_path=None,
    pretrained_embedding_model=None, freeze_pretrained_embeddings=True)
-> 31,543,866 parameters (31.54M)
```

Matches the figure in `docs/blockflow_gaussian_evidence_p3_results.md`
exactly — confirmed, not just repeated.

## 4. `bash_scripts/run_train_blockflow_lm1b.sh` — the *original* 135M launch script

This script (unmodified, still the 135M/24-layer/hidden-512 LM1B launch
recipe, `MAX_DURATION` default `200000ba`) is **not** what launched P3 — P3
used ad hoc CLI overrides at 24000ba/256-hidden/8-layer instead. It's the
origin of the `flow_scope=next_block_only` pin's rationale (the comment in
`configs/model/blockflow.yaml` references "this run," i.e. this script's
135M run) and of the `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
convention P3 also needed (this script already sets it by default, line
`export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"`
— P3's own OOM in `docs/blockflow_gaussian_evidence_p3_results.md` could
have been avoided by reusing this script instead of a bespoke launch
command).

## 5. Sampler/inference defaults in `scripts/eval/generate_samples_blockflow.py` (current HEAD)

- `--num-flow-steps` default: **16** (this is the Euler NFE per generation
  round).
- `do_sample`: **hardcoded `True`** at the `model.generate(...)` call site
  (line 243), not exposed as a CLI flag at all.
- `--commit-size` default: 16 (matches training's `block_size=16`) — **but
  this flag is a confirmed no-op bug**: `load_blockflow_checkpoint` calls
  `build_lm1b_blockflow_model(tokenizer, hidden_size=..., num_layers=...,
  n_heads=..., gaussian_logit_residual=..., evidence_scale=...,
  evidence_max_coeff=...)` — it never forwards `commit_size` or
  `flow_scope` into that call. `build_lm1b_blockflow_model`'s own default
  (`commit_size: int = 16`) is what actually gets used regardless of the
  CLI value; `args.commit_size` is only ever written into the metadata dict
  for reporting, never applied to the model. Harmless in P3's case only
  because 16 happens to be both the hardcoded default and the correct
  value — **this will bite the first time anyone passes `--commit-size`
  expecting it to do something.**
- **`--flow-scope` default: `"all_remaining"`** (line
  `parser.add_argument("--flow-scope", default="all_remaining")`). Unlike
  `commit_size`, this one *is* actually applied — but post-construction, via
  direct attribute mutation `model.flow_scope = args.flow_scope` in
  `main()`, not through `build_lm1b_blockflow_model`.

### Confirmed: P3's actual generation/eval runs used `flow_scope="all_remaining"`, not training's `next_block_only`

`scripts/eval/periodic_real_checkpoint_eval.py::evaluate_checkpoint`'s
hardcoded subprocess argument list for `generate_samples_blockflow.py`
(lines ~183-197) passes `--checkpoint-path`, `--output-path`,
`--num-samples`, `--device`, `--capture-entropy-at-commit`, and (as of the
P3 bugfix commit `5f29486`) whatever `--extra-generate-arg` values are
supplied — **`--flow-scope` is never among them**, and the actual P3
watcher launch commands (this session) only passed `--extra-generate-arg`
for `--hidden-size`/`--num-layers`/`--n-heads`/the residual flags, never
`--flow-scope`. So every one of P3's 6 real-checkpoint evaluations (3
checkpoints x 2 arms) ran generation under the CLI default
`flow_scope="all_remaining"`, while both models were *trained* under
`flow_scope="next_block_only"`.

**This is a genuine train/eval mismatch, identical across both arms (so it
does not invalidate the ON-vs-OFF comparison itself — both arms got the
same mismatch), but it means the absolute P3 numbers (gen_ppl, entropy,
MAUVE) were measured under a generation regime the model was never trained
for.** This was not previously flagged. P4-0A should treat `next_block_only`
(matching training) as the primary setting to sweep under, with
`all_remaining` run as the explicitly-separate comparison the task brief
asks for.

## 6. FLM reference — re-read directly, not from a summary

`/home.na1/ad.wsu.edu/khiem.tran/pvt/flm/models/dit.py`:

```python
# lines 518-531
class EmbeddingLayer(nn.Module):
    def __init__(self, dim, vocab_dim):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        torch.nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x):
        if x.ndim == 2:
            return self.embedding[x]
        assert x.ndim == 3
        return torch.einsum("blv,ve->ble", x.float(), self.embedding.float()).to(x.dtype)
```

Confirmed precisely: **one single `nn.Parameter`** (`self.embedding`, shape
`(vocab_dim, dim)`) serves both the discrete lookup (`ndim==2`) and the
continuous projection (`ndim==3`, plain matmul via einsum — no bias, no
nonlinearity). Not two parameters, not a view/alias of two separately
registered tensors — literally the same `nn.Parameter` object.

```python
# lines 534-556
class DDiTFinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, cond_dim, adaLN, bias=True):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels, bias=bias)
        ...
    def forward(self, x, c):
        ...
        x = self.linear(x)
        return x
```

Confirmed precisely: the **output classifier head is a fully separate
`nn.Linear`** with its own independently-initialized (zeroed) weight —
`DDiTFinalLayer.__init__` takes no embedding/weight-sharing argument at all,
and nothing in `DIT.__init__`/`forward` (`models/dit.py:560+`) ties
`output_layer.linear.weight` to `EmbeddingLayer.embedding`. **FLM shares the
input embedding (clean-token lookup and continuous-state projection) but
does not tie the output head.** This matches the task brief's claim exactly
and should be the one-line justification for P4-1's instruction "do not tie
the output classifier in this ablation."

## 7. Existing relevant tests (one-line each, not read in full)

- `tests/test_blockflow.py`, `tests/test_blockflow_smoke.py` — core
  `AdaptiveBlockFlow` forward/training smoke tests.
- `tests/test_blockflow_embed.py` — `AdaptiveBlockFlowEmbed` (T5-embedding
  variant, separate class, not used by the LM1B/BERT-tokenizer path).
- `tests/test_blockflow_attention_contract.py` — the 3-way
  clean/committed/active attention mask contract across
  `active_attention` modes.
- `tests/test_blockflow_generate_all_active.py` — generation-time active
  mask / commit-position bookkeeping.
- `tests/test_blockflow_continuous_scale.py` — continuous-state scale
  sanity checks.
- `tests/test_blockflow_t5_context_consistency.py` — T5-embed variant only.
- `tests/test_gaussian_evidence_channel.py`,
  `tests/test_gaussian_evidence_channel_plumbing.py` — P1's toy/plumbing
  tests for the closed-form Gaussian channel.
- `tests/test_blockflow_gaussian_evidence_integration.py`,
  `tests/test_gaussian_evidence_residual.py` — P2's residual helper +
  integration tests (flag-off bitwise identity, shape handling, cap
  behavior).
- `tests/test_generate_samples_blockflow.py` — checkpoint loader / sample
  generation script tests (5 tests, all currently passing post-P3-fix).
- `tests/test_periodic_real_checkpoint_eval.py` — watcher script tests (10
  tests, all currently passing post-P3-fix).

## 8. Known risks flagged for P4-0A / P4-0B / P4-1 / P4-2

1. **`flow_scope` mismatch (Section 5 above) is the single most important
   finding in this audit.** P4-0A must explicitly choose and report which
   `flow_scope` it evaluates under per the task brief's instruction, and run
   `next_block_only` (matching training) as the primary setting with
   `all_remaining` as an explicitly separate, clearly-labeled comparison —
   never silently default to the eval script's `all_remaining` default
   again.
2. **`--commit-size` CLI flag is a no-op** (Section 5) — irrelevant as long
   as every P4 arm keeps `commit_size=16` (which all current plans do), but
   do not rely on this flag to change behavior; if a different commit size
   is ever needed, `build_lm1b_blockflow_model`/`load_blockflow_checkpoint`
   need an actual fix first.
3. `do_sample=True` is hardcoded with no CLI exposure — fine for this task
   (nothing asks for greedy decoding), but worth knowing it can't currently
   be toggled from the CLI if a future diagnostic needs determinism beyond
   fixed RNG seeding.
4. `scripts/eval/gaussian_evidence_p2_smoke.py` still exists in the repo
   (used for P2's toy `evidence_scale` sweep) — **not yet checked for the
   double-`_prepare_inputs()` mask-misalignment risk the task brief warns
   about; that check is explicitly P4-0B's job, not done here.**
5. Both P3 checkpoints' optimizer/EMA state is included in the `.pt` files
   (hence the ~518MB size for a 31.54M-param fp32 model) — any P4-0A/0B
   inference-only script must load with `weights_only=False` as the
   existing loader already does; do not assume a smaller "inference-only"
   checkpoint format exists.
