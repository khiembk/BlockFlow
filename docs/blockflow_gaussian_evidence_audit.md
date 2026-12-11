# Gaussian evidence task — P0 audit

HEAD: `e3ff603261c1a4ace3a0459d3150005b945c5f20`. Read-only audit, no production
code modified. Scope: confirm the existing AdaptiveBlockFlow path matches the
claims below before any Gaussian-evidence code change (P2) is attempted.

## 1. Training interpolant and CE objective

`src/denoiser/blockflow.py:320-327` (`AdaptiveBlockFlow._prepare_inputs`):
```python
x0_noise = torch.randn(batch_size, seq_len, self.vocab_size, ...)
one_hot_target = F.one_hot(input_ids.clamp(min=0), self.vocab_size).to(torch.float32)
t_broadcast = t[..., None] if t.dim() == 2 else t[:, None, None]
continuous_states = (1 - t_broadcast) * x0_noise + t_broadcast * one_hot_target
```
Confirmed: `z_t = (1-t)*epsilon + t*one_hot(y)`, `epsilon ~ N(0, I_V)`, exactly
as claimed.

CE over all valid active tokens: `_compute_loss` (`blockflow.py:426-443`)
gathers `log_p_theta` (the base class's `log_softmax` output, see item 3)
at the target token index, masked by `tokens_mask` (`= self._window_tokens_mask(active_mask)`,
line 347). `_window_tokens_mask` (`blockflow.py:170-177`):
```python
if self.window_size is None:
    return active_mask.to(torch.float32)
```
`AdaptiveBlockFlowConfig.window_size` defaults to `None` (`blockflow.py:76`)
— confirmed: with the default config, every active position is scored,
not a narrowed window. **Confirmed, matches claim exactly.**

## 2. `_time_reparam` already vocab-aware, shared train/generation

`AdaptiveBlockFlow.__init__` (`blockflow.py:168`): `self._time_reparam = TimeReparam(vocab_size=self.vocab_size)`
— one instance per model, built once.

- **Training**: `_sample_active_flow_time` (`blockflow.py:192-226`) samples
  `tau ~ Uniform(eps, 1-eps)` then calls `self._time_reparam.tau_to_t(tau)`
  (lines 218, 225) — never samples raw `t` directly.
- **Generation**: `_solve_flow_round` (`blockflow.py:505-510`):
  ```python
  tau_steps = torch.linspace(0.0, 1.0, num_flow_steps + 1, device=device)
  timesteps = self._time_reparam.tau_to_t(tau_steps)
  ```
  Euler step spacing uses the same `tau_to_t` LUT, same `self._time_reparam`
  instance.

`TimeReparam.tau_to_t` (`src/denoiser/time_reparam.py:69-75`) is a cubic-spline
inversion of `compute_alpha_exact` (exact Gauss-Hermite quadrature over the
true order-statistics probability, `time_reparam.py:32-51`), built once per
vocab size (`__init__`, lines 60-67). **Confirmed vocab-size-aware and
identically shared between training and generation — not reimplemented, no
action needed, no P2 code should touch this file.**

## 3. Raw-logits / log_softmax / softmax call sites

- **Backbone returns raw logits**: `ContinuousDIT.forward`
  (`src/backbone/dit_continuous.py:161-209`) ends with
  `logits = self.output_layer(x, t_cond)` (line 205) and returns them
  directly in a `CausalLMOutputWithPast` — no softmax/log_softmax applied
  inside the backbone.
- **Training call site** (`src/denoiser/base.py`): `Denoiser.forward`
  (lines 332-403) calls `_backbone_forward` (line 364) to get raw logits,
  then calls `self._forward(backbone_output, denoiser_inputs, ...)` (lines
  371-382). `AdaptiveBlockFlow` does not override `_forward`, so the base
  class's default implementation runs (`base.py:242-262`):
  ```python
  def _forward(self, backbone_output, denoiser_inputs, **kwargs):
      backbone_output = backbone_output.log_softmax(-1)
      return backbone_output
  ```
  This `log_softmax` output is what `_compute_loss` (`blockflow.py:433-435`)
  gathers the target-token log-probability from.
- **Generation call site**: `_solve_flow_round` (`blockflow.py:536-537`):
  ```python
  logits = getattr(backbone_output, "logits", backbone_output)
  p_theta = logits.softmax(dim=-1)
  ```
  A separate, independent `softmax` call (not `log_softmax`, not reusing the
  training path) directly on the raw backbone output each Euler step.

**Confirmed: exactly two call sites, both operating on raw backbone logits,
as claimed.** These are the two places a later P2 "optional Gaussian logit
residual" would need to inject `effective_logits = backbone_logits +
evidence_scale * beta(t) * z_t` *before* either the `log_softmax` (training,
`base.py:261`) or the `softmax` (generation, `blockflow.py:537`) — i.e. the
residual must be added to raw logits, consistently, before whichever
normalization each path independently applies. Not this fork's job to
implement; flagging the precise injection points for the P2 task.

## 4. Current defaults

Class-level defaults in `AdaptiveBlockFlowConfig.__init__` (`blockflow.py:72-95`),
confirmed by reading the current HEAD directly (not assumed from memory):
- `flow_scope: str = "all_remaining"` (line 77) — spec-compliant default.
- `active_attention: str = "isolated_blocks"` (line 78).
- `commit_size: int = 1` (line 74) — **note**: the class *default* is 1, not
  16. `commit_size=16` is a launch-time override used by the (now-terminated)
  120k LM1B run's actual config, not the class's own default. The task
  brief's "commit the next b=16" describes the currently-relevant launched
  experiment's configuration, not an unconditional code default — worth
  being precise about this distinction since P2/P3 config files should set
  it explicitly rather than rely on the class default.
- Attention masks / `active_attention` mode: `_build_attention_mask`
  (`blockflow.py:361-410`) implements the 3-way source/committed/active
  contract with `isolated_blocks`/`joint_bidirectional`/`block_causal`
  exactly as documented in the class docstring (lines 98-147) — unchanged
  since the prior session's P0 pass, reconfirmed at this exact HEAD.
- Checkpoint config compatibility: the last available real checkpoint,
  `ep1-ba96000-rank0.pt` (batch 96,000 of the now-terminated 120k run,
  `/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/lm1b_commit16_lr3e-4_bsz544_warm2500ba_layers24_hidden512_blockflow_vfm_stage1_discrete_lm1b_135M_winnull_120k/checkpoints/`),
  was trained under `backbone_config={hidden_size: 512, n_heads: 8,
  num_layers: 24, vocab_size: 30522, block_size: 16, ...}` and
  `tokenization_config` matching `bert-base-uncased` (`mask_token_id: 103,
  pad_token_id: 0, bos_token_id: 102, eos_token_id: 102`) — this exact
  config recipe loads with zero missing/unexpected state-dict keys (already
  verified multiple times this session; re-verified again in P1 below).

## 5. V-to-d projection: hypothesis, not an established bug — cross-checked against real FLM code

`ContinuousEmbedding` (`src/backbone/dit_continuous.py:24-48`): a 2-layer MLP
(`Linear(vocab_dim, dim) -> GELU -> Linear(dim, dim)`), separate from and
untied with the discrete-token embedding table (`self.vocab_embed`, a plain
`EmbeddingLayer`).

Cross-checked against the actual local FLM clone
(`/home.na1/ad.wsu.edu/khiem.tran/pvt/flm`, arXiv:2602.16813 — the paper this
task's "FLM" reference names): `models/dit.py:518-530`,
`EmbeddingLayer.forward`:
```python
def forward(self, x):
    if x.ndim == 2:
        return self.embedding[x]                      # discrete lookup
    assert x.ndim == 3
    return torch.einsum("blv,ve->ble", x.float(), self.embedding.float())  # continuous
```
Confirmed: FLM's own continuous-state path (`x.ndim == 3`, the Gaussian/one-hot
V-dimensional state — constructed via `corrupt_continuous`, `algo.py:887-890`,
`target_data = F.one_hot(x0, self.vocab_size).float()`, the same Gaussian-to-
one-hot construction as item 1 above) is **also** a learned V-to-d linear
projection — `x @ self.embedding`. So the task brief's claim ("official FLM
also embeds full vocabulary-space continuous vectors using a learned V-to-d
linear projection") is accurate and confirmed by direct code inspection, not
assumed.

**One precise difference worth flagging, not glossed over**: FLM's version is
a *single* linear layer (no bias, no nonlinearity) and is **weight-tied** with
the discrete embedding table (`self.embedding` is the same `nn.Parameter` used
for both the `ndim==2` lookup and the `ndim==3` einsum). BlockFlow's
`ContinuousEmbedding` is a separate, untied, 2-layer MLP with a GELU
nonlinearity in between. Both are "a learned V-to-d projection" in the sense
the task brief means, but they are not architecturally identical — BlockFlow's
is more expressive (extra nonlinear layer) but has more parameters and no
weight-tying with the discrete path. This is additional, confirmed context,
not a contradiction of the task brief's claim: **the V-to-d bottleneck
hypothesis remains exactly that — a hypothesis, not a confirmed bug** in
either codebase, since the reference implementation (FLM) ships a comparably
"simple" (indeed simpler) projection and reports working results with it.
No change recommended to `ContinuousEmbedding` by this audit.

## Summary

All five P0 claims confirmed accurate at current HEAD, with exact file:line
citations above. No discrepancies found between the task brief's description
of the existing code and the code itself. No production code was modified to
produce this audit.
