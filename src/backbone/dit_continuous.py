"""Continuous-input DIT backbone for Adaptive BlockFlow's Gaussian-to-categorical VFM.

Reuses the transformer blocks, time embedder, final layer, and rotary embeddings
from ``src.backbone.dit`` unchanged. Adds a parallel continuous-state embedding
path so uncommitted (active) target positions can be fed as continuous vectors in
``R^V`` instead of integer token ids, while source/committed positions keep using
the ordinary token-embedding lookup.
"""

import logging
import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from src.backbone.dit import DIT

log = logging.getLogger(__name__)

CONTINUOUS_EMBEDDING_TYPES = ("mlp", "shared_linear", "shared_linear_normalized")


class ContinuousEmbedding(nn.Module):
    """Projects continuous vocabulary-space vectors (Gaussian/simplex) to model width.

    A 2-layer MLP (Linear -> GELU -> Linear), not a single linear layer: a
    single linear map can only compute weighted sums of the ~30k noisy input
    coordinates, but identifying "which coordinate is the outlier relative to
    its expected Gaussian noise band" is a comparison/ranking operation that
    isn't representable as one linear map. The intermediate nonlinearity lets
    this module do at least one round of that comparison before the lossy
    compression down to `dim`, rather than deferring all of it to the
    transformer body acting on an already-compressed, already-lossy vector.
    """

    def __init__(self, dim: int, vocab_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_dim, dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim, bias=False),
        )
        nn.init.kaiming_uniform_(self.net[0].weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.net[2].weight, a=math.sqrt(5))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ContinuousDIT(DIT):
    """DIT variant accepting a hybrid clean-token-id / continuous-state input.

    At each position, the embedded representation is either:
      - ``self.vocab_embed(input_ids)`` (standard integer lookup) if the position
        is clean (source or already-committed), or
      - ``self._embed_continuous(continuous_states, t)`` if the position is
        active (uncommitted, holding a Gaussian-to-categorical flow state) --
        `continuous_embedding_type="mlp"` (default), `"shared_linear"`, or
        `"shared_linear_normalized"`, see `_embed_continuous`.

    Time conditioning (``t``) is applied via the existing AdaLN-Zero mechanism
    inherited from ``DIT``/``DDiTBlock``, either globally (``t`` shape ``(B,)``,
    one flow time per example, broadcast to every position) or per-position
    (``t`` shape ``(B, L)``, e.g. independent per-block noise levels -- see
    ``AdaptiveBlockFlow._prepare_inputs``). This backbone is only ever used
    uncached (Stage 1, M1/M2); the spec's caching contract (Section 6.1) wants
    clean-context representations independent of flow time so they can be
    safely cached -- revisit when KV-caching (M3) is implemented.
    """

    def __init__(
        self,
        *args: Any,
        pretrained_embedding_model: Optional[str] = None,
        freeze_pretrained_embeddings: bool = True,
        continuous_embedding_type: str = "mlp",
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        if not self.adaLN:
            raise ValueError("ContinuousDIT requires adaln=true for time conditioning.")
        if continuous_embedding_type not in CONTINUOUS_EMBEDDING_TYPES:
            raise ValueError(
                f"continuous_embedding_type must be one of "
                f"{CONTINUOUS_EMBEDDING_TYPES}, got {continuous_embedding_type!r}"
            )
        self.continuous_embedding_type = continuous_embedding_type
        if continuous_embedding_type == "mlp":
            self.continuous_embed = ContinuousEmbedding(
                dim=self.vocab_embed.embedding.shape[1], vocab_dim=self.vocab_size
            )
        # else "shared_linear"/"shared_linear_normalized": no module/parameter
        # constructed here at all -- `_embed_continuous` below reuses
        # `self.vocab_embed.embedding` directly, so there is nothing to
        # register (one optimizer slot for this matrix regardless of mode).
        if pretrained_embedding_model is not None:
            self._init_pretrained_token_embeddings(
                pretrained_embedding_model, freeze=freeze_pretrained_embeddings
            )

    def _init_pretrained_token_embeddings(
        self, pretrained_model_name: str, freeze: bool = True
    ) -> None:
        """Initializes `vocab_embed` (clean-token lookup) and `output_layer`'s
        projection from a pretrained model's token embedding table (e.g.
        T5-small), instead of random init. Only the vocab-tied matrices are
        affected -- `continuous_embed` (the active-position continuous-input
        projection) and the transformer body have no pretrained equivalent and
        are left as-is.

        Requires `hidden_size` to exactly equal the pretrained model's
        embedding dimension (e.g. 512 for t5-small) -- there is no learned
        projection bridging a dimension mismatch here, by design (freezing a
        projected pretrained embedding would just be training a new random
        projection anyway).
        """
        from transformers import T5EncoderModel

        log.info(
            "Initializing vocab_embed/output_layer from pretrained '%s' token embeddings",
            pretrained_model_name,
        )
        pretrained = T5EncoderModel.from_pretrained(pretrained_model_name)
        embedding = pretrained.shared.weight.detach()
        hidden_dim = self.vocab_embed.embedding.shape[1]
        if embedding.shape[1] != hidden_dim:
            raise ValueError(
                f"hidden_size={hidden_dim} must equal the pretrained model's "
                f"embedding dim={embedding.shape[1]} (e.g. 512 for t5-small) "
                "to reuse its token embeddings directly."
            )
        if embedding.shape[0] < self.vocab_size:
            raise ValueError(
                f"Pretrained embedding table has {embedding.shape[0]} rows, "
                f"fewer than our vocab_size={self.vocab_size}."
            )
        embedding = embedding[: self.vocab_size].to(
            dtype=self.vocab_embed.embedding.dtype
        )
        # T5's raw embedding table has a *much* larger absolute scale than this
        # architecture's own conventions (observed row-norm mean ~520 for
        # t5-small, vs. ~0.58 for this backbone's default EmbeddingLayer init).
        # That scale is only well-behaved inside T5's own co-designed stack
        # (its own attention/LayerNorm scaling, no absolute position embeddings,
        # tied-weight model_dim**-0.5 output correction); copying it as-is into a
        # differently-scaled architecture (rotary attention, AdaLN, standard SDPA
        # scaling) produced loss in the thousands, and even applying T5's own
        # model_dim**-0.5 correction alone still left large logit spread (row
        # norms ~23). So: unit-normalize each row first (preserving the directions
        # / cosine similarities -- the actual transferred semantic information --
        # while discarding T5's absolute scale), then apply a target scale
        # appropriate for *this* architecture's conventions.
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        with torch.no_grad():
            # Input lookup: unit-norm rows is a reasonable embedding-layer scale
            # on its own (comparable order of magnitude to many trained embedding
            # tables), and the first LayerNorm in each transformer block
            # renormalizes activations regardless.
            self.vocab_embed.embedding.copy_(embedding)
            # Output projection: DDiTFinalLayer.linear is zero-initialized by
            # default (so initial predictions are exactly uniform); replacing it
            # with unit-norm rows scaled by hidden_dim**-0.5 keeps logits small
            # (empirically: std ~0.04 for hidden_dim=512) so initial predictions
            # stay close to uniform while still encoding the pretrained token
            # geometry, rather than reintroducing a large, unstable logit spread.
            self.output_layer.linear.weight.copy_(embedding * (hidden_dim**-0.5))
            self.output_layer.linear.bias.zero_()
        del pretrained
        if freeze:
            self.vocab_embed.embedding.requires_grad_(False)
            self.output_layer.linear.weight.requires_grad_(False)
            self.output_layer.linear.bias.requires_grad_(False)

    def _embed_continuous(
        self,
        continuous_states: torch.FloatTensor,
        t: Optional[torch.FloatTensor] = None,
    ) -> torch.Tensor:
        """Projects the active-position continuous vocab-space state to model
        width. `"mlp"` (default) delegates to the untied `ContinuousEmbedding`
        module, unchanged. `"shared_linear"` (FLM-style) reuses
        `self.vocab_embed.embedding` (the SAME `nn.Parameter` as the discrete
        lookup, not a copy) via a plain matmul -- no `.detach()`, no second
        `nn.Parameter`, so there is exactly one optimizer slot for this
        matrix regardless of mode. No manual dtype/autocast handling is
        needed for this mode: `@`/`torch.matmul` is one of autocast's own
        registered lower-precision-cast ops (the same category
        `nn.Linear`/`F.linear` falls into), so this behaves identically to
        every other linear op in this backbone under `amp_bf16` -- both
        operands cast automatically inside an autocast context, and run in
        plain fp32 outside one.

        `"shared_linear_normalized"` (P5 scale-diagnostic ablation, default
        OFF) divides that same projection by
        `sqrt(t**2 + (1-t)**2 * vocab_size)` -- `t` here MUST be the physical
        flow time actually used to build `continuous_states`
        (`AdaptiveBlockFlow`'s `_time_reparam.tau_to_t(...)`-mapped value,
        the same one used to construct `z_t = (1-t)*epsilon + t*one_hot(y)`),
        never a reparameterized pre-image or an Euler step index -- passing
        the wrong time value silently decouples the normalization from the
        actual noise level it is meant to compensate for. At `t=1` the
        denominator is 1 (reduces to plain `shared_linear`); at `t=0` it is
        `sqrt(vocab_size)`. The denominator is always `>= 1` for `t` in
        `[0, 1]` (minimized at `t=0` or `t=1` boundary trade-off, never
        smaller than `min(1, sqrt(vocab_size))`), so this never divides by
        zero. Computed in fp32 regardless of ambient dtype/autocast (cast
        back to `raw`'s dtype at the end) -- plain elementwise division is
        not one of autocast's registered ops, so leaving `t` in whatever
        dtype it arrived in would risk silent dtype-promotion surprises;
        doing the division explicitly in fp32 avoids that rather than
        relying on it."""
        if self.continuous_embedding_type == "mlp":
            return self.continuous_embed(continuous_states)
        raw = continuous_states @ self.vocab_embed.embedding
        if self.continuous_embedding_type == "shared_linear":
            return raw
        # "shared_linear_normalized"
        if t is None:
            raise ValueError(
                "continuous_embedding_type='shared_linear_normalized' "
                "requires `t` (the physical flow time used to build "
                "`continuous_states`) to be passed to `_embed_continuous`."
            )
        t_fp32 = t.to(torch.float32)
        denom = torch.sqrt(t_fp32**2 + (1.0 - t_fp32) ** 2 * self.vocab_size)
        denom = denom[:, None, None] if denom.dim() == 1 else denom[:, :, None]
        return (raw.to(torch.float32) / denom).to(raw.dtype)

    def run_mixed_hidden(
        self,
        inputs_embeds: torch.FloatTensor,
        position_ids: torch.LongTensor,
        network_time: torch.FloatTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """SetFlow (BlockFlow P9 Sec 4.3) entry point: runs the transformer
        body on PRECOMPUTED embeddings (the dual-copy clean+noisy concat, or
        the clean-context+candidate concat at generation time) instead of
        looking up/projecting token ids internally the way `forward` does.

        `network_time` is one time value PER POSITION, not per example
        (clean positions get u=1, each noisy/candidate position gets its own
        independently-sampled FLM progress u_j) -- `DDiTBlock`/
        `DDiTFinalLayer` already support this via their `c.dim() == 3`
        per-position-conditioning branch, so no change to those classes is
        needed. `attention_mask` must already be the final additive float
        mask (see `Denoiser._preprocess_attention_mask`), not a raw boolean
        keep matrix -- this mirrors `forward`'s own contract (it also expects
        a pre-processed `attention_mask`), so the bool->float conversion
        happens once at the denoiser level, not per call here.
        """
        if not self.adaLN:
            raise ValueError("run_mixed_hidden requires adaln=true for time conditioning.")
        batch_size, seq_len = network_time.shape
        t_cond = F.silu(self.sigma_map(network_time.reshape(-1))).reshape(
            batch_size, seq_len, -1
        )
        rotary_cos_sin = self.rotary_emb(position_ids)
        x = inputs_embeds
        for i in range(len(self.blocks)):
            x = self.blocks[i](
                x,
                rotary_cos_sin,
                c=t_cond,
                causal=False,
                mask=attention_mask,
                use_cache=False,
            )
        return x, t_cond

    def forward(
        self,
        input_ids: torch.LongTensor,
        continuous_states: torch.FloatTensor,
        active_mask: torch.BoolTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
        t: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        del kwargs  # No KV-cache / legacy-signature kwargs are supported here.

        if t is None:
            raise ValueError("ContinuousDIT.forward requires `t` (flow time).")
        clean_embed = self.vocab_embed(input_ids)
        active_embed = self._embed_continuous(continuous_states, t)
        x = torch.where(active_mask[..., None], active_embed, clean_embed)

        if t.dim() == 2:
            # Per-position flow time (e.g. independent per-block noise levels):
            # (B, L) -> flatten through the scalar-time embedder -> (B, L, cond_dim).
            batch_size, seq_len = t.shape
            t_cond = F.silu(self.sigma_map(t.reshape(-1))).reshape(
                batch_size, seq_len, -1
            )
        else:
            t_cond = F.silu(self.sigma_map(t))

        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[-1], device=input_ids.device)[
                None, :
            ].expand(input_ids.shape[0], -1)
        rotary_cos_sin = self.rotary_emb(position_ids)

        for i in range(len(self.blocks)):
            x = self.blocks[i](
                x,
                rotary_cos_sin,
                c=t_cond,
                causal=False,
                mask=attention_mask,
                use_cache=False,
            )
        logits = self.output_layer(x, t_cond)
        hidden_states = (x,) if output_hidden_states else None
        return CausalLMOutputWithPast(
            logits=logits, past_key_values=None, hidden_states=hidden_states
        )
