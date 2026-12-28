"""P14 Stage 2: `BudgetMaskPolicy` -- one lightweight binary-mask controller,
conditioned on the remaining-budget scalar `b`, trained across budgets via
budget-conditioned GRPO (spec section 3).

P14c addendum: `partial_forced_bernoulli_sample`/`_logprob` implement the
"exact feasible adaptive mask" distribution (P14c spec section 3) used by
the `local_adaptive` rollout mode. Given per-eligible-position logits and a
mandatory-prefix size `r` (from `src.rl.adaptive_window.mandatory_prefix`,
0 <= r < n, n = number of eligible positions):

  - `r == 0`: no position is forced; delegate to the existing
    `nonempty_bernoulli_sample`/`_logprob` over the FULL logit vector --
    identical distribution and identical normalizer to the non-adaptive
    policy's mask distribution.
  - `0 < r < n`: the first `r` positions (by ascending absolute position,
    matching `mandatory_prefix`'s own ordering) are forced committed with
    probability 1 and contribute NOTHING to the log-probability (they are
    not modeled as random choices at all, not merely clamped-and-still-
    normalized Bernoulli draws); the remaining `n - r` ("optional") logits
    are independent, UNCONDITIONED `Bernoulli(sigmoid(z_i))` draws -- no
    second nonempty-renormalization on this suffix, since the mandatory
    prefix alone already guarantees the overall mask is nonempty regardless
    of how the suffix is sampled (every optional bit may be sampled False).

`r >= n` and `n <= 1` (the fully deterministic case: the entire eligible
window must be committed, or there is only one eligible position to begin
with) is NOT handled by these two functions -- callers must detect it
themselves (trivial: `mask = ones(n)`, `logprob = 0.0`, excluded from the
GRPO surrogate) before ever constructing logits for it, exactly mirroring
how `run_budget_episode`'s `is_forced` rounds bypass `action_fn` entirely.


Architecture: MLP-with-global-pooling (the "first smoke" variant the spec
explicitly sanctions as a complete option, not merely a placeholder --
"Recommended small policy: a shallow transformer ... or MLP with global
pooling for first smoke"). Per-position features (frozen generator token
embedding + 12 scalar features, see `setflow_rollout.NUM_SCALAR_FEATURES`)
are projected through a shared position-wise MLP; a mean-pooled summary
across the currently-active candidate set is concatenated back onto every
position before the final per-position logit head, giving every position
some context about the rest of the active set without an autoregressive
position decoder or any attention over the full canvas. `num_layers`/
`num_heads` are accepted in the constructor for forward Hydra-config
compatibility with a future shallow-transformer variant, but are unused by
this MLP architecture (documented, not a silent no-op mask).

Exact nonempty-Bernoulli mask distribution (spec section 3.1): factorized
Bernoulli(sigmoid(z_i)) per active position, conditioned on at least one
success. `sample_action` and `log_prob` share the identical distribution
implementation (`nonempty_bernoulli_sample` / `nonempty_bernoulli_logprob`
both route through `_logsigmoid_pair` + the same exclusive-cumsum `w`
vector), so there is no separate/divergent scoring path that could drift out
of sync with the sampler.
"""
import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _logsigmoid_pair(logits: torch.Tensor) -> tuple:
    """Returns `(log p, log(1-p))` via `F.logsigmoid`, numerically stable for
    extreme logits (no overflow/NaN at +/-30 or -80: `logsigmoid` internally
    uses `-softplus(-x)`, not `log(sigmoid(x))`)."""
    return F.logsigmoid(logits), F.logsigmoid(-logits)


def _exclusive_cumsum(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.zeros(1, dtype=x.dtype, device=x.device), torch.cumsum(x, dim=0)[:-1]])


def nonempty_bernoulli_logprob(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Spec Eq. (3.1): exact joint log-probability of a GIVEN nonempty mask
    under the factorized-then-conditioned-on-nonempty Bernoulli distribution.
    Works for ANY nonempty mask (not just ones produced by
    `nonempty_bernoulli_sample`) -- the renormalization `- log Z` is a
    constant w.r.t. the mask, so this is the correct score for GRPO replay
    under updated policy parameters, not just for the original sample.

    `log Z = logsumexp(w)` where `w_j = a_j + sum_{i<j} c_i` -- identically
    equal to `log(1 - prod_i(1 - p_i))` (the probability of at least one
    success), but computed via logsumexp for numerical stability when that
    probability is extremely close to 0 (catastrophic cancellation in
    `log1p(-exp(log_total_fail))` when `log_total_fail` is close to 0).
    """
    mask = mask.to(dtype=torch.bool)
    if not bool(mask.any()):
        raise ValueError(
            "nonempty_bernoulli_logprob called with an all-zero mask: the "
            "empty mask has no probability mass under this distribution by "
            "construction (conditioned on at least one success)."
        )
    a, c = _logsigmoid_pair(logits)
    raw = torch.where(mask, a, c).sum()
    excl = _exclusive_cumsum(c)
    w = a + excl
    log_z = torch.logsumexp(w, dim=0)
    return raw - log_z


def nonempty_bernoulli_sample(
    logits: torch.Tensor, generator: Optional[torch.Generator] = None
) -> tuple:
    """Spec section 3.1's efficient exact sampler (no rejection loop, correct
    even when every `p_i` is tiny): samples the first-success index `J` from
    `Categorical(logits=w)`, forces `mask[J] = True` and `mask[i<J] = False`,
    then draws remaining positions `i > J` as independent
    `Bernoulli(sigmoid(z_i))`. Returns `(mask, joint_logprob)` where
    `joint_logprob` is computed via `nonempty_bernoulli_logprob` on the
    resulting mask (not the categorical-J logprob alone) -- the two
    necessarily agree because `softmax(w) == exp(w - logsumexp(w))` is
    exactly the first-success distribution this sampler draws `J` from.
    """
    n = logits.shape[0]
    a, c = _logsigmoid_pair(logits)
    excl = _exclusive_cumsum(c)
    w = a + excl
    probs = torch.softmax(w, dim=0)
    if generator is not None:
        j = torch.multinomial(probs, 1, generator=generator).item()
    else:
        j = torch.multinomial(probs, 1).item()

    mask = torch.zeros(n, dtype=torch.bool, device=logits.device)
    mask[j] = True
    if j + 1 < n:
        tail_logits = logits[j + 1 :]
        p_tail = torch.sigmoid(tail_logits)
        if generator is not None:
            tail_draw = torch.bernoulli(p_tail, generator=generator)
        else:
            tail_draw = torch.bernoulli(p_tail)
        mask[j + 1 :] = tail_draw.to(dtype=torch.bool)

    logprob = nonempty_bernoulli_logprob(logits, mask)
    return mask, logprob


def partial_forced_bernoulli_logprob(logits: torch.Tensor, r: int, mask: torch.Tensor) -> torch.Tensor:
    """Exact joint log-probability of a GIVEN mask under the mandatory-
    prefix-forced distribution (P14c spec section 3; see module docstring).
    `r` must satisfy `0 <= r < n` (the caller handles `r >= n`/`n <= 1`
    separately as a deterministic, zero-logprob action). Raises `ValueError`
    if `mask[:r]` is not entirely `True` -- a mask that omits any mandatory
    position has zero probability under this distribution and is not a
    valid mask to score (spec: "Reject invalid masks")."""
    n = logits.shape[0]
    if not (0 <= r < n):
        raise ValueError(f"partial_forced_bernoulli_logprob requires 0 <= r < n, got r={r}, n={n}")
    mask = mask.to(dtype=torch.bool)
    if r > 0 and not bool(mask[:r].all()):
        raise ValueError(
            f"mask violates the mandatory prefix: positions [0:{r}] must all "
            f"be committed (True), got {mask[:r].tolist()}"
        )
    if r == 0:
        return nonempty_bernoulli_logprob(logits, mask)
    suffix_logits = logits[r:]
    suffix_mask = mask[r:]
    a, c = _logsigmoid_pair(suffix_logits)
    return torch.where(suffix_mask, a, c).sum()


def partial_forced_bernoulli_sample(
    logits: torch.Tensor, r: int, generator: Optional[torch.Generator] = None
) -> tuple:
    """Samples a mask under the mandatory-prefix-forced distribution:
    positions `[0:r)` are forced `True` (not sampled), positions `[r:n)`
    ("optional") are drawn as independent `Bernoulli(sigmoid(z_i))` -- the
    optional suffix may come out entirely `False`, and that is a valid,
    nonzero-probability outcome (the mandatory prefix alone already
    guarantees a nonempty overall mask). `r` must satisfy `0 <= r < n`; see
    `partial_forced_bernoulli_logprob` and the module docstring for the
    `r >= n`/`n <= 1` deterministic case, which this function does not
    handle."""
    n = logits.shape[0]
    if not (0 <= r < n):
        raise ValueError(f"partial_forced_bernoulli_sample requires 0 <= r < n, got r={r}, n={n}")
    if r == 0:
        return nonempty_bernoulli_sample(logits, generator=generator)

    prefix = torch.ones(r, dtype=torch.bool, device=logits.device)
    suffix_logits = logits[r:]
    p_tail = torch.sigmoid(suffix_logits)
    if generator is not None:
        tail_draw = torch.bernoulli(p_tail, generator=generator)
    else:
        tail_draw = torch.bernoulli(p_tail)
    mask = torch.cat([prefix, tail_draw.to(dtype=torch.bool)])
    logprob = partial_forced_bernoulli_logprob(logits, r, mask)
    return mask, logprob


def clip_target_count(A: int, b: int, r: int, n: int, boundary_eps: float = 1e-3) -> float:
    """P14i: the expected-commit-count target for `calibrate_intercept`,
    clipped into `[max(1,r), n]` per spec, then pulled a small `boundary_eps`
    inside both ends. Both boundaries are reached only in the limit
    `c -> -inf`/`c -> +inf` under `_expected_count` (see there) -- an EXACT
    boundary target has no finite solution, so solving for a point
    `boundary_eps` inside is a documented, deliberate approximation, not an
    oversight. `boundary_eps=1e-3` keeps the resulting `c` comfortably inside
    the bisection bracket `[-60, 60]` (worst case, `alpha=0.5`/`n=16`, needs
    `c ~= 17.2`) and far from float64 sigmoid saturation (`|z| ~= 745`)."""
    lo, hi = float(max(1, r)), float(n)
    target = min(max(float(A) / max(b, 1), lo), hi)
    return min(max(target, lo + boundary_eps), hi - boundary_eps)


def _stable_sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _stable_log1m_sigmoid(z: float) -> float:
    """`log(1 - sigmoid(z))`, stable for large |z| (mirrors this module's
    `_logsigmoid_pair`, in pure Python since calibration operates on a plain
    list of floats, not tensors)."""
    if z >= 0:
        return -z - math.log1p(math.exp(-z))
    return -math.log1p(math.exp(z))


def _expected_count(bias_init_vals: List[float], r: int, c: float) -> float:
    """Exact expected number of committed positions under logits
    `z_i = c + bias_init_vals[i]`, for the SAME two distributions
    `partial_forced_bernoulli_sample` actually implements:

    - `r == 0`: `sum(p_i) / (1 - prod(1-p_i))` -- the nonempty-conditioned
      expectation (`nonempty_bernoulli_sample`'s exact law). The denominator
      is computed as `-expm1(sum(log(1-p_i)))`, matching the spec's
      "compute the denominator via log1p and expm1" and this module's own
      `logsumexp`-over-`log1p` convention in `nonempty_bernoulli_logprob`.
    - `r > 0`: `r + sum(p_i for i in the optional suffix)` -- no
      normalization, matching `partial_forced_bernoulli_sample`'s actual
      (unconditioned-suffix) law exactly."""
    n = len(bias_init_vals)
    if r >= n:
        return float(n)  # defensive only; callers must not reach calibration for r>=n (see calibrate_intercept)
    if r == 0:
        ps = [_stable_sigmoid(c + bv) for bv in bias_init_vals]
        log1m = [_stable_log1m_sigmoid(c + bv) for bv in bias_init_vals]
        denom = -math.expm1(sum(log1m))
        return sum(ps) / denom
    ps_opt = [_stable_sigmoid(c + bv) for bv in bias_init_vals[r:]]
    return r + sum(ps_opt)


def calibrate_intercept(
    bias_init_vals: List[float], r: int, target: float,
    bracket: tuple = (-60.0, 60.0), tol: float = 1e-9, max_iter: int = 100,
) -> float:
    """P14i: solves for the scalar intercept `c` (added identically to every
    position's FROZEN `bias_init` offset, never to the learned
    `position_bias`/neural residual) such that `_expected_count(bias_init_vals,
    r, c) == target`, by bisection. `_expected_count` is strictly increasing
    in `c` for fixed, possibly-unequal per-position `bias_init_vals` (each
    `p_i(c)=sigmoid(c+bias_init_vals[i])` is strictly increasing, and both the
    `r==0` and `r>0` expectations are monotonic transforms/sums of the `p_i`),
    so bisection is well-posed -- `scripts/eval/p14i_calibration_verify.py`
    additionally checks this numerically (a dense monotonicity sweep) rather
    than relying on this docstring's claim alone. No closed form is used even
    for the degenerate `bias_init_vals==0` case (`alpha=0`): a single,
    uniformly-tested code path is safer than a parallel closed-form branch
    that could silently diverge from this one exactly at the boundary most
    relevant to the `alpha=0` arm."""
    n = len(bias_init_vals)
    if r >= n:
        raise ValueError(
            f"calibrate_intercept requires r < n (r>=n is the deterministic "
            f"bypass case and must never reach calibration), got r={r}, n={n}"
        )
    lo_c, hi_c = bracket
    f_lo, f_hi = _expected_count(bias_init_vals, r, lo_c), _expected_count(bias_init_vals, r, hi_c)
    if not (f_lo <= target <= f_hi):
        raise ValueError(
            f"target={target} outside achievable range [{f_lo},{f_hi}] for bracket={bracket} "
            f"-- widen the bracket or check the target computation"
        )
    mid = 0.5 * (lo_c + hi_c)
    for _ in range(max_iter):
        mid = 0.5 * (lo_c + hi_c)
        f_mid = _expected_count(bias_init_vals, r, mid)
        if abs(f_mid - target) < tol:
            return mid
        if f_mid < target:
            lo_c = mid
        else:
            hi_c = mid
    return mid


class ResidualMLPBlock(nn.Module):
    """P14c: one pre-normalized residual MLP block (spec section 4):
    `x + fc2(GELU(fc1(LayerNorm(x))))` -- two biased `dim -> dim` linears,
    affine LayerNorm, no dropout."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


def build_rope_cos_sin(positions: torch.Tensor, head_dim: int) -> tuple:
    """P14g: standard rotary position embedding cos/sin tables, keyed by
    TRUE absolute integer positions (not `0..n-1` sequence indices) -- the
    eligible window `E` can have gaps (earlier out-of-order commits leave
    holes in the unresolved set `U`, see `src.rl.adaptive_window`), so two
    candidates separated by a large canvas gap must get a correspondingly
    large relative-rotation difference, not be treated as adjacent just
    because they are adjacent entries in `E`.

    `positions`: `(n,)` long tensor, any nonnegative integers, not
    necessarily sorted or contiguous. Returns `(cos, sin)`, each `(n,
    head_dim)`, in the standard "duplicated-half" layout consumed by
    `apply_rope`'s rotate-half formulation."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")
    half = head_dim // 2
    device = positions.device
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = positions.to(dtype=torch.float32).unsqueeze(-1)  # (n, 1)
    freqs = pos * inv_freq.unsqueeze(0)  # (n, half)
    emb = torch.cat([freqs, freqs], dim=-1)  # (n, head_dim)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`x`: `(n, num_heads, head_dim)`. `cos`/`sin`: `(n, head_dim)`,
    broadcast over the head dimension (RoPE is identical across heads,
    only the per-position angle varies)."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return x * cos + _rotate_half(x) * sin


class TransformerEncoderBlockPreLN(nn.Module):
    """P14g: one pre-LN bidirectional self-attention block with RoPE on
    Q/K, operating on a SINGLE round's eligible-candidate set (batch size
    1 in the sense that there is exactly one "sequence" -- the `n` active
    candidates -- per call; see module-level design note in
    `BudgetMaskPolicy.compute_adaptive_logits` for why this stays unbatched
    across rounds/episodes rather than padding multiple rounds together).

    `key_padding_mask` (optional `(n,)` bool, `True` = attendable): exists
    so this block is CORRECT if ever reused with padded multi-round
    batching in the future, even though no current call site passes
    anything but `None` (every call's `n` already equals the real eligible
    count for that one round -- no padding exists to mask in the current
    per-round-unbatched usage). Masked-out keys receive `-inf` attention
    score for every query, so they contribute zero weight after softmax
    without ever letting one round's padding influence a real position's
    output, and (by the same mechanism, when this is ever used across
    distinct rounds/episodes in one padded batch) without leaking
    information between episodes or rounds."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # each (n, heads, head_dim)
        q = apply_rope(q, cos, sin).transpose(0, 1)  # (heads, n, head_dim)
        k = apply_rope(k, cos, sin).transpose(0, 1)
        v = v.transpose(0, 1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (heads, n, n)
        if key_padding_mask is not None:
            valid = key_padding_mask.to(dtype=torch.bool, device=x.device)
            scores = scores.masked_fill(~valid.view(1, 1, n), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(0, 1).reshape(n, dim)  # (n, dim)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


ARCHITECTURES = ("mlp", "transformer")


class BudgetMaskPolicy(nn.Module):
    def __init__(
        self,
        token_embed_dim: int,
        num_scalar_features: int = 12,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.0,
        use_budget_prior: bool = True,
        residual_blocks: int = 0,
        architecture: str = "mlp",
        transformer_blocks: int = 2,
        transformer_heads: int = 4,
        transformer_ffn_dim: int = 512,
        position_bias_enabled: bool = False,
        position_bias_init_alpha: float = 0.0,
        position_bias_len: int = 16,
    ) -> None:
        super().__init__()
        del num_layers, num_heads  # reserved for a future shallow-transformer variant; unused by this MLP
        if architecture not in ARCHITECTURES:
            raise ValueError(f"architecture={architecture!r} must be one of {ARCHITECTURES}")
        if position_bias_enabled and use_budget_prior:
            raise ValueError(
                "position_bias_enabled=True supersedes the old budget-prior intercept "
                "entirely -- pass use_budget_prior=False explicitly so it's unambiguous "
                "which intercept mechanism governs the logits."
            )
        self.architecture = architecture
        self.use_budget_prior = use_budget_prior
        self.position_bias_enabled = position_bias_enabled
        self.position_bias_len = position_bias_len
        if position_bias_enabled:
            # P14i: a learnable, per-OFFSET (not per-architecture, not
            # per-position-in-canvas) bias added to every round's logits,
            # calibrated at generation time (see `compute_adaptive_logits`)
            # so the EXPECTED commit count matches the old budget-prior's
            # target exactly at init -- these two tensors live directly on
            # `BudgetMaskPolicy`, not under `head`/`head_t`, because they are
            # architecture-independent and non-neural, the same property
            # that already makes the MLP/Transformer architectures produce
            # byte-identical logits at the old zero-init baseline.
            d = torch.arange(position_bias_len, dtype=torch.float32)
            bias_init = -position_bias_init_alpha * d
            self.position_bias = nn.Parameter(bias_init.clone())  # trainable
            self.register_buffer("bias_init", bias_init.clone())  # frozen, calibration-only
        if architecture == "mlp":
            self.input_proj = nn.Linear(token_embed_dim + num_scalar_features, hidden_dim)
            self.pool_proj = nn.Linear(hidden_dim, hidden_dim)
            self.combine = nn.Linear(hidden_dim * 2, hidden_dim)
            # P14c: two independent pre-normalized residual MLP blocks inserted
            # after `combine`, before the scalar head (spec section 4). Empty
            # by default (`residual_blocks=0`), so every existing P14/P14a
            # checkpoint, config, and call site is completely unaffected.
            self.blocks = nn.ModuleList([ResidualMLPBlock(hidden_dim) for _ in range(residual_blocks)])
            self.head = nn.Linear(hidden_dim, 1)
        else:
            # P14g: scalars-only input (no token embeddings concatenated at
            # all, unlike the MLP's zero-but-present embedding slot -- see
            # `compute_adaptive_logits`'s docstring for why). Bidirectional
            # self-attention with RoPE over the eligible-candidate set,
            # `transformer_blocks` pre-LN blocks, final LayerNorm, then a
            # zero-initialized per-position head -- mirrors the MLP's
            # zero-init exactly so both architectures' initial logits
            # (prior + 0 residual) agree on identical states.
            self.input_proj_t = nn.Linear(num_scalar_features, hidden_dim)
            self.blocks_t = nn.ModuleList(
                [TransformerEncoderBlockPreLN(hidden_dim, transformer_heads, transformer_ffn_dim)
                 for _ in range(transformer_blocks)]
            )
            self.final_norm_t = nn.LayerNorm(hidden_dim)
            self.head_t = nn.Linear(hidden_dim, 1)
            self._transformer_head_dim = hidden_dim // transformer_heads
        self.dropout = nn.Dropout(dropout)
        # Residual logit starts at (near) zero so the initial policy matches
        # the budget-aware prior exactly (spec: "initialize residual near
        # zero") -- true for BOTH architectures.
        head = self.head if architecture == "mlp" else self.head_t
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)

    def _budget_prior_logit(self, b: int, A: Optional[int] = None, n: Optional[int] = None) -> float:
        """Default (P14/P14a): `p = clamp(1/b, 0.01, 0.99)`. P14c
        (`A`/`n` both given): `p0 = clamp(A/(b*n), 0.01, 0.99)` -- the share
        of the GLOBAL remaining canvas each of the `n` eligible-window
        positions would carry if progress were split evenly over the `b`
        rounds left, so a zero residual does not default to committing half
        the window regardless of how much of the canvas is actually left
        (spec section 4). This is a soft initialization only -- learned
        conditioning changes the actual realized action size."""
        if A is not None and n is not None:
            p = min(max(float(A) / (max(b, 1) * max(n, 1)), 0.01), 0.99)
        else:
            p = min(max(1.0 / float(b), 0.01), 0.99)
        return math.log(p / (1.0 - p))

    def _shared_body(self, token_embeds: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        x = torch.cat([token_embeds, scalars], dim=-1)  # (A, E+F)
        h = F.relu(self.input_proj(x))
        h = self.dropout(h)
        pooled = h.mean(dim=0, keepdim=True)  # (1, hidden) -- global pooling over the active set
        pooled = F.relu(self.pool_proj(pooled)).expand(h.shape[0], -1)
        combined = F.relu(self.combine(torch.cat([h, pooled], dim=-1)))
        for block in self.blocks:
            combined = block(combined)
        return combined

    def _transformer_body(self, scalars: torch.Tensor, eligible_positions: List[int]) -> torch.Tensor:
        """P14g: scalars-only input (no token embeddings -- `token_embeds`
        is accepted by every public method for API parity with the MLP
        architecture and because `embedding_enabled=False` already means
        it's all-zero for both P14g arms, but it is never even concatenated
        here, per spec: "Project only scalar features into the
        Transformer... No token identities, vocabulary logits or generator
        hidden states as controller inputs."). `eligible_positions`: the
        TRUE absolute canvas positions of this round's `n` eligible
        candidates (may have gaps -- see `build_rope_cos_sin`), required
        (not optional) for this architecture."""
        if eligible_positions is None:
            raise ValueError(
                "architecture='transformer' requires eligible_positions (the "
                "true absolute canvas positions of this round's candidates) "
                "for RoPE -- got None."
            )
        n = scalars.shape[0]
        if len(eligible_positions) != n:
            raise ValueError(
                f"eligible_positions has length {len(eligible_positions)}, "
                f"expected {n} (one per row of scalars)"
            )
        pos_t = torch.as_tensor(eligible_positions, dtype=torch.long, device=scalars.device)
        cos, sin = build_rope_cos_sin(pos_t, self._transformer_head_dim)
        h = self.input_proj_t(scalars)
        h = self.dropout(h)
        for block in self.blocks_t:
            h = block(h, cos, sin)
        return self.final_norm_t(h)

    def compute_logits(
        self, token_embeds: torch.Tensor, scalars: torch.Tensor, b: int, H: int
    ) -> torch.Tensor:
        del H  # already present as a scalar feature column; no separate use in this architecture
        if self.architecture != "mlp":
            raise NotImplementedError(
                f"compute_logits (the non-adaptive P14/P14a path) is only "
                f"implemented for architecture='mlp'; got {self.architecture!r}. "
                f"P14c/P14f/P14g all use compute_adaptive_logits instead."
            )
        combined = self._shared_body(token_embeds, scalars)
        residual = self.head(combined).squeeze(-1)  # (A,)
        if self.use_budget_prior:
            return self._budget_prior_logit(b) + residual
        return residual

    def compute_adaptive_logits(
        self, token_embeds: torch.Tensor, scalars: torch.Tensor, b: int, H: int, A: int, n: int,
        eligible_positions: Optional[List[int]] = None,
        r: Optional[int] = None,
    ) -> torch.Tensor:
        """P14c: identical shared body to `compute_logits`, but the
        budget-aware prior additionally uses `A` (global unresolved count)
        and `n` (eligible-window size) -- see `_budget_prior_logit`.

        P14g: `eligible_positions` (default `None`, ignored by the MLP
        architecture -- every pre-P14g call site is unaffected) is REQUIRED
        when `architecture='transformer'` -- see `_transformer_body`.

        P14i: when `self.position_bias_enabled`, the scalar budget-prior
        intercept is replaced entirely by a per-offset calibrated intercept
        `c + position_bias[d_i]` (see `__init__`/`calibrate_intercept`),
        requiring both `eligible_positions` and `r` (default `None`, ignored
        by every pre-P14i call/checkpoint -- `position_bias_enabled` defaults
        `False`)."""
        del H
        if self.architecture == "mlp":
            combined = self._shared_body(token_embeds, scalars)
            residual = self.head(combined).squeeze(-1)  # (n,)
        else:
            combined = self._transformer_body(scalars, eligible_positions)
            residual = self.head_t(combined).squeeze(-1)  # (n,)
        if self.position_bias_enabled:
            if eligible_positions is None or r is None:
                raise ValueError("position_bias_enabled requires both eligible_positions and r")
            f = eligible_positions[0]  # == min(U) always, by mandatory_prefix's own invariant
            d_idx = [p - f for p in eligible_positions]
            if max(d_idx) >= self.position_bias_len:
                raise ValueError(
                    f"offset {max(d_idx)} >= position_bias_len={self.position_bias_len} "
                    f"-- eligible_positions={eligible_positions}"
                )
            d_t = torch.tensor(d_idx, dtype=torch.long, device=residual.device)
            pb = self.position_bias[d_t]  # TRAINABLE -- contributes to the actually-served logits
            bias_init_vals = self.bias_init[d_t].tolist()  # FROZEN -- calibration input only, never learned weights
            target = clip_target_count(A, b, r, n)
            c = calibrate_intercept(bias_init_vals, r, target)
            return c + pb + residual
        if self.use_budget_prior:
            return self._budget_prior_logit(b, A=A, n=n) + residual
        return residual

    def sample_action(
        self,
        scalars: torch.Tensor,
        token_embeds: torch.Tensor,
        b: int,
        H: int,
        generator: Optional[torch.Generator] = None,
    ) -> tuple:
        logits = self.compute_logits(token_embeds, scalars, b, H)
        return nonempty_bernoulli_sample(logits, generator=generator)

    def log_prob(
        self,
        scalars: torch.Tensor,
        token_embeds: torch.Tensor,
        mask: torch.Tensor,
        b: int,
        H: int,
    ) -> torch.Tensor:
        logits = self.compute_logits(token_embeds, scalars, b, H)
        return nonempty_bernoulli_logprob(logits, mask)

    def sample_adaptive_action(
        self,
        scalars: torch.Tensor,
        token_embeds: torch.Tensor,
        b: int,
        H: int,
        A: int,
        r: int,
        n: int,
        generator: Optional[torch.Generator] = None,
        eligible_positions: Optional[List[int]] = None,
    ) -> tuple:
        """P14c dispatch (spec section 3): `r >= n` or `n <= 1` is the fully
        deterministic case (commit the entire eligible window; logprob
        0.0, no network forward pass needed since nothing is learned from a
        decision that was never actually made). Otherwise samples under
        `partial_forced_bernoulli_sample`, which itself further delegates
        to the plain nonempty-Bernoulli distribution when `r == 0`.

        `eligible_positions` (P14g, default `None`): forwarded to
        `compute_adaptive_logits`; ignored by the MLP architecture, required
        by the transformer architecture."""
        if n <= 1 or r >= n:
            return torch.ones(n, dtype=torch.bool), torch.tensor(0.0)
        logits = self.compute_adaptive_logits(token_embeds, scalars, b, H, A, n, eligible_positions=eligible_positions, r=r)
        return partial_forced_bernoulli_sample(logits, r, generator=generator)

    def adaptive_log_prob(
        self,
        scalars: torch.Tensor,
        token_embeds: torch.Tensor,
        mask: torch.Tensor,
        b: int,
        H: int,
        A: int,
        r: int,
        n: int,
        eligible_positions: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if n <= 1 or r >= n:
            return torch.tensor(0.0)
        logits = self.compute_adaptive_logits(token_embeds, scalars, b, H, A, n, eligible_positions=eligible_positions, r=r)
        return partial_forced_bernoulli_logprob(logits, r, mask)
