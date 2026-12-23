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
from typing import Optional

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
    ) -> None:
        super().__init__()
        del num_layers, num_heads  # reserved for a future shallow-transformer variant; unused by this MLP
        self.use_budget_prior = use_budget_prior
        self.input_proj = nn.Linear(token_embed_dim + num_scalar_features, hidden_dim)
        self.pool_proj = nn.Linear(hidden_dim, hidden_dim)
        self.combine = nn.Linear(hidden_dim * 2, hidden_dim)
        # P14c: two independent pre-normalized residual MLP blocks inserted
        # after `combine`, before the scalar head (spec section 4). Empty
        # by default (`residual_blocks=0`), so every existing P14/P14a
        # checkpoint, config, and call site is completely unaffected.
        self.blocks = nn.ModuleList([ResidualMLPBlock(hidden_dim) for _ in range(residual_blocks)])
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        # Residual logit starts at (near) zero so the initial policy matches
        # the budget-aware prior exactly (spec: "initialize residual near
        # zero").
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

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

    def compute_logits(
        self, token_embeds: torch.Tensor, scalars: torch.Tensor, b: int, H: int
    ) -> torch.Tensor:
        del H  # already present as a scalar feature column; no separate use in this architecture
        combined = self._shared_body(token_embeds, scalars)
        residual = self.head(combined).squeeze(-1)  # (A,)
        if self.use_budget_prior:
            return self._budget_prior_logit(b) + residual
        return residual

    def compute_adaptive_logits(
        self, token_embeds: torch.Tensor, scalars: torch.Tensor, b: int, H: int, A: int, n: int
    ) -> torch.Tensor:
        """P14c: identical shared body to `compute_logits`, but the
        budget-aware prior additionally uses `A` (global unresolved count)
        and `n` (eligible-window size) -- see `_budget_prior_logit`."""
        del H
        combined = self._shared_body(token_embeds, scalars)
        residual = self.head(combined).squeeze(-1)  # (n,)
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
    ) -> tuple:
        """P14c dispatch (spec section 3): `r >= n` or `n <= 1` is the fully
        deterministic case (commit the entire eligible window; logprob
        0.0, no network forward pass needed since nothing is learned from a
        decision that was never actually made). Otherwise samples under
        `partial_forced_bernoulli_sample`, which itself further delegates
        to the plain nonempty-Bernoulli distribution when `r == 0`."""
        if n <= 1 or r >= n:
            return torch.ones(n, dtype=torch.bool), torch.tensor(0.0)
        logits = self.compute_adaptive_logits(token_embeds, scalars, b, H, A, n)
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
    ) -> torch.Tensor:
        if n <= 1 or r >= n:
            return torch.tensor(0.0)
        logits = self.compute_adaptive_logits(token_embeds, scalars, b, H, A, n)
        return partial_forced_bernoulli_logprob(logits, r, mask)
