"""P14 Stage 2: `BudgetMaskPolicy` -- one lightweight binary-mask controller,
conditioned on the remaining-budget scalar `b`, trained across budgets via
budget-conditioned GRPO (spec section 3).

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
    ) -> None:
        super().__init__()
        del num_layers, num_heads  # reserved for a future shallow-transformer variant; unused by this MLP
        self.use_budget_prior = use_budget_prior
        self.input_proj = nn.Linear(token_embed_dim + num_scalar_features, hidden_dim)
        self.pool_proj = nn.Linear(hidden_dim, hidden_dim)
        self.combine = nn.Linear(hidden_dim * 2, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        # Residual logit starts at (near) zero so the initial policy matches
        # the budget-aware prior exactly (spec: "initialize residual near
        # zero").
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _budget_prior_logit(self, b: int) -> float:
        p = min(max(1.0 / float(b), 0.01), 0.99)
        return math.log(p / (1.0 - p))

    def compute_logits(
        self, token_embeds: torch.Tensor, scalars: torch.Tensor, b: int, H: int
    ) -> torch.Tensor:
        del H  # already present as a scalar feature column; no separate use in this architecture
        x = torch.cat([token_embeds, scalars], dim=-1)  # (A, E+F)
        h = F.relu(self.input_proj(x))
        h = self.dropout(h)
        pooled = h.mean(dim=0, keepdim=True)  # (1, hidden) -- global pooling over the active set
        pooled = F.relu(self.pool_proj(pooled)).expand(h.shape[0], -1)
        combined = F.relu(self.combine(torch.cat([h, pooled], dim=-1)))
        residual = self.head(combined).squeeze(-1)  # (A,)
        if self.use_budget_prior:
            return self._budget_prior_logit(b) + residual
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
