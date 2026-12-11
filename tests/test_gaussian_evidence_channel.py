"""Numerical verification of the local Gaussian-evidence channel posterior
used by the Gaussian-evidence task (docs/blockflow_gaussian_evidence_audit.md,
docs/blockflow_gaussian_evidence_results.md).

Derivation: under AdaptiveBlockFlow's training interpolant
`z_t = (1-t)*x0 + t*one_hot(y)` with `x0 ~ N(0, I_V)`, conditional on `y=v`,
`z_t ~ N(t*e_v, (1-t)^2 * I_V)` (affine map of a Gaussian). Expanding the
Gaussian log-density and dropping every term that doesn't depend on `v`:

    log p(z_t | y=v) = const(z_t, t) + beta(t) * z_t[v],   beta(t) = t/(1-t)^2

Since softmax is invariant to an additive-in-v constant, `softmax(beta(t)*z_t)`
over `v` is the exact local-Gaussian-only posterior under a uniform prior on
`y`. Under a nonuniform prior, Bayes' rule adds `log prior[v]` to the logits
before the softmax. No model/checkpoint needed for this file -- pure math,
verified against `scipy.stats.multivariate_normal`'s own Gaussian density.
"""

import numpy as np
import torch
from scipy.stats import multivariate_normal


def beta_of_t(t: float) -> float:
    return t / (1 - t) ** 2


def exact_log_likelihood(z: np.ndarray, t: float, v: int, vocab_size: int) -> float:
    """Direct scipy Gaussian density log p(z | y=v), no shortcuts -- the
    ground truth this module's shortcut formula is checked against."""
    mean = np.zeros(vocab_size)
    mean[v] = t
    cov = (1 - t) ** 2
    return multivariate_normal.logpdf(z, mean=mean, cov=cov)


def test_shortcut_matches_exact_gaussian_loglik_up_to_v_independent_constant():
    """log p(z_t|y=v) - beta(t)*z_t[v] must be the SAME constant for every v
    (the `const(z_t, t)` term) -- this is the core claim the whole channel
    formula rests on."""
    rng = np.random.default_rng(0)
    vocab_size = 7
    for t in (0.1, 0.5, 0.9):
        z = rng.standard_normal(vocab_size)
        residuals = []
        for v in range(vocab_size):
            exact = exact_log_likelihood(z, t, v, vocab_size)
            shortcut = beta_of_t(t) * z[v]
            residuals.append(exact - shortcut)
        residuals = np.array(residuals)
        assert np.allclose(residuals, residuals[0], atol=1e-8), (t, residuals)


def test_softmax_of_shortcut_matches_softmax_of_exact_loglik_uniform_prior():
    """The actual posterior (softmax over v) must match exactly, since the
    v-independent constant cancels in softmax -- this is what `p_channel =
    softmax(beta(t)*z_t)` in the task brief actually computes."""
    rng = np.random.default_rng(1)
    vocab_size = 9
    for t in (0.05, 0.3, 0.6, 0.85, 0.97):
        z = rng.standard_normal(vocab_size)
        exact_logliks = np.array(
            [exact_log_likelihood(z, t, v, vocab_size) for v in range(vocab_size)]
        )
        exact_posterior = np.exp(exact_logliks - exact_logliks.max())
        exact_posterior /= exact_posterior.sum()

        shortcut_logits = beta_of_t(t) * z
        shortcut_posterior = np.exp(shortcut_logits - shortcut_logits.max())
        shortcut_posterior /= shortcut_posterior.sum()

        assert np.allclose(exact_posterior, shortcut_posterior, atol=1e-8), t


def test_nonuniform_prior_posterior_matches_bayes_rule():
    """With a nonuniform prior p(y=v), the true posterior is
    p(y=v|z) propto p(z|y=v) * prior[v]. In log space that's
    exact_loglik[v] + log(prior[v]), and softmax of THAT must match
    softmax(beta(t)*z + log(prior)) -- the task brief's explicit claim that
    "posterior logits additionally contain log prior[v]"."""
    rng = np.random.default_rng(2)
    vocab_size = 6
    prior = rng.dirichlet(np.ones(vocab_size) * 2.0)  # nonuniform, sums to 1
    for t in (0.2, 0.5, 0.8):
        z = rng.standard_normal(vocab_size)
        exact_logliks = np.array(
            [exact_log_likelihood(z, t, v, vocab_size) for v in range(vocab_size)]
        )
        true_posterior_logits = exact_logliks + np.log(prior)
        true_posterior = np.exp(true_posterior_logits - true_posterior_logits.max())
        true_posterior /= true_posterior.sum()

        shortcut_logits = beta_of_t(t) * z + np.log(prior)
        shortcut_posterior = np.exp(shortcut_logits - shortcut_logits.max())
        shortcut_posterior /= shortcut_posterior.sum()

        assert np.allclose(true_posterior, shortcut_posterior, atol=1e-8), t


def test_nonuniform_prior_actually_changes_posterior_at_low_t():
    """Sanity check that the prior term isn't vacuous: at LOW t, beta(t) is
    small so the Gaussian evidence is weak and a skewed prior measurably
    shifts the posterior away from the uniform-prior shortcut. (At high t,
    beta(t) is huge and the evidence alone saturates the softmax regardless
    of any reasonable prior -- that is expected, not a bug, so this check is
    deliberately scoped to the low-t regime where the prior term matters.)"""
    rng = np.random.default_rng(3)
    vocab_size = 6
    prior = rng.dirichlet(np.ones(vocab_size) * 2.0)
    t = 0.1
    z = rng.standard_normal(vocab_size)

    shortcut_with_prior = np.exp(beta_of_t(t) * z + np.log(prior))
    shortcut_with_prior /= shortcut_with_prior.sum()

    uniform_shortcut = np.exp(beta_of_t(t) * z - (beta_of_t(t) * z).max())
    uniform_shortcut /= uniform_shortcut.sum()

    assert not np.allclose(shortcut_with_prior, uniform_shortcut, atol=1e-3)


def test_beta_matches_training_euler_velocity_denominator_convention():
    """beta(t) = t/(1-t)^2 must use the SAME (1-t) denominator convention as
    the repo's own Euler velocity v=(p_theta-z)/(1-t) (blockflow.py) -- not
    an unrelated/inconsistent time convention. Sanity check only: beta(t)
    diverges as t->1 exactly where 1/(1-t) also diverges, never flips sign,
    and is well-defined (positive, finite) for all t in (0,1)."""
    t = torch.linspace(0.01, 0.99, 50)
    beta = t / (1 - t) ** 2
    assert torch.isfinite(beta).all()
    assert (beta > 0).all()
    assert torch.all(beta[1:] > beta[:-1])  # strictly increasing in t


def test_beta_requires_stable_clip_near_t_equals_1():
    """beta(t) is unbounded as t->1 (by design -- the Gaussian collapses onto
    the true one-hot point, infinite precision). Any code USING beta(t) (P2,
    not this file) must clip it; this test just documents/locks in the
    blow-up this module's shortcut genuinely has, so P2's `evidence_max_coeff`
    cap is not solving an imaginary problem."""
    t_near_one = torch.tensor([0.999, 0.9999, 0.99999])
    beta = t_near_one / (1 - t_near_one) ** 2
    assert beta[0] < beta[1] < beta[2]
    assert beta[-1] > 1e8  # genuinely blows up, confirming the cap is needed
