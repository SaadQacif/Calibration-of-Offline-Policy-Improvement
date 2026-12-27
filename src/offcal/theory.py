"""Closed-form predictions from docs/derivations.md, used to check the study against theory.

Only quantities that a derivation states exactly are computed here; nothing is fitted.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def ensemble_miss_rate(kappa: float, lam: float, n_members: int, delta: float) -> float:
    """Proposition 4: miss rate of the bound mean - z_{1-delta} sd of an ensemble of K members
    when the ensemble mean's error A = mean - Delta is N(mu_A, sigma_A^2), the members' sample
    variance is (s^2 / (K - 1)) chi^2_{K-1} independent of A, kappa = s / sigma_A and
    lam = mu_A / sigma_A. The rate is Pr(T > z kappa) for T noncentral t with K - 1 degrees of
    freedom and noncentrality lam."""
    if n_members < 2 or kappa < 0:
        raise ValueError("need at least two members and kappa >= 0")
    z = stats.norm.ppf(1.0 - delta)
    return float(stats.nct.sf(z * kappa, n_members - 1, lam))


def calibrated_ensemble_miss_rate(n_members: int, delta: float) -> float:
    """Corollary 4: members that are exact bootstrap replicates of a well-specified estimate
    (kappa = (1 + 1/K)^{-1/2}, lam = 0) still miss with probability
    Pr(t_{K-1} > z_{1-delta} / sqrt(1 + 1/K)), above delta for every finite K."""
    return ensemble_miss_rate((1.0 + 1.0 / n_members) ** -0.5, 0.0, n_members, delta)


def correlated_kappa(rho: float, r: float, n_members: int) -> float:
    """kappa when the members' errors around the estimate have standard deviation rho sigma
    (sigma the estimate's own error) and pairwise correlation r: the within-ensemble spread
    shrinks by sqrt(1 - r) while the common part adds to the error of the mean."""
    if not 0.0 <= r < 1.0:
        raise ValueError("r must lie in [0, 1)")
    return float(rho * np.sqrt(1.0 - r) / np.sqrt(1.0 + rho**2 * (r + (1.0 - r) / n_members)))
