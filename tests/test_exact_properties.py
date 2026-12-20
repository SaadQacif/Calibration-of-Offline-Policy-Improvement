"""Property-based tests of the exact core.

Two kinds of check:

* an exact-arithmetic reference: MDPs with rational parameters are solved in ``fractions.Fraction``
  (no rounding at all) and the float results must agree to within a few units of floating-point
  error;
* structural properties that must hold for every MDP and policy (linearity and monotonicity in
  the reward, the value range bounding every policy, the occupancy identity).

Hypothesis generates the MDPs; ``derandomize=True`` makes every run use the same examples, so CI
is reproducible.
"""

from fractions import Fraction

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from offcal.exact import (
    finite_horizon_values,
    occupancy,
    optimal_finite_horizon,
    policy_value,
    value_range,
)
from offcal.mdp import FiniteMDP

SETTINGS = settings(max_examples=150, deadline=None, derandomize=True,
                    suppress_health_check=[HealthCheck.too_slow])


@st.composite
def rational_problems(draw):
    """A small MDP and policy with rational entries, returned both as Fractions and as an MDP."""
    S = draw(st.integers(1, 4))
    A = draw(st.integers(1, 3))
    H = draw(st.integers(1, 6))
    gamma = draw(st.sampled_from([Fraction(1, 2), Fraction(9, 10), Fraction(1)]))

    def dist(n):
        w = draw(st.lists(st.integers(0, 5), min_size=n, max_size=n).filter(lambda x: sum(x) > 0))
        return [Fraction(x, sum(w)) for x in w]

    P = [[dist(S) for _ in range(A)] for _ in range(S)]
    R = [[Fraction(draw(st.integers(-6, 6)), draw(st.integers(1, 4))) for _ in range(A)]
         for _ in range(S)]
    rho0 = dist(S)
    pi = [dist(A) for _ in range(S)]
    mdp = FiniteMDP(np.array(P, dtype=float), np.array(R, dtype=float),
                    np.array(rho0, dtype=float), float(gamma), H)
    return (P, R, rho0, gamma, H, pi), mdp, np.array(pi, dtype=float)


def exact_value(P, R, rho0, gamma, H, pi):
    S, A = len(R), len(R[0])
    v = [Fraction(0)] * S
    for _ in range(H):
        v = [sum(pi[s][a] * (R[s][a] + gamma * sum(P[s][a][t] * v[t] for t in range(S)))
                 for a in range(A)) for s in range(S)]
    return sum(rho0[s] * v[s] for s in range(S))


def exact_optimum(P, R, rho0, gamma, H, maximize):
    S, A = len(R), len(R[0])
    pick = max if maximize else min
    v = [Fraction(0)] * S
    for _ in range(H):
        v = [pick(R[s][a] + gamma * sum(P[s][a][t] * v[t] for t in range(S)) for a in range(A))
             for s in range(S)]
    return sum(rho0[s] * v[s] for s in range(S))


def tol(R, H):
    # values are sums of at most S*A*H terms of size <= max|R|; 1e-13 relative is ~500 ulps
    return 1e-13 * max(1.0, float(max(abs(r) for row in R for r in row)) * H)


@SETTINGS
@given(rational_problems())
def test_policy_value_matches_exact_rational_arithmetic(problem):
    (P, R, rho0, gamma, H, pi), mdp, pi_f = problem
    assert abs(policy_value(mdp, pi_f) - float(exact_value(P, R, rho0, gamma, H, pi))) <= tol(R, H)


@SETTINGS
@given(rational_problems())
def test_value_range_matches_exact_rational_arithmetic(problem):
    (P, R, rho0, gamma, H, pi), mdp, _ = problem
    lo, hi = value_range(mdp)
    assert abs(hi - float(exact_optimum(P, R, rho0, gamma, H, True))) <= tol(R, H)
    assert abs(lo - float(exact_optimum(P, R, rho0, gamma, H, False))) <= tol(R, H)


@SETTINGS
@given(rational_problems(), st.floats(-3, 3), st.integers(0, 2**32 - 1))
def test_value_is_linear_in_the_reward(problem, c, seed):
    _, m, pi = problem
    R2 = np.random.default_rng(seed).normal(size=m.R.shape)
    m2 = FiniteMDP(m.P, R2, m.rho0, m.gamma, m.horizon)
    m3 = FiniteMDP(m.P, m.R + c * R2, m.rho0, m.gamma, m.horizon)
    lhs = policy_value(m3, pi)
    rhs = policy_value(m, pi) + c * policy_value(m2, pi)
    assert abs(lhs - rhs) <= 1e-12 * (1 + abs(lhs))


@SETTINGS
@given(rational_problems(), st.floats(-5, 5))
def test_constant_reward_shift_adds_shift_times_discount_mass(problem, c):
    _, m, pi = problem
    shifted = FiniteMDP(m.P, m.R + c, m.rho0, m.gamma, m.horizon)
    expected = policy_value(m, pi) + c * m.discount_mass
    assert abs(policy_value(shifted, pi) - expected) <= 1e-12 * (1 + abs(expected))


@SETTINGS
@given(rational_problems(), st.integers(0, 2**32 - 1))
def test_value_is_monotone_in_the_reward(problem, seed):
    _, m, pi = problem
    bump = np.abs(np.random.default_rng(seed).normal(size=m.R.shape))
    higher = FiniteMDP(m.P, m.R + bump, m.rho0, m.gamma, m.horizon)
    assert np.all(finite_horizon_values(higher, pi) >= finite_horizon_values(m, pi) - 1e-12)


@SETTINGS
@given(rational_problems())
def test_value_range_bounds_policy_and_occupancy_identity(problem):
    _, m, pi = problem
    lo, hi = value_range(m)
    j = policy_value(m, pi)
    assert lo - 1e-12 <= j <= hi + 1e-12
    d = occupancy(m, pi)
    assert abs(m.discount_mass * float(np.sum(d * m.R)) - j) <= 1e-12 * (1 + abs(j))
    # the best and worst values are ordered state by state, at every horizon
    assert np.all(optimal_finite_horizon(m, False) <= optimal_finite_horizon(m, True) + 1e-12)
