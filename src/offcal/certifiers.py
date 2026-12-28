"""Track A certification methods (preregistration §5, methods 1, 2, 4, 5, 6 and 7).

Each class implements :class:`offcal.benchmark.Certifier`: it gets the known part of the problem,
the certification split, the whole dataset, the candidate and a vector of nominal levels, and
returns one lower bound on Delta = J(pi_c) - J(pi_b) per level. Method 3 (the self-normalised IS
bound of Kuzborskij et al., 2021) is withdrawn: its guarantee assumes a one-step problem with 0/1
rewards, and its authors leave MDPs open (preregistration v0.7). Track B (SPIBB, robust baseline
regret) is not implemented yet. The checks each method has passed against its published source
are listed in docs/anchors.md.

Quantile-type bounds (methods 4, 5, 6) all use the same order statistic: the k-th smallest of B
values with k = floor(delta (B + 1)), which is exact for method 6 (Proposition 2) and the usual
finite-sample percentile for the two bootstraps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse, stats

from . import backend, sparsemodels
from .benchmark import Problem
from .data import Trajectories, transition_counts
from .ope import cumulative_weights
from .posterior import order_statistic_index, sample_posterior_kernels


def order_statistic_bounds(samples: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """k-th smallest of ``samples`` with k = floor(delta (B + 1)) for each delta; -inf if k = 0."""
    x = np.sort(np.asarray(samples, dtype=np.float64).ravel())
    out = np.full(len(deltas), -np.inf)
    for i, d in enumerate(deltas):
        k = order_statistic_index(float(d), x.size)
        if k > 0:
            out[i] = x[k - 1]
    return out


def _paired_terms(cert: Trajectories, pi_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trajectory weights w_i of pi_c and returns G_i on the certification split."""
    return cumulative_weights(cert, pi_c)[:, -1], cert.returns()


# ---- methods 1 and 2: concentration bounds on importance-weighted differences ----


@dataclass(frozen=True)
class HCOPEStudentT:
    """Method 1: one-sided Student-t bound on X_i = w_i G_i - G_i (Thomas et al., 2015)."""

    name: str = "hcope_t"

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        w, g = _paired_terms(cert, pi_c)
        x = w * g - g
        m = x.size
        if m < 2:
            return np.full(len(deltas), -np.inf)
        se = x.std(ddof=1) / np.sqrt(m)
        return x.mean() - stats.t.ppf(1.0 - np.asarray(deltas), m - 1) * se


def maurer_pontil_lower(z: np.ndarray, delta: float, m: int | None = None) -> float:
    """Empirical-Bernstein lower bound on E[Z] for Z in [0, 1] (Maurer and Pontil, 2009,
    Theorem 4): mean - sqrt(2 V ln(2/delta) / m) - 7 ln(2/delta) / (3 (m - 1)), V the unbiased
    sample variance. ``m`` overrides the sample size, as in the predicted bound used to choose
    the clipping level."""
    n = z.size
    m = n if m is None else m
    if n < 2 or m < 2:
        return -np.inf
    log = np.log(2.0 / delta)
    return float(z.mean() - np.sqrt(2.0 * z.var(ddof=1) * log / m) - 7.0 * log / (3.0 * (m - 1)))


CLIP_GRID = 2.0 ** np.arange(0, 31)  # c >= 1, as Thomas et al. (2015) require


@dataclass(frozen=True)
class HCOPEBernstein:
    """Method 2: empirical-Bernstein bound on clipped importance-weighted differences.

    Returns are shifted to G' = G - G_lo >= 0, so that min(w, c) G' <= w G' and the clipped
    difference X = min(w, c) G' - G' has mean at most Delta for every c > 0; X lies in
    [-b, (c - 1) b] with b the return width. Following Thomas et al. (2015), c >= 1 is chosen on
    the first 1/20 of the certification split as the value that maximises their predicted bound
    (their Eq. 7: the empirical-Bernstein bound with the selection part's mean and variance and the
    remaining sample size), and the bound is computed on the other 19/20. With a single c, their
    Theorem 1 is the empirical-Bernstein bound applied to the clipped values scaled by c, which is
    what is computed here (tests/test_anchors.py checks the identity).
    """

    name: str = "hcope_eb"
    selection_fraction: float = 1.0 / 20.0

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        w, g = _paired_terms(cert, pi_c)
        g = g - problem.return_lo
        b = problem.return_width
        k = int(np.ceil(self.selection_fraction * w.size))
        if b <= 0 or w.size - k < 2 or k < 2:
            return np.full(len(deltas), -np.inf)
        def bound(c: float, part: slice, delta: float, m: int | None = None) -> float:
            x = np.minimum(w[part], c) * g[part] - g[part]
            width = b * max(c, 1.0)
            return -b + width * maurer_pontil_lower((x + b) / width, delta, m)

        select, rest = slice(0, k), slice(k, None)
        out = np.empty(len(deltas))
        for i, d in enumerate(map(float, deltas)):
            predicted = [bound(float(c), select, d, w.size - k) for c in CLIP_GRID]
            c_best = float(CLIP_GRID[int(np.argmax(predicted))])
            out[i] = bound(c_best, rest, d)
        return out


# ---- method 4: percentile bootstrap of the weighted-IS difference ----


@dataclass(frozen=True)
class WISBootstrap:
    """Method 4: lower percentile of the bootstrap distribution of WIS(pi_c) - mean(G).

    A resample in which every weight is zero has no WIS estimate; it counts as -inf (no evidence
    of improvement), which can only lower the bound.
    """

    name: str = "wis_bootstrap"
    n_boot: int = 2000

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        w, g = _paired_terms(cert, pi_c)
        idx = rng.integers(w.size, size=(self.n_boot, w.size))
        W, G = w[idx], g[idx]
        tot = W.sum(axis=1)
        wis = np.where(tot > 0, (W * G).sum(axis=1) / np.where(tot > 0, tot, 1.0), -np.inf)
        return order_statistic_bounds(wis - G.mean(axis=1), deltas)


# ---- methods 5, 6, 7: model-based ----


def trajectory_counts(traj: Trajectories, S: int, A: int) -> np.ndarray:
    """Per-trajectory transition counts, shape (n, S * A * S)."""
    flat = (traj.states[:, :-1] * A + traj.actions) * S + traj.states[:, 1:]
    out = np.zeros((traj.n, S * A * S))
    np.add.at(out, (np.repeat(np.arange(traj.n), traj.horizon), flat.ravel()), 1.0)
    return out


def kernels_from_counts(counts: np.ndarray, S: int, A: int) -> np.ndarray:
    """Maximum-likelihood kernels for a batch of count tensors (shape (B, S, A, S)); unseen pairs
    get a self-loop, as in :func:`offcal.benchmark.empirical_mdp` (the rule that Hanna, Stone and
    Niekum, 2017, use for their tabular models)."""
    counts = counts.reshape(-1, S, A, S)
    tot = counts.sum(axis=3, keepdims=True)
    P = np.divide(counts, tot, out=np.zeros_like(counts), where=tot > 0)
    b, s, a = np.nonzero(tot[..., 0] == 0)
    P[b, s, a, s] = 1.0
    return P


def batched_values(kernels: np.ndarray, problem: Problem, pis: list[np.ndarray],
                   shared_target: bool = False) -> np.ndarray:
    """J of each policy under each kernel, shape (len(pis), B), by H-step backward induction with
    the known reward function (expected reward c + K u under kernel K) and rho0.

    With ``shared_target`` every kernel backs up the mean of the ensemble's previous-step values
    instead of its own (the shared-target ensemble of method 7).

    With OFFCAL_BACKEND set to a torch backend the same computation runs there, in float64, on
    the same kernels (`offcal.backend`)."""
    if backend.name() != "numpy":
        return backend.batched_values_torch(kernels, problem.pair_reward, problem.entry_reward,
                                            problem.rho0, problem.gamma, problem.horizon, pis,
                                            shared_target)
    out = []
    R = problem.expected_reward(kernels)  # (B, S, A)
    for pi in pis:
        P_pi = np.einsum("sa,bsat->bst", pi, kernels)
        r_pi = np.einsum("sa,bsa->bs", pi, R)
        v = np.zeros((kernels.shape[0], problem.n_states))
        for _ in range(problem.horizon):
            target = np.broadcast_to(v.mean(axis=0), v.shape) if shared_target else v
            v = r_pi + problem.gamma * np.einsum("bst,bt->bs", P_pi, target)
        out.append(v @ problem.rho0)
    return np.array(out)


def _resampled_kernels(cert: Trajectories, problem: Problem, n: int,
                       rng: np.random.Generator) -> np.ndarray:
    S, A = problem.n_states, problem.n_actions
    weights = rng.multinomial(cert.n, np.full(cert.n, 1.0 / cert.n), size=n).astype(np.float64)
    # sparse product: each trajectory has at most H nonzero transition counts, so this equals
    # weights @ trajectory_counts(cert, S, A) exactly (integer counts) at a fraction of the cost
    flat = ((cert.states[:, :-1] * A + cert.actions) * S + cert.states[:, 1:]).ravel()
    rows = np.repeat(np.arange(cert.n), cert.horizon)
    per_traj = sparse.csr_matrix((np.ones(flat.size), (rows, flat)), shape=(cert.n, S * A * S))
    return kernels_from_counts(np.asarray((per_traj.T @ weights.T).T), S, A)


@dataclass(frozen=True)
class ModelBootstrap:
    """Method 5: model-based bootstrap (Hanna, Stone and Niekum, 2017). Each resample of the
    certification trajectories gives a maximum-likelihood model, in which Delta is computed
    exactly; the bound is the lower order statistic of the B values."""

    name: str = "model_bootstrap"
    n_boot: int = 2000

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if sparsemodels.use_sparse(problem.n_states):
            batch = sparsemodels.resampled_batch(cert, problem, self.n_boot, rng)
            jc, jb = sparsemodels.bootstrap_values(batch, problem, [pi_c, problem.pi_b])
        else:
            K = _resampled_kernels(cert, problem, self.n_boot, rng)
            jc, jb = batched_values(K, problem, [pi_c, problem.pi_b])
        return order_statistic_bounds(jc - jb, deltas)


@dataclass(frozen=True)
class DirichletPosterior:
    """Method 6: posterior Dirichlet(alpha0 + counts) from the whole dataset, M exact posterior
    values of Delta, the k-th smallest with k = floor(delta (M + 1)) (Proposition 2)."""

    name: str = "posterior"
    alpha0: float = 1.0
    n_samples: int = 1999

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        S, A = problem.n_states, problem.n_actions
        pis = [pi_c, problem.pi_b]
        if problem.support is not None:  # G1: prior on the successors the rules allow (§5)
            jc, jb = sparsemodels.posterior_values_known_support(
                sparsemodels.sparse_counts(data, S, A), problem.support, self.alpha0,
                self.n_samples, problem, pis, rng)
        elif sparsemodels.use_sparse(S):
            jc, jb = sparsemodels.posterior_values_dense_chunked(
                transition_counts(data, S, A), self.alpha0, self.n_samples, problem, pis, rng)
        else:
            K = sample_posterior_kernels(transition_counts(data, S, A), self.alpha0,
                                         self.n_samples, rng)
            jc, jb = batched_values(K, problem, pis)
        return order_statistic_bounds(jc - jb, deltas)


@dataclass(frozen=True)
class EnsembleLCB:
    """Method 7: K tabular Q-estimates, each fitted by H-step fitted Q evaluation on a bootstrap
    resample of the certification split; bound = mean(Delta_k) - z_{1-delta} sd(Delta_k).

    In the tabular case fitted Q evaluation on one resample is exact evaluation in that
    resample's maximum-likelihood model. ``shared_target`` makes every member back up the
    ensemble's mean value instead of its own, as ensembles with a common target network do."""

    shared_target: bool = False
    n_members: int = 10

    @property
    def name(self) -> str:
        return "ensemble_shared" if self.shared_target else "ensemble_independent"

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if sparsemodels.use_sparse(problem.n_states):
            batch = sparsemodels.resampled_batch(cert, problem, self.n_members, rng)
            jc, jb = sparsemodels.bootstrap_values(batch, problem, [pi_c, problem.pi_b],
                                                   self.shared_target)
        else:
            K = _resampled_kernels(cert, problem, self.n_members, rng)
            jc, jb = batched_values(K, problem, [pi_c, problem.pi_b], self.shared_target)
        d = jc - jb
        return d.mean() - stats.norm.ppf(1.0 - np.asarray(deltas)) * d.std(ddof=1)





# ---- method 10: robust-model bound ----


def l1_worst_expectation(p_hat: np.ndarray, radius: np.ndarray, w: np.ndarray) -> np.ndarray:
    """min_p p . w over {p in the simplex: ||p - p_hat||_1 <= radius}, for each row of p_hat
    (shape (..., S)); radius has shape p_hat.shape[:-1]. The minimiser moves up to radius / 2 of
    mass from the states with the largest w to the state with the smallest (Iyengar, 2005;
    Petrik, Ghavamzadeh and Chow, 2016)."""
    order = np.argsort(w)
    k = order[0]
    p = p_hat[..., order]
    ws = w[order]
    eps = np.minimum(radius / 2.0, 1.0 - p[..., 0])
    # take eps from the top of the order, never from the first state
    rest = p[..., 1:][..., ::-1]
    above = np.cumsum(rest, axis=-1) - rest
    take = np.clip(eps[..., None] - above, 0.0, rest)
    value = (p * ws).sum(axis=-1) + eps * w[k] - (take * ws[1:][::-1]).sum(axis=-1)
    return value


def weissman_radius(counts_sa: np.ndarray, n_states: int, n_actions: int, delta: float,
                    max_count: int) -> np.ndarray:
    """L1 radius such that, with probability at least 1 - delta, every pair's empirical next-state
    distribution is within it of the true one, whatever its count (Weissman et al., 2003, with a
    union bound over pairs, over the 2^S events of the inequality and over the max_count possible
    counts). Unvisited pairs get radius 2, the whole simplex."""
    log = (np.log(n_states * n_actions * max(max_count, 1) / delta) + n_states * np.log(2.0))
    with np.errstate(divide="ignore"):
        r = np.sqrt(2.0 * log / counts_sa)
    return np.where(counts_sa > 0, np.minimum(r, 2.0), 2.0)


@dataclass(frozen=True)
class RobustModelBound:
    """Method 10: worst-case value of pi_c minus best-case value of pi_b over an L1 confidence set
    around the maximum-likelihood kernel, by H-step robust backward induction.

    On the event that the true kernel lies in the set (probability at least 1 - delta), the
    robust values bracket the true J of every policy at once, so the bound holds even though the
    candidate depends on the data; this is why it may use the whole dataset. Exact validity, no
    asymptotics; expected to be conservative.
    """

    name: str = "robust_model"

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        S, A = problem.n_states, problem.n_actions
        out = np.empty(len(deltas))
        if sparsemodels.use_sparse(S):
            counts_sp = sparsemodels.sparse_counts(data, S, A)
            n_sa = np.asarray(counts_sp.sum(axis=1)).reshape(S, A)
            P = sparsemodels.mle_matrix(counts_sp)
            for i, d in enumerate(map(float, deltas)):
                radius = weissman_radius(n_sa, S, A, d, int(n_sa.sum())).ravel()
                lo = sparsemodels.robust_value_sparse(problem, P, radius, pi_c, True)
                hi = sparsemodels.robust_value_sparse(problem, P, radius, problem.pi_b, False)
                out[i] = lo - hi
            return out
        counts = transition_counts(data, S, A).astype(np.float64)
        n_sa = counts.sum(axis=2)
        p_hat = kernels_from_counts(counts[None], S, A)[0]
        u = problem.entry_reward if problem.entry_reward is not None else np.zeros(S)
        for i, d in enumerate(map(float, deltas)):
            radius = weissman_radius(n_sa, S, A, d, int(n_sa.sum()))
            lo = self._robust_value(problem, p_hat, radius, u, pi_c, pessimistic=True)
            hi = self._robust_value(problem, p_hat, radius, u, problem.pi_b, pessimistic=False)
            out[i] = lo - hi
        return out

    @staticmethod
    def _robust_value(problem, p_hat, radius, u, pi, pessimistic):
        v = np.zeros(problem.n_states)
        sign = 1.0 if pessimistic else -1.0
        for _ in range(problem.horizon):
            w = u + problem.gamma * v
            q = problem.pair_reward + sign * l1_worst_expectation(p_hat, radius, sign * w)
            v = (pi * q).sum(axis=1)
        return float(problem.rho0 @ v)


def track_a_methods() -> list:
    """The Track A methods, in preregistration order."""
    return [HCOPEStudentT(), HCOPEBernstein(), WISBootstrap(), ModelBootstrap(),
            DirichletPosterior(), EnsembleLCB(shared_target=True),
            EnsembleLCB(shared_target=False), RobustModelBound()]
