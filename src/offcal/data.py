"""Offline datasets: H-step trajectories of a behaviour policy, and the statistics methods use.

Reproducibility rule (preregistration §7.3): every dataset is drawn from a generator derived only
from (root seed, family, cell, replicate), never from the method that will use it, so all methods
see identical data in every cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mdp import FiniteMDP, TabularMDP, check_policy
from .sparse import SparseMDP


def dataset_rng(root_seed: int, *keys: int) -> np.random.Generator:
    """Independent generator for one dataset, addressed by integer keys.

    Uses numpy's SeedSequence spawn keys, so ``dataset_rng(s, 3, 1, 7)`` is the same stream on
    every machine and every run, and streams with different keys are statistically independent.
    """
    if any(int(k) != k or k < 0 for k in (root_seed, *keys)):
        raise ValueError("seed and keys must be non-negative integers")
    return np.random.default_rng(np.random.SeedSequence(int(root_seed),
                                                        spawn_key=tuple(int(k) for k in keys)))


@dataclass(frozen=True, eq=False)
class Trajectories:
    """n trajectories of exactly H steps.

    ``states`` has shape (n, H + 1) (the last column is the state after the final step);
    ``actions``, ``rewards`` and ``propensities`` have shape (n, H). ``propensities[i, t]`` is
    pi_b(a_t | s_t), the logging probability that importance sampling needs.
    """

    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    propensities: np.ndarray
    gamma: float

    @property
    def n(self) -> int:
        return self.actions.shape[0]

    @property
    def horizon(self) -> int:
        return self.actions.shape[1]

    def returns(self) -> np.ndarray:
        """Discounted return of each trajectory, sum_t gamma^t r_t (shape (n,))."""
        return self.rewards @ (self.gamma ** np.arange(self.horizon))

    def subset(self, idx) -> Trajectories:
        idx = np.asarray(idx)
        return Trajectories(self.states[idx], self.actions[idx], self.rewards[idx],
                            self.propensities[idx], self.gamma)

    def split(self, frac: float = 0.5) -> tuple[Trajectories, Trajectories]:
        """First ``frac`` of the trajectories and the rest, in order (no reshuffling needed:
        trajectories are i.i.d.)."""
        if not 0.0 < frac < 1.0:
            raise ValueError("frac must lie in (0, 1)")
        k = int(round(frac * self.n))
        if k == 0 or k == self.n:
            raise ValueError(f"split of {self.n} trajectories at {frac} leaves one side empty")
        return self.subset(np.arange(k)), self.subset(np.arange(k, self.n))


def _sample_rows(cdf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inverse-CDF sampling from each row of a normalised cumulative table.

    The sampled index is the number of entries with cdf <= u for u in [0, 1). An index with zero
    probability has the same cdf as the entry before it, so it can never be returned, and the
    last column is exactly 1, so the index is always in range.
    """
    u = rng.random((cdf.shape[0],))
    return (u[:, None] >= cdf).sum(axis=1)


def _cdf(p: np.ndarray) -> np.ndarray:
    c: np.ndarray = np.cumsum(p, axis=-1)
    c /= c[..., -1:]
    c[..., -1] = 1.0
    return c


class _SparseRowSampler:
    """Exact inverse-CDF sampling from the rows of a CSR transition matrix.

    For row r and u in [0, 1) it returns the first stored entry whose within-row cumulative
    probability exceeds u, the same rule as the dense sampler. Rows are located with one
    vectorised search on keys r + cdf; because those keys lose precision for large r, every
    result is then corrected with exact within-row comparisons, so the rule holds exactly.
    """

    def __init__(self, T) -> None:
        self.indptr = np.asarray(T.indptr)
        self.indices = np.asarray(T.indices)
        data = np.asarray(T.data, dtype=np.float64)
        nnz_per_row = np.diff(self.indptr)
        if np.any(nnz_per_row == 0):
            raise ValueError("every row of T needs at least one successor")
        # within-row cumulative sums, computed row by row on a padded array so that every row
        # is summed in the same order as the dense sampler sums it (zeros add exactly nothing)
        row_of = np.repeat(np.arange(len(nnz_per_row)), nnz_per_row)
        slot = np.arange(len(data)) - self.indptr[:-1][row_of]
        padded = np.zeros((len(nnz_per_row), int(nnz_per_row.max())))
        padded[row_of, slot] = data
        cum = np.cumsum(padded, axis=1)
        local = cum[row_of, slot] / cum[row_of, -1]
        local[self.indptr[1:] - 1] = 1.0
        self.local = local
        self.keys = row_of + local

    def __call__(self, rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        u = rng.random((rows.shape[0],))
        start, end = self.indptr[rows], self.indptr[rows + 1]
        pos = np.searchsorted(self.keys, rows + u, side="right")
        pos = np.clip(pos, start, end - 1)
        while True:  # step left while the previous entry already exceeds u
            back = (pos > start) & (self.local[np.maximum(pos - 1, 0)] > u)
            if not back.any():
                break
            pos[back] -= 1
        while True:  # step right while the current entry does not exceed u
            fwd = self.local[pos] <= u
            if not fwd.any():
                break
            pos[fwd] += 1
        return self.indices[pos]


def sample_trajectories(mdp: TabularMDP, pi_b: np.ndarray, n: int, rng: np.random.Generator,
                        reward_noise: float = 0.0) -> Trajectories:
    """Draw n independent H-step trajectories of ``pi_b`` in ``mdp``.

    Rewards are R(s, a), or the realised reward when the MDP has an entry reward (see
    :func:`offcal.mdp.validate_entry_reward`), plus optional Gaussian noise with standard deviation
    ``reward_noise`` (the reward-noise ablation, preregistration §6).
    """
    pi_b = check_policy(mdp, pi_b)
    if n < 1:
        raise ValueError("n must be >= 1")
    if reward_noise < 0:
        raise ValueError("reward_noise must be >= 0")
    H = mdp.horizon
    pi_cdf = _cdf(pi_b)
    if isinstance(mdp, FiniteMDP):
        p_cdf = _cdf(mdp.P)

        def next_state(s, a):
            return _sample_rows(p_cdf[s, a], rng)
    elif isinstance(mdp, SparseMDP):
        sampler = _SparseRowSampler(mdp.T)

        def next_state(s, a):
            return sampler(s * mdp.n_actions + a, rng)
    else:
        raise TypeError(f"unsupported MDP type {type(mdp).__name__}")
    states = np.empty((n, H + 1), dtype=np.int64)
    actions = np.empty((n, H), dtype=np.int64)
    # same rule as _sample_rows: the index is the number of cdf entries <= u
    states[:, 0] = np.searchsorted(_cdf(mdp.rho0), rng.random((n,)), side="right")
    for t in range(H):
        s = states[:, t]
        a = _sample_rows(pi_cdf[s], rng)
        actions[:, t] = a
        states[:, t + 1] = next_state(s, a)
    rewards = mdp.R[states[:, :-1], actions]
    u = getattr(mdp, "entry_reward", None)
    if u is not None:  # realised reward: R - E[u(s')] + u(s'), see validate_entry_reward
        rewards = rewards - mdp.expect(u)[states[:, :-1], actions] + u[states[:, 1:]]
    if reward_noise > 0:
        rewards = rewards + rng.normal(scale=reward_noise, size=rewards.shape)
    propensities = pi_b[states[:, :-1], actions]
    return Trajectories(states, actions, rewards, propensities, mdp.gamma)


def transition_counts(traj: Trajectories, n_states: int, n_actions: int) -> np.ndarray:
    """N[s, a, s'] = number of observed transitions, shape (S, A, S)."""
    counts = np.zeros((n_states, n_actions, n_states), dtype=np.int64)
    np.add.at(counts, (traj.states[:, :-1], traj.actions, traj.states[:, 1:]), 1)
    return counts


def empirical_occupancy(traj: Trajectories, n_states: int, n_actions: int) -> np.ndarray:
    """Discount-weighted share of visits to each (s, a), the sample analogue of
    :func:`offcal.exact.occupancy`. Sums to 1."""
    w = np.broadcast_to(traj.gamma ** np.arange(traj.horizon), traj.actions.shape)
    d = np.zeros((n_states, n_actions))
    np.add.at(d, (traj.states[:, :-1], traj.actions), w)
    return d / d.sum()
