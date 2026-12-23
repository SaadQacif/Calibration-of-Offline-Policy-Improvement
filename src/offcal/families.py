"""Development MDP families F1 to F3 (preregistration §4.1).

Each constructor returns a :class:`offcal.mdp.FiniteMDP` with the study's γ = 0.9 and H = 50
unless told otherwise. Conventions shared by every family:

* rewards are expected rewards R(s, a), deterministic in the primary grid;
* terminal states absorb with zero reward, so a reward for reaching a terminal is paid on the
  transition into it;
* every action is valid in every state unless stated.
"""

from __future__ import annotations

import numpy as np

from .data import dataset_rng
from .mdp import FiniteMDP

GAMMA, HORIZON = 0.9, 50

# generator streams: family id is the first key, so draws for different families never coincide
F1_STREAM = 1


def random_sparse(seed: int, n_states: int, n_actions: int, n_successors: int,
                  reward: str = "uniform01", stream: int = F1_STREAM, gamma: float = GAMMA,
                  horizon: int = HORIZON, name: str = "") -> FiniteMDP:
    """Random MDP where each P(. | s, a) puts Dirichlet(1) weights on ``n_successors`` distinct
    next states chosen uniformly at random. The start state is uniform over all states.

    ``reward`` is "uniform01" (U[0, 1]), "uniform11" (U[-1, 1]) or "beta25" (Beta(2, 5)).
    Draws come from ``dataset_rng(stream, seed)``, so the same (stream, seed) always gives the
    same MDP.
    """
    if not 1 <= n_successors <= n_states:
        raise ValueError("n_successors must lie in [1, n_states]")
    rng = dataset_rng(stream, seed)
    P = np.zeros((n_states, n_actions, n_states))
    for s in range(n_states):
        for a in range(n_actions):
            nxt = rng.choice(n_states, size=n_successors, replace=False)
            P[s, a, nxt] = rng.dirichlet(np.ones(n_successors))
    if reward == "uniform01":
        R = rng.uniform(0.0, 1.0, size=(n_states, n_actions))
    elif reward == "uniform11":
        R = rng.uniform(-1.0, 1.0, size=(n_states, n_actions))
    elif reward == "beta25":
        R = rng.beta(2.0, 5.0, size=(n_states, n_actions))
    else:
        raise ValueError(f"unknown reward distribution {reward!r}")
    rho0 = np.full(n_states, 1.0 / n_states)
    return FiniteMDP(P, R, rho0, gamma, horizon, name=name or f"random_sparse[{stream},{seed}]")


def f1(seed: int) -> FiniteMDP:
    """F1: |S| = 20, |A| = 4, three successors per pair, rewards U[0, 1]."""
    return random_sparse(seed, 20, 4, 3, "uniform01", F1_STREAM, name=f"F1[{seed}]")


# moves on the grid: up, down, left, right as (row, column) offsets
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


def gridworld(size: int, goal: tuple[int, int], traps: tuple[tuple[int, int], ...],
              slip: float, start: tuple[int, int] = (0, 0), goal_reward: float = 1.0,
              trap_reward: float = -1.0, step_reward: float = 0.0,
              walls: frozenset = frozenset(), gamma: float = GAMMA, horizon: int = HORIZON,
              name: str = "gridworld") -> FiniteMDP:
    """Grid with four moves. The intended move happens with probability 1 - slip; otherwise one
    of the other three moves happens, each with probability slip / 3. Moving into the border or a
    wall cell leaves the agent in place. Goal and trap cells are absorbing terminals; entering one
    pays its reward (an entry reward, so data record the realised reward, not its expectation).
    Every non-terminal step also pays ``step_reward``.

    States are cells in row-major order (wall cells included as unreachable absorbing states, so
    indices stay simple).
    """
    if not 0.0 <= slip < 1.0:
        raise ValueError("slip must lie in [0, 1)")
    n = size * size
    idx = lambda r, c: r * size + c  # noqa: E731
    terminal = {idx(*goal): goal_reward, **{idx(*t): trap_reward for t in traps}}
    blocked = {idx(*w) for w in walls}
    if idx(*start) in terminal or idx(*start) in blocked:
        raise ValueError("start must be an ordinary cell")
    P = np.zeros((n, 4, n))
    R = np.zeros((n, 4))
    for r in range(size):
        for c in range(size):
            s = idx(r, c)
            if s in terminal or s in blocked:
                P[s, :, s] = 1.0
                continue
            for a in range(4):
                for b, (dr, dc) in enumerate(MOVES):
                    p = 1.0 - slip if b == a else slip / 3.0
                    if p == 0.0:
                        continue
                    rr, cc = r + dr, c + dc
                    if not (0 <= rr < size and 0 <= cc < size) or idx(rr, cc) in blocked:
                        rr, cc = r, c
                    s2 = idx(rr, cc)
                    P[s, a, s2] += p
                    R[s, a] += p * (terminal.get(s2, 0.0) + step_reward)
    rho0 = np.zeros(n)
    rho0[idx(*start)] = 1.0
    entry = np.zeros(n)
    for s, value in terminal.items():
        entry[s] = value
    return FiniteMDP(P, R, rho0, gamma, horizon, name=name, entry_reward=entry)


def f2() -> FiniteMDP:
    """F2: 6 x 6 gridworld, slip 0.1, goal (+1) in the far corner, three traps (-1)."""
    return gridworld(6, goal=(5, 5), traps=((1, 3), (3, 1), (4, 4)), slip=0.1, name="F2")


def chain(n_states: int = 10, slip: float = 0.2, end_reward: float = 1.0,
          start_reward: float = 0.05, gamma: float = GAMMA, horizon: int = HORIZON,
          name: str = "chain") -> FiniteMDP:
    """Hard-exploration chain. Action 0 ("forward") moves one state right with probability
    1 - slip and otherwise stays; in the last state it stays and pays ``end_reward``. Action 1
    ("back") returns to state 0 and pays ``start_reward``. Start in state 0.

    The small reward near the start is found at once; the large reward at the far end needs a
    long run of forward moves, which a behaviour policy that often goes back almost never
    produces. With the defaults and gamma = 0.9, going forward is optimal (checked in the tests).
    """
    if n_states < 2 or not 0.0 <= slip < 1.0:
        raise ValueError("need n_states >= 2 and slip in [0, 1)")
    P = np.zeros((n_states, 2, n_states))
    R = np.zeros((n_states, 2))
    for s in range(n_states):
        if s < n_states - 1:
            P[s, 0, s + 1] += 1.0 - slip
            P[s, 0, s] += slip
        else:
            P[s, 0, s] = 1.0
            R[s, 0] = end_reward
        P[s, 1, 0] = 1.0
        R[s, 1] = start_reward
    rho0 = np.zeros(n_states)
    rho0[0] = 1.0
    return FiniteMDP(P, R, rho0, gamma, horizon, name=name)


def f3() -> FiniteMDP:
    """F3: 10-state chain, slip 0.2, end reward 1, start reward 0.05."""
    return chain(10, name="F3")
