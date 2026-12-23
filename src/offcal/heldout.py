"""Held-out MDP families G2 to G6 (preregistration §4.2). G1, tic-tac-toe, is in
:mod:`offcal.tictactoe`.

These families are fixed before any certification method runs. Until the preregistration is
frozen, only exact values and method-independent quantities (such as coverage) may be computed
on them; tests in this repository respect that by importing no certification code.
"""

from __future__ import annotations

import numpy as np

from .data import dataset_rng
from .families import GAMMA, HORIZON, gridworld, random_sparse
from .mdp import FiniteMDP

# generator streams for the random held-out families (F1 uses stream 1)
G3_STREAM, G4_STREAM, G6_STREAM = 3, 4, 6


def river_swim(
    n_states: int = 6,
    start_reward: float = 0.005,
    end_reward: float = 1.0,
    gamma: float = GAMMA,
    horizon: int = HORIZON,
    name: str = "river swim",
) -> FiniteMDP:
    """River-swim-type MDP (after Strehl & Littman, 2008), with the parameters fixed here.

    States 0..n-1 along a river; start in state 0. "Left" (action 0) swims with the current:
    it moves one state left (state 0 stays) and pays ``start_reward`` when taken in state 0.
    "Right" (action 1) swims against it: from state 0 it moves right with probability 0.4 and
    stays with 0.6; from an interior state it moves right with 0.35, stays with 0.6 and is pushed
    left with 0.05; in the last state it stays with 0.6 and is pushed left with 0.4, and taking it
    there pays ``end_reward``. Swimming right to the end is optimal at gamma = 0.9 (checked in
    the tests); a behaviour policy that often swims left rarely gets there.
    """
    if n_states < 3:
        raise ValueError("river swim needs at least 3 states")
    P = np.zeros((n_states, 2, n_states))
    R = np.zeros((n_states, 2))
    last = n_states - 1
    for s in range(n_states):
        P[s, 0, max(s - 1, 0)] = 1.0
        if s == 0:
            P[s, 1, 1] += 0.4
            P[s, 1, 0] += 0.6
        elif s < last:
            P[s, 1, s + 1] += 0.35
            P[s, 1, s] += 0.6
            P[s, 1, s - 1] += 0.05
        else:
            P[s, 1, s] += 0.6
            P[s, 1, s - 1] += 0.4
    R[0, 0] = start_reward
    R[last, 1] = end_reward
    rho0 = np.zeros(n_states)
    rho0[0] = 1.0
    return FiniteMDP(P, R, rho0, gamma, horizon, name=name)


def g2() -> FiniteMDP:
    """G2: river swim with 6 states."""
    return river_swim(6, name="G2")


def g3(seed: int) -> FiniteMDP:
    """G3: |S| = 30, |A| = 3, three successors per pair, rewards Beta(2, 5)."""
    return random_sparse(seed, 30, 3, 3, "beta25", G3_STREAM, name=f"G3[{seed}]")


def g4(seed: int, alpha0: float = 1.0) -> FiniteMDP:
    """G4: |S| = 15, |A| = 3, every P(. | s, a) drawn from a dense Dirichlet(alpha0 * 1) over all
    next states (the prior of the posterior method, so H2's matched case), rewards U[0, 1]
    (known to every method), uniform start state."""
    rng = dataset_rng(G4_STREAM, seed)
    S, A = 15, 3
    P = rng.dirichlet(np.full(S, alpha0), size=(S, A))
    P /= P.sum(axis=2, keepdims=True)  # guard against rounding in tiny Dirichlet draws
    R = rng.uniform(0.0, 1.0, size=(S, A))
    return FiniteMDP(P, R, np.full(S, 1.0 / S), GAMMA, HORIZON, name=f"G4[{seed}]")


def g5() -> FiniteMDP:
    """G5: 8 x 8 two-room gridworld. A wall fills column 4 except a one-cell door at row 4; start
    top-left, goal (+1) bottom-right in the other room, slip 0.2, step cost -0.01."""
    walls = frozenset((r, 4) for r in range(8) if r != 4)
    return gridworld(8, goal=(7, 7), traps=(), slip=0.2, walls=walls, step_reward=-0.01,
                     name="G5")


def g6(seed: int) -> FiniteMDP:
    """G6: |S| = 50, |A| = 5, two successors per pair, rewards U[-1, 1]."""
    return random_sparse(seed, 50, 5, 2, "uniform11", G6_STREAM, name=f"G6[{seed}]")
