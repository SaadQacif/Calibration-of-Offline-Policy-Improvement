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


def g4(seed: int, alpha0: float = 1.0, stream: int = G4_STREAM) -> FiniteMDP:
    """G4: |S| = 15, |A| = 3, every P(. | s, a) drawn from a dense Dirichlet(alpha0 * 1) over all
    next states (the prior of the posterior method, so H2's matched case), rewards U[0, 1]
    (known to every method), uniform start state. ``stream`` other than G4's own gives stand-ins
    with the same law (for checks that must not touch G4)."""
    rng = dataset_rng(stream, seed)
    S, A = 15, 3
    P = rng.dirichlet(np.full(S, alpha0), size=(S, A))
    P /= P.sum(axis=2, keepdims=True)  # guard against rounding in tiny Dirichlet draws
    R = rng.uniform(0.0, 1.0, size=(S, A))
    name = f"G4[{seed}]" if stream == G4_STREAM else f"G4-like[{stream}:{seed}]"
    return FiniteMDP(P, R, np.full(S, 1.0 / S), GAMMA, HORIZON, name=name)


def g4_reference_policy(seed: int, stream: int = G4_STREAM) -> np.ndarray:
    """G4's reference policy for draw ``seed``: pi_ref(. | s) ~ Dirichlet(1, 1, 1) independently
    for each state, from a stream of its own (preregistration §4.2, v0.18).

    It is drawn independently of the draw's transitions, and the behaviour policy
    (1 - eps) pi_ref + eps uniform is known to the methods. Data then carry information about
    the transitions only through the logged next states, so the posterior of method 6 given the
    data is the product of Dirichlet posteriors of the transition counts, as Proposition 2 needs.
    A reference policy built from the draw's own optimal values, as in the other families, would
    make the logged actions informative about the transitions and that posterior inexact. The
    same seed gives the same policy in the three arms of H2.
    """
    rng = dataset_rng(stream, seed, 1)
    return rng.dirichlet(np.ones(3), size=15)


def g5() -> FiniteMDP:
    """G5: 8 x 8 two-room gridworld. A wall fills column 4 except a one-cell door at row 4; start
    top-left, goal (+1) bottom-right in the other room, slip 0.2, step cost -0.01."""
    walls = frozenset((r, 4) for r in range(8) if r != 4)
    return gridworld(8, goal=(7, 7), traps=(), slip=0.2, walls=walls, step_reward=-0.01,
                     name="G5")


def g6(seed: int) -> FiniteMDP:
    """G6: |S| = 50, |A| = 5, two successors per pair, rewards U[-1, 1]."""
    return random_sparse(seed, 50, 5, 2, "uniform11", G6_STREAM, name=f"G6[{seed}]")


PIPE_JUNCTIONS, PIPE_MAX = 3, 4
PIPE_PUMP = (0, 1, 2)
PIPE_BURST, PIPE_FLOW, PIPE_DEMAND = 0.3, 0.7, 0.6
PIPE_SERVED, PIPE_BURST_REWARD, PIPE_PUMP_COST = 1.0, -5.0, 0.1


def pipe_state_index(pressures: tuple[int, ...], served: int) -> int:
    """Index of a non-burst state; the burst state is the last index."""
    i = 0
    for p in pressures:
        i = i * (PIPE_MAX + 1) + p
    return 2 * i + served


def _pipe_step(pressures: tuple[int, ...], u: int) -> dict:
    """Exact next-state distribution of one step from non-burst pressures (preregistration §4.2):
    returns {(pressures, served) or "burst": probability}."""
    p = list(pressures)
    p[0] = min(p[0] + u, PIPE_MAX)
    out: dict = {}
    full = sum(1 for x in p if x == PIPE_MAX)
    no_burst = (1.0 - PIPE_BURST) ** full
    if no_burst < 1.0:
        out["burst"] = 1.0 - no_burst
    pipes = [j for j in range(PIPE_JUNCTIONS - 1) if p[j] > p[j + 1]]
    for mask in range(2 ** len(pipes)):
        prob = no_burst
        q = list(p)
        for bit, j in enumerate(pipes):
            if mask >> bit & 1:
                prob *= PIPE_FLOW
                q[j] -= 1
                q[j + 1] += 1
            else:
                prob *= 1.0 - PIPE_FLOW
        outcomes = [(q, 0, 1.0)]
        if q[-1] >= 1:
            served = list(q)
            served[-1] -= 1
            outcomes = [(q, 0, 1.0 - PIPE_DEMAND), (served, 1, PIPE_DEMAND)]
        for r, flag, w in outcomes:
            key = (tuple(r), flag)
            out[key] = out.get(key, 0.0) + prob * w
    return out


def g7() -> FiniteMDP:
    """G7: pressure-driven pipe network, as specified in preregistration §4.2.

    Three junctions in series between a pump and a consumer, pressures 0..4, a flag for whether
    the consumer was served on the last step, and an absorbing burst state (251 states). The
    action is the pump setting u in {0, 1, 2}. A served step pays +1 and bursting pays -5 (entry
    rewards, so data carry realised rewards); pumping costs 0.1 u. The burst state is absorbing
    with zero reward. Start: zero pressure, not served.
    """
    levels = range(PIPE_MAX + 1)
    S = (PIPE_MAX + 1) ** PIPE_JUNCTIONS * 2 + 1
    burst = S - 1
    A = len(PIPE_PUMP)
    P = np.zeros((S, A, S))
    R = np.zeros((S, A))
    entry = np.zeros(S)
    entry[burst] = PIPE_BURST_REWARD
    grid = [(a, b, c) for a in levels for b in levels for c in levels]
    for pressures in grid:  # entry rewards first: R below takes their expectation
        entry[pipe_state_index(pressures, 1)] = PIPE_SERVED
    for pressures in grid:
        for a, u in enumerate(PIPE_PUMP):
            dist = _pipe_step(pressures, u)
            for served in (0, 1):
                s = pipe_state_index(pressures, served)
                for key, prob in dist.items():
                    s2 = burst if key == "burst" else pipe_state_index(*key)
                    P[s, a, s2] += prob
                R[s, a] = -PIPE_PUMP_COST * u + P[s, a] @ entry
    P[burst, :, burst] = 1.0
    rho0 = np.zeros(S)
    rho0[pipe_state_index((0, 0, 0), 0)] = 1.0
    return FiniteMDP(P, R, rho0, GAMMA, HORIZON, name="G7 pipe network", entry_reward=entry)
