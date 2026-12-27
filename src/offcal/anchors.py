"""Environments rebuilt from published sources, used only for anchor checks (docs/anchors.md).

They are not study families and never enter the study.

SPIBB gridworld (Laroche, Trichelair and Tachet des Combes, 2019, Section 3.1; layout read from
their public code). A 5 x 5 grid, states x + 5 y, start (0, 0), goal (4, 4) terminal. The four
actions are up, right, down and left; the intended move happens with probability 0.75, the
opposite move with 0.05 and each sideways move with 0.10. Moving off the grid or through a wall
leaves the agent in place. Two walls: one between columns 2 and 3 for rows 0 to 2, one between
columns 3 and 4 for rows 2 and 3. Reaching the goal pays 1 and ends the episode; gamma = 0.95;
episodes are cut after 50 steps. The baseline policy is the softmax of a stored table of
Q-values (tests/fixtures/spibb_gridworld). The paper reports baseline performance 0.4 and optimal
performance 0.6.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .benchmark import Problem

GRID, GOAL, GAMMA, MAX_STEPS = 5, 24, 0.95, 50
_BLOCKED = ({((2, y), (3, y)) for y in (0, 1, 2)} | {((3, y), (4, y)) for y in (2, 3)})
_MOVES = {"up": (0, 1), "right": (1, 0), "down": (0, -1), "left": (-1, 0)}
_PROBS = ({"up": .75, "down": .05, "right": .10, "left": .10},
          {"up": .10, "down": .10, "right": .75, "left": .05},
          {"up": .05, "down": .75, "right": .10, "left": .10},
          {"up": .10, "down": .10, "right": .05, "left": .75})
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "spibb_gridworld"


def _blocked(a: tuple[int, int], b: tuple[int, int]) -> bool:
    if not (0 <= b[0] < GRID and 0 <= b[1] < GRID):
        return True
    return (a, b) in _BLOCKED or (b, a) in _BLOCKED


def spibb_gridworld() -> tuple[np.ndarray, np.ndarray]:
    """(P, R): P has shape (25, 4, 25) with an all-zero row for the terminal goal; R(s, a) is the
    probability of reaching the goal."""
    P = np.zeros((GRID * GRID, 4, GRID * GRID))
    for x in range(GRID):
        for y in range(GRID):
            s = x + GRID * y
            if s == GOAL:
                continue
            for a, probs in enumerate(_PROBS):
                for move, p in probs.items():
                    dx, dy = _MOVES[move]
                    nxt = (x + dx, y + dy)
                    s2 = s if _blocked((x, y), nxt) else nxt[0] + GRID * nxt[1]
                    P[s, a, s2] += p
    return P, P[:, :, GOAL].copy()


def spibb_baseline_policy(path: Path = FIXTURE / "baseline_q.json") -> np.ndarray:
    q = np.asarray(json.loads(path.read_text())["q"])
    e = np.exp(q - q.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def spibb_problem(pi_b: np.ndarray) -> Problem:
    S = GRID * GRID
    entry = np.zeros(S)
    entry[GOAL] = 1.0
    rho0 = np.zeros(S)
    rho0[0] = 1.0
    return Problem(S, 4, np.zeros((S, 4)), entry, rho0, GAMMA, MAX_STEPS, np.ones((S, 4), bool),
                   pi_b, 0.0, 1.0 / (1.0 - GAMMA), 0.0, 1.0)


def sample_episodes(P: np.ndarray, pi: np.ndarray, n: int, rng: np.random.Generator
                    ) -> np.ndarray:
    """Transition counts N[s, a, s'] of n episodes from state 0, each ending at the goal or after
    50 steps."""
    S, A = pi.shape
    counts = np.zeros((S, A, S))
    for _ in range(n):
        s = 0
        for _ in range(MAX_STEPS):
            a = rng.choice(A, p=pi[s])
            s2 = rng.choice(S, p=P[s, a])
            counts[s, a, s2] += 1
            if s2 == GOAL:
                break
            s = s2
    return counts
