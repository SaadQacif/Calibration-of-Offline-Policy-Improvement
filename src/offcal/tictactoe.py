"""Held-out family G1: tic-tac-toe against the uniform random opponent, as a sparse MDP.

Written from the rules, independently of earlier code. The learner plays X and moves first. The
opponent O picks a legal move uniformly at random, and its move is folded into the transition:
from an X-to-move board, X's action leads either to a finished game or, through O's random
reply, to the next X-to-move board or a finished game.

* States: every board with X to move that is reachable from the empty board under legal play,
  plus every reachable finished board (absorbing, reward 0).
* Actions: the nine cells; a cell is valid when it is empty. Finished boards have one valid
  action (cell 0) that loops.
* Reward: X's utility (+1 win, 0 draw, -1 loss), paid on the transition into a finished board.
  R(s, a) is its expectation over O's reply; sampled games record the realised outcome
  (an entry reward, see :func:`offcal.mdp.validate_entry_reward`).
* gamma = 1 and H = 9 (preregistration §6). X makes at most five moves, so H = 9 covers every
  game and J equals the expected final utility.

A board is a 9-tuple read row by row with 0 empty, 1 X, 2 O.
"""

from __future__ import annotations

from functools import cache, lru_cache

import numpy as np
import scipy.sparse as sp

from .sparse import SparseMDP

EMPTY, X, O = 0, 1, 2  # noqa: E741 (O is the player, as in the game)
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8),
         (2, 4, 6))
Board = tuple[int, ...]


def winner(board: Board) -> int:
    """X or O for a completed line, -1 for a full board with no line (draw), 0 otherwise."""
    for a, b, c in LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return -1 if EMPTY not in board else 0


def x_utility(board: Board) -> float:
    w = winner(board)
    if w == 0:
        raise ValueError("game is not finished")
    return {X: 1.0, O: -1.0, -1: 0.0}[w]


def empty_cells(board: Board) -> list[int]:
    return [i for i, v in enumerate(board) if v == EMPTY]


def place(board: Board, cell: int, mark: int) -> Board:
    if board[cell] != EMPTY:
        raise ValueError("cell is taken")
    b = list(board)
    b[cell] = mark
    return tuple(b)


@lru_cache(maxsize=1)
def _enumerate() -> tuple[list[Board], dict[Board, int]]:
    """X-to-move and finished boards reachable when X moves and O replies, in BFS order."""
    start: Board = (EMPTY,) * 9
    boards, index = [start], {start: 0}
    frontier = [start]
    while frontier:
        nxt = []
        for b in frontier:
            if winner(b) != 0:
                continue
            for cell in empty_cells(b):
                after_x = place(b, cell, X)
                outcomes = [after_x] if winner(after_x) != 0 else [
                    place(after_x, o, O) for o in empty_cells(after_x)]
                for s2 in outcomes:
                    if s2 not in index:
                        index[s2] = len(boards)
                        boards.append(s2)
                        nxt.append(s2)
        frontier = nxt
    return boards, index


def tictactoe_mdp() -> SparseMDP:
    """G1 as a :class:`offcal.sparse.SparseMDP`."""
    boards, index = _enumerate()
    S, A = len(boards), 9
    rows, cols, vals = [], [], []
    R = np.zeros((S, A))
    valid = np.zeros((S, A), dtype=bool)
    for s, b in enumerate(boards):
        if winner(b) != 0:
            for a in range(A):
                rows.append(s * A + a)
                cols.append(s)
                vals.append(1.0)
            valid[s, 0] = True
            continue
        legal = set(empty_cells(b))
        for a in range(A):
            r = s * A + a
            if a not in legal:
                rows.append(r)
                cols.append(s)
                vals.append(1.0)
                continue
            valid[s, a] = True
            after_x = place(b, a, X)
            if winner(after_x) != 0:
                rows.append(r)
                cols.append(index[after_x])
                vals.append(1.0)
                R[s, a] = x_utility(after_x)
                continue
            replies = empty_cells(after_x)
            for o in replies:
                s2 = place(after_x, o, O)
                rows.append(r)
                cols.append(index[s2])
                vals.append(1.0 / len(replies))
                if winner(s2) != 0:
                    R[s, a] += x_utility(s2) / len(replies)
    T = sp.csr_matrix((vals, (rows, cols)), shape=(S * A, S))
    rho0 = np.zeros(S)
    rho0[0] = 1.0
    entry = np.array([x_utility(b) if winner(b) != 0 else 0.0 for b in boards])
    return SparseMDP(T, R, rho0, 1.0, 9, valid, name="G1 tic-tac-toe", entry_reward=entry)


def boards() -> list[Board]:
    """The board of each state, in state order."""
    return list(_enumerate()[0])


def minimax_value(board: Board, to_move: int) -> int:
    """Game-theoretic value from X's side under perfect play by both players."""
    return _minimax(board, to_move)


@cache
def _minimax(board: Board, to_move: int) -> int:
    w = winner(board)
    if w != 0:
        return int(x_utility(board))
    vals = [_minimax(place(board, c, to_move), O if to_move == X else X)
            for c in empty_cells(board)]
    return max(vals) if to_move == X else min(vals)


def minimax_policy(mdp: SparseMDP) -> np.ndarray:
    """X's policy that plays uniformly among moves keeping the minimax value (a perfect player
    that does not try to exploit the random opponent)."""
    pi = np.zeros((mdp.n_states, mdp.n_actions))
    for s, b in enumerate(boards()):
        if winner(b) != 0:
            pi[s, 0] = 1.0
            continue
        cells = empty_cells(b)
        vals = [_minimax(place(b, c, X), O) for c in cells]
        best = [c for c, v in zip(cells, vals, strict=True) if v == max(vals)]
        pi[s, best] = 1.0 / len(best)
    return pi
