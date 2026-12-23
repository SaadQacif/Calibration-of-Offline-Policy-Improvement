"""G1 checked three ways: known facts of the game, an independent game-tree computation in exact
fractions, and the values from the earlier ttt_research enumeration."""

from fractions import Fraction
from functools import cache

import numpy as np
import pytest

from offcal.data import dataset_rng, sample_trajectories
from offcal.exact import policy_value, value_range
from offcal.mdp import uniform_policy
from offcal.tictactoe import (
    EMPTY,
    O,
    X,
    boards,
    empty_cells,
    minimax_policy,
    minimax_value,
    place,
    tictactoe_mdp,
    winner,
    x_utility,
)


@pytest.fixture(scope="module")
def mdp():
    return tictactoe_mdp()


def test_rules():
    assert winner((1, 1, 1, 0, 2, 2, 0, 0, 0)) == X
    assert winner((2, 1, 1, 0, 2, 1, 0, 0, 2)) == O
    assert winner((1, 2, 1, 1, 2, 2, 2, 1, 1)) == -1  # full board, no line: draw
    assert winner((EMPTY,) * 9) == 0
    with pytest.raises(ValueError):
        x_utility((EMPTY,) * 9)
    with pytest.raises(ValueError):
        place((1,) + (EMPTY,) * 8, 0, O)


def test_structure(mdp):
    finished = [b for b in boards() if winner(b) != 0]
    assert len(finished) == 958  # the number of terminal tic-tac-toe positions
    assert (mdp.gamma, mdp.horizon) == (1.0, 9)
    assert mdp.rho0[0] == 1.0 and boards()[0] == (EMPTY,) * 9
    for s, b in enumerate(boards()):
        if winner(b) == 0:
            np.testing.assert_array_equal(np.flatnonzero(mdp.valid[s]), empty_cells(b))
            assert b.count(X) == b.count(O)  # X to move
    assert mdp.nbytes < 2_000_000


def test_empty_board_is_a_draw_under_perfect_play():
    assert minimax_value((EMPTY,) * 9, X) == 0


# ---- independent game-tree computation in exact arithmetic (no MDP code involved) ----

@cache
def tree_value(board, best_reply):
    """X's expected utility against the uniform random O, with X uniform (best_reply=False) or
    X maximising (best_reply=True), by recursion over the game tree in Fractions."""
    w = winner(board)
    if w != 0:
        return Fraction(int(x_utility(board)))
    if board.count(X) == board.count(O):  # X to move
        vals = [tree_value(place(board, c, X), best_reply) for c in empty_cells(board)]
        return max(vals) if best_reply else sum(vals) / len(vals)
    vals = [tree_value(place(board, c, O), best_reply) for c in empty_cells(board)]
    return sum(vals) / len(vals)


def test_values_match_exact_game_tree(mdp):
    uniform = tree_value((EMPTY,) * 9, False)
    best = tree_value((EMPTY,) * 9, True)
    assert uniform == Fraction(187, 630)
    assert best == Fraction(191, 192)
    assert policy_value(mdp, uniform_policy(mdp)) == pytest.approx(float(uniform), abs=1e-14)
    assert value_range(mdp)[1] == pytest.approx(float(best), abs=1e-14)


def test_values_match_earlier_enumeration(mdp):
    # reference table of the earlier ttt_research code: X minimax 0.9678, X best reply to the
    # random opponent 0.9948; agreement to 1e-10 was checked against that code on 2026-12-18
    assert policy_value(mdp, minimax_policy(mdp)) == pytest.approx(0.9678112140, abs=1e-10)
    assert value_range(mdp)[1] == pytest.approx(0.9947916667, abs=1e-10)


def test_sampled_games_follow_the_rules(mdp):
    d = sample_trajectories(mdp, uniform_policy(mdp), 2000, dataset_rng(1))
    bs = boards()
    for i in range(200):
        for t in range(mdp.horizon):
            b, a, b2 = bs[d.states[i, t]], d.actions[i, t], bs[d.states[i, t + 1]]
            if winner(b) != 0:
                assert b2 == b and d.rewards[i, t] == 0
                continue
            assert b[a] == EMPTY and b2[a] == X
            assert sum(x != y for x, y in zip(b, b2, strict=True)) in (1, 2)
    # every game ends within the horizon and returns its final utility
    final = [bs[s] for s in d.states[:, -1]]
    assert all(winner(b) != 0 for b in final)
    np.testing.assert_allclose(d.returns(), [x_utility(b) for b in final], atol=1e-12)
