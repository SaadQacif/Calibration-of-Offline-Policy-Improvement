"""A certifier written against the benchmark interface, as an example for new methods.

The plug-in "bound" reports the improvement estimated by the maximum-likelihood model of the
certification split, at every level delta. It accounts for no uncertainty, so it is not a
confidence bound: on the suite its miss rate sits near one half whatever delta is, which is what
an uncalibrated method looks like on the calibration curve.

    python scripts/run_suite.py examples/plugin_certifier.py:PlugIn --reps 50 --workers 4
"""

import numpy as np

from offcal.benchmark import Problem, empirical_mdp
from offcal.data import Trajectories, transition_counts
from offcal.exact import policy_value


class PlugIn:
    name = "plug_in"

    def lower_bounds(self, problem: Problem, cert: Trajectories, data: Trajectories,
                     pi_c: np.ndarray, deltas: np.ndarray,
                     rng: np.random.Generator) -> np.ndarray:
        model = empirical_mdp(problem, transition_counts(cert, problem.n_states,
                                                         problem.n_actions))
        estimate = policy_value(model, pi_c) - policy_value(model, problem.pi_b)
        return np.full(len(deltas), estimate)
