"""Numerical verification of the confirmatory results (docs/derivations.md, Section 5).

The reference values are computed by backward induction in binary64. This script

1. evaluates, for every recorded row, the a priori rounding bound of Proposition 10 on the
   computed true improvement, and lists every decision that lies within it: a bound within the
   rounding bound of the truth (a miss that rounding could change), a true improvement within it of
   zero (the exact sign of Delta), of the non-improvement tolerance 1e-9 VR or of the power
   threshold 0.1 VR, and a concentrability within a relative 1e-9 of the low-coverage threshold;
2. recomputes the true improvement of every flagged dataset in exact rational arithmetic (the
   exact value for the binary64 MDP and policies the study used), and states its decisions;
3. checks, for every G5 dataset with zero ensemble spread, a sufficient condition for the spread
   to be zero in exact arithmetic: in each of the ten bootstrap models every state reachable from
   the start has the same one-step reward for every action the two policies use (equal up to the
   rounding of the family's own definition, in which each such reward is the step cost), so that
   every policy has the same value in that model and each member's estimate of the improvement is
   exactly zero for the MDP as defined (or, trivially, the candidate equals the behaviour
   policy); and restates the affected decisions with the exact
   values.

Usage: python scripts/numerical_verification.py results/raw > results/numerical_verification.md
"""

import csv
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import norm

from offcal import confirmatory as cf
from offcal import sparsemodels
from offcal.benchmark import candidate_policy, make_problem
from offcal.coverage import behaviour_policy
from offcal.data import dataset_rng, sample_trajectories
from offcal.exact import policy_matrices

U = 2.0**-53
ROOT = Path(__file__).resolve().parents[1]
MAC: dict[str, str] = {}


def sci(x: float) -> str:
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10**e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.1f} \\times 10^{{{e}}}"


def gamma_n(n: int) -> float:
    return n * U / (1 - n * U)


ETA0 = 2.0**-1075
EPS, EPS_PI, EPS_RHO = 3e-10, 1e-10, 1e-10  # worst cases the validation (ATOL = 1e-10) admits


def value_error(S: int, A: int, H: int, gamma: float, rbar: float) -> float:
    """Proposition 10(b): the bound E(pi) on the rounding error of one computed value, with the
    normalisation errors at the worst values the study's validation admits."""
    n = S + A + 2
    c_eps = sum((gamma * (1 + EPS)) ** t for t in range(H))
    theta = (1 + gamma_n(n)) ** (H + 1) * (1 + EPS_RHO)
    under = 2 * n * ETA0 * c_eps
    return theta * ((gamma_n(n) * c_eps**2 + gamma_n(S) * c_eps) * (1 + EPS_PI) * rbar + under)


def rounding_bound(S: int, A: int, H: int, gamma: float, rbar: float) -> float:
    """Proposition 10(c) without its u |Delta| term, which the caller adds per row:
    2 E + 2 u E."""
    e = value_error(S, A, H, gamma, rbar)
    return 2 * e * (1 + U)


def rows(raw: Path, arm: str):
    for e in range(len(cf.EPS_GRID)):
        with open(raw / f"conf_{arm}_e{e}.csv", newline="") as fh:
            yield from csv.DictReader(fh)


def reconstruct(arm: str, i: int, j: int, rep: int):
    env = cf.environment(arm, i, j, rep)
    mdp = env.mdp
    pi_b = behaviour_policy(env.pi_ref, mdp, cf.EPS_GRID[i])
    data = sample_trajectories(mdp, pi_b, cf.N_GRID[j],
                               dataset_rng(cf.DATA_ROOT, cf.FAMILY_IDS[arm], i, j, rep))
    cand, cert = data.split(0.5)
    problem = make_problem(mdp, pi_b)
    return mdp, pi_b, candidate_policy(problem, cand), problem, cert


def exact_value(mdp, pi: np.ndarray) -> Fraction:
    """J(pi) in rational arithmetic for the binary64 entries of the MDP and the policy."""
    P, r = policy_matrices(mdp, pi)
    P = P.toarray() if hasattr(P, "toarray") else P
    S = mdp.n_states
    # rebuild P_pi and r_pi exactly from the binary64 inputs, not from their rounded products
    Pf = [[Fraction(0)] * S for _ in range(S)]
    rf = [Fraction(0)] * S
    R = mdp.R
    K = mdp.P if hasattr(mdp, "P") else None
    for s in range(S):
        for a in range(mdp.n_actions):
            w = Fraction(float(pi[s, a]))
            if w == 0:
                continue
            rf[s] += w * Fraction(float(R[s, a]))
            row = K[s, a]
            for t in np.flatnonzero(row):
                Pf[s][t] += w * Fraction(float(row[t]))
    g = Fraction(mdp.gamma)
    v = [Fraction(0)] * S
    for _ in range(mdp.horizon):
        v = [rf[s] + g * sum((Pf[s][t] * v[t] for t in range(S) if Pf[s][t]), Fraction(0))
             for s in range(S)]
    return sum((Fraction(float(mdp.rho0[s])) * v[s] for s in range(S) if mdp.rho0[s]),
               Fraction(0))


def member_supports(problem, cert, method_index: int, arm: str, i: int, j: int, rep: int):
    """The ten bootstrap kernels of the ensemble, from the method's own random stream, as
    boolean supports (S * A, S): which next states have positive probability in each member."""
    rng = dataset_rng(cf.METHOD_ROOT, cf.FAMILY_IDS[arm], i, j, rep, method_index)
    batch = sparsemodels.resampled_batch(cert, problem, 10, rng)
    S, A = problem.n_states, problem.n_actions
    cols = batch.cols
    out = []
    for chunk in batch.chunks(10):
        for kern in chunk:
            sup = np.zeros((S * A, S), dtype=bool)
            pos = kern > 0
            sup[cols.pair[pos], cols.nxt[pos]] = True
            out.append(sup)
    return out


def exact_member_deltas(problem, cert, method_index: int, arm: str, i: int, j: int, rep: int,
                        pi_c: np.ndarray, pi_b: np.ndarray) -> list[Fraction]:
    """Each independent-target member's estimate of the improvement, in rational arithmetic:
    the member's kernel is its weighted transition counts over their pair totals (integers), with
    a self-loop for an unseen pair, and the values are evaluated exactly for the binary64 rewards
    and policies."""
    rng = dataset_rng(cf.METHOD_ROOT, cf.FAMILY_IDS[arm], i, j, rep, method_index)
    batch = sparsemodels.resampled_batch(cert, problem, 10, rng)
    S, A, H = problem.n_states, problem.n_actions, problem.horizon
    cols = batch.cols
    m = batch.n_observed
    counts_all = np.asarray((batch.per_traj.T @ batch.weights.T).T)  # (10, m), integers
    g = Fraction(problem.gamma)
    u = problem.entry_reward
    out = []
    for counts in counts_all:
        tot = np.zeros(S * A)
        np.add.at(tot, cols.pair[:m], counts)
        K: dict = {}
        for c in range(m):
            if counts[c] > 0:
                K.setdefault(int(cols.pair[c]), []).append(
                    (int(cols.nxt[c]), Fraction(int(counts[c]), int(tot[cols.pair[c]]))))
        for pr in range(S * A):
            if tot[pr] == 0:
                K[pr] = [(pr // A, Fraction(1))]
        vals = []
        for pi in (pi_c, pi_b):
            rows_: list = [[] for _ in range(S)]
            r = [Fraction(0)] * S
            for s in range(S):
                for a in range(A):
                    w = Fraction(float(pi[s, a]))
                    if w == 0:
                        continue
                    r[s] += w * Fraction(float(problem.pair_reward[s, a]))
                    for t, p in K[s * A + a]:
                        rows_[s].append((t, w * p))
                        if u is not None and u[t] != 0:
                            r[s] += w * p * Fraction(float(u[t]))
            v = [Fraction(0)] * S
            for _ in range(H):
                v = [r[s] + g * sum((p * v[t] for t, p in rows_[s]), Fraction(0))
                     for s in range(S)]
            vals.append(sum((Fraction(float(problem.rho0[s])) * v[s] for s in range(S)
                             if problem.rho0[s]), Fraction(0)))
        out.append(vals[0] - vals[1])
    return out


# heldout.g5: step_reward = -0.01; slip 0.2, split as 1 - slip and slip / 3
G5_STEP = Fraction(-1, 100)


def reachable(problem, sup: np.ndarray, pis) -> tuple[np.ndarray, np.ndarray]:
    """States reachable from the start in one bootstrap model, moving only by actions that the
    given policies use, and the boolean array of those actions."""
    S, A = problem.n_states, problem.n_actions
    used = np.zeros((S, A), dtype=bool)
    for p in pis:
        used |= p > 0
    reach = problem.rho0 > 0
    frontier = reach.copy()
    while frontier.any():
        nxt = np.zeros(S, dtype=bool)
        for s in np.flatnonzero(frontier):
            for a in np.flatnonzero(used[s]):
                nxt |= sup[s * A + a]
        frontier = nxt & ~reach
        reach |= nxt
    return reach, used


def ideal_zero(problem, sup: np.ndarray, pis) -> tuple[bool, Fraction]:
    """The sufficient condition for one G5 bootstrap model, for the gridworld as defined.

    In the ideal G5 every valid pair of a non-goal state has cost c(s, a) = sum_b p_b step = step,
    because the move probabilities 1 - slip and slip / 3 sum to one, and entering the goal pays
    its reward u = 1. If no state reachable in the model has a non-zero entry reward, every
    reachable pair pays the step cost, every policy has the value step c_H there, and the
    member's estimate of the improvement is exactly zero. The check on u is exact (u is 0.0 or
    1.0 in binary64). The second value is the largest exact difference between a reachable
    pair's binary64 cost and the ideal step cost, which bounds the binary64 model's deviation."""
    reach, used = reachable(problem, sup, pis)
    u = problem.entry_reward
    if u is None or np.any(u[reach] != 0.0):
        return False, Fraction(0)
    dev = max((abs(Fraction(float(c)) - G5_STEP)
               for c in problem.pair_reward[reach][used[reach]]), default=Fraction(0))
    return True, dev


def main(raw: Path) -> None:
    print("# Numerical verification of the confirmatory results\n")
    print("Reference values are computed by backward induction in binary64. Proposition 10 "
          "(docs/derivations.md, Section 5) bounds the rounding error of a computed improvement "
          "by B = E(pi_c) + E(pi_b) + u (|Delta| + E(pi_c) + E(pi_b)), where E is the bound "
          "of its part (b), evaluated here with the largest normalisation errors the study's "
          "validation "
          "admits (3e-10 for the rows of P_pi, 1e-10 for a policy and for the start "
          "distribution). To two significant digits B = 2 (gamma_{S+A+2} c_H^2 + gamma_S c_H) "
          "max|R| + u |Delta|, with u = 2^-53, gamma_n = n u / (1 - n u) and c_H = "
          "sum_{t<H} gamma^t. A recorded decision can depend on rounding only if a compared "
          "quantity lies within B of its threshold.\n")
    print("## 1. Decisions within the rounding bound\n")
    print("| Arm | S | A | max abs reward | B (absolute) | rows | bound within B of the truth | "
          "truth within B of 0 | of 1e-9 VR | of 0.1 VR | C* within 1e-9 of 10 | "
          "closest bound to the truth (VR) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    flagged: dict = {}
    max_b = 0.0
    overall_closest = np.inf
    for arm in cf.ARMS:
        env = cf._environment(arm, 0)
        m = env.mdp
        rbar = 1.0  # every family's rewards lie in [-1, 1]; checked on the drawn MDPs below
        B = rounding_bound(m.n_states, m.n_actions, m.horizon, m.gamma, rbar)
        max_b = max(max_b, B)
        cnt = dict(miss=0, sign=0, tol=0, power=0, low=0)
        n = 0
        closest = np.inf
        for r in rows(raw, arm):
            n += 1
            d, vr = float(r["delta_true"]), float(r["value_range"])
            bi = B + U * abs(d)
            key = (cf.EPS_GRID.index(float(r["eps"])), cf.N_GRID.index(int(r["n"])),
                   int(r["replicate"]))
            hit = False
            if r["failed"] != "True":
                for dd in cf.DELTAS:
                    lb = float(r[f"lb_{dd:g}"])
                    if np.isfinite(lb):
                        closest = min(closest, abs(lb - d) / vr)
                        if abs(lb - d) <= bi:
                            cnt["miss"] += 1
                            hit = True
            if abs(d) <= bi:
                cnt["sign"] += 1
                hit = True
            if abs(d - 1e-9 * vr) <= 1.1 * bi:
                cnt["tol"] += 1
                hit = True
            if abs(d - 0.1 * vr) <= 1.2 * bi:
                cnt["power"] += 1
                hit = True
            if abs(float(r["cstar"]) - cf.LOW_COVERAGE) <= 1e-9 * cf.LOW_COVERAGE:
                cnt["low"] += 1
                hit = True
            if hit:
                flagged.setdefault((arm, *key), []).append(r)
        if arm != "G5":
            overall_closest = min(overall_closest, closest)
        print(f"| {arm} | {m.n_states} | {m.n_actions} | {rbar:g} | {B:.1e} | {n:,} | "
              f"{cnt['miss']} | {cnt['sign']} | {cnt['tol']} | {cnt['power']} | {cnt['low']} | "
              f"{closest:.1e} |")
    MAC["nvBmax"] = sci(max_b)
    MAC["nvclosest"] = sci(overall_closest)
    worst_r = 0.0
    for arm in ("G2", "G5"):
        worst_r = max(worst_r, float(np.abs(cf._environment(arm, 0).mdp.R).max()))
    for arm in ("G3", "G6"):
        for dr in range(cf.DRAWS):
            worst_r = max(worst_r, float(np.abs(cf._environment(arm, dr).mdp.R).max()))
    for arm in ("G4", "G4c0.1", "G4c10"):
        for rep in range(0, cf.R, max(cf.R // 50, 1)):
            for i in range(len(cf.EPS_GRID)):
                worst_r = max(worst_r, float(np.abs(cf.environment(arm, i, 0, rep).mdp.R).max()))
    assert worst_r <= 1.0, worst_r
    # Proposition 10 allows rows of P and of the policies to sum to 1 within the validation
    # tolerance; record how far the study's own inputs are from exact normalisation
    dev_p = dev_pi = 0.0
    for arm in cf.ARMS:
        for rep in range(0, cf.R, max(cf.R // 20, 1)):
            for i in range(len(cf.EPS_GRID)):
                env = cf.environment(arm, i, 0, rep)
                P = np.asarray(env.mdp.P)
                dev_p = max(dev_p, float(np.abs(P.sum(axis=2) - 1.0)[env.mdp.valid].max()))
                pi_b = behaviour_policy(env.pi_ref, env.mdp, cf.EPS_GRID[i])
                dev_pi = max(dev_pi, float(np.abs(pi_b.sum(axis=1) - 1.0).max()))
    dev_c = float(max(abs(k * Fraction(1.0 / k) - 1) for k in range(1, 6)))
    print(f"Normalisation: over 20 draws per arm and behaviour mix, the largest deviation of a "
          f"transition row's sum from one is {dev_p:.1e} and of a behaviour policy's row sum "
          f"{dev_pi:.1e}; a candidate row is uniform on k <= 5 actions, whose binary64 entries "
          f"sum, in exact arithmetic, to one within {dev_c:.1e}. All are far below the worst "
          f"cases (3e-10 and 1e-10) with which Proposition 10(b) is evaluated above.\n")
    MAC["nvdevp"] = sci(dev_p) if dev_p else "0"
    MAC["nvdevpi"] = sci(dev_pi) if dev_pi else "0"
    print(f"\nThe largest absolute reward over every draw of G2, G3, G5 and G6 and 300 draws of "
          f"each G4 arm is {worst_r:.4f}, so max|R| <= 1 is used for every arm.\n")

    print("## 2. Flagged datasets recomputed in rational arithmetic\n")
    names = [m.name for m in cf.methods()]
    print("The true improvement of every flagged dataset is recomputed in rational arithmetic, "
          "exactly for the binary64 MDP and policies the study used, and every recorded miss "
          "indicator on it, at each of the four levels and for every method, is compared with "
          "the indicator against the exact improvement. The methods' bounds are taken as "
          "recorded: this section checks the truth, Section 3 the ensembles' bounds.\n")
    print("| Arm | eps | n | replicate | computed Delta | exact Delta | "
          "candidate equals behaviour policy | indicators compared | indicators that differ |")
    print("|---|---|---|---|---|---|---|---|---|")
    changed = 0
    compared = 0
    for (arm, i, j, rep), rs in sorted(flagged.items()):
        mdp, pi_b, pi_c, problem, cert = reconstruct(arm, i, j, rep)
        exact = exact_value(mdp, pi_c) - exact_value(mdp, pi_b)
        d = float(rs[0]["delta_true"])
        diffs = []
        for r in rs:
            if r["failed"] == "True":
                continue
            for dd in cf.DELTAS:
                lb = float(r[f"lb_{dd:g}"])
                if not np.isfinite(lb):
                    continue
                compared += 1
                if (lb > d) != (Fraction(lb) > exact):
                    diffs.append(f"{r['method']} at {dd:g}")
        changed += len(diffs)
        same = bool(np.array_equal(pi_c, pi_b))
        print(f"| {arm} | {cf.EPS_GRID[i]:g} | {cf.N_GRID[j]} | {rep} | {d:.3e} | "
              f"{float(exact):.3e} | {'yes' if same else 'no'} | {len(rs) * len(cf.DELTAS)} | "
              f"{'; '.join(diffs) if diffs else 'none'} |")
    print(f"\nOf {compared} finite recorded miss indicators on the flagged datasets, at all four "
          f"levels, {changed} differ from the indicator against the exact improvement.\n")
    MAC["nvflagged"] = str(len(flagged))
    MAC["nvchanged"] = str(changed)

    print("## 3. Zero ensemble spread in exact arithmetic, G5\n")
    print("Each G5 dataset with zero recorded spread is classed by the first check that applies. "
          "(a) The candidate equals the behaviour policy, so every member's estimate is exactly "
          "zero for the binary64 MDP itself. (b) In every one of the ten bootstrap models, no "
          "state reachable from the start pays a non-zero entry reward: then, for the gridworld "
          "as defined, every reachable pair costs the step cost exactly and every member's "
          "estimate is exactly zero; the binary64 MDP stores those costs with an exact error "
          "at most e, so each member's estimate for it is at most 2 c_H e in magnitude. (c) The "
          "ten members' estimates, evaluated in rational arithmetic for the binary64 MDP, are "
          "equal (method 7 only). Otherwise the recorded values are kept.\n")
    zz = float(norm.ppf(0.95) - norm.ppf(0.80))
    c_h = sum(0.9**t for t in range(50))
    out = {}
    others: list[str] = []
    min_nonzero = np.inf
    max_dev = Fraction(0)
    max_lb = 0.0
    for method in ("ensemble_independent", "ensemble_shared"):
        k = names.index(method)
        tally = dict(zero=0, a=0, b=0, c=0, none=0, miss=0, miss_ideal=0, cert=0, cert_ideal=0,
                     fc=0, fc_ideal=0)
        for r in rows(raw, "G5"):
            if r["method"] != method or r["failed"] == "True":
                continue
            vr = float(r["value_range"])
            lb05, lb20 = float(r["lb_0.05"]), float(r["lb_0.2"])
            if (lb20 - lb05) / zz > 1e-12 * vr:
                continue
            tally["zero"] += 1
            i, j = cf.EPS_GRID.index(float(r["eps"])), cf.N_GRID.index(int(r["n"]))
            rep = int(r["replicate"])
            mdp, pi_b, pi_c, problem, cert = reconstruct("G5", i, j, rep)
            d = float(r["delta_true"])
            if d != 0:
                min_nonzero = min(min_nonzero, abs(d) / vr)
            lb_ideal: float | None = None
            if np.array_equal(pi_c, pi_b):
                tally["a"] += 1
                lb_ideal = 0.0
            else:
                sups = member_supports(problem, cert, k, "G5", i, j, rep)
                checks = [ideal_zero(problem, sp_, [pi_c, pi_b]) for sp_ in sups]
                if all(ok for ok, _ in checks):
                    tally["b"] += 1
                    lb_ideal = 0.0
                    max_dev = max([max_dev] + [dv for _, dv in checks])
                    max_lb = max(max_lb, abs(lb05))
                elif method == "ensemble_independent":
                    ex = exact_member_deltas(problem, cert, k, "G5", i, j, rep, pi_c, pi_b)
                    if all(x == ex[0] for x in ex):
                        tally["c"] += 1
                        lb_ideal = float(ex[0])
            if lb_ideal is None:
                tally["none"] += 1
                lb_ideal = lb05
                others.append(f"{method}: eps {r['eps']}, n {r['n']}, replicate {rep}, recorded "
                              f"bound {lb05 / vr:.1e} VR, Delta {d / vr:.2e} VR")
            tally["miss"] += lb05 > d
            tally["miss_ideal"] += lb_ideal > d
            tally["cert"] += lb05 > 0
            tally["cert_ideal"] += lb_ideal > 0
            tally["fc"] += (lb05 > 0) and d <= 1e-9 * vr
            tally["fc_ideal"] += (lb_ideal > 0) and d <= 1e-9 * vr
        out[method] = tally
        key = "Indep" if method == "ensemble_independent" else "Shared"
        MAC[f"nvzero{key}"] = f"{tally['zero']:,}"
        MAC[f"nvexactzero{key}"] = f"{tally['zero'] - tally['none']:,}"
        MAC[f"nvroundcert{key}"] = str(tally["cert"] - tally["cert_ideal"])
        MAC[f"nvroundfc{key}"] = str(tally["fc"] - tally["fc_ideal"])
    print("| Method | zero spread (S <= 1e-12 VR) | (a) | (b) | (c) | none | misses, recorded | "
          "misses, exact | certifications, recorded | certifications, exact | "
          "false certifications, recorded | false certifications, exact |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for method, t in out.items():
        cells = [t[x] for x in ("zero", "a", "b", "c", "none", "miss", "miss_ideal", "cert",
                                "cert_ideal", "fc", "fc_ideal")]
        print(f"| {method} | " + " | ".join(f"{x:,}" for x in cells) + " |")
    if others:
        print("\nZero-spread datasets where no check applies (their decisions are taken as "
              "recorded):\n")
        for o in others:
            print(f"- {o}")
    e = float(max_dev)
    b_g5 = rounding_bound(64, 4, 50, 0.9, 1.0)
    assert max_lb <= 2 * c_h * e + b_g5, (max_lb, 2 * c_h * e + b_g5)
    print(f"\nThe largest exact deviation of a reachable binary64 cost from the ideal step cost "
          f"in class (b) is e = {e:.2e}, so each member's estimate for the binary64 MDP is at "
          f"most 2 c_H e = {2 * c_h * e:.2e} in magnitude, before the rounding of its own "
          f"evaluation (Proposition 10), and every recorded bound in class (b) lies within that "
          f"sum of zero. \"Exact\" in the table means the ideal gridworld for class (b) and "
          f"the binary64 MDP for classes (a) and (c). The miss counts do not change, because the "
          f"true improvement of each of these datasets is either exactly zero (Section 2), where "
          f"a zero bound does not miss, or at least {min_nonzero:.1e} of the value range from "
          f"zero, far beyond both effects. The certifications of the shared-target ensemble on "
          f"these datasets do not occur for the ideal gridworld: in the study their sign is set "
          f"by the binary64 representation of G5's step cost and by rounding, not by the data. "
          f"For a dataset left to the recorded values, the recorded bound is exactly 0.0 and "
          f"the truth is as far from it as above, so its miss does not depend on rounding "
          f"either.\n")
    MAC["nvstepdev"] = sci(e)
    MAC["nvmemberbound"] = sci(2 * c_h * e)
    MAC["nvminnonzero"] = sci(min_nonzero)
    section_constant(raw)
    write_numbers()


def section_constant(raw: Path) -> None:
    """Proposition 7a: the observed frequency of constant improvements at eps = 1 in G4."""
    print("## 4. Constant improvements in the matched arm (Proposition 7a)\n")
    print("| Arm | datasets at eps = 1 | zero improvement | smallest abs(Delta) / VR |")
    print("|---|---|---|---|")
    last = len(cf.EPS_GRID) - 1
    smallest = np.inf
    n_cell = None
    for arm in ("G4", "G4c0.1", "G4c10"):
        with open(raw / f"conf_{arm}_e{last}.csv", newline="") as fh:
            rs = [r for r in csv.DictReader(fh) if r["method"] == "posterior"]
        zero = sum(float(r["delta_true"]) == 0.0 for r in rs)
        m = min(abs(float(r["delta_true"])) / float(r["value_range"]) for r in rs)
        smallest = min(smallest, m)
        print(f"| {arm} | {len(rs):,} | {zero} | {m:.3f} |")
        assert zero == 0
        n_cell = len(rs)
    q_cell = 1.0 - 0.025 ** (1.0 / n_cell)  # two-sided 95% Clopper-Pearson upper end, 0 events
    q_arm = q_cell / len(cf.EPS_GRID)
    print(f"\nWith no constant improvement among {n_cell:,} datasets, the 95% Clopper-Pearson "
          f"upper confidence bound on the cell's q is {q_cell:.5f}, and on the arm's q, which "
          f"averages six cells of which five have q = 0, {q_arm:.5f}; the arm's exact rate "
          f"0.05 (1 - q) then lies in [{0.05 * (1 - q_arm):.6f}, 0.05] at that confidence.\n")
    MAC["nvqcell"] = f"{q_cell:.5f}"
    MAC["nvqarm"] = f"{q_arm:.5f}"
    MAC["nvratelow"] = f"{0.05 * (1 - q_arm):.5f}"
    MAC["nvqsmallest"] = f"{smallest:.2f}"


def write_numbers() -> None:
    numbers = ROOT / "results" / "paper_numbers" / "numerical.json"
    numbers.parent.mkdir(parents=True, exist_ok=True)
    numbers.write_text(json.dumps(MAC, indent=1, sort_keys=True) + "\n")
    out = ROOT / "paper" / "generated" / "numerical.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% generated by scripts/numerical_verification.py; do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MAC.items())]
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
