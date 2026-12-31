# ruff: noqa: E501
"""Planted-bug check of the certification code (preregistration §8a).

Each mutant changes one line of src/offcal in a copy of the repository and runs the test suite;
a mutant is "killed" if some test fails. A surviving mutant is either a gap in the tests or an
equivalent change; each survivor is examined by hand and recorded in docs/anchors.md.

Usage: python scripts/mutation_check.py [--python PATH]
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MUTANTS = [
    ("certifiers.py", "out[i] = x[k - 1]", "out[i] = x[k]", "order statistic off by one"),
    ("posterior.py", "k = math.floor(Fraction(repr(float(delta))) * (n_samples + 1))",
     "k = math.ceil(Fraction(repr(float(delta))) * (n_samples + 1))", "rank rounded up"),
    ("certifiers.py", "se = x.std(ddof=1) / np.sqrt(m)", "se = x.std(ddof=0) / np.sqrt(m)",
     "t bound with biased variance"),
    ("certifiers.py", "stats.t.ppf(1.0 - np.asarray(deltas), m - 1) * se",
     "stats.norm.ppf(1.0 - np.asarray(deltas)) * se", "t quantile replaced by normal"),
    ("certifiers.py", "x = w * g - g", "x = w * g", "HCOPE drops the behaviour return"),
    ("certifiers.py", "7.0 * log / (3.0 * (m - 1))", "7.0 * log / (3.0 * m)",
     "Maurer-Pontil second term"),
    ("certifiers.py", "c_best = float(CLIP_GRID[int(np.argmax(predicted))])",
     "c_best = float(CLIP_GRID[int(np.argmin(predicted))])", "clip level chosen to minimise"),
    ("certifiers.py", "select, rest = slice(0, k), slice(k, None)",
     "select, rest = slice(0, k), slice(0, None)", "clip selection data reused"),
    ("certifiers.py", "wis = np.where(tot > 0, (W * G).sum(axis=1) / np.where(tot > 0, tot, 1.0), -np.inf)",
     "wis = np.where(tot > 0, (W * G).sum(axis=1) / np.where(tot > 0, tot, 1.0), 0.0)",
     "empty WIS resample counted as zero"),
    ("certifiers.py", "P[b, s, a, s] = 1.0", "P[b, s, a, 0] = 1.0", "unseen pairs jump to state 0"),
    ("certifiers.py", "v = r_pi + problem.gamma * np.einsum(\"bst,bt->bs\", P_pi, target)",
     "v = r_pi + np.einsum(\"bst,bt->bs\", P_pi, target)", "batched values drop the discount"),
    ("certifiers.py", "counts = transition_counts(data, problem.n_states, problem.n_actions)\n        K = sample_posterior_kernels",
     "counts = transition_counts(cert, problem.n_states, problem.n_actions)\n        K = sample_posterior_kernels",
     "posterior on the certification split only"),
    ("certifiers.py", "return d.mean() - stats.norm.ppf(1.0 - np.asarray(deltas)) * d.std(ddof=1)",
     "return d.mean() - stats.norm.ppf(1.0 - np.asarray(deltas)) * d.std(ddof=1) / np.sqrt(d.size)",
     "ensemble spread divided by root K"),
    ("certifiers.py", "eps = np.minimum(radius / 2.0, 1.0 - p[..., 0])",
     "eps = np.minimum(radius, 1.0 - p[..., 0])", "L1 worst case moves the full radius"),
    ("certifiers.py", "+ n_states * np.log(2.0))", ")", "Weissman radius without the 2^S term"),
    ("certifiers.py", "return np.where(counts_sa > 0, np.minimum(r, 2.0), 2.0)",
     "return np.where(counts_sa > 0, np.minimum(r, 2.0), 0.0)", "unvisited pairs get radius 0"),
    ("certifiers.py", "hi = self._robust_value(problem, p_hat, radius, u, problem.pi_b, pessimistic=False)",
     "hi = self._robust_value(problem, p_hat, radius, u, problem.pi_b, pessimistic=True)",
     "robust bound uses the worst case for the baseline too"),
    ("trackb.py", "trusted = (counts_sa > n_wedge if strict else counts_sa >= n_wedge) & valid",
     "trusted = (counts_sa >= n_wedge if strict else counts_sa > n_wedge) & valid",
     "SPIBB bootstrapping rules swapped"),
    ("trackb.py", "return 4.0 * v_max / (1.0 - problem.gamma) * np.sqrt(2.0 / n_wedge * log)",
     "return 4.0 * v_max * np.sqrt(2.0 / n_wedge * log)", "zeta without 1/(1 - gamma)"),
    ("trackb.py", "base = np.where(trusted, 0.0, pi_b)", "base = np.where(trusted, pi_b, 0.0)",
     "SPIBB keeps baseline mass on trusted actions"),
    ("benchmark.py", "floor = problem.reward_lo / (1.0 - problem.gamma)",
     "floor = problem.reward_hi / (1.0 - problem.gamma)", "untried pairs valued optimistically"),
    ("runner.py", "miss = np.array([bound(r) > r[\"delta_true\"] for r in rs])",
     "miss = np.array([bound(r) >= r[\"delta_true\"] for r in rs])", "bound miss counts ties"),
    ("runner.py", "fill = -np.inf if failures == \"no_claim\" else np.inf",
     "fill = np.inf if failures == \"no_claim\" else np.inf", "failures counted as claims"),
    # added for the confirmatory protocol (v1.0)
    ("benchmark.py", "return np.where(tried_valid.any(axis=1, keepdims=True), tried_valid, problem.valid)",
     "return problem.valid", "candidate may pick an untried action at a tie"),
    ("heldout.py", "rng = dataset_rng(stream, seed, 1)\n    return rng.dirichlet(np.ones(3), size=15)",
     "rng = dataset_rng(stream, seed)\n    return rng.dirichlet(np.ones(3), size=15)",
     "G4 policy drawn from the transitions' stream"),
    ("confirmatory.py", "        return False\n    changed = ", "        return True\n    changed = ",
     "held-out arms served without the freeze tag"),
    ("confirmatory.py", "return 1000 * (len(N_GRID) * eps_index + n_index) + replicate",
     "return 1000 * (eps_index + n_index) + replicate", "G4 draws shared between cells"),
    ("confirmatory.py", "    if sorted(names) != sorted(METHODS) or len(set(names)) != len(names):",
     "    if not set(names) <= set(METHODS):", "rows with a missing or repeated method accepted"),
    ("confirmatory.py", "    for k in (\"canonical\", \"bytes_sha256\", \"config_sha256\", \"protocol_sha256\"):",
     "    for k in (\"canonical\", \"bytes_sha256\", \"protocol_sha256\"):",
     "marker not bound to the configuration"),
    ("confirmatory.py", "        elif i != len(order) - 1:", "        elif False:",
     "incomplete dataset inside a part accepted"),
    ("confirmatory.py", "        if host == socket.gethostname() and not _alive(int(pid)):",
     "        if True:", "a live writer's lock taken over"),
    ("confirmatory.py", "draw = replicate // (R // DRAWS)", "draw = replicate % DRAWS",
     "G3 draws not those of the coverage table"),
    ("confirmatory.py", "if _base(arm) in CALIBRATED_ARMS and cstar >= LOW_COVERAGE:",
     "if _base(arm) in CALIBRATED_ARMS and cstar > LOW_COVERAGE:",
     "method 12 skips datasets at the coverage threshold"),
    ("confirmatory.py", "if _base(arm) in CALIBRATED_ARMS and cstar >= LOW_COVERAGE:",
     "if _base(arm)[:2] in (\"G2\", \"G3\", \"G4\") and cstar >= LOW_COVERAGE:",
     "method 12 also run on the misspecified arms"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--start", type=int, default=0, help="first mutant to run (0-based)")
    ap.add_argument("--stop", type=int, default=None, help="mutant to stop before")
    args = ap.parse_args()
    killed = 0
    todo = MUTANTS[args.start:args.stop]
    for fname, old, new, desc in todo:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "results", "*.pyc"))
            path = work / "src" / "offcal" / fname
            text = path.read_text()
            if text.count(old) != 1:
                raise SystemExit(f"mutant site not unique or missing: {desc}")
            path.write_text(text.replace(old, new))
            r = subprocess.run([args.python, "-m", "pytest", "-q", "-x", "-o", "addopts=",
                                "-p", "no:cacheprovider"], cwd=work, capture_output=True,
                               text=True, env={**os.environ, "PYTHONPATH": str(work / "src")})
            ok = r.returncode != 0
            killed += ok
            print(f"{'killed  ' if ok else 'SURVIVED'} {fname:14s} {desc}", flush=True)
    print(f"\n{killed} of {len(todo)} mutants killed")


if __name__ == "__main__":
    main()
