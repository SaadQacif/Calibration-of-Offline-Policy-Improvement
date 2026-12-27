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
    ("posterior.py", "return int(math.floor(delta * (n_samples + 1) + 1e-9))",
     "return int(math.ceil(delta * (n_samples + 1) - 1e-9))", "rank rounded up"),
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
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    killed = 0
    for fname, old, new, desc in MUTANTS:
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
    print(f"\n{killed} of {len(MUTANTS)} mutants killed")


if __name__ == "__main__":
    main()
