"""offcal.backend: the PyTorch path gives numpy's values on the same kernels (run where torch is
installed; CI runs it in its own job with the CPU build of torch)."""

import os
import subprocess
import sys

import numpy as np
import pytest

from offcal import backend
from offcal.benchmark import make_problem
from offcal.certifiers import batched_values
from offcal.coverage import behaviour_policy, reference_policy
from offcal.families import f2
from offcal.posterior import sample_posterior_kernels

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("shared", [False, True])
def test_torch_values_equal_numpy_values(shared, monkeypatch):
    m = f2()  # has entry rewards, so the expected-reward path is exercised
    pi_b = behaviour_policy(reference_policy(m)[0], m, 0.5)
    pr = make_problem(m, pi_b)
    counts = np.random.default_rng(0).integers(0, 5, size=(36, 4, 36))
    K = sample_posterior_kernels(counts, 1.0, 64, np.random.default_rng(1))
    pis = [pi_b, np.full((36, 4), 0.25)]
    ref = batched_values(K, pr, pis, shared)
    monkeypatch.setenv("OFFCAL_BACKEND", "torch-cpu")
    backend.name.cache_clear()
    backend.device.cache_clear()
    try:
        got = batched_values(K, pr, pis, shared)
    finally:
        monkeypatch.setenv("OFFCAL_BACKEND", "numpy")
        backend.name.cache_clear()
        backend.device.cache_clear()
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_unknown_backend_is_refused(monkeypatch):
    monkeypatch.setenv("OFFCAL_BACKEND", "tpu")
    backend.name.cache_clear()
    with pytest.raises(ValueError, match="OFFCAL_BACKEND"):
        backend.name()
    monkeypatch.setenv("OFFCAL_BACKEND", "numpy")
    backend.name.cache_clear()


def test_backend_check_passes_on_torch_cpu():
    env = dict(os.environ, OFFCAL_BACKEND="torch-cpu", OFFCAL_TORCH_THREADS="2",
               PYTHONPATH="src")
    r = subprocess.run([sys.executable, "scripts/check_backend.py"], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout
