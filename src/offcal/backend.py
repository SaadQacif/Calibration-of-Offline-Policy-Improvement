"""Where the batched model evaluations run: numpy (the reference) or PyTorch on a GPU or CPU.

Almost all of the study's time goes into one operation: the exact H-step value of a policy under
each of a batch of B kernels (B = 2,000 for the model bootstrap, M = 1,999 for the posterior;
`offcal.certifiers.batched_values`). Every kernel is still drawn on the CPU by numpy from the
study's seeded generators, so the random draws are identical whatever the backend; only the
arithmetic of the evaluation moves, in float64. Results then agree with the reference to
floating-point rounding (summation order differs), which `tests/test_backend.py` checks.

The backend is chosen by the environment variable OFFCAL_BACKEND, read once per process, so that
worker processes inherit it: "numpy" (default), "torch" (CUDA if available, else CPU),
"torch-cuda" or "torch-cpu". With several GPUs, OFFCAL_N_GPU makes `offcal.parts` give its worker
processes the GPUs in turn.

Whether the GPU is faster depends on the GPU: the evaluation is in float64, and a GPU built for
single precision (such as the T4) is slow at it. `offcal.parts.time_backends` measures both on
the machine at hand, so that each kind of part can use the faster.
"""

from __future__ import annotations

import os
from functools import cache

import numpy as np

VALID = ("numpy", "torch", "torch-cuda", "torch-cpu")


@cache
def name() -> str:
    choice = os.environ.get("OFFCAL_BACKEND", "numpy").strip().lower()
    if choice not in VALID:
        raise ValueError(f"OFFCAL_BACKEND must be one of {VALID}, not {choice!r}")
    return choice


@cache
def device():
    """The torch device of a torch backend; None for numpy."""
    if name() == "numpy":
        return None
    import torch

    if name() == "torch-cuda" or (name() == "torch" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("OFFCAL_BACKEND=torch-cuda but no CUDA device is available")
        # OFFCAL_CUDA_DEVICE spreads worker processes over several GPUs (offcal.parts); the
        # device only changes where the arithmetic runs, never a random draw
        index = int(os.environ.get("OFFCAL_CUDA_DEVICE", "0")) % torch.cuda.device_count()
        return torch.device(f"cuda:{index}")
    torch.set_num_threads(int(os.environ.get("OFFCAL_TORCH_THREADS", "1")))
    return torch.device("cpu")


def describe() -> str:
    """One line naming the backend and device, for logs and result files."""
    if name() == "numpy":
        return "numpy"
    import torch

    d = device()
    label = torch.cuda.get_device_name(d) if d.type == "cuda" else "cpu"
    return f"torch {torch.__version__} on {label}"


def batched_values_torch(kernels: np.ndarray, pair_reward: np.ndarray,
                         entry_reward: np.ndarray | None, rho0: np.ndarray, gamma: float,
                         horizon: int, pis: list[np.ndarray],
                         shared_target: bool = False) -> np.ndarray:
    """J of each policy under each kernel, shape (len(pis), B): the same H-step backward
    induction as the numpy reference, in float64 on the torch device."""
    import torch

    dev = device()
    K = torch.from_numpy(np.ascontiguousarray(kernels, dtype=np.float64)).to(dev)
    c = torch.from_numpy(np.array(pair_reward, dtype=np.float64)).to(dev)
    R = c + K @ torch.from_numpy(np.array(entry_reward, dtype=np.float64)).to(dev) \
        if entry_reward is not None else c.expand(K.shape[:-1])
    start = torch.from_numpy(np.array(rho0, dtype=np.float64)).to(dev)
    out = []
    for pi in pis:
        p = torch.from_numpy(np.array(pi, dtype=np.float64)).to(dev)
        P_pi = torch.einsum("sa,bsat->bst", p, K)
        r_pi = torch.einsum("sa,bsa->bs", p, R)
        v = torch.zeros(r_pi.shape, dtype=torch.float64, device=dev)
        for _ in range(horizon):
            target = v.mean(dim=0).expand(v.shape) if shared_target else v
            v = r_pi + gamma * torch.bmm(P_pi, target.unsqueeze(-1)).squeeze(-1)
        out.append(v @ start)
    return torch.stack(out).cpu().numpy()
