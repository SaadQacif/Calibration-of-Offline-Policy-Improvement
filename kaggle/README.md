# Optional GPU workflow for the development parts (archived)

This workflow is optional and archived: every part it covers has been computed, and the results
reported in the repository do not depend on it. It is kept because it is one of the two ways the
development parts were produced, and because it reruns them on a GPU if wanted.
`rl_a_gpu_runs.ipynb` runs the parts of the development study listed in
(`offcal.parts.REMAINING`: the linear family L1 at five behaviour mixes, the eighteen ablation
parts and the calibrated ensemble on four families). Random draws are made on the CPU exactly as
in the CPU runs, and a check of the GPU path against finished CPU results runs first
(`scripts/check_backend.py`), so the rows are those the CPU code gives, to floating-point
rounding.

The repository is private, so the notebook does not download it. It reads it from a private
Kaggle dataset that you upload once; no token or password is needed anywhere.

## What to expect from the GPU

Kaggle retired the P100 on September 15, 2026, so the GPU on offer is the T4 (one or two). The
T4 is built for single precision, NVIDIA's datasheet gives no double-precision figure for it, and
these computations are kept in float64, so the GPU may well be no faster than the CPU. The
notebook therefore measures it: for each kind of part that can use the GPU it times a few
datasets with the GPU and with the CPU workers alone, prints both rates, and runs that kind on
the faster. With two T4s the worker processes take the two GPUs in turn; that changes where the
arithmetic runs and never a random draw.

The gain has a ceiling even with a fast GPU. On the development machine one dataset of L1 takes
3.7 seconds on one core, of which 2.5 seconds are the batched evaluation that the GPU can take;
the rest (drawing posterior kernels and bootstrap resamples, which must stay on the CPU to keep
the draws identical) bounds the speed-up at about three times. The calibrated ensemble spends its
time simulating trajectories on the CPU and gains nothing. With 4 CPU cores, which is what the
development machine also has, a Kaggle session is therefore at best about three times faster for
L1 and the bootstrap-heavy ablations, and no faster for the rest. No GPU timing has been made
yet: the development machine has none.

## Steps

1. On the repository's GitHub page, choose **Code**, then **Download ZIP**.
2. On Kaggle, choose **Create**, then **New Dataset**, upload the ZIP, keep the dataset
   **Private**, and create it.
3. Choose **Create**, then **New Notebook**, then **File**, **Import Notebook**, and upload
   `kaggle/rl_a_gpu_runs.ipynb` from the unzipped download.
4. In the notebook's right-hand panel, choose **Add Input**, then **Your Datasets**, and add the
   dataset from step 2. Set the accelerator to **GPU T4 x2**.
5. Choose **Save Version**, then **Save & Run All (Commit)**. The run continues without the browser
   open and stops cleanly after the `HOURS` setting in the second cell (11 hours by default; sessions are
   reported to end after 12 hours, which Kaggle's own pages did not state when this was written).
6. When the version has finished, open its **Output**. The timing cell's printout says which kinds
   ran on the GPU. The folder `upload/` holds a compressed copy of every finished part, with its
   digest (`.done`) and the hardware it ran on (`.backend`).
7. If the last cell lists parts still to run, open the notebook again, choose **Add Input**, then
   **Notebook Output Files**, add the output of the version that just finished, and repeat step 5.
   The notebook copies the earlier results in and resumes where they stopped.

Kaggle's GPU quota is 30 hours a week, or sometimes more, and resets weekly (Kaggle's
documentation).
