# Running the remaining parts on Kaggle

`rl_a_gpu_runs.ipynb` runs the parts of the development study that are still missing
(`offcal.parts.REMAINING`: the linear family L1 at five behaviour mixes, the eighteen ablation
parts and the calibrated ensemble on four families) with the batched model evaluations on a GPU.
Random draws are made on the CPU exactly as in the CPU runs, and a check against finished CPU
results runs first (`scripts/check_backend.py`), so the rows are those the CPU code gives, to
floating-point rounding.

The repository is private, so the notebook does not download it. It reads it from a private
Kaggle dataset that you upload once; no token or password is needed anywhere.

## Steps

1. On the repository's GitHub page, choose **Code**, then **Download ZIP**.
2. On Kaggle, choose **Create**, then **New Dataset**, upload the ZIP, keep the dataset
   **Private**, and create it.
3. Choose **Create**, then **New Notebook**, then **File**, **Import Notebook**, and upload
   `kaggle/rl_a_gpu_runs.ipynb` from the unzipped download.
4. In the notebook's right-hand panel, choose **Add Input**, then **Your Datasets**, and add the
   dataset from step 2. Under **Session options**, set the accelerator to **GPU P100**. The
   computations are in float64, and NVIDIA rates the P100 at 4.7 TFLOPS in double precision with
   732 GB/s of memory bandwidth, while the T4's datasheet gives no double-precision figure and
   300 GB/s.
5. Choose **Save Version**, then **Save & Run All (Commit)**. The run continues without the browser
   open and stops cleanly after the `HOURS` setting in the second cell (11 hours by default).
6. When the version has finished, open its **Output**. The folder `upload/` holds a compressed
   copy of every finished part, with its digest (`.done`) and the hardware it ran on
   (`.backend`).
7. If the last cell lists parts still to run, open the notebook again, choose **Add Input**, then
   **Notebook Output Files**, add the output of the version that just finished, and repeat step 5.
   The notebook copies the earlier results in and resumes where they stopped.

## What it uses

Kaggle's own documentation gives a GPU quota of 30 hours a week, or sometimes more, that resets
weekly. The run time on a P100 has not been measured: the development machine has no GPU. On its
CPU the batched evaluation is two thirds of the time per dataset of L1, and the calibrated
ensemble, which simulates trajectories, does not use the GPU at all and runs on the CPU workers.
