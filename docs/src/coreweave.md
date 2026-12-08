# CoreWeave CPU replay

This pilot asks whether the frozen CPU decisions reproduce on Linux x86-64. It is not a new held-out experiment. The local pilot has already exposed these wells and plates. A separate cohort is needed for a new transfer claim.

## Measured replay

On December 8, 2026, CoreWeave SUNK job `260` completed in 96 seconds on one CPU node with four CPUs, 8 GiB of RAM, and no GPU. Slurm recorded a peak batch RSS of 2,125 MiB. The elapsed time includes environment setup, not just scoring.

The real TIFF smoke reproduced all 11 features within tolerance and returned three schema-valid recommendations. All 432 top choices matched the local run across 48 focus fields and 32 segmentation fields. The largest probability difference was `1.11e-16`. All paired segmentation scores also matched, including the validation-selected mix against the fixed recipe. TabPFN and Kev did not run on CoreWeave in this pilot.

| Replayed model | Focus macro F1 | Nuclei instance F1 | Warm focus / algorithm / settings, ms |
| -------------- | -------------: | -----------------: | ------------------------------------: |
| Fixed recipe   |          0.541 |              0.797 |              0.0033 / 0.0028 / 0.0065 |
| LightGBM       |          0.580 |              0.804 |              0.0324 / 0.0266 / 0.0251 |
| CatBoost       |          0.733 |              0.800 |              0.0899 / 0.0808 / 0.0780 |

Warm timings are medians of seven one-row repeats per head. They exclude image features and model load. This single job verifies portability on an exposed cohort. It does not establish a speedup, improvement in accuracy, or performance on a new acquisition.

The private run and its local copy at `runs/coreweave-260/` contain the accounting, logs, prediction arrays, checksums and replay receipt. The local readback verified all eight output checksums and independently rebuilt the paired results from the saved predictions.

## Full fit and comparison

The CPU replay above verified portability without fitting. See the [measured full comparison](coreweave-comparison.md) for the separate run. It refits LightGBM and CatBoost, builds task-specific TabPFN contexts, refits the fixed rule, and trains the three Kev-derived heads and final-layer LoRA. TabPFN uses a frozen external checkpoint, not weight fine-tuning. Kev uses one epoch and validation-only calibration.

Use `experiments/sunk_full_benchmark.sh` in a newly staged private run directory. The script stages the development tables and separate CPU Python environments for the tabular models and Kev. It needs a pinned Linux `uv` executable, hash-locked `tabular.txt`, `torch.txt`, and `kev.txt` requirements, the source snapshot, and a ledger of the pinned upstream Kev model URLs and hashes. Prepare the tabular lock from `uv.lock` without the CUDA Torch wheel and NVIDIA dependencies. Use the same verified CPU Torch wheel for both environments. Compile the Kev requirements separately with hashes. Keep source, dependency, and development hashes in `inputs.sha256`. Keep the test table and its hash in `holdout/`, outside the directory the fitting commands read.

Use the existing audited tables, not newly selected examples. The job freezes and checksums the models before it copies the test table into the benchmark directory. It records model selection separately and selects heads using validation only. The run scores 48 focus fields, 32 algorithm choices, and two conditional configuration choices per segmentation field. The two conditional rows are not two independent fields. The mixed chain uses the predicted algorithm to select its configuration row.

The job archive contains validation and test predictions for every head, the metric receipt, the selected mix, fitted artifacts, the development and test tables, and the failure CSV. The archive does not include the upstream checkpoints. Verify the archive and `fit.sha256`. Then rebuild the comparison from its predictions:

```sh
uv run --locked python -m experiments.verify_comparison BENCHMARK_DIR verification.json
```

The check reconstructs the choice of models on validation and all test metrics. It also reports paired segmentation gains, ties and losses, and a well-resampled interval for the difference in focus macro F1. It refuses incomplete prediction matrices or a split ledger that does not match the source tables. This comparison reuses the original cohort. Treat the results as a compute replication, not an independent accuracy estimate.

## Inputs and checks

- Use the frozen `test.jsonl`, `metrics.json`, native model folders for `fixed`, `lightgbm`, and `catboost`, and a single test TIFF. Do not include development tables. Record hashes for the exact staged source, lockfile, model files, data, and reference predictions.
- Generate one reference NPZ per family on the working baseline runtime. From the project root, run `python experiments/benchmark.py score-family INPUT --partition test --families FAMILY --out INPUT/references/FAMILY.npz`. Use the environment from the frozen run and replace `FAMILY` with each of the three model names. The replay compares the resulting sample-level decisions and scores with the frozen metrics.
- Put the TIFF in `INPUT/smoke/` under its original test ID. The replay first loads this image and runs the fixed model through the public Python API. All feature names must match, and finite feature values must agree within relative tolerance `1e-5` and absolute tolerance `1e-8`. Missing values must remain missing.
- Score all saved test rows without fitting. Require identical top choices, correct sample IDs, and probability agreement within absolute tolerance `1e-6`. Require identical segmentation choices, grid settings and per-field instance F1, plus identical focus macro F1 for each model family.

## Run on SUNK

Follow the site's access rules and the CoreWeave research skills for discovery, preflight, submission, and verification. Use a fresh private directory on approved shared storage. Do not set up the application on the login node. Review quotas, memory and allocation rules separately from reported free space.

The job script is `experiments/sunk_cpu_replay.sh`. It expects a verified Linux uv executable in `bin/uv`, a hash-locked `requirements.txt`, the staged source in `code/`, frozen artifacts in `input/`, and a SHA-256 ledger `inputs.sha256`. Export the requirements from `uv.lock` with `uv export --frozen --no-dev --extra benchmark --no-emit-project`. Omit the complete requirement entries for TabPFN, Torch, Triton, and NVIDIA wheels. The CPU job does not score TabPFN or Kev. The launcher creates a private runtime and checks the staged files again from the allocation.

Send the script and the job directory to `sbatch --test-only` with the intended resource flags before submitting. Use the same flags on the real submission, including a CPU partition, explicit account and QoS, one node, one task, explicit CPU and memory limits, and no GPU requests. Capture the real `--parsable` ID immediately and keep the submission command in the run directory.

Require successful accounting and verify `output/outputs.sha256` before using the results. In `output/replay.json`, confirm the frozen test hash and the row counts. Compare per-field IDs and values with the frozen result. The timings separate model load, warm scoring, batched scoring, and the one-image smoke. Do not divide these measurements by workstation timings and call the result a hardware speedup.
