#!/bin/bash
# Score untouched HeLaCytoNuc training fields without fitting or selecting any model.
set -euo pipefail
umask 077
root=${1:?Provide staged run directory}
full=${2:?Provide full pilot run}
fit=${3:?Provide frozen correction run}
prior=${4:?Provide frozen original pointer run}
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
cd "$root"
sha256sum --quiet -c staged.sha256
(cd "$fit" && sha256sum --quiet -c fit.sha256)
read -r digest _ < "$fit/fit.sha256"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$root:$fit:$fit/src"
export EXTRA_SITE="$full/tabular-env/lib/python3.11/site-packages:$prior/test-site"
run() {
  local limit=$1 module=$2
  shift 2
  printf '%s Stage: %s %s\n' "$(date -u +%FT%TZ)" "$module" "${1:-}"
  timeout "$limit" "$full/kev-env/bin/python" -u -c 'import os,runpy,sys; sys.path.extend(os.environ["EXTRA_SITE"].split(os.pathsep)); runpy.run_module(sys.argv.pop(1),run_name="__main__")' "$module" "$@"
}
run 120 pytest -q -o addopts='' --tb=short tests/test_helacytonuc_transfer.py
bench="$full/benchmark/models"
for arm in fixed lightgbm catboost; do
  for task in algorithm_selection parameter_configuration; do
    find "$bench/$arm/$task" -type f -print0
  done
done | sort -z | xargs -0 sha256sum > baselines.sha256
run 2400 experiments.helacytonuc_transfer prepare panel dataset.zip
run 5400 experiments.pointer_tuning capture --adapter "$prior/adapter" --upstream "$prior/upstream" --base "$full/weights/qwen" --batch-size 12 --threads "$SLURM_CPUS_PER_TASK" --inputs panel/inputs.npz --output panel/pointer-cache.npz
run 120 experiments.pointer_tuning predict --adapter "$prior/adapter" --upstream "$prior/upstream" --cache panel/pointer-cache.npz --inputs panel/inputs.npz --artifact "$prior/fit" --objective original --output panel/kev-pointer.npz --threads "$SLURM_CPUS_PER_TASK"
for arm in fixed lightgbm catboost; do
  run 60 experiments.transfer predict-tabular panel "$bench" "$arm"
done
sha256sum --quiet -c baselines.sha256
run 60 experiments.helacytonuc_transfer freeze panel "$fit/correction.json" "$digest"
run 5400 experiments.helacytonuc_transfer score panel dataset.zip
(cd panel && sha256sum inputs.npz panel.json *.npz *.json | LC_ALL=C sort -u > outputs.sha256 && sha256sum --quiet -c outputs.sha256)
