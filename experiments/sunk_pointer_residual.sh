#!/bin/bash
# Fit and reload small corrections using the verified frozen Kev caches.
set -euo pipefail
umask 077
root=${1:?Provide the run directory}
prior=${2:?Provide the verified pointer readback directory}
full=${3:?Provide the verified full benchmark directory}
: "${SLURM_JOB_ID:?Run through Slurm}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
cd "$root"
sha256sum --quiet -c staged.sha256
(cd "$prior" && sha256sum --quiet -c outputs.sha256)
sha256sum --quiet -c "$prior/development.sha256"
export PYTHONPATH="$root:$full/code/src"
export EXTRA_SITE="$full/tabular-env/lib/python3.11/site-packages:$prior/test-site"
run() {
  local limit=$1 module=$2
  shift 2
  timeout "$limit" "$full/kev-env/bin/python" -u -c 'import os,runpy,sys; sys.path.extend(os.environ["EXTRA_SITE"].split(os.pathsep)); runpy.run_module(sys.argv.pop(1),run_name="__main__")' "$module" "$@"
}
run 60 pytest -q -o addopts='' tests/test_pointer_residual.py tests/test_pointer_tuning.py
bench="$full/benchmark"
mkdir probabilities
run 45 experiments.pointer_tuning predict --adapter "$prior/adapter" --upstream "$prior/upstream" --cache "$prior/cache/train.npz" --inputs "$bench/kev-input-train.npz" --artifact "$prior/fit" --objective original --output probabilities/train.npz --threads 1
cp "$prior/validation/original.npz" probabilities/validation.npz
run 45 experiments.pointer_residual fit --benchmark "$bench" --prior probabilities --output correction.json
sha256sum correction.json > fit.sha256
run 45 experiments.pointer_residual evaluate --benchmark "$bench" --prior probabilities --artifact correction.json --split validation --output validation
# Do not stage the exposed test predictions until after the artifact is frozen.
sha256sum --quiet -c "$prior/exposed.sha256"
cp "$prior/test/original.npz" probabilities/test.npz
run 45 experiments.pointer_residual evaluate --benchmark "$bench" --prior probabilities --artifact correction.json --split test --output test
sha256sum --quiet -c fit.sha256
find probabilities validation test -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
sha256sum --quiet -c outputs.sha256
