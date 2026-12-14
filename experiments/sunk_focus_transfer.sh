#!/bin/bash
# Freeze every focus prediction before reading the external ratings.
set -euo pipefail
umask 077
root=${1:?Provide staged focus inputs}
full=${2:?Provide verified pilot run}
fit=${3:?Provide verified correction run}
prior=${4:?Provide verified pointer run}
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
cd "$root"
sha256sum --quiet -c staged.sha256
(cd "$fit" && sha256sum --quiet -c fit.sha256)
read -r digest _ < "$fit/fit.sha256"
export PYTHONPATH="$root:$fit/src:$fit/.venv/lib/python3.11/site-packages"
export EXTRA_SITE="$full/tabular-env/lib/python3.11/site-packages:$prior/test-site"
export PATH="$fit/.venv/bin:$full/bin:$PATH" UV_NO_SYNC=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
run() {
  local limit=$1 module=$2
  shift 2
  printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$module" "${1:-}"
  timeout "$limit" "$full/kev-env/bin/python" -u -c 'import os,runpy,sys; sys.path.extend(os.environ["EXTRA_SITE"].split(os.pathsep)); runpy.run_module(sys.argv.pop(1),run_name="__main__")' "$module" "$@"
}
PYTHONPATH="$PYTHONPATH:$EXTRA_SITE" run 60 pytest -q -o addopts='' --tb=short tests
run 60 experiments.focus_transfer prepare panel .
opts=(--adapter "$prior/adapter" --upstream "$prior/upstream" --threads "$SLURM_CPUS_PER_TASK")
run 300 experiments.pointer_tuning capture "${opts[@]}" --base "$full/weights/qwen" --batch-size 12 --inputs panel/inputs.npz --output panel/pointer-cache.npz
run 50 experiments.pointer_tuning predict "${opts[@]}" --cache panel/pointer-cache.npz --inputs panel/inputs.npz --artifact "$prior/fit" --objective original --output panel/kev-pointer.npz
for arm in fixed lightgbm catboost tabpfn; do
  timeout 100 "$full/tabular-env/bin/python" -u -m experiments.focus_transfer predict panel "$full/benchmark/models" "$arm" --checkpoint "$full/benchmark/tabpfn-v2-classifier-v2_default.ckpt"
done
run 45 experiments.focus_transfer freeze panel "$fit/correction.json" "$digest"
run 45 experiments.focus_transfer score panel . panel/metrics.json
run 45 experiments.focus_transfer score panel . replay-metrics.json
cmp panel/metrics.json replay-metrics.json
(cd panel && sha256sum *.json *.npz > outputs.sha256 && sha256sum --quiet -c outputs.sha256)
