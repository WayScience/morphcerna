#!/bin/bash
# Fit on pilot development only, then replay frozen diagnostic panels.
set -euo pipefail
umask 077
root=${1:?Provide staged run directory}
full=${2:?Provide verified pilot run}
fit=${3:?Provide verified correction run}
pointer=${4:?Provide verified pointer run}
aits=${5:?Provide verified Aitslab panel}
kromp=${6:?Provide verified Kromp panel}
: "${SLURM_JOB_ID:?Run through Slurm}"
cd "$root"
sha256sum --quiet -c staged.sha256
(cd "$fit" && sha256sum --quiet -c fit.sha256 && sha256sum --quiet -c outputs.sha256)
sha256sum --quiet -c "$pointer/development.sha256"
export PYTHONPATH="$root:$fit:$fit/src"
export EXTRA_SITE="$full/tabular-env/lib/python3.11/site-packages:$pointer/test-site"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
run() {
  local limit=$1 module=$2
  shift 2
  timeout "$limit" "$full/kev-env/bin/python" -u -c 'import os,runpy,sys; sys.path.extend(os.environ["EXTRA_SITE"].split(os.pathsep)); runpy.run_module(sys.argv.pop(1),run_name="__main__")' "$module" "$@"
}
run 45 pytest -q -o addopts='' tests/test_pointer_chain.py tests/test_pointer_residual.py
bench="$full/benchmark"
run 60 experiments.pointer_chain fit "$bench" "$fit/probabilities" chain.json
sha256sum chain.json > fit.sha256
sha256sum --quiet -c "$pointer/exposed.sha256"
for split in validation test; do
  io=(chain.json "$bench/kev-input-$split.npz" "$fit/probabilities/$split.npz" "$split")
  run 45 experiments.pointer_chain freeze "${io[@]}"
  run 45 experiments.pointer_chain score "${io[@]}" "$bench/$split.jsonl" --scope "$split" \
    --baseline correction "$fit/$split/residual.npz" \
    --baseline fixed "$bench/predictions/fixed-$split.npz" \
    --baseline lightgbm "$bench/predictions/lightgbm-$split.npz" \
    --baseline catboost "$bench/predictions/catboost-$split.npz"
done
for name in aits kromp; do
  if [[ $name == aits ]]; then
    panel=$aits
    ref=$panel/predictions
  else
    panel=$kromp
    ref=$panel
  fi
  (cd "$panel" && sha256sum --quiet -c outputs.sha256)
  io=(chain.json "$panel/inputs.npz" "$ref/kev-pointer.npz" "$name")
  run 45 experiments.pointer_chain freeze "${io[@]}"
  run 45 experiments.pointer_chain score "${io[@]}" "$panel/oracle.json" --scope external-diagnostic \
    --panel "$panel/panel.json" --baseline fixed "$ref/fixed.npz" \
    --baseline lightgbm "$ref/lightgbm.npz" --baseline catboost "$ref/catboost.npz"
done
sha256sum --quiet -c fit.sha256
find validation test aits kromp -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
sha256sum --quiet -c outputs.sha256
