#!/bin/bash
# Train on two sources and score the third. Both transfer panels are exposed.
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
(cd "$fit" && sha256sum --quiet -c outputs.sha256)
sha256sum --quiet -c "$pointer/development.sha256"
for panel in "$aits" "$kromp"; do
  (cd "$panel" && sha256sum --quiet -c outputs.sha256)
done
export PYTHONPATH="$root:$fit/src:$fit/.venv/lib/python3.11/site-packages:$full/tabular-env/lib/python3.11/site-packages:$pointer/test-site"
export PATH="$fit/.venv/bin:$full/bin:$PATH" UV_NO_SYNC=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
run() {
  local limit=$1 module=$2
  shift 2
  printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$module" "${1:-}"
  timeout "$limit" "$full/kev-env/bin/python" -u -m "$module" "$@"
}
run 60 pytest -q -o addopts='' --tb=short tests
bench="$full/benchmark"
for name in aits kromp; do
  if [[ $name == aits ]]; then
    target=$aits; target_predictions=$aits/predictions; dataset=Aitslab-bioimaging1
    extra=$kromp; extra_predictions=$kromp
  else
    target=$kromp; target_predictions=$kromp; dataset=S-BSST265
    extra=$aits; extra_predictions=$aits/predictions
  fi
  run 45 experiments.pointer_multisource fit \
    --pilot "$bench/train.jsonl" "$bench/kev-input-train.npz" "$fit/probabilities/train.npz" \
    --extra "$extra/oracle.json" "$extra/inputs.npz" "$extra_predictions/kev-pointer.npz" \
    "$name-model.json"
  sha256sum "$name-model.json" > "$name-fit.sha256"
  io=("$name-model.json" "$target/panel.json" "$target/inputs.npz" "$target_predictions/kev-pointer.npz" "$name")
  run 45 experiments.pointer_multisource freeze "${io[@]}" --dataset "$dataset"
  run 45 experiments.pointer_multisource score "${io[@]}" "$target/oracle.json" "$target_predictions"
  sha256sum --quiet -c "$name-fit.sha256"
done
find aits kromp -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
sha256sum --quiet -c outputs.sha256
