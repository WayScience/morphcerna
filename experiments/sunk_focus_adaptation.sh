#!/bin/bash
# Fit and reload one focus correction per held-out acquisition video.
set -euo pipefail
umask 077
root=${1:?Provide staged run directory}
full=${2:?Provide verified pilot run}
fit=${3:?Provide verified correction run}
prior=${4:?Provide verified pointer run}
arcadia=${5:?Provide verified focus transfer run}
: "${SLURM_JOB_ID:?Run through Slurm}"
cd "$root"
sha256sum --quiet -c staged.sha256
(cd "$fit" && sha256sum --quiet -c outputs.sha256)
(cd "$arcadia/panel" && sha256sum --quiet -c outputs.sha256)
sha256sum --quiet -c "$prior/development.sha256"
export PYTHONPATH="$root:$fit/src:$fit/.venv/lib/python3.11/site-packages:$full/tabular-env/lib/python3.11/site-packages:$prior/test-site"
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
run 60 experiments.focus_adaptation fit "$arcadia/panel" "$arcadia" models \
  "$full/benchmark/kev-input-train.npz" "$fit/probabilities/train.npz"
find models -type f -print0 | sort -z | xargs -0 sha256sum > fit.sha256
sha256sum --quiet -c fit.sha256
run 45 experiments.focus_adaptation evaluate "$arcadia/panel" "$arcadia" result models
run 45 experiments.focus_adaptation evaluate "$arcadia/panel" "$arcadia" replay models
diff -qr result replay
find result -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
sha256sum --quiet -c outputs.sha256
