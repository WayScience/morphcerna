#!/bin/bash
# Run the shipped AutoSegment selector as a frozen baseline on one panel.
set -euo pipefail
umask 077
root=${1:?Provide staged run directory}
module=${2:?Provide panel module name}
full=${3:?Provide full pilot run}
fit=${4:-$HOME/morphcerna/pointer-residual.IJbVnkz4}
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
cd "$root"
sha256sum --quiet -c staged.sha256
export PYTHONPATH="$root:$fit/src:$fit/.venv/lib/python3.11/site-packages:$full/tabular-env/lib/python3.11/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
archive=$(find "$root" -maxdepth 1 -name "dataset.zip" | head -1 || true)
arch=${archive:?dataset.zip must be staged in the run root}
read -r expected _ < <(sha256sum "$arch")
printf '%s autosegment %s\n' "$(date -u +%FT%TZ)" "$module"
timeout 12600 "$full/kev-env/bin/python" -u -m experiments.autosegment_baseline panel "$module" "$arch" "$expected" "$root/panel" --channel "${5:-}"
(cd "$root/panel" && sha256sum autosegment.json > autosegment.sha256 && sha256sum --quiet -c autosegment.sha256)
