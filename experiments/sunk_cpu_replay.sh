#!/bin/bash
# CPU-only SUNK entry point. Slurm resource requests belong in the submit command.
set -euo pipefail
umask 077
if [[ $# -ne 1 || $1 != /* || ! -d $1 ]]; then
    printf 'Usage: sunk_cpu_replay.sh ABSOLUTE_RUN_DIR\n' >&2
    exit 2
fi
: "${SLURM_JOB_ID:?Run inside a Slurm CPU allocation}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
jobdir=$1
cd "$jobdir"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$jobdir/code/src" PYTHONNOUSERSITE=1
export UV_CACHE_DIR="$jobdir/cache" UV_PYTHON_INSTALL_DIR="$jobdir/python"
export UV_HTTP_TIMEOUT=20 UV_HTTP_RETRIES=1 UV_CONCURRENT_DOWNLOADS=4
export UV_CONCURRENT_INSTALLS=4 UV_LINK_MODE=copy UV_NO_PROGRESS=1
export PATH=/usr/bin:/bin

stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage check-inputs
sha256sum --quiet -c inputs.sha256
findmnt -n -T "$jobdir" -o TARGET,FSTYPE
printf 'Slurm job %s, CPUs %s, machine %s\n' "$SLURM_JOB_ID" "$SLURM_CPUS_PER_TASK" "$(uname -m)"
./bin/uv --version
stage create-runtime
# Use the exact Python minor and patch release from the frozen run.
timeout 210 ./bin/uv venv --python 3.11.13 --managed-python .venv
stage install-pinned-dependencies
timeout 240 ./bin/uv pip install --python .venv/bin/python --no-deps --require-hashes -r requirements.txt
stage frozen-replay
cd code
timeout 120 "$jobdir/.venv/bin/python" -u -m experiments.sunk_replay "$jobdir/input" "$jobdir/output"
cd "$jobdir/output"
set -o noclobber
sha256sum smoke.json replay.json fixed.npz fixed.json lightgbm.npz lightgbm.json catboost.npz catboost.json > outputs.sha256
sha256sum --quiet -c outputs.sha256
stage complete
