#!/bin/bash
set -euo pipefail
umask 077
root=${1:?Provide the fresh run directory}
prior=${2:?Provide the verified comparison directory}
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
export PATH=/usr/bin:/bin HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export UV_HTTP_TIMEOUT=30 UV_HTTP_RETRIES=1 UV_CONCURRENT_DOWNLOADS=4
export UV_LINK_MODE=copy UV_NO_PROGRESS=1 UV_CACHE_DIR="$root/cache"
cd "$root"
sha256sum --quiet -c inputs.sha256
uv="$prior/bin/uv"
bench="$prior/benchmark"
sha256sum --quiet -c development.sha256
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage install
"$uv" venv --python "$prior/kev-env/bin/python" env
timeout 360 "$uv" pip install --python env/bin/python --require-hashes -r requirements.txt
"$uv" pip check --python env/bin/python
"$uv" pip freeze --python env/bin/python > runtime.txt
checkpoint="$root/tabicl-classifier-v2-20260212.ckpt"
run() { timeout 450 env/bin/python -u tabicl_compare.py "$@" --threads "$SLURM_CPUS_PER_TASK"; }
stage fit
run fit "$checkpoint" "$bench/kev-input-train.npz" "$bench/kev-input-validation.npz" fitted
find fitted -type f -print0 | sort -z | xargs -0 sha256sum > fit.sha256
stage validate
run predict "$checkpoint" "$bench/kev-input-train.npz" "$bench/kev-input-validation.npz" validation --fitted fitted
stage evaluate-exposed-pilot
sha256sum --quiet -c test.sha256
run predict "$checkpoint" "$bench/kev-input-train.npz" "$bench/kev-input-test.npz" test --fitted fitted
sha256sum --quiet -c fit.sha256
find validation test -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
stage complete
