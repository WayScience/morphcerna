#!/bin/bash
# Freeze every focus prediction before scoring the independent z-sweep.
set -euo pipefail
umask 077
root=${1:?Provide staged defocus inputs}
full=${2:?Provide verified pilot run}
fit=${3:?Provide verified correction run}
prior=${4:?Provide verified pointer run}
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
cd "$root"
sha256sum --quiet -c staged.sha256
if [[ ! -f "$HOME/morphcerna/lsfm-test-small.zip" ]]; then
  timeout 3600 curl -sSL --fail -C - -o "$HOME/morphcerna/lsfm-test-small.zip" \
    "https://ndownloader.figshare.com/files/33282863"
  md5sum "$HOME/morphcerna/lsfm-test-small.zip"
fi
if [[ -f panel/panel.json && -f panel/inputs.npz && -f panel/test_small.zip ]]; then
  printf '%s prepare-reuse\n' "$(date -u +%FT%TZ)"
else
  rm -rf panel
  mkdir -p panel
  ln -f "$HOME/morphcerna/lsfm-test-small.zip" panel/test_small.zip
fi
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
PYTHONPATH="$PYTHONPATH:$EXTRA_SITE" run 120 pytest -q -o addopts='' --tb=short tests
if [[ -f panel/inputs.npz && -f panel/panel.json ]]; then
  printf '%s prepare-reuse\n' "$(date -u +%FT%TZ)"
else
  run 3600 experiments.lsfm_focus prepare panel panel/test_small.zip
fi
if [[ -f panel/pointer-cache.npz ]]; then
  printf '%s capture-reuse\n' "$(date -u +%FT%TZ)"
else
  run 900 experiments.pointer_tuning capture --adapter "$prior/adapter" --upstream "$prior/upstream" --threads "$SLURM_CPUS_PER_TASK" --base "$full/weights/qwen" --batch-size 12 --inputs panel/inputs.npz --output panel/pointer-cache.npz
fi
run 300 experiments.pointer_tuning predict --adapter "$prior/adapter" --upstream "$prior/upstream" --threads "$SLURM_CPUS_PER_TASK" --cache panel/pointer-cache.npz --inputs panel/inputs.npz --artifact "$prior/fit" --objective original --output panel/kev-pointer.npz
for arm in fixed lightgbm catboost tabpfn; do
  timeout 200 "$full/tabular-env/bin/python" -u -m experiments.lsfm_focus predict panel "$full/benchmark/models" "$arm" --checkpoint "$full/benchmark/tabpfn-v2-classifier-v2_default.ckpt"
done
run 120 experiments.lsfm_focus freeze panel "$fit/correction.json" "$digest"
run 120 experiments.lsfm_focus score panel panel/metrics.json
run 120 experiments.lsfm_focus score panel replay-metrics.json
cmp panel/metrics.json replay-metrics.json
(cd panel && sha256sum *.json *.npz > outputs.sha256 && sha256sum --quiet -c outputs.sha256)
