#!/bin/bash
# Run the original-pointer tuning pilot on a bounded SUNK CPU allocation.
set -euo pipefail
umask 077
root=${1:?Provide the fresh run directory}
prior=${2:?Provide the verified full benchmark directory}
resume=${3:-}
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
export PATH=/usr/bin:/bin HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export UV_HTTP_TIMEOUT=25 UV_HTTP_RETRIES=1 UV_NO_PROGRESS=1 UV_CACHE_DIR="$root/uv-cache"
cd "$root"
sha256sum --quiet -c staged.sha256
sha256sum --quiet -c development.sha256
bench="$prior/benchmark"
kev="$prior/kev-env/bin/python"
export PYTHONPATH="$root:$prior/code/src"
export POINTER_TABULAR_SITE="$prior/tabular-env/lib/python3.11/site-packages"
export POINTER_TEST_SITE="$root/test-site"
run() {
  local limit=$1 module=$2
  shift 2
  timeout "$limit" "$kev" -u -c 'import os,runpy,sys; sys.path.extend([os.environ["POINTER_TABULAR_SITE"], os.environ["POINTER_TEST_SITE"]]); runpy.run_module(sys.argv.pop(1),run_name="__main__")' "$module" "$@"
}
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
stage tests
bash -n experiments/sunk_pointer_tuning.sh
# Check staged runtime imports before spending time capturing model features.
run 55 experiments.pointer_tuning_readback --help >/dev/null
timeout 100 "$prior/bin/uv" pip install --python "$kev" --target "$POINTER_TEST_SITE" 'pytest==8.3.5'
run 90 pytest -q -o addopts='' tests/test_pointer_tuning.py tests/test_kev_pointer.py
stage setup
# Transfer the shallow repository together with its shallow boundary metadata.
mkdir upstream
tar -xf kev-source.tar.gz -C upstream
git -C upstream rev-parse --verify HEAD
# The loader validates the pinned weights without reading any project records.
mkdir adapter cache
cp "$prior"/weights/adapter/{adapter_config.json,adapter_model.safetensors} adapter/
cp head.pt adapter/
opts=(--adapter "$root/adapter" --upstream "$root/upstream" --threads "$SLURM_CPUS_PER_TASK")
capture() { run "$1" experiments.pointer_tuning capture "${opts[@]}" --base "$prior/weights/qwen" --batch-size 12 --inputs "$2" --output "$3"; }
if [[ -n "$resume" ]]; then
  stage restore-fit
  # Only the runner and readback code may differ from the fit inputs.
  training_manifest() {
    awk '$2 !~ /(^|\/)(sunk_pointer_tuning.sh|pointer_tuning_readback.py|benchmark.py|verify_comparison.py)$/' "$1" | LC_ALL=C sort -k2
  }
  cmp <(training_manifest staged.sha256) <(training_manifest "$resume/staged.sha256")
  cmp development.sha256 "$resume/development.sha256"
  cp "$resume"/cache/{smoke,train,validation}.{npz,json} cache/
  cp -r "$resume/fit" .
  cp "$resume/fit.sha256" .
else
  stage real-input-smoke
  capture 100 "$root/smoke.npz" "$root/cache/smoke.npz"
  stage capture-train
  capture 500 "$bench/kev-input-train.npz" "$root/cache/train.npz"
  stage capture-validation
  capture 220 "$bench/kev-input-validation.npz" "$root/cache/validation.npz"
  stage fit
  run 180 experiments.pointer_tuning fit "${opts[@]}" --run "$bench" --train "$bench/train.jsonl" --validation "$bench/validation.jsonl" --cache "$root/cache" --output "$root/fit" --epochs 4 --lr 0.00002
  find fit -type f -print0 | sort -z | xargs -0 sha256sum > fit.sha256
fi
sha256sum --quiet -c fit.sha256
stage reload
mkdir validation
for arm in original hard utility; do
  run 55 experiments.pointer_tuning predict "${opts[@]}" --cache "$root/cache/validation.npz" --inputs "$bench/kev-input-validation.npz" --artifact "$root/fit" --objective "$arm" --output "$root/validation/$arm.npz"
done
run 55 experiments.pointer_tuning_readback validation "$bench/validation.jsonl" "$root" "$bench"
if [[ -f exposed.sha256 ]]; then
  stage capture-exposed-test
  sha256sum --quiet -c exposed.sha256
  capture 240 "$bench/kev-input-test.npz" "$root/cache/test.npz"
  mkdir test
  for arm in original hard utility; do
    run 55 experiments.pointer_tuning predict "${opts[@]}" --cache "$root/cache/test.npz" --inputs "$bench/kev-input-test.npz" --artifact "$root/fit" --objective "$arm" --output "$root/test/$arm.npz"
  done
  run 55 experiments.pointer_tuning_readback test "$bench/test.jsonl" "$root" "$bench"
fi
sha256sum --quiet -c fit.sha256
outputs=(cache fit validation)
if [[ -d test ]]; then outputs+=(test); fi
find "${outputs[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > outputs.sha256
sha256sum --quiet -c outputs.sha256
stage complete
