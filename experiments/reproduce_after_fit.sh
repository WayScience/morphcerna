#!/usr/bin/env bash
# Run only after the fit and its calibration receipt have completed.
set -euo pipefail
if [[ $# -ne 2 && $# -ne 6 ]]; then
  printf 'usage: %s DATA RUN [KEV_PYTHON KEV_BASE KEV_ADAPTER KEV_ARTIFACT]\n' "$0" >&2
  exit 2
fi
DATA=$1
RUN=$2
for model in fixed lightgbm catboost tabpfn; do
  for task in image_qc algorithm_selection parameter_configuration; do
    [[ -s "$RUN/models/$model/$task/metadata.json" ]] || {
      printf 'missing frozen model: %s/%s\n' "$model" "$task" >&2
      exit 1
    }
  done
done
if [[ $# -eq 6 && ! -s "$6/receipt.json" ]]; then
  printf 'missing frozen Kev calibration receipt\n' >&2
  exit 1
fi
uv run --no-sync python -m morphcerna.experiment \
  --seg "$DATA/bbbc039" --qc "$DATA/bbbc006" --split test --out "$RUN/test.jsonl"
if [[ $# -eq 6 ]]; then
  uv run --no-sync python experiments/benchmark.py kev-input "$RUN" --partition test
  predict() {
    local split=$1
    "$KEV_PYTHON" experiments/kev.py predict --base "$KEV_BASE" --adapter "$KEV_ADAPTER" \
      --artifact "$KEV_ARTIFACT" --input "$RUN/kev-input-$split.npz" --out "$RUN/kev-$split.npz"
  }
  KEV_PYTHON=$3 KEV_BASE=$4 KEV_ADAPTER=$5 KEV_ARTIFACT=$6
  predict validation &
  validation_pid=$!
  predict test
  wait "$validation_pid"
  uv run --no-sync python experiments/benchmark.py evaluate "$RUN" --with-kev
else
  uv run --no-sync python experiments/benchmark.py evaluate "$RUN"
fi
