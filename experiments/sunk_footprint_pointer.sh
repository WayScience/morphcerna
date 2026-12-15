#!/bin/bash
# Measure the Kev original pointer's peak memory (all three tasks, one process).
#   sunk_footprint_pointer.sh <stage root>
# The stage root holds src/, experiments/ and kev-pointer.records.json.
set -euo pipefail
umask 077
root=${1:?stage root}
home=$HOME/morphcerna
full=$home/all-models-20261208T223605Z-QmLKKyGV
tuning=$home/pointer-tuning-20261209T182950
cd "$root"
export PYTHONPATH=$root/src:$root
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
out=$root/out-footprint-pointer
mkdir -p "$out"
timeout 1200 "$full/kev-env/bin/python" "$root/experiments/measure_module.py" \
  experiments.kev_pointer predict "$root/kev-pointer.records.json" "$out/pointer.npz" \
  --base "$full/weights/qwen" --adapter "$tuning/adapter" \
  --upstream "$tuning/upstream" --threads 4 \
  --family kev-pointer > "$out/peaks.jsonl"
(cd "$out" && sha256sum peaks.jsonl pointer.npz pointer.json > SHA256SUMS)
echo "=== done" >&2
