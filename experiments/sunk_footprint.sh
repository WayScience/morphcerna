#!/bin/bash
# Measure storage and peak memory for the CPU models (everything but Mitra).
#   sunk_footprint.sh <stage root>
# The stage root holds src/, experiments/, out/pilot-inputs.npz and
# kev-pointer.records.json.
set -euo pipefail
umask 077
root=${1:?stage root}
home=$HOME/morphcerna
full=$home/all-models-20261208T223605Z-QmLKKyGV
bench=$full/benchmark
fa=$home/foundation-arms.c1YbU9aX
tabicl=$home/tabicl-20261209T030441Z
foundation_py=$fa/foundation-env/bin/python
tabicl_py=$tabicl/env/bin/python
cd "$root"
export PYTHONPATH=$root/src:$root
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# Fitted pickles must load without downloading anything.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
out=$root/out-footprint
mkdir -p "$out"
tasks="image_qc algorithm_selection parameter_configuration"

echo "=== sizes" >&2
"$foundation_py" -m experiments.model_footprint sizes "$home" "$out/sizes.json"
"$tabicl_py" -m experiments.model_footprint weights-only "$home" "$out/tabicl-weights.json" \
  "${tabicl#"$home"/}/tabicl-classifier-v2-20260212.ckpt" \
  "${tabicl#"$home"/}/fitted/image_qc/best.ckpt" \
  "${tabicl#"$home"/}/fitted/algorithm_selection/best.ckpt"

echo "=== peak memory: tabular arms" >&2
for family in tabdpt realmlp tabm; do
  for task in $tasks; do
    timeout 600 "$foundation_py" -m experiments.model_footprint peak "$family" "$task" \
      --inputs "$root/out/pilot-inputs.npz" --models "$fa/models" >> "$out/peaks.jsonl"
  done
done

echo "=== peak memory: TabICL" >&2
for family in tabicl-pretrained tabicl-finetuned; do
  for task in $tasks; do
    timeout 900 "$tabicl_py" -m experiments.model_footprint peak "$family" "$task" \
      --checkpoint "$tabicl/tabicl-classifier-v2-20260212.ckpt" --fitted "$tabicl/fitted" \
      --train "$bench/kev-input-train.npz" --query "$bench/kev-input-test.npz" \
      >> "$out/peaks.jsonl"
  done
done

(cd "$out" && sha256sum sizes.json tabicl-weights.json peaks.jsonl > SHA256SUMS)
echo "=== done" >&2
