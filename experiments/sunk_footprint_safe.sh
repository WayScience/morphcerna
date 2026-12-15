#!/bin/bash
# Measure storage and peak memory of RealMLP, TabM and TabDPT from their
# pickle-free files, the same way the pickles were measured.
#   sunk_footprint_safe.sh <stage root> <safe models dir>
set -euo pipefail
umask 077
root=${1:?stage root}
safe=${2:?directory with realmlp/, tabm/ and tabdpt/}
home=$HOME/morphcerna
fa=$home/foundation-arms.c1YbU9aX
py=$fa/foundation-env/bin/python
inputs=$home/pilot-arms-20261214T163314Z/out/pilot-inputs.npz
cd "$root"
export PYTHONPATH=$root/src:$root
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
upstream=$(ls "$HOME"/.cache/huggingface/hub/models--Layer6--TabDPT/snapshots/*/tabdpt1_3.safetensors)
out=$root/out-footprint-safe
mkdir -p "$out"

echo "=== sizes" >&2
"$py" -m experiments.model_footprint sizes-safe "$safe" "$upstream" "$out/sizes.json"

echo "=== peak memory" >&2
for family in tabdpt realmlp tabm; do
  for task in image_qc algorithm_selection parameter_configuration; do
    timeout 600 "$py" -m experiments.model_footprint peak "$family" "$task" \
      --inputs "$inputs" --safe "$safe" --tabdpt-weights "$upstream" >> "$out/peaks.jsonl"
  done
done
(cd "$out" && sha256sum sizes.json peaks.jsonl > SHA256SUMS)
echo "=== done" >&2
