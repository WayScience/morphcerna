#!/bin/bash
# Measure Mitra-v2's peak memory, one fresh process per task (CPU, bounded).
#   sunk_footprint_mitra.sh <stage root>
set -euo pipefail
umask 077
root=${1:?stage root}
home=$HOME/morphcerna
mitra=$home/mitra-cpu.aK7pQ2sW
full=$home/all-models-20261208T223605Z-QmLKKyGV
py=$mitra/mitra-env/bin/python
cd "$root"
export UV_NO_SYNC=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$root/src:$mitra/src:$root
out=$root/out-footprint-mitra
mkdir -p "$out"
for task in image_qc algorithm_selection parameter_configuration; do
  timeout 2400 "$py" -m experiments.model_footprint peak mitra "$task" \
    --inputs "$root/out/pilot-inputs.npz" --checkpoint "$mitra/mitra-checkpoint" \
    --context "$full/benchmark/models/tabpfn" >> "$out/peaks.jsonl"
done
(cd "$out" && sha256sum peaks.jsonl > SHA256SUMS)
echo "=== done" >&2
