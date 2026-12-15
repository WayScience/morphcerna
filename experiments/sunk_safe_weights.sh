#!/bin/bash
# Convert the fitted RealMLP, TabM and TabDPT pickles to safetensors, then
# predict the frozen panels from the new files only and compare.
#   sunk_safe_weights.sh <stage root>
# The stage root holds src/ and experiments/. Frozen panels are only read.
set -euo pipefail
umask 077
root=${1:?stage root}
home=$HOME/morphcerna
full=$home/all-models-20261208T223605Z-QmLKKyGV
fa=$home/foundation-arms.c1YbU9aX
py=$fa/foundation-env/bin/python
cd "$root"
export PYTHONPATH=$root/src:$root
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# Nothing here may download: the upstream TabDPT file is already cached.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
upstream=$(ls "$HOME"/.cache/huggingface/hub/models--Layer6--TabDPT/snapshots/*/tabdpt1_3.safetensors)
out=$root/out-safe
mkdir -p "$out"

echo "=== pytest (safe weights)" >&2
timeout 900 "$py" -m pytest -q -p no:cacheprovider tests/test_safe_weights.py

echo "=== export" >&2
timeout 1200 "$py" -m experiments.safe_weights export \
  "$fa/models/models/foundation" "$full/benchmark/models/tabpfn" "$out/models" \
  --tabdpt-weights "$upstream"

echo "=== verify (pickle-free)" >&2
timeout 1800 "$py" -m experiments.safe_weights verify "$out/models" "$out/verify" \
  --tabdpt-weights "$upstream" \
  --panel "kromp=$home/independent-panel.jjWUUNsN/connected-panel" \
  --panel "bbbc038=$home/bbbc038-panel.rPS59j7k/panel" \
  --panel "helacytonuc=$home/helacytonuc-panel.wtwSeUpT/panel" \
  --panel "lsfm=$home/lsfm-focus.sLO12faE/panel"

(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "=== done" >&2
