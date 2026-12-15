#!/bin/bash
# Fit and score the AutoSegment focus gate (CPU, a few seconds).
#   sunk_focus_gate.sh <stage root>
set -euo pipefail
umask 077
root=${1:?stage root}
home=$HOME/morphcerna
bench=$home/all-models-20261208T223605Z-QmLKKyGV/benchmark
panel=$home/lsfm-focus.sLO12faE/panel
py=$home/foundation-arms.c1YbU9aX/foundation-env/bin/python
cd "$root"
export PYTHONPATH=$root/src:$root OMP_NUM_THREADS=2
mkdir -p out
rm -f out/focus-gate.json
timeout 600 "$py" -m experiments.focus_gate run "$bench" "$panel" out/focus-gate.json
(cd out && sha256sum focus-gate.json > SHA256SUMS)
echo "=== done" >&2
