#!/bin/bash
# Score TabDPT, RealMLP and TabM on the pilot test fields and on Aitslab.
#   sunk_pilot_arms.sh <stage root>
# The stage root holds src/, experiments/, tests/ and aits-panel/ (inputs.npz,
# panel.json, oracle.json and the fixed recipe's fixed.npz).
set -euo pipefail
umask 077
root=${1:?stage root}
home=$HOME/morphcerna
fa=$home/foundation-arms.c1YbU9aX
bench=$home/all-models-20261208T223605Z-QmLKKyGV/benchmark
py=$fa/foundation-env/bin/python
cd "$root"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$root/src:$root
mkdir -p out

echo "=== pytest" >&2
timeout 560 "$py" -m pytest -q -p no:cacheprovider tests/test_pilot_arms.py \
  tests/test_foundation_arms.py

echo "=== pilot inputs" >&2
"$py" -m experiments.pilot_arms export "$bench" "$root/pilot-inputs"

echo "=== pilot tabular arms" >&2
timeout 900 "$py" -m experiments.pilot_arms tabular "$bench" \
  "$root/out/pilot-tabular-metrics.json" --dest "$fa/models"

echo "=== Aitslab tabular arms" >&2
timeout 900 "$py" -m experiments.foundation_arms predict "$fa/models" "$root/aits-panel"
cp -f aits-panel/foundation-metrics.json out/aits-tabular-metrics.json
for arm in tabdpt realmlp tabm; do cp -f "aits-panel/$arm.npz" "out/aits-$arm.npz"; done
cp -f pilot-inputs/inputs.npz out/pilot-inputs.npz
(cd out && sha256sum * > SHA256SUMS)
echo "=== done" >&2
