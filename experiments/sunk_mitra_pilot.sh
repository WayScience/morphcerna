#!/bin/bash
# Refit Mitra-v2 and score the pilot test fields and Aitslab (CPU, bounded).
#   sunk_mitra_pilot.sh <stage root>
set -euo pipefail
umask 077
root=${1:?stage root}
home=$HOME/morphcerna
mitra=$home/mitra-cpu.aK7pQ2sW
full=$home/all-models-20261208T223605Z-QmLKKyGV
# Run from the stage root so its experiments package is the one imported.
cd "$root"
ln -sfn "$mitra/mitra-checkpoint" mitra-checkpoint
py=$mitra/mitra-env/bin/python
export UV_NO_SYNC=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$root/src:$mitra/src:$root
export BENCHMARK_DIR=$full/benchmark
export BENCHMARK_MODELS=$full/benchmark/models
export AITS_PANEL=$root/aits-panel
export KROMP_PANEL=$home/independent-panel.jjWUUNsN/connected-panel
export OUT_DIR=$root/out-mitra
export MORPHCERNA_HOME=$home
test -f "$KROMP_PANEL/mitra.npz"
"$py" -m pytest -q -p no:cacheprovider "$root/tests/test_pilot_arms.py"
"$py" -m experiments.mitra_pilot
(cd "$OUT_DIR" && sha256sum * > SHA256SUMS)
echo "=== done" >&2
