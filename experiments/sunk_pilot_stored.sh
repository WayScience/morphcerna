#!/bin/bash
# Score the Kev residual and linear-control predictions on the pilot test fields.
#   sunk_pilot_stored.sh <stage root>
# The stage root holds src/, experiments/, residual.npz, tabular-linear.npz and
# outputs.sha256 (the checksums recorded when those predictions were made).
set -euo pipefail
umask 077
root=${1:?stage root}
home=$HOME/morphcerna
bench=$home/all-models-20261208T223605Z-QmLKKyGV/benchmark
py=$home/foundation-arms.c1YbU9aX/foundation-env/bin/python
cd "$root"
export PYTHONPATH=$root/src:$root OMP_NUM_THREADS=2
grep -E ' (\./)?test/(residual|tabular-linear)\.npz$' outputs.sha256 | sed 's# \(\./\)\?test/# #' | sha256sum -c -
mkdir -p out
timeout 600 "$py" -m experiments.pilot_arms stored "$bench" out/pilot-stored-metrics.json \
  --predictions residual residual.npz --predictions tabular-linear tabular-linear.npz
(cd out && sha256sum * > SHA256SUMS)
echo "=== done" >&2
