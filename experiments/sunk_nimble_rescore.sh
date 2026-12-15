#!/bin/bash
# Score Nimble's answers from one serving run on every frozen panel (CPU).
#   sunk_nimble_rescore.sh <stage root> <serving run dir> <out dir>
# The serving run holds answers-<shipped|ft>-<panel>.json and
# answers-<shipped|ft>-<pilot|lsfm>-focus.json. Frozen panels are read only.
set -euo pipefail
umask 077
root=${1:?stage root}
run=${2:?serving run directory}
out=${3:?output directory}
home=$HOME/morphcerna
bench=$home/all-models-20261208T223605Z-QmLKKyGV/benchmark
py=$home/foundation-arms.c1YbU9aX/foundation-env/bin/python
pilot_stage=${PILOT_STAGE:?pilot-arms stage root (holds aits-panel)}
cd "$root"
export PYTHONPATH=$root/src:$root OMP_NUM_THREADS=2
mkdir -p "$out" work
declare -A tags=([nimble2choice]=shipped [nimbleft]=ft)
# The focus question goes to the focus adapter (ftq), not the algorithm adapter.
declare -A ftags=([nimble2choice]=shipped [nimbleft]=ftq)
declare -A panels=(
  [aits]="$pilot_stage/aits-panel"
  [kromp]="$home/independent-panel.jjWUUNsN/connected-panel"
  [bbbc038]="$home/bbbc038-panel.rPS59j7k/panel"
  [helacytonuc]="$home/helacytonuc-panel.wtwSeUpT/panel"
)
declare -A scopes=(
  [nimble2choice]="frozen chain panel; shipped Bespoke-Nimble-9B-v3, no fit; algorithm from Nimble (two-choice prompt, measurements named in matrix order), parameters from the fixed recipe"
  [nimbleft]="frozen chain panel; Bespoke-Nimble-9B-v3 with an adapter fitted on pilot training rows (measurements named in matrix order); algorithm from Nimble (two-choice prompt), parameters from the fixed recipe"
)
for arm in nimble2choice nimbleft; do
  tag=${tags[$arm]}
  echo "=== $arm pilot" >&2
  "$py" -m experiments.pilot_arms nimble "$bench" "$out/pilot-$arm-metrics.json" \
    "$run/answers-$tag-pilot.json" --arm "$arm"
  echo "=== $arm pilot focus" >&2
  "$py" -m experiments.nimble_focus pilot "$bench" "$run/answers-${ftags[$arm]}-pilot-focus.json" \
    "$out/pilot-$arm-focus.json" --arm "$arm"
  for panel in "${!panels[@]}"; do
    echo "=== $arm $panel" >&2
    rm -rf "work/$panel-$arm" && mkdir -p "work/$panel-$arm"
    cp "${panels[$panel]}/oracle.json" "${panels[$panel]}/fixed.npz" "work/$panel-$arm/"
    "$py" -m experiments.nimble_arm "work/$panel-$arm" "$run/answers-$tag-$panel.json" \
      --arm "$arm" --scope "${scopes[$arm]}"
    cp "work/$panel-$arm/$arm-metrics.json" "$out/$panel-$arm-metrics.json"
  done
done
echo "=== light-sheet focus" >&2
"$py" -m experiments.nimble_focus lsfm "$home/lsfm-focus.sLO12faE/panel" \
  "$out/lsfm-focus.json" \
  --answers nimble2choice "$run/answers-shipped-lsfm-focus.json" \
  --answers nimbleft "$run/answers-ftq-lsfm-focus.json"
cp "$run"/answers-*.json "$run"/server-args-*.txt "$run"/server.sha256 "$out/"
(cd "$out" && sha256sum * > SHA256SUMS)
echo "=== done" >&2
