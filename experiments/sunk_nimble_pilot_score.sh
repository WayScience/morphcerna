#!/bin/bash
# Score the Nimble answers for the pilot test fields and Aitslab.
#   sunk_nimble_pilot_score.sh <stage root> <nimble run dir>
set -euo pipefail
umask 077
root=${1:?stage root}
run=${2:?nimble run directory}
home=$HOME/morphcerna
bench=$home/all-models-20261208T223605Z-QmLKKyGV/benchmark
py=$home/foundation-arms.c1YbU9aX/foundation-env/bin/python
cd "$root"
export PYTHONPATH=$root/src:$root
mkdir -p out-nimble
declare -A tags=([nimble2choice]=shipped [nimbleft]=ft)
declare -A scopes=(
  [nimble2choice]="frozen chain panel; shipped Bespoke-Nimble-9B-v3, no fit; algorithm from Nimble (two-choice prompt), parameters from the fixed recipe"
  [nimbleft]="frozen chain panel; Bespoke-Nimble-9B-v3 with an adapter fitted on pilot training rows; algorithm from Nimble (two-choice prompt), parameters from the fixed recipe"
)
for arm in nimble2choice nimbleft; do
  tag=${tags[$arm]}
  echo "=== $arm pilot" >&2
  "$py" -m experiments.pilot_arms nimble "$bench" \
    "out-nimble/pilot-$arm-metrics.json" "$run/answers-$tag-pilot.json" --arm "$arm"
  echo "=== $arm aits" >&2
  rm -rf "aits-$arm" && cp -r aits-panel "aits-$arm"
  "$py" -m experiments.nimble_arm "aits-$arm" "$run/answers-$tag-aits.json" \
    --arm "$arm" --scope "${scopes[$arm]}"
  cp "aits-$arm/$arm-metrics.json" "out-nimble/aits-$arm-metrics.json"
done
cp "$run"/answers-*-pilot.json "$run"/answers-*-aits.json "$run"/server-args-*.txt \
  "$run"/server.sha256 out-nimble/
(cd out-nimble && sha256sum * > SHA256SUMS)
echo "=== done" >&2
