#!/bin/bash
# Serve shipped Nimble and both fine-tuned adapters, and ask each its questions.
#   NIMBLE_LIB=<dir with experiments/> PILOT_STAGE=<pilot-arms stage> \
#     sunk_nimble_v2_score.sh <training run> <serving run>
# shipped: algorithm question on five panels, focus question on pilot and light sheet.
# ft:      algorithm adapter, algorithm question on the five panels.
# ftq:     focus adapter, focus question on pilot and light sheet.
set -euo pipefail
umask 077
train=${1:?training run directory}
run=${2:?serving run directory}
home=$HOME/morphcerna
lib=${NIMBLE_LIB:?NIMBLE_LIB}
pilot_stage=${PILOT_STAGE:?PILOT_STAGE}
stack=$home/nimble-stack.aee2bfbb
script=$lib/sunk_nimble_ft.sh
export EXTRA_INPUTS="pilot=$pilot_stage/out/pilot-inputs.npz aits=$pilot_stage/aits-panel/inputs.npz lsfm=$home/lsfm-focus.sLO12faE/panel/inputs.npz"
chain="pilot aits kromp bbbc038 helacytonuc"
mkdir -p "$run"
PANELS="$chain" FOCUS_PANELS="pilot lsfm" bash "$script" score "$run" "shipped=$stack/nimble/merged"
PANELS="$chain" FOCUS_PANELS="" bash "$script" score "$run" "ft=$train/merged-ft"
PANELS="" FOCUS_PANELS="pilot lsfm" bash "$script" score "$run" "ftq=$train/merged-ft-focus"
echo "=== all three servers done" >&2
