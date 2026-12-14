#!/bin/bash
# Predict one frozen panel with the models that were never run on it, then score.
#   sunk_fill_gaps.sh <stage root> <panel>
# panel: aits | kromp | bbbc038 | helacytonuc | lsfm
# The stage root holds src/, experiments/, selected.json (the selection record),
# lsfm-stored.json, and aits/ (the stored Aitslab run with its predictions).
# Frozen panels are read only: new files go under <stage root>/work and /out.
set -euo pipefail
umask 077
root=${1:?stage root}
panel=${2:?panel name}
: "${SLURM_CPUS_PER_TASK:?Run through Slurm}"
home=$HOME/morphcerna
full=$home/all-models-20261208T223605Z-QmLKKyGV
bench=$full/benchmark
tabicl=$home/tabicl-20261209T030441Z
control=$home/kev-control-20261209T030032Z/control
tab_py=$full/tabular-env/bin/python
kev_py=$full/kev-env/bin/python
tabicl_py=$tabicl/env/bin/python
score_py=$home/foundation-arms.c1YbU9aX/foundation-env/bin/python
case $panel in
  aits) source=$root/aits ;;
  kromp) source=$home/independent-panel.jjWUUNsN/connected-panel ;;
  bbbc038) source=$home/bbbc038-panel.rPS59j7k/panel ;;
  helacytonuc) source=$home/helacytonuc-panel.wtwSeUpT/panel ;;
  lsfm) source=$home/lsfm-focus.sLO12faE/panel ;;
  *) echo "unknown panel $panel" >&2; exit 2 ;;
esac
cd "$root"
export PYTHONPATH=$root/src:$root
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
work=$root/work/$panel
out=$root/out/$panel
rm -rf "$work" "$out"
mkdir -p "$work" "$out"
cp "$source/inputs.npz" "$source/panel.json" "$work/"
"$score_py" - "$work" <<'PY'
import json, sys
from pathlib import Path
from morphcerna.datasets import sha256
work = Path(sys.argv[1])
panel = json.loads((work / "panel.json").read_text())
digest = panel.get("input_sha256", panel.get("inputs_sha256"))
if sha256(work / "inputs.npz") != digest:
    raise SystemExit("panel inputs differ from panel.json")
import numpy as np
with np.load(work / "inputs.npz") as data:
    print({key: [data[key].shape, bool(np.isfinite(data[key]).all())] for key in data.files})
PY
step() { printf '=== %s %s\n' "$(date -u +%FT%TZ)" "$*" >&2; }

if [[ $panel != lsfm ]]; then
  step "TabPFN v2"
  timeout 900 "$tab_py" -m experiments.transfer predict-tabular "$work" "$bench/models" tabpfn \
    --checkpoint "$bench/tabpfn-v2-classifier-v2_default.ckpt"
fi
step "Kev fine-tuned"
timeout 3000 "$kev_py" -u -m experiments.kev predict --base "$full/weights/qwen" \
  --adapter "$full/weights/adapter" --input "$work/inputs.npz" --artifact "$bench/kev3" \
  --out "$work/kev3.npz" --threads "$SLURM_CPUS_PER_TASK"
step "Kev frozen backbone"
timeout 3000 "$kev_py" -u -m experiments.kev predict --base "$full/weights/qwen" \
  --adapter "$full/weights/adapter" --input "$work/inputs.npz" --artifact "$control" \
  --out "$work/heads-only.npz" --threads "$SLURM_CPUS_PER_TASK"
step "TabICL (pretrained and fine-tuned)"
timeout 3000 "$tabicl_py" -u "$root/experiments/tabicl_compare.py" predict \
  "$tabicl/tabicl-classifier-v2-20260212.ckpt" "$bench/kev-input-train.npz" \
  "$work/inputs.npz" "$work/tabicl" --fitted "$tabicl/fitted" \
  --threads "$SLURM_CPUS_PER_TASK"

step "score"
if [[ $panel == lsfm ]]; then
  timeout 600 "$score_py" -m experiments.fill_gaps focus "$source" "$work" "$out/fill-metrics.json" \
    --selected "$root/selected.json" --stored "$root/lsfm-stored.json"
elif [[ $panel == aits ]]; then
  timeout 600 "$score_py" -m experiments.fill_gaps chain "$source" "$work" "$out/fill-metrics.json" \
    --selected "$root/selected.json" --existing "$source/predictions" \
    --reference "$source/predictions" --tolerate tabpfn
else
  timeout 600 "$score_py" -m experiments.fill_gaps chain "$source" "$work" "$out/fill-metrics.json" \
    --selected "$root/selected.json" --existing "$source"
fi
cp "$work"/*.npz "$out/"
cp -r "$work/tabicl" "$out/tabicl"
cp "$work"/*.timing.json "$out/" 2>/dev/null || true
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
step "done"
