#!/bin/bash
# Fine-tune Nimble on pilot rows, then serve and score a model on frozen panels.
#   sunk_nimble_ft.sh train <run>
#   sunk_nimble_ft.sh score <run> <tag>=<model dir> [<tag>=<model dir> ...]
set -euo pipefail
umask 077
stage=${1:?stage}
run=${2:?run directory}
shift 2
home=$HOME/morphcerna
stack=$home/nimble-stack.aee2bfbb
fa=$home/foundation-arms.c1YbU9aX
lib=$home/nimble-lib
bench=$home/all-models-20261208T223605Z-QmLKKyGV/benchmark
VENV=$stack/.venv
py=$VENV/bin/python
# Same toolchain environment the zero-shot scoring runs used.
export PATH="$VENV/bin:$PATH"
export LD_LIBRARY_PATH="$VENV/lib64:${LD_LIBRARY_PATH:-}"
export MAX_JOBS=2 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$stack/nimble:$lib"
cd "$stack/nimble"
mkdir -p "$run"

if [[ $stage == train ]]; then
  echo "=== export pilot rows" >&2
  PYTHONPATH="$fa/src:$fa" "$fa/foundation-env/bin/python" \
    -m experiments.nimble_data "$bench" "$run/data"
  echo "=== train" >&2
  "$py" -m experiments.nimble_finetune train \
    --merged "$stack/nimble/merged" --data "$run/data" --out "$run/ft"
  echo "=== merge" >&2
  "$py" -m experiments.nimble_finetune merge \
    --merged "$stack/nimble/merged" --adapter "$run/ft/best-adapter" \
    --out "$run/merged-ft"
  (cd "$run" && sha256sum data/*.npz ft/selection.json ft/history.json \
    ft/config.json ft/best-adapter/adapter_model.safetensors \
    merged-ft/READY.json > train.sha256)
  echo "=== done" >&2
  exit 0
fi

# score: the launcher patch from the zero-shot runs must already be in place.
server=nimble/serving/server.py
grep -q -- '--disable-flashinfer-autotune' "$server"
if grep -q 'opt/sglang/bin/python' "$server"; then
  echo "server.py is not patched; run sunk_nimble_score.sh first" >&2
  exit 1
fi
sha256sum "$server" > "$run/server.sha256"
declare -A inputs=(
  [helacytonuc]="$home/helacytonuc-panel.wtwSeUpT/panel/inputs.npz"
  [kromp]="$home/independent-panel.jjWUUNsN/connected-panel/inputs.npz"
  [bbbc038]="$home/bbbc038-panel.rPS59j7k/panel/inputs.npz"
)
# Extra panels can be added as EXTRA_INPUTS="name=path ..." and listed in PANELS.
for extra in ${EXTRA_INPUTS:-}; do inputs[${extra%%=*}]=${extra#*=}; done
panels=${PANELS:-helacytonuc kromp bbbc038}
healthy() {
  timeout 20 "$py" -c "import httpx; print(httpx.get('http://127.0.0.1:8000/health').status_code)" 2>/dev/null | grep -q 200
}
# The SGLang backend listens on its own port and can outlive the web wrapper.
backend_up() {
  timeout 20 "$py" -c "import httpx; print(httpx.get('http://127.0.0.1:30000/health').status_code)" 2>/dev/null | grep -q 200
}
gpu_busy() {
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [[ ${used:-0} -ge 2000 ]]
}
for spec in "$@"; do
  tag=${spec%%=*}
  model=${spec#*=}
  echo "=== serve $tag ($model)" >&2
  if healthy || backend_up || gpu_busy; then
    echo "a server or GPU memory is already in use before $tag started" >&2
    exit 1
  fi
  export NIMBLE_MODEL_PATH=$model
  setsid "$py" -c "import asyncio; from nimble.serving.server import main; asyncio.run(main())" \
    >> "$run/serve-$tag.log" 2>&1 &
  pid=$!
  deadline=$((SECONDS + 900))
  until healthy; do
    if [[ $SECONDS -ge $deadline ]]; then
      echo "server unhealthy for $tag" >&2
      tail -20 "$run/serve-$tag.log" >&2
      pkill -KILL -u "$USER" -f sglang || true
      exit 1
    fi
    sleep 10
  done
  echo "healthy after ${SECONDS}s" >&2
  # The log of THIS server must name the model we meant to score.
  grep -q "'model_path': '$model'" "$run/serve-$tag.log" || {
    echo "server log does not show model_path=$model" >&2
    pkill -KILL -u "$USER" -f sglang || true
    exit 1
  }
  grep "server_args=" "$run/serve-$tag.log" | tail -1 | grep -o \
    "'\(model_path\|attention_backend\|disable_flashinfer_autotune\)': [^,]*" \
    > "$run/server-args-$tag.txt"
  for panel in $panels; do
    "$py" -m experiments.nimble_client "${inputs[$panel]}" \
      "$run/answers-$tag-$panel.json" --ready "$model/READY.json" \
      --label "Nimble 9B v3 $tag, two-choice prompt"
  done
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  pkill -TERM -u "$USER" -f sglang || true
  for _ in $(seq 1 36); do
    if ! healthy && ! backend_up && ! gpu_busy; then break; fi
    sleep 5
  done
  if healthy || backend_up || gpu_busy; then
    pkill -KILL -u "$USER" -f sglang || true
    sleep 10
  fi
  if healthy || backend_up || gpu_busy; then
    echo "server for $tag did not stop" >&2
    exit 1
  fi
done
(cd "$run" && sha256sum answers-*.json server.sha256 server-args-*.txt \
  > score.sha256)
echo "=== done" >&2
