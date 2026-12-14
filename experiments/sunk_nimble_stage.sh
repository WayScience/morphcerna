#!/bin/bash
# Stage: clone nimble at a pinned revision, build the serving venv with uv, download the 9B v3 weights, run a smoke import check.
set -euo pipefail
umask 077
root=$HOME/morphcerna/nimble-stack.aee2bfbb
mkdir -p "$root"
cd "$root"
test -d nimble || git clone --quiet https://github.com/bespokelabsai/nimble.git nimble
cd nimble
git fetch --quiet origin aee2bfbb924cc9083df0d6f08b25061fcdcfd30f 2>/dev/null || true
git checkout --quiet aee2bfbb924cc9083df0d6f08b25061fcdcfd30f
uvbin=$(ls $HOME/morphcerna/all-models-20261208T223605Z-QmLKKyGV/bin/uv)
if [[ ! -f ../.venv/pyvenv.cfg ]]; then
  timeout 240 "$uvbin" venv ../.venv --python 3.12
  timeout 480 "$uvbin" pip install --python ../.venv/bin/python --upgrade pip wheel
  timeout 560 "$uvbin" pip install --python ../.venv/bin/python torch==2.8.0 -r requirements/training.txt
fi
if ! ../.venv/bin/python -c "import openjev.api" 2>/dev/null; then
  timeout 300 "$uvbin" pip install --python ../.venv/bin/python "openjev-sglang @ git+https://github.com/ekzhang/openjev-sglang"
fi
if ! ../.venv/bin/python -c "import sglang" 2>/dev/null; then
  timeout 900 "$uvbin" pip install --python ../.venv/bin/python "sglang[blackwell]>=0.5.19"
fi
if ! ../.venv/bin/python -c "import huggingface_hub" 2>/dev/null; then
  timeout 240 "$uvbin" pip install --python ../.venv/bin/python huggingface_hub
fi
../.venv/bin/python - <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

snapshot = Path(snapshot_download("bespokelabs/Bespoke-Nimble-9B-v3", cache_dir=".cache/huggingface/hub", max_workers=4))
contract = Path(snapshot / "schema_config.json")
print("snapshot", snapshot.name, "contract", contract.exists())
if contract.exists():
    data = json.loads(contract.read_text())
    print("model", data.get("model"), "revision", data.get("revision"))
PY
../.venv/bin/python - <<'PY'
import sys
from nimble.scoring import serving_schema
from openjev.api import create_app  # noqa: F401
print("serve-import-ok")
PY
hostname
