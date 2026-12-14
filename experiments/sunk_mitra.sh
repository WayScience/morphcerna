#!/bin/bash
# Mitra-v2: fit the shipped fine-tune recipe on the pilot (CPU, bounded) and score the frozen panels.
set -euo pipefail
umask 077
root=$HOME/morphcerna/mitra-cpu.aK7pQ2sW
full=$HOME/morphcerna/all-models-20261208T223605Z-QmLKKyGV
cd $root
export UV_NO_SYNC=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
if [[ ! -x mitra-env/bin/python ]]; then
  timeout 240 $full/bin/uv venv mitra-env --python 3.11
  timeout 560 $full/bin/uv pip install --python mitra-env/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu || true
  timeout 560 $full/bin/uv pip install --python mitra-env/bin/python "mitra-finetune[full]" || \
    timeout 300 $full/bin/uv pip install --python mitra-env/bin/python mitra-finetune
fi
timeout 560 $full/bin/uv pip install --python mitra-env/bin/python pillow tifffile "scikit-learn" scikit-image pandas scipy pytest cp-anywhere==0.0.7
if [[ ! -f mitra-checkpoint/config.json ]]; then
  mitra-env/bin/python - <<'PY'
from pathlib import Path

from huggingface_hub import snapshot_download

path = Path(snapshot_download("autogluon/mitra-classifier-2", local_dir="mitra-checkpoint"))
print("checkpoint", path)
PY
fi
if [[ ! -f src/mitra_finetune/api.py ]]; then
  mkdir -p src/mitra_finetune
  mitra-env/bin/python - <<'PY'
import urllib.request
from pathlib import Path

base = "https://huggingface.co/autogluon/mitra-finetune/raw/main/"
for name in (
    "src/mitra_finetune/__init__.py", "src/mitra_finetune/api.py",
    "src/mitra_finetune/checkpoint.py", "src/mitra_finetune/distribution.py",
    "src/mitra_finetune/feature_selection.py", "src/mitra_finetune/guard.py",
    "src/mitra_finetune/hierarchy.py", "src/mitra_finetune/hooks.py",
    "src/mitra_finetune/modes.py", "src/mitra_finetune/patches.py",
    "src/mitra_finetune/runner.py", "src/mitra_finetune/speed.py",
    "pyproject.toml",
):
    text = urllib.request.urlopen(base + name, timeout=60).read()
    Path(name).write_bytes(text)
    print("fetched", name)
PY
  (cd src/mitra_finetune && sha256sum *.py > mitra-code.sha256)
fi
export PYTHONPATH=$root/src:$root
mitra-env/bin/python experiments/mitra_run.py
