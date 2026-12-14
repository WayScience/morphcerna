#!/bin/bash
# Fit the tabular foundation arms on the pilot and score the frozen panels.
set -euo pipefail
umask 077
base=$HOME/morphcerna/foundation-arms.c1YbU9aX
full=$HOME/morphcerna/all-models-20261208T223605Z-QmLKKyGV
cd $base
export UV_NO_SYNC=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
if [[ ! -x foundation-env/bin/python ]]; then
  timeout 240 $full/bin/uv venv foundation-env --python 3.11
  timeout 480 $full/bin/uv pip install --python foundation-env/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
fi
timeout 560 $full/bin/uv pip install --python foundation-env/bin/python pytabkit tabdpt faiss-cpu pytest pillow scikit-learn tifffile pandas scikit-image pyarrow scipy jsonschema
if ! timeout 240 $full/bin/uv pip install --python foundation-env/bin/python cp-anywhere==0.0.7; then
  site=$(foundation-env/bin/python -c "import site; print(site.getsitepackages()[0])")
  cp -rf $full/tabular-env/lib/python3.11/site-packages/cp_anywhere* "$site/"
fi
export PYTHONPATH=$base/src:$base
echo "=== pytest (foundation)" >&2
timeout 560 foundation-env/bin/python -m pytest -q tests/test_foundation_arms.py
echo "=== fit" >&2
timeout 560 foundation-env/bin/python -m experiments.foundation_arms fit models \
  --models $full/benchmark/models
echo "=== predict bbbc038" >&2
timeout 560 foundation-env/bin/python -m experiments.foundation_arms predict models \
  $HOME/morphcerna/bbbc038-panel.rPS59j7k/panel
echo "=== predict hela" >&2
timeout 560 foundation-env/bin/python -m experiments.foundation_arms predict models \
  $HOME/morphcerna/helacytonuc-panel.wtwSeUpT/panel
echo "=== predict kromp" >&2
timeout 560 foundation-env/bin/python -m experiments.foundation_arms predict models \
  $HOME/morphcerna/independent-panel.jjWUUNsN/connected-panel
echo "=== focus lsfm" >&2
timeout 560 foundation-env/bin/python -m experiments.foundation_arms focus-predict models \
  $HOME/morphcerna/lsfm-focus.sLO12faE/panel
mkdir -p stage-out
cp -f $HOME/morphcerna/bbbc038-panel.rPS59j7k/panel/foundation-metrics.json stage-out/bbbc038-foundation.json
cp -f $HOME/morphcerna/helacytonuc-panel.wtwSeUpT/panel/foundation-metrics.json stage-out/helacytonuc-foundation.json
cp -f $HOME/morphcerna/independent-panel.jjWUUNsN/connected-panel/foundation-metrics.json stage-out/kromp-foundation.json
cp -f $HOME/morphcerna/lsfm-focus.sLO12faE/panel/foundation-metrics.json stage-out/lsfm-foundation.json
for arm in tabdpt realmlp tabm; do
  cp -f $HOME/morphcerna/bbbc038-panel.rPS59j7k/$arm.npz stage-out/bb-$arm.npz
  cp -f $HOME/morphcerna/helacytonuc-panel.wtwSeUpT/$arm.npz stage-out/hel-$arm.npz
  cp -f $HOME/morphcerna/independent-panel.jjWUUNsN/connected-panel/$arm.npz stage-out/kro-$arm.npz
  cp -f $HOME/morphcerna/lsfm-focus.sLO12faE/panel/$arm.npz stage-out/lsf-$arm.npz
done
(cd stage-out && sha256sum * > stage-out.sha256)
echo "=== done" >&2
hostname
