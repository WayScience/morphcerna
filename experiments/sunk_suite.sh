#!/bin/bash
# Run the full morphcerna pytest suite from a clean copy of the working tree.
set -euo pipefail
umask 077
root=${1:?stage root}
full=$HOME/morphcerna/all-models-20261208T223605Z-QmLKKyGV
cd "$root"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MORPHCERNA=0.1.0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "=== sync" >&2
timeout 600 "$full/bin/uv" sync --frozen
timeout 300 "$full/bin/uv" pip install --python .venv/bin/python \
  cp-anywhere==0.0.7 pillow tifffile scikit-image scikit-learn pandas scipy \
  jsonschema pyarrow
# Optional model libraries live in the sibling environments; keep them last so
# the project's own pins win.
extra="$full/tabular-env/lib/python3.11/site-packages"
extra="$extra:$full/kev-env/lib/python3.11/site-packages"
export PYTHONPATH="$root/src:$root:$extra"
# One CLI test shells out to `uv run morphcerna`; give it the shared uv binary
# and stop it from re-syncing the environment.
export PATH="$root/.venv/bin:$full/bin:$PATH"
export UV_NO_SYNC=1
echo "=== pytest" >&2
timeout 1500 .venv/bin/python -m pytest -q -p no:cacheprovider 2>&1 | tail -60
echo "=== done" >&2
hostname
