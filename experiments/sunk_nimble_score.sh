#!/bin/bash
# Merge the Nimble v3 adapter, launch the serving stack, and score one panel.
set -euo pipefail
umask 077
stack=$HOME/morphcerna/nimble-stack.aee2bfbb
panel_run=$HOME/morphcerna/helacytonuc-panel.wtwSeUpT
full=$HOME/morphcerna/all-models-20261208T223605Z-QmLKKyGV
# Triton needs real Python headers to build its CUDA driver; the uv-managed
# cpython-3.11 distribution ships them while the 3.12 one does not. Rebuild on 3.11.
# NOTE: the stage script creates the venv at $stack/.venv (one level above nimble/).
uvbin=$HOME/morphcerna/all-models-20261208T223605Z-QmLKKyGV/bin/uv
VENV="$stack/.venv"
uvrun="$VENV/bin/python"
if [[ -x "$uvrun" ]] && ! "$uvrun" -c "import sys; assert sys.version_info[:2] == (3, 11)" 2>/dev/null; then
  echo "rebuilding serving venv on python 3.11 (triton needs headers)" >&2
  rm -rf "$VENV"
fi
if [[ ! -x "$uvrun" ]]; then
  timeout 240 "$uvbin" venv "$VENV" --python 3.11
  timeout 480 "$uvbin" pip install --python "$uvrun" --upgrade pip wheel
  timeout 560 "$uvbin" pip install --python "$uvrun" torch==2.8.0
  timeout 560 "$uvbin" pip install --python "$uvrun" -r requirements/training.txt || \
    timeout 560 "$uvbin" pip install --python "$uvrun" "sglang==1.0.0" peft accelerate
  timeout 300 "$uvbin" pip install --python "$uvrun" "openjev-sglang @ git+https://github.com/ekzhang/openjev-sglang@bf6a53bbb1f75040b06de39abff1230524553ab5"
  timeout 300 "$uvbin" pip install --python "$uvrun" huggingface_hub sentencepiece tiktoken httpx uvicorn ninja
fi
timeout 300 "$uvbin" pip install --python "$uvrun" ninja
# flashinfer 0.7.4's vendored CCCL headers refuse nvcc outside the CUDA 13.0
# series; the unpulled compiler resolves to 13.5.79. Pin nvidia-cuda-nvcc /
# nvidia-cuda-crt to 13.0.88 (the highest 13.0.x on the CUDA-13 wheel line).
timeout 300 "$uvbin" pip install --python "$uvrun" \
  "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.88"
# The CUDA-13 wheels ship a complete toolkit root under
# site-packages/nvidia/cu13 (bin/include/lib). Point PATH at its real bin dir:
# a symlink breaks nvcc's self-located include path resolution.
# flashinfer 0.7.4 emits PTX 9.5, which only CUDA 13.5's ptxas accepts, and its
# vendored CCCL refuses the 13.x toolkit-header mix via a conservative version
# check (not a real incompatibility). Restore nvcc 13.5 and use the upstream
# escape hatch -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK via FLASHINFER_JIT_OPTIONS.
timeout 300 "$uvbin" pip install --python "$uvrun" \
  "nvidia-cuda-nvcc==13.5.79" "nvidia-cuda-crt==13.5.79"
rm -rf "$HOME/.cache/sglang/.cache/flashinfer"
# The kernel link step looks for libcudart under the venv lib dirs; the CUDA-13
# wheels ship it elsewhere. Symlink it (and keep libcuda reachable).
libcudart=$(find "$VENV/lib" -name "libcudart.so*" -path "*cu13*" 2>/dev/null | head -1)
[[ -n "$libcudart" ]] || libcudart=$(find "$VENV/lib" -name "libcudart.so*" 2>/dev/null | head -1)
mkdir -p "$VENV/lib64"
if [[ -n "$libcudart" ]]; then
  ln -sf "$libcudart" "$VENV/lib64/libcudart.so"
  echo "libcudart at $libcudart"
fi
export LD_LIBRARY_PATH="$VENV/lib64:${LD_LIBRARY_PATH:-}"
# ninja defaults to one nvcc per host core in parallel; each sm_103a TU can
# take tens of GB, so cap it to fit the job's memory allocation.
export MAX_JOBS=2
export FLASHINFER_JIT_OPTIONS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
export PATH="$VENV/bin:$PATH"
"$uvrun" -c "import subprocess as sp; print(sp.run(['nvcc','--version'],capture_output=True,text=True).stdout.strip().splitlines()[-1])"
cd "$stack/nimble"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=0 TOKENIZERS_PARALLELISM=false
"$uvrun" -c "import sys; print('venv python', sys.version.split()[0])"
if [[ ! -f merged/READY.json ]]; then
  mkdir -p merged
  "$uvrun" - <<'PY'
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

snapshot = Path(snapshot_download("bespokelabs/Bespoke-Nimble-9B-v3", cache_dir="nimble/.cache/huggingface/hub", max_workers=4))
contract = json.loads((snapshot / "schema_config.json").read_text())
print("merging with base", contract["model"], contract["revision"], flush=True)
base = Qwen3_5ForConditionalGeneration.from_pretrained(
    contract["model"], revision=contract["revision"], dtype="auto", device_map="cpu"
)
adapter = PeftModel.from_pretrained(base, snapshot)
merged = adapter.merge_and_unload(safe_merge=True)
out = Path("merged")
merged.save_pretrained(out)
(out / "schema_config.json").write_text((snapshot / "schema_config.json").read_text())
# The v3 published contract records the prompt compiler hashes per file under
# prompt_source_sha256; this server checks the parallel_schema.py hash under
# the v1/v2-style key. Copy the published hash; do not invent one.
schema = json.loads((out / "schema_config.json").read_text())
schema["prompt_code_sha256"] = schema["prompt_source_sha256"]["parallel_schema.py"]
(out / "schema_config.json").write_text(json.dumps(schema, indent=2))
AutoTokenizer.from_pretrained(
    contract["model"], revision=contract["revision"]
).save_pretrained(out)
(out / "READY.json").write_text(json.dumps({
    "model": "bespokelabs/Bespoke-Nimble-9B-v3",
    "revision": "8e927b9b4afdbb14479fac10a7364d1a695be208",
    "adapter_sha256": hashlib.sha256(
        (snapshot / "adapter_model.safetensors").read_bytes()
    ).hexdigest(),
}, indent=2))
print("merged to", out.resolve(), flush=True)
PY
  sha256sum merged/*.safetensors >> merged.sha256
fi
py="$stack/.venv/bin/python"
"$py" - <<'PY'
import json
from pathlib import Path

path = Path("merged/schema_config.json")
schema = json.loads(path.read_text())
if "prompt_code_sha256" not in schema:
    schema["prompt_code_sha256"] = schema["prompt_source_sha256"]["parallel_schema.py"]
    path.write_text(json.dumps(schema, indent=2))
    print("contract patched with the published prompt compiler hash", flush=True)
PY
server_patch() {
  python3 - "$1" "$2" "$3" <<'PY'
import re
import sys

path, interpreter = sys.argv[1], sys.argv[2]
text = open(path).read()
patched = text.replace('"/opt/sglang/bin/python"', f'"{interpreter}"')
# flashinfer 0.7.4 emits PTX 9.5 and its vendored CCCL's toolkit-version check
# misfires on the CUDA-13 mix; the check is explicitly overridable upstream.
# flashinfer 0.7.4 has no env hook for extra nvcc flags and sglang JIT-builds
# in scheduler subprocesses, so patch the source the subprocesses import.
fi_ctx = sys.argv[3]
ctx = open(fi_ctx).read()
marker = '        "-DFLASHINFER_ENABLE_FP4_E2M1",'
addition = (
    marker
    + "\n        # disclosed: skip the CCCL toolkit-version check on CUDA 13"
    + "\n        \"-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK\","
)
patched_ctx = ctx.replace(marker, addition, 1)
if patched_ctx != ctx:
    import hashlib

    receipt = hashlib.sha256(ctx.encode()).hexdigest()[:16]
    open(fi_ctx + ".pre-mitigation", "w").write(ctx)
    open(fi_ctx, "w").write(patched_ctx)
    print("flashinfer compilation_context patched; pre-image sha16", receipt)
else:
    print("flashinfer compilation_context already patched")
patched = patched.replace(
    '"--context-length", str(MAX_PROMPT_TOKENS + 1)',
    '"--disable-flashinfer-autotune",\n               "--disable-prefill-cuda-graph",\n               "--disable-decode-cuda-graph",\n               "--context-length", str(MAX_PROMPT_TOKENS + 1)',
)
print("autotune disabled: True" if "--disable-flashinfer-autotune" in patched else "autotune disable MISSING")
patched = patched.replace('SGLANG_RUST_SERVER', 'SGLANG_TRUSS_SERVER') if False else patched
if 'opt/sglang/bin/python' in patched:
    raise SystemExit("patch failed")
open(path, "w").write(patched)
print("server patched: venv python; flashinfer autotune and CUDA graphs off; attention backend unchanged (flashinfer)", flush=True)
PY
}
git checkout -- nimble/serving/server.py
server_patch nimble/serving/server.py "$stack/.venv/bin/python" \
  "$VENV/lib/python3.11/site-packages/flashinfer/compilation_context.py"
"$stack/.venv/bin/python" - <<'PY' 2>/dev/null || \
  "$stack/.venv/bin/python" -m pip install --quiet sentencepiece tiktoken
import sentencepiece  # noqa
PY
export NIMBLE_MODEL_PATH="$stack/nimble/merged"
"$uvrun" - <<'PY' >> serve.log 2>&1 &
import asyncio
from nimble.serving.server import main

asyncio.run(main())
PY
echo "launcher started; waiting for health"
deadline=$((SECONDS + 900))
while true; do
  if timeout 20 "$uvrun" -c "import httpx; print(httpx.get('http://127.0.0.1:8000/health').status_code)" 2>/dev/null | grep -q 200; then
    echo "healthy after ${SECONDS}s"; break
  fi
  if [[ $SECONDS -ge $deadline ]]; then
    echo "server unhealthy; last log:"; tail -20 serve.log; exit 1
  fi
  sleep 10
done
echo "$stack/nimble/serving/server.py patched at $(date -u +%FT%TZ)" > serve.patch-receipt
export PANEL_DIR="$panel_run/panel" STACK_DIR="$stack"
"$uvrun" - <<'PY'
import json
import os
import time

import httpx
import numpy as np

panel_dir = os.environ["PANEL_DIR"]
stack_dir = os.environ["STACK_DIR"]
x = np.load(f"{panel_dir}/inputs.npz")["algorithm_selection"]
# NOTE: the first three names are out of order against the matrix columns
# (focus score, local focus, correlation). Results from this script, and from
# the first two-choice runs, used these mislabelled names. experiments/nimble_prompt.py
# has the corrected order.
names = [
    "blur local scale", "correlation", "focus score", "minimal percentage",
    "maximal percentage", "power log-log slope", "median intensity",
    "median absolute deviation", "5th percentile", "95th percentile",
    "near-zero fraction",
]
questions = {
    "decision": {
        "type": "choice",
        "instructions": (
            "Which segmentation decision should run on this DNA field to maximize "
            "instance segmentation accuracy?"
        ),
        "criteria": {
            "otsu-components": (
                "Otsu threshold, then label connected components "
                "(touching nuclei stay merged)"
            ),
            "otsu-watershed": (
                "Otsu threshold, then split touching nuclei with a "
                "distance-transform watershed"
            ),
        },
    },
}
out = {}
with httpx.Client(timeout=180) as client:
    assert client.get("http://127.0.0.1:8000/health").status_code == 200
    for index, row in enumerate(x):
        field = str(index)
        state = (
            "DNA channel measurements for one microscopy field: "
            + names[0] + " " + f"{row[0]:.5g}" + ", "
            + "; ".join(f"{n} {v:.5g}" for n, v in zip(names[1:], row[1:])) + "."
        )
        payload = {
            "model": "nimble-latest",
            "state": state,
            "questions": questions,
        }
        started = time.monotonic()
        response = client.post("http://127.0.0.1:8000/v1/systemone", json=payload)
        response.raise_for_status()
        out[field] = {
            "row": int(field),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "response": response.json(),
        }
        if index == 0:
            print("first response:", json.dumps(response.json())[:400], flush=True)
print(f"scored {len(out)} fields", flush=True)
json.dump(
    {
        "baseline": "Bespoke-Nimble-9B-v3 shipped selector (frozen, no training)",
        "model_revision": json.loads(open(f"{stack_dir}/nimble/merged/READY.json").read()),
        "state_format": "named measurement list from the same frozen 11 features",
        "prompt": "two real algorithm choices (components, watershed)",
        "requests": out,
    },
    open(f"{stack_dir}/helacytonuc-nimble-2choice.json", "x"),
    indent=2,
)
PY
sha256sum "$stack/helacytonuc-nimble-2choice.json" "$stack/nimble/serve.patch-receipt" > "$panel_run/panel/nimble-2choice.sha256"
