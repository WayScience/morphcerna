#!/bin/bash
set -euo pipefail
umask 077
root=${1:?Provide the fresh run directory}
prior=${2:?Provide the verified comparison directory}
: "${SLURM_JOB_ID:?Run through Slurm}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
export PATH=/usr/bin:/bin HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$root"
sha256sum --quiet -c inputs.sha256
(cd "$prior/weights" && sha256sum --quiet -c "$prior/weights.sha256")
(cd "$prior/benchmark" && sha256sum --quiet -c fit.sha256)
python="$prior/kev-env/bin/python"
bench="$prior/benchmark"
opts=(--base "$prior/weights/qwen" --adapter "$prior/weights/adapter" --threads "$SLURM_CPUS_PER_TASK")
printf '%s validating-original-artifact\n' "$(date -u +%FT%TZ)"
"$python" -m experiments.kev_audit "$prior/weights/adapter/adapter_model.safetensors" "$bench/kev3" audit.json
printf '%s fitting-frozen-backbone-control\n' "$(date -u +%FT%TZ)"
timeout 600 "$python" -u -m experiments.kev fit "${opts[@]}" --mode heads-only \
  --input "$bench/kev-input-train.npz" --val "$bench/kev-input-validation.npz" --artifact control
sha256sum control/* > frozen-control.sha256
printf '%s evaluating-frozen-artifacts\n' "$(date -u +%FT%TZ)"
for mode in control original; do
  artifact="$root/control"
  if [[ $mode == original ]]; then artifact="$bench/kev3"; fi
  timeout 300 "$python" -u -m experiments.kev predict "${opts[@]}" \
    --input "$bench/kev-input-test.npz" --artifact "$artifact" --out "$mode.npz"
done
sha256sum --quiet -c frozen-control.sha256
sha256sum audit.json control/* control.npz original.npz ./*.timing.json > outputs.sha256
printf '%s complete\n' "$(date -u +%FT%TZ)"
