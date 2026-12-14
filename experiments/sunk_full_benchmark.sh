#!/bin/bash
# Platform allocations are specified by the reviewed sbatch command.
set -euo pipefail
umask 077
if [[ $# -ne 1 || $1 != /* || ! -d $1 ]]; then
  printf 'Usage: sunk_full_benchmark.sh ABSOLUTE_RUN_DIR\n' >&2
  exit 2
fi
: "${SLURM_JOB_ID:?Submit this script through Slurm}"
: "${SLURM_CPUS_PER_TASK:?Request explicit CPUs}"
root=$1
cd "$root"
export PATH=/usr/bin:/bin PYTHONNOUSERSITE=1
export PYTHONPATH="$root/code/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export UV_CACHE_DIR="$root/cache" UV_PYTHON_INSTALL_DIR="$root/python"
export UV_HTTP_TIMEOUT=30 UV_HTTP_RETRIES=1 UV_CONCURRENT_DOWNLOADS=4
export UV_CONCURRENT_INSTALLS=4 UV_LINK_MODE=copy UV_NO_PROGRESS=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }

stage verify-staging
sha256sum --quiet -c inputs.sha256
[[ $(git -C code rev-parse HEAD) == "$(<base-commit.txt)" ]] || {
  printf 'Staged Git base revision differs from the manifest\n' >&2
  exit 1
}
findmnt -n -T "$root" -o TARGET,FSTYPE
awk -F ': *' '/^model name/{print $2; exit}' /proc/cpuinfo
printf 'Slurm job %s, CPUs %s\n' "$SLURM_JOB_ID" "$SLURM_CPUS_PER_TASK"
mkdir benchmark weights
mkdir weights/qwen weights/adapter
while read -r name url; do
  curl -fsSL --connect-timeout 10 --max-time 300 --retry 0 "$url" -o "weights/$name"
done < weights.urls
(cd weights && sha256sum --quiet -c ../weights.sha256)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cp development/{train.jsonl,validation.jsonl,*.ckpt,*.sha256} benchmark/

stage install-runtimes
timeout 180 ./bin/uv venv --python 3.11.13 --managed-python tabular-env
timeout 300 ./bin/uv pip install --python tabular-env/bin/python --no-deps --require-hashes -r tabular.txt
timeout 180 ./bin/uv pip install --python tabular-env/bin/python --no-deps --require-hashes -r torch.txt
timeout 180 ./bin/uv venv --python 3.11.13 --managed-python kev-env
timeout 300 ./bin/uv pip install --python kev-env/bin/python --require-hashes -r kev.txt
./bin/uv pip check --python tabular-env/bin/python
./bin/uv pip check --python kev-env/bin/python
./bin/uv pip freeze --python tabular-env/bin/python > tabular-runtime.txt
./bin/uv pip freeze --python kev-env/bin/python > kev-runtime.txt

cd code
r="$root/benchmark"
tabular="$root/tabular-env/bin/python"
kev="$root/kev-env/bin/python"
benchmark() { timeout 300 "$tabular" -u experiments/benchmark.py "$1" "$r" "${@:2}"; }
run_kev() {
  local limit=$1 action=$2
  shift 2
  timeout "$limit" "$kev" -u experiments/kev.py "$action" \
    --base "$root/weights/qwen" --adapter "$root/weights/adapter" \
    --threads "$SLURM_CPUS_PER_TASK" --artifact "$r/kev3" "$@"
}
stage fit-tabular
benchmark fit
for split in train validation; do
  benchmark kev-input --partition "$split"
done
stage fit-kev
run_kev 1200 fit --input "$r/kev-input-train.npz" --val "$r/kev-input-validation.npz"
stage freeze-models
(cd "$r"; find models kev3 -type f -print0 | sort -z | xargs -0 sha256sum > fit.sha256)
run_kev 360 predict --input "$r/kev-input-validation.npz" --out "$r/kev-validation.npz"
stage release-frozen-test
(cd "$root/holdout"; sha256sum --quiet -c test.sha256)
cp "$root/holdout/test.jsonl" "$r/test.jsonl"
benchmark kev-input --partition test
run_kev 480 predict --input "$r/kev-input-test.npz" --out "$r/kev-test.npz"
stage benchmark-all-families
benchmark evaluate --with-kev --save-predictions
(cd "$r" && sha256sum --quiet -c fit.sha256)

stage archive
cd "$root"
tar -czf comparison.tar.gz --exclude='*.ckpt' --exclude='*.ckpt.sha256' \
  benchmark tabular-runtime.txt kev-runtime.txt base-commit.txt inputs.sha256 weights.sha256
sha256sum comparison.tar.gz > comparison.sha256
sha256sum --quiet -c comparison.sha256
stage complete
