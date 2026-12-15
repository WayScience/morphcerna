# Reproduce the research benchmark

Use Python 3.11 with `uv`. macOS LightGBM also needs the native OpenMP runtime (for Homebrew installations, `brew install libomp`). Run the commands from the checkout. Keep data, trained weights and generated outputs outside Git. Use a fresh run directory; preparation and evaluation refuse to overwrite completed outputs.

```sh
uv sync --locked --extra benchmark
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$DATA/bbbc039" "$RUN"
for name in images masks metadata; do
  curl -fSL --max-time 120 "https://data.broadinstitute.org/bbbc/BBBC039/$name.zip" \
    -o "$DATA/bbbc039/$name.zip"
done
uv run --no-sync python experiments/fetch_focus.py "$DATA/bbbc006"
file=tabpfn-v2-classifier-v2_default.ckpt
revision=275f19d2add9c2c0de38f9ebaded3856599fa2e7
curl -fSL --max-time 120 \
  "https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/$revision/$file" \
  -o "$RUN/$file"
printf '%s  %s\n' cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49 "$file" \
  > "$RUN/$file.sha256"
for split in train validation; do
  uv run --no-sync python -m morphcerna.experiment \
    --seg "$DATA/bbbc039" --qc "$DATA/bbbc006" --split "$split" --out "$RUN/$split.jsonl"
done
uv run --no-sync python experiments/benchmark.py fit "$RUN"
```

`DATA` and `RUN` are absolute local directories you choose. For the tabular-only benchmark, freeze the models after `fit`, then continue:

```sh
uv run --no-sync python -m morphcerna.experiment \
  --seg "$DATA/bbbc039" --qc "$DATA/bbbc006" --split test --out "$RUN/test.jsonl"
uv run --no-sync python experiments/benchmark.py evaluate "$RUN"
uv run --no-sync morphcerna evaluate "$DATA/bbbc006/z16-n07.tif" \
  --models "$RUN/models/lightgbm"
```

For the Kev comparison, keep Transformers and TabPFN in separate virtual environments. Set `KEV_BASE` and `KEV_ADAPTER` to local folders containing the pinned models in `experiments/manifests/sources.json`. The base folder needs the model shard, index, config and tokenizer files; the adapter folder needs the LoRA safetensors and adapter config. The original pointer head is not loaded.

```sh
uv venv --python 3.11 "$KEV_ENV"
uv pip install --python "$KEV_ENV/bin/python" -r experiments/kev-requirements.txt
```

Create the training inputs before touching test annotation files:

```sh
for split in train validation; do
  uv run --no-sync python experiments/benchmark.py kev-input "$RUN" --partition "$split"
done
"$KEV_ENV/bin/python" experiments/kev.py fit --base "$KEV_BASE" --adapter "$KEV_ADAPTER" \
  --input "$RUN/kev-input-train.npz" --val "$RUN/kev-input-validation.npz" --artifact "$RUN/kev3"
```

After both the tabular and Kev fits complete, prepare test as above, export its label-free matrices with `kev-input --partition test`, and run `experiments/kev.py predict` for validation and test. Use `--input "$RUN/kev-input-$split.npz" --out "$RUN/kev-$split.npz"` and the same base, adapter and artifact paths. Then run `experiments/benchmark.py evaluate "$RUN" --with-kev` once. Do not first run `evaluate` into the same directory; it refuses to overwrite the test report.

## Reproduce the external segmentation test

Download the `test_nuclei.zip` file listed in `experiments/manifests/sources.json`. Use a new `TRANSFER` directory. Preparation checks the archive digest and reads only the images.

```sh
uv run --no-sync python -m experiments.transfer prepare "$ARCHIVE" "$TRANSFER"
for arm in fixed lightgbm catboost tabpfn; do
  uv run --no-sync python -m experiments.transfer predict-tabular \
    "$TRANSFER" "$RUN/models" "$arm" --checkpoint "$RUN/tabpfn-v2-classifier-v2_default.ckpt"
done
"$KEV_ENV/bin/python" experiments/kev.py predict --base "$KEV_BASE" --adapter "$KEV_ADAPTER" \
  --input "$TRANSFER/inputs.npz" --artifact "$RUN/kev3" --out "$TRANSFER/kev3.npz"
```

Use the same input file to score the separately trained heads-only control. To score TabICLv2, pass the pinned upstream checkpoint and the saved `fitted` directory to `experiments.tabicl_compare predict`. Pass the unchanged `kev-input-train.npz` as the context and the external `inputs.npz` as the query. The original pointer arm uses `experiments.kev_pointer prepare` and `predict` with the pinned Kev source checkout and `head.pt`.

After you save all predictions, call `experiments.transfer evaluate` with the archive, run directory, and one `--prediction ARM NPZ` pair per arm. To reproduce the results without decoding the source images again, call `experiments.transfer verify` with the run directory and the same prediction pairs. See [the follow-up](follow-up.md) for the recorded comparison.

## Generate the report and stage model bundles

Run the gallery against the same segmentation archives. It rebuilds the recorded recommendations and compares each score to the benchmark.

```sh
uv run --no-sync python experiments/failure_gallery.py "$DATA/bbbc039" "$RUN"
```

To stage local model bundles, place the exact upstream licenses in `"$RUN/licenses"`. The Kev-only commands are necessary only for a run with Kev predictions.

```sh
mkdir -p "$RUN/licenses"
curl -fSL --max-time 60 \
  https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/275f19d2add9c2c0de38f9ebaded3856599fa2e7/LICENSE.txt \
  -o "$RUN/licenses/tabpfn.txt"
# Kev runs only:
curl -fSL --max-time 60 \
  https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/resolve/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/LICENSE \
  -o "$RUN/licenses/kev3.txt"
curl -fSL --max-time 60 https://raw.githubusercontent.com/jaredpalmer/kev/kev-1.0/LICENSE \
  -o "$RUN/licenses/kev-adapter.txt"
```

Choose a new path for `REVIEW`. The generator leaves the frozen run unchanged and does not upload files.

```sh
uv run --no-sync python experiments/report.py "$RUN" --output "$REVIEW"
for bundle in "$REVIEW"/release-review/*/; do
  (cd "$bundle" && shasum -a 256 -c SHA256SUMS) || exit 1
done
```

## How scores are constructed

The candidate families share an Otsu threshold, adjusted relative to the fifth-percentile background. One labels connected components; the other uses prominence-one distance-transform markers followed by watershed. Both try the same six combinations of threshold scale and minimum area. The utility is instance F1 at IoU ≥ 0.50, one-to-one maximum-cardinality matching. Two empty masks score 1, and one empty mask scores 0. For tied utilities the first algorithm or grid entry wins, so agreement can favor that entry even when regret is zero. Top-2 accuracy is uninformative with two options.

LightGBM and CatBoost tune 20 vs. 40 iterations by validation accuracy. TabPFN v2 uses one CPU estimator and a pinned external checkpoint. There is no TabPFN weight fine-tune; its fitted context is a numeric training table. The fixed recipe uses a learned focus threshold and the best constant segmentation choices on training fields. Kev is a bounded one-epoch comparison: numeric features become ordered rounded text, shared weights initialize from published Kev LoRA, final-layer LoRA tensors and three new heads are updated together, and only these changed tensors are saved. The original pointer head is not used. This is not a canonical Kev architecture or an exhaustive tuning comparison.

Validation-only temperature scaling minimizes log loss over a fixed grid. Model families for the mixed chain are chosen on validation (focus macro F1, algorithm regret, and parameter regret); reported test scores never pick a model. Intervals resample acquisition groups, and segmentation comparisons are paired against the fixed recipe. The report includes per-field errors and separate focal-offset strata. CPU timing separates feature extraction, model load, batch scoring and warm single-row scoring. The confidence sweep is descriptive; it does not establish a safe deployment threshold.
