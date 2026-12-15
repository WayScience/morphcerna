---
license: other
license_name: per-folder
license_link: https://huggingface.co/d33bs/morphcerna/blob/main/LICENSES.md
library_name: morphcerna
tags:
  - biology
  - microscopy
  - fluorescence
  - segmentation
  - image-quality
  - tabular
---

# morphcerna decision models

Small research models that make three decisions for a fluorescence microscopy field. They read 11 measurements taken from the image and decide:

1. **Focus:** is the image in focus or out of focus?
1. **Algorithm:** which nuclei-segmentation algorithm to run (Otsu threshold with connected components, or Otsu threshold with watershed)?
1. **Configuration:** which parameter setting to use for that algorithm?

This repository holds the models we trained and compared. They are research prototypes. Treat their outputs as evidence, not as production decisions.

**Each folder has its own licence.** Read [LICENSES.md](LICENSES.md) first. The Nimble adapter is non-commercial only.

## What is here

| Folder                      | What it is                                                                                                                                                                                                         | Size       | Built on                          |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- | --------------------------------- |
| `fixed`                     | The fixed recipe: one hand-set rule per task. The baseline.                                                                                                                                                        | 8 KB       | nothing                           |
| `lightgbm`                  | Gradient-boosted trees, one per task                                                                                                                                                                               | 150 KB     | nothing                           |
| `catboost`                  | Gradient-boosted trees, one per task                                                                                                                                                                               | 46 KB      | nothing                           |
| `tabpfn-context`            | The 11-number training rows and labels that TabPFN v2 reads at prediction time. It holds no TabPFN weights.                                                                                                        | 24 KB      | TabPFN v2 (weights not included)  |
| `kev-fine-tuned`            | Three decision heads and adapter changes, fine-tuned from Kev                                                                                                                                                      | 1.7 MB     | Kev-0.8B on Qwen3.5-0.8B-Base     |
| `kev-frozen-backbone`       | The same three heads, trained with the backbone frozen                                                                                                                                                             | 66 KB      | Kev-0.8B                          |
| `kev-pointer`               | The head that picks among the allowed choices, trained on the original Kev model                                                                                                                                   | 2.1 MB     | Kev-0.8B                          |
| `kev-residual`              | The correction layers (a residual correction and a linear control) applied on top of the Kev pointer's probabilities                                                                                               | 16 KB      | Kev pointer                       |
| `realmlp`                   | RealMLP TD, one fitted model per task, as safetensors plus JSON. Runs on NumPy alone.                                                                                                                              | 1.8 MB     | pytabkit (to train only)          |
| `tabm`                      | TabM, one fitted model per task, as safetensors plus JSON. Runs on NumPy and SciPy alone.                                                                                                                          | 8.6 MB     | pytabkit (to train only)          |
| `tabdpt`                    | TabDPT 1.3: the training rows it reads, as safetensors plus JSON. **No model weights**; they are upstream's.                                                                                                       | 42 KB      | TabDPT 1.3 (weights not included) |
| `safe-weights`, `code`      | The checks behind the three folders above, and the loader `code/safe_weights.py`.                                                                                                                                  | 0.1 MB     | nothing                           |
| `mitra-results`             | Mitra-v2 scores and refit check. **No weights**: Mitra fine-tunes inside each prediction.                                                                                                                          | 0.9 MB     | Mitra-v2 (autogluon)              |
| `tabicl-fine-tuned`         | TabICL v2 fine-tuned, one checkpoint per task. Each file also holds training state.                                                                                                                                | 3 × 331 MB | TabICL v2                         |
| `nimble-fine-tuned-adapter` | Two LoRA adapters (`algorithm/`, `focus/`) that teach Nimble to pick the algorithm and to call a field in or out of focus. Their base is the shipped Nimble model, with the Nimble adapter merged into Qwen3.5-9B. | 2 × 166 MB | Bespoke-Nimble-9B-v3              |

**No pickles.** RealMLP, TabM and TabDPT were first saved as Python pickles. A pickle can run code when it is loaded, so we replaced them with `.safetensors` files (numbers only) and `.json` files (settings). The pickles are no longer in this repository. Load the new files with `code/safe_weights.py`:

```python
from pathlib import Path
from safe_weights import load

# Also "tabm", and "tabdpt" with the tabdpt package.
model = load(Path("realmlp/image_qc"))
probabilities = model.predict_proba(rows)  # rows: (n, 11) array
```

We checked the new files against the pickles. For every task we predicted four frozen panels (Kromp, BBBC038v1, HeLaCytoNuc and the light-sheet z-sweep) from the new files alone, in a process that never imported pytabkit. The largest difference in any probability was 9e-7, no choice changed, and every panel score was identical. `safe-weights/verify-receipt.json` has the numbers and `safe-weights/export-receipt.json` has the hash of each source pickle. The `.pt` and `.ckpt` files hold only tensors, so `torch.load(path, weights_only=True)` reads them.

`SHA256SUMS` lists the checksum of every file. Each folder's `receipt.json`, `metadata.json` or `config.json` records how that model was trained.

## How well they did

These numbers come from the saved run files, not from this card. Higher is better. "Three-task score" is the mean of the focus, algorithm and configuration scores on the pilot test fields. "Chain F1" is the nucleus segmentation score you get when you follow the model's algorithm and configuration choices.

| Model                                           | Pilot three-task score | Pilot chain F1 | Aitslab chain F1 (10 fields) |
| ----------------------------------------------- | ---------------------- | -------------- | ---------------------------- |
| Fixed recipe                                    | 0.709                  | 0.797          | 0.833                        |
| LightGBM                                        | 0.723                  | 0.804          | 0.792                        |
| CatBoost                                        | 0.774                  | 0.800          | 0.792                        |
| TabPFN v2                                       | 0.774                  | 0.801          | 0.792                        |
| TabICL v2, fine-tuned where validation chose it | 0.774                  | 0.801          | 0.792                        |
| Kev fine-tuned                                  | 0.600                  | 0.790          | 0.792                        |
| Kev frozen backbone                             | 0.589                  | 0.790          | 0.792                        |
| Kev original pointer                            | 0.631                  | 0.795          | 0.821                        |
| Kev + trained residual (diagnostic)             | 0.773                  | 0.794          | 0.792                        |
| Kev prior, linear control (diagnostic)          | 0.774                  | 0.799          | 0.684                        |
| Nimble, fine-tuned adapters                     | 0.735                  | 0.797          | 0.833                        |
| Nimble, shipped, no training (not in this repo) | 0.659                  | 0.746          | 0.687                        |

What this shows, and what it does not:

- On the pilot test fields, most trained models beat the fixed recipe on the three-task score. Most of that gap is the focus step, not the segmentation choices. The segmentation scores are close to each other and to the fixed recipe.
- **Nothing beat the fixed recipe on Aitslab.** It scored 0.833. Every trained tabular model scored 0.792. Ten fields is a small test, and many models tie because they made the same choices.
- Kev fine-tuned scored below the fixed recipe on the pilot three-task score (0.600 against 0.709). Its focus step is the cause: focus macro F1 0.23, against 0.54 for the fixed recipe.
- The fine-tuned Nimble algorithm adapter matches the fixed recipe on the pilot and Aitslab chain scores. It does not beat it. Nimble's three-task score uses the fixed recipe's configuration. Its focus adapter scored 0.619 focus macro F1 on the pilot test fields (the shipped model 0.450, the fixed recipe 0.541) and 0.397 on the light-sheet z-sweep (the fixed recipe 0.410).
- **Correction.** Our first Nimble prompts named three of the 11 measurements in the wrong order. The error was ours, not Nimble's. We ran every Nimble row again with the right names and trained both adapters again. The algorithm scores did not change on any cohort, because each model gives one answer on every field. The adapters here are the retrained ones.
- The pilot test fields were looked at before for the residual and linear-control rows, so treat those two as diagnostic.
- The report has the independent cohorts (Kromp, BBBC038v1, HeLaCytoNuc, a light-sheet z-sweep), the intervals, and the storage and memory each model needs.

## Data

- **Focus:** BBBC006v1 images, split by well.
- **Algorithm and configuration:** BBBC039v1 images, split by plate.
- **Independent tests:** Aitslab-bioimaging1, Kromp (S-BSST265), BBBC038v1, HeLaCytoNuc, and a light-sheet z-sweep. No model was fitted or chosen on these.

The `tabpfn-context` rows are 11 summary numbers and a label per image. They are not images. Both source datasets are CC0. See [LICENSES.md](LICENSES.md).

## What is not here

- Upstream weights: Qwen3.5, Kev, TabPFN v2, the pretrained TabICL v2 checkpoint, and the shipped Nimble model. Download them from their own pages.
- TabDPT weights. Our `tabdpt` folder holds only the training rows. The model is upstream's `tabdpt1_3.safetensors` from `Layer6/TabDPT` (Apache-2.0). `tabdpt/*/model.json` records its SHA-256, and the loader refuses a different file.
- Mitra-v2 weights. It fine-tunes inside each prediction call, so no fitted model was saved. Only its results are here (`mitra-results`). Refitting would give a refit, not the exact model that was scored.
- AutoSegment. It is the cp-anywhere library, and it has no weights.

## Source

The code, tests and full report live in the morphcerna repository (github.com/d33bs/morphcerna). The Kev pointer needs the upstream Kev code at commit `6b719c3c3f367295f6ef336f4f751cf5ff970abc`.
