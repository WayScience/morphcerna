______________________________________________________________________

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

______________________________________________________________________

# morphcerna decision models

Small research models that make three decisions for a fluorescence microscopy field. They read 11 measurements taken from the image and decide:

1. **Focus:** is the image in focus or out of focus?
1. **Algorithm:** which nuclei-segmentation algorithm to run (Otsu threshold with connected components, or Otsu threshold with watershed)?
1. **Configuration:** which parameter setting to use for that algorithm?

This repository holds the models we trained and compared. They are research prototypes. Treat their outputs as evidence, not as production decisions.

**Each folder has its own licence.** Read [LICENSES.md](LICENSES.md) first. The Nimble adapter is non-commercial only.

## What is here

| Folder                      | What it is                                                                                                                                      | Size       | Built on                         |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ---------- | -------------------------------- |
| `fixed`                     | The fixed recipe: one hand-set rule per task. The baseline.                                                                                     | 8 KB       | nothing                          |
| `lightgbm`                  | Gradient-boosted trees, one per task                                                                                                            | 150 KB     | nothing                          |
| `catboost`                  | Gradient-boosted trees, one per task                                                                                                            | 46 KB      | nothing                          |
| `tabpfn-context`            | The 11-number training rows and labels that TabPFN v2 reads at prediction time. It holds no TabPFN weights.                                     | 24 KB      | TabPFN v2 (weights not included) |
| `kev-fine-tuned`            | Three decision heads and adapter changes, fine-tuned from Kev                                                                                   | 1.7 MB     | Kev-0.8B on Qwen3.5-0.8B-Base    |
| `kev-frozen-backbone`       | The same three heads, trained with the backbone frozen                                                                                          | 66 KB      | Kev-0.8B                         |
| `kev-pointer`               | The head that picks among the allowed choices, trained on the original Kev model                                                                | 2.1 MB     | Kev-0.8B                         |
| `kev-residual`              | The correction layers (a residual correction and a linear control) applied on top of the Kev pointer's probabilities                            | 16 KB      | Kev pointer                      |
| `realmlp`                   | RealMLP TD (pytabkit), one fitted model per task. **Python pickles: see the warning below.**                                                    | 1.9 MB     | pytabkit                         |
| `tabm`                      | TabM (pytabkit), one fitted model per task. **Python pickles.**                                                                                 | 8.6 MB     | pytabkit                         |
| `mitra-results`             | Mitra-v2 scores and refit check. **No weights**: Mitra fine-tunes inside each prediction.                                                       | 0.9 MB     | Mitra-v2 (autogluon)             |
| `tabicl-fine-tuned`         | TabICL v2 fine-tuned, one checkpoint per task. Each file also holds training state.                                                             | 3 × 331 MB | TabICL v2                        |
| `nimble-fine-tuned-adapter` | A LoRA adapter that teaches Nimble to pick the algorithm. Its base is the shipped Nimble model, with the Nimble adapter merged into Qwen3.5-9B. | 166 MB     | Bespoke-Nimble-9B-v3             |

**Pickle warning.** The `realmlp` and `tabm` files are Python pickles of whole fitted objects. Loading a pickle can run code. Only load them if you trust this repository, and check `SHA256SUMS` first. The `.pt` and `.ckpt` files hold only tensors, so `torch.load(path, weights_only=True)` reads them. We checked every pickled name in them.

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
| Nimble, fine-tuned adapter                      | no focus step          | 0.797          | 0.833                        |
| Nimble, shipped, no training (not in this repo) | no focus step          | 0.746          | 0.687                        |

What this shows, and what it does not:

- On the pilot test fields, most trained models beat the fixed recipe on the three-task score. Most of that gap is the focus step, not the segmentation choices. The segmentation scores are close to each other and to the fixed recipe.
- **Nothing beat the fixed recipe on Aitslab.** It scored 0.833. Every trained tabular model scored 0.792. Ten fields is a small test, and many models tie because they made the same choices.
- Kev fine-tuned scored below the fixed recipe on the pilot three-task score (0.600 against 0.709). Its focus step is the cause: focus macro F1 0.23, against 0.54 for the fixed recipe.
- The fine-tuned Nimble adapter matches the fixed recipe on both cohorts. It does not beat it.
- The pilot test fields were looked at before for the residual and linear-control rows, so treat those two as diagnostic.
- The report has the independent cohorts (Kromp, BBBC038v1, HeLaCytoNuc, a light-sheet z-sweep), the intervals, and the storage and memory each model needs.

## Data

- **Focus:** BBBC006v1 images, split by well.
- **Algorithm and configuration:** BBBC039v1 images, split by plate.
- **Independent tests:** Aitslab-bioimaging1, Kromp (S-BSST265), BBBC038v1, HeLaCytoNuc, and a light-sheet z-sweep. No model was fitted or chosen on these.

The `tabpfn-context` rows are 11 summary numbers and a label per image. They are not images. Both source datasets are CC0. See [LICENSES.md](LICENSES.md).

## What is not here

- Upstream weights: Qwen3.5, Kev, TabPFN v2, the pretrained TabICL v2 checkpoint, and the shipped Nimble model. Download them from their own pages.
- TabDPT. Its fitted file embeds the upstream TabDPT weights and holds only the training rows we gave it, which are already in `tabpfn-context`. Refit it from those rows.
- Mitra-v2 weights. It fine-tunes inside each prediction call, so no fitted model was saved. Only its results are here (`mitra-results`). Refitting would give a refit, not the exact model that was scored.
- AutoSegment. It is the cp-anywhere library, and it has no weights.

## Source

The code, tests and full report live in the morphcerna repository (github.com/d33bs/morphcerna). The Kev pointer needs the upstream Kev code at commit `6b719c3c3f367295f6ef336f4f751cf5ff970abc`.
