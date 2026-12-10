# Kev and TabICLv2 follow-up

The Kev and TabICLv2 control runs use the original, previously inspected panels. The final section reports a separate segmentation test on new plates.

## Kev: fine-tuning is verified

The model loads the Qwen3.5-0.8B base at `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` and the Kev adapter at `9a45d25eb2ab761841196625383fa1dff0e56c1e`. Both use Apache 2.0 terms. One backbone feeds separate heads for focus, algorithm selection, and parameter configuration. Our model replaces the original Kev pointer head. It does not require that pointer head at inference.

Job `263` trained the three heads and updated the final layer's LoRA tensors in one shared model. An audit compared the saved `three-heads.safetensors` with the pinned upstream adapter. All 14 eligible adapter tensors changed, across 401,408 values. The saved file contains all three task heads. The rest of the pretrained backbone stayed frozen. A fresh process in job `272` loaded the original artifact and exactly reproduced all three full test prediction arrays.

Job `272` also trained a new three-head model with the entire backbone and adapter frozen. It used the same development data, seed, loss, head learning rate, one-epoch budget, and validation-based calibration. That model is saved separately under `runs/coreweave-272/control/`.

| Kev-derived arm                 | Focus macro F1 | Algorithm top-1 | Settings regret ↓ | Chained instance F1 |
| ------------------------------- | -------------: | --------------: | ----------------: | ------------------: |
| Frozen backbone, trained heads  |          0.200 |           0.781 |            0.0309 |               0.790 |
| Fine-tuned LoRA, trained heads  |          0.230 |           0.781 |            0.0309 |               0.790 |
| Original Kev pointer, zero-shot |          0.323 |           0.781 |            0.0285 |               0.795 |

The two trained Kev arms tied on all 32 segmentation fields. The focus difference was +0.030, with a paired well-bootstrap 95% interval of 0.000 to +0.087. This does not establish a benefit of the LoRA update. The zero-shot pointer used the original upstream head and temperature. Its scores were higher than those of either trained Kev arm, but below the fixed recipe (0.541 focus macro F1 and 0.797 chained instance F1). The `runs/kev-pointer-pilot/` directory holds all 144 probability rows and the scoring receipt.

## TabICLv2: pretrained and adapted models

Job `275` used `tabicl` 2.2.1 (source revision `5cbfd7911897f727e858bafab0ebc4eca513a97c`). It loaded the BSD-3-Clause `tabicl-classifier-v2-20260212.ckpt` from `jingang/TabICL` at `4dcd344ece2c00be9e831fdd35bed57b5ad83e19`. For each task, it compared pretrained weights with the result of a two-epoch CPU fine-tuning budget. Checkpoint selection used validation log loss and allowed the pretrained checkpoint to win. Each scoring stage loaded the selected checkpoints from disk.

| TabICLv2 arm                          | Focus macro F1 | Algorithm top-1 | Settings regret ↓ | Chained instance F1 |
| ------------------------------------- | -------------: | --------------: | ----------------: | ------------------: |
| Pretrained                            |          0.733 |           0.875 |            0.0160 |               0.801 |
| Validation-selected after fine-tuning |          0.733 |           0.875 |            0.0160 |               0.801 |

The selected focus and algorithm checkpoints each changed 390 tensors. The configuration arm trained, but validation retained the pretrained weights. None of the saved top choices changed after fine-tuning. The chain's paired difference versus fixed was +0.0035 (95% plate interval −0.0085 to +0.0151).

On six CPU threads, median warm single-row times were 37.7, 56.7, and 95.6 ms across the three tasks. The CPU job finished in 3m 23s, including installation. It used no GPU. All three selected checkpoints passed SHA-256 checks after transfer to `runs/coreweave-275-verified/fitted/`. A fresh macOS CPU process matched every Linux test choice across both arms. The largest absolute probability difference was 4.77e−6.

## Independent segmentation test

We ran the frozen models on all ten published test fields from five CX7 plates in [Aitslab-bioimaging1](https://doi.org/10.5281/zenodo.6657260), CC BY 4.0. None of these plates entered the morphcerna training or validation sets. We used the authors' 8-bit PNGs and decoded each distinct RGB color as one annotated object. The [data paper](https://doi.org/10.1016/j.dib.2022.108769) defines those objects as nuclei, fragments, or micronuclei.

We saved model predictions before reading the annotations. The evaluation used the original feature schema, both algorithms, all six configurations per algorithm, and the same instance-matching rule. No model or threshold changed in response to this cohort. The 8-bit input and broader annotation scope both differ from the pilot. The test does not isolate the effect of the microscope alone.

| Model arm                                    | Chained instance F1 | Difference from fixed | 95% plate-bootstrap interval |
| -------------------------------------------- | ------------------: | --------------------: | ---------------------------: |
| Fixed recipe                                 |               0.833 |                 0.000 |               0.000 to 0.000 |
| LightGBM, CatBoost, TabPFN v2                |          0.792 each |                −0.041 |             −0.067 to −0.025 |
| Kev-derived, with and without LoRA updates   |          0.792 each |                −0.041 |             −0.067 to −0.025 |
| TabICLv2, pretrained and validation-selected |          0.792 each |                −0.041 |             −0.067 to −0.025 |
| Original Kev pointer, zero-shot              |               0.821 |                −0.012 |             −0.022 to −0.008 |

Every arm selected connected components on all ten fields, the best evaluated method for each field. Differences came from the configuration, not the algorithm. The fixed recipe chose configuration 2. The seven fitted or context-based arms chose configuration 0 and did worse on eight fields. The original pointer chose configuration 3 and did worse on seven fields, with two ties and one improvement.

The best configurations in the grid averaged 0.854 F1. This is a small transfer test, not a universal ranking. The lowest pilot training-field 95th-percentile intensity was 156. The highest value on the new cohort was 109. That shift is consistent with different input encoding, but the run does not prove it caused the configuration errors.

The `runs/aits-transfer-verified/` directory contains the panel, input matrices, per-field oracle scores, nine prediction files, metrics, and SHA-256 manifest. `experiments.transfer verify` reconstructs the metrics from those saved inputs. The test has no focus labels.

Independent focus remains open. The [FluoMix study](https://fluoclip.github.io/) describes ordinal focus levels. We did not verify a downloadable archive and label manifest for this test. Report rank separately from binary classification unless the source provides an independent basis for a fixed binary mapping.
