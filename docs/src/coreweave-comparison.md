# Full CoreWeave model comparison

CoreWeave SUNK job `263` completed on December 8, 2026. It fit or initialized all four model families and the fixed recipe, then compared all three tasks. It reproduced every top choice from the original workstation run. This is a fresh fit on the same frozen tables, not a new test cohort.

## Held-out results by task

| Model                   | Focus macro F1 ↑ | Out-of-focus recall at unseen offsets ↑ | Algorithm top-1 ↑ | Algorithm regret ↓ | Settings accuracy ↑ | Settings regret ↓ | Chained instance F1 ↑ |
| ----------------------- | ---------------: | --------------------------------------: | ----------------: | -----------------: | ------------------: | ----------------: | --------------------: |
| Fixed recipe            |            0.541 |                                   0.167 |             0.781 |             0.0112 |               0.406 |            0.0127 |                0.7972 |
| LightGBM                |            0.580 |                                   0.167 |             0.844 |             0.0059 |               0.438 |            0.0145 |                0.8042 |
| CatBoost                |            0.733 |                                   0.500 |             0.844 |             0.0050 |               0.438 |            0.0160 |                0.8005 |
| TabPFN v2               |            0.733 |                                   0.500 |             0.875 |             0.0059 |               0.438 |            0.0164 |                0.8007 |
| Kev-derived             |            0.230 |                                   0.000 |             0.781 |             0.0112 |               0.219 |            0.0309 |                0.7898 |
| Validation-selected mix |            0.580 |                                   0.167 |             0.781 |             0.0112 |               0.438 |            0.0160 |                0.7905 |

- **Focus:** CatBoost and TabPFN tied at 0.733 macro F1 and detected 12 of the 24 out-of-focus images at unseen offsets. Their macro F1 difference from the fixed recipe was +0.192 (paired well-bootstrap 95% interval +0.095 to +0.298). CatBoost had the lowest focus Brier score, 0.453. Both unseen offsets came from the same acquisition, not a different instrument.
- **Algorithm:** TabPFN matched the top-ranked candidate most often. CatBoost had the lowest mean loss in attainable instance F1 from choosing the wrong algorithm. Ties in the retrospectively scored grid can affect top-1 agreement without affecting regret.
- **Settings:** All forced choices stayed within the allowed grid. The fixed settings gave the lowest conditional regret and the highest conditional instance F1, despite lower exact agreement with the oracle. The conditional scores cover two candidate algorithms per field. They are not 64 independent fields.
- **Chained segmentation:** LightGBM led on point estimate, but every learned model's paired interval against the fixed recipe included zero. Kev did not lead any task under this recipe. This run does not compare against a larger or more extensively tuned Kev model.

The focus panel contains 48 fields from 12 wells. The segmentation panel contains 32 fields from four plates. These panels do not have both independent label types on the same images. Chained instance F1 measures algorithm selection and settings, not the effect of a focus gate on segmentation. [The written methodology](methodology.md) defines the oracle and matching rules.

## Paired segmentation results

| Model                   | Difference from fixed | 95% plate-bootstrap interval | Gains / ties / losses by field |
| ----------------------- | --------------------: | ---------------------------: | -----------------------------: |
| LightGBM                |               +0.0069 |           −0.0025 to +0.0151 |                    13 / 9 / 10 |
| CatBoost                |               +0.0032 |           −0.0101 to +0.0179 |                    12 / 5 / 15 |
| TabPFN v2               |               +0.0035 |           −0.0085 to +0.0151 |                    14 / 3 / 15 |
| Kev-derived             |               −0.0074 |           −0.0152 to +0.0019 |                    10 / 3 / 19 |
| Validation-selected mix |               −0.0067 |           −0.0143 to +0.0025 |                    10 / 5 / 17 |

The mix chose LightGBM for focus, the fixed recipe for algorithm selection, and CatBoost for settings. The mix made both segmentation choices at the demo’s 0.50 floor on just one field, and its mask scored 0.000 there. No model selection or threshold changed in response to the test scores.

## CPU cost

One AMD EPYC 9655P CPU node provided eight allocated CPUs, 32 GiB RAM, and no GPU. Slurm recorded 11 minutes 30 seconds elapsed including installation, and about 8.30 GiB peak batch RSS. Warm measurements are medians of seven one-row predictions per head. Tabular prediction used up to two CPU threads; Kev used eight. This compares the run recipes, not equal-thread hardware efficiency.

| Model        | Warm focus / algorithm / settings (ms) | Load (s) | Batch across three heads (s) | Peak scoring RSS (MiB) |
| ------------ | -------------------------------------: | -------: | ---------------------------: | ---------------------: |
| Fixed recipe |                  0.003 / 0.003 / 0.006 |    0.001 |                       0.0001 |                    149 |
| LightGBM     |                  0.031 / 0.025 / 0.025 |    0.501 |                       0.0006 |                    218 |
| CatBoost     |                  0.062 / 0.054 / 0.050 |    0.031 |                       0.0019 |                    167 |
| TabPFN v2    |            110.735 / 211.498 / 524.250 |    2.233 |                        1.646 |                    583 |
| Kev-derived  |            292.682 / 292.362 / 302.090 |    1.706 |                       36.626 |                   5159 |

Each batch scored 48, 32, and 64 rows for the three heads. These timings exclude feature extraction. The full comparison reused the frozen image measurements and oracle utilities. The earlier [CoreWeave replay](coreweave.md) checked feature extraction on one real TIFF. Kev’s one-epoch fit and validation ran for 149.7 seconds and wrote a 1.67 MB update. The update is not the model footprint: inference also needs the original Qwen base and Kev adapter. TabPFN stores numeric contexts and still needs its pretrained weights.

## Readback

The archive and every fitted artifact matched their hashes after transfer. A separate reader rebuilt the validation selection, scores for every head, paired comparisons, and the failure list from ten prediction files. The largest test probability difference from the original run was below 0.0093 (TabPFN settings). No saved top choice changed. The single seed, limited training budgets, and small source panels limit the conclusions.

See [the CoreWeave procedure](coreweave.md). The verified local run is `runs/coreweave-263/`. It contains the checksums, fitted models, timings, predictions, and comparison receipt. The standalone visual report is in its `site/visual-report/` directory. The report is published on GitHub Pages and the models are on Hugging Face.
