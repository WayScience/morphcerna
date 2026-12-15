# Held-out pilot results

See [how to open the full results report](visual-report-build.md) for sortable scores and side-by-side nuclei outlines.

The validation-selected mix scored **0.791 instance F1** on 32 BBBC039 fields from four held-out plates. The fixed recipe scored **0.797**. The paired difference was −0.007 (plate-bootstrap 95% interval −0.014 to +0.002). This pilot did not establish an improvement over the fixed recipe.

| Model                   | Focus macro F1 | Out-of-focus recall at unseen offsets | Algorithm top-1 | Algorithm regret | Parameter regret | Segmentation chain F1 |
| ----------------------- | -------------: | ------------------------------------: | --------------: | ---------------: | ---------------: | --------------------: |
| Fixed recipe            |          0.541 |                                 0.167 |           0.781 |            0.011 |            0.013 |                 0.797 |
| LightGBM                |          0.580 |                                 0.167 |           0.844 |            0.006 |            0.015 |                 0.804 |
| CatBoost                |          0.733 |                                 0.500 |           0.844 |            0.005 |            0.016 |                 0.800 |
| TabPFN v2               |          0.733 |                                 0.500 |           0.875 |            0.006 |            0.016 |                 0.801 |
| Kev-derived             |          0.230 |                                 0.000 |           0.781 |            0.011 |            0.031 |                 0.790 |
| Validation-selected mix |          0.580 |                                 0.167 |           0.781 |            0.011 |            0.016 |                 0.791 |

Validation chose LightGBM for focus, the fixed algorithm rule, and CatBoost for parameters. Against the fixed recipe, the mix improved 10 fields, tied on 5, and did worse on 17. LightGBM had the highest test chain score, but its paired interval still included zero (−0.003 to +0.015). The one-epoch Kev-derived model did not lead any task. Test scores did not change the selection.

The mix kept the fixed algorithm on all 32 fields. It replaced configuration 2 with configuration 0 on 30 fields. CatBoost had lower configuration regret than the fixed recipe on validation (0.0085 versus 0.0100). On test, that ordering reversed (0.0160 versus 0.0127). The configuration change accounts for the chain difference. This comparison does not establish why CatBoost preferred configuration 0.

Focus used 48 BBBC006 fields from 12 held-out wells. The 24 fields at unseen offsets were all out of focus, so the table reports recall for that subset. This was not a new plate or instrument. Segmentation used a separate dataset, so the chain does not test whether QC helps segmentation.

## Confidence and failure cases

The main table scores the highest-probability choice on every field. At the demo's 0.50 confidence floor, the mixed model returned both segmentation decisions on **1 of 32** fields. The mask for that field scored 0.000 instance F1. At 0.70 or 0.90, no field passed both heads. These counts do not justify changing the threshold on the test set.

The retrospective best grid choices averaged 0.826 instance F1. All forced-choice parameter recommendations belonged to the allowed grid. That does not make the settings good: the largest gap between a mixed recommendation and the oracle was 0.231 F1. The local gallery reconstructs 12 high-regret cases and verifies their scores before it writes overlays.

## CPU cost

Measured on Apple M4 Pro, macOS arm64. Warm inference used up to seven single-row repetitions per head after warmup. Peak RSS includes the runtime and model in the scoring process, not image feature extraction.

| Model        | Focus ms | Algorithm ms | Configuration ms | Peak RSS MiB |
| ------------ | -------: | -----------: | ---------------: | -----------: |
| Fixed recipe |    0.004 |        0.003 |            0.007 |        136.5 |
| LightGBM     |    0.044 |        0.046 |            0.057 |        210.3 |
| CatBoost     |    0.054 |        0.048 |            0.045 |        170.9 |
| TabPFN v2    |  154.070 |      238.874 |          523.309 |        597.2 |
| Kev-derived  | 4833.430 |     4251.090 |         4673.409 |       4810.3 |

Median feature extraction took 98.24 ms per BBBC006 field and 109.94 ms per BBBC039 field during parallel preparation. These are per-field wall times, not serial throughput. The run receipt keeps batch row counts, batch times, and raw samples. The small Kev update is not the model's total footprint: inference still needs the pinned external base and adapter.

## Reproduce and inspect

Follow the [reproduction procedure](methodology.md). `metrics.json` contains per-task scores, calibration, paired intervals, per-field segmentation decisions, and timing samples. `selection.json` records the validation choices. `failure-cases.csv`, `failure-gallery/index.html`, and `chain-f1.svg` show error cases and the chain comparison. The checked-in plan records the publication status.

A replay with the frozen development and test tables reproduced the validation selection, task metrics, composed metrics, and failure CSV exactly. It regenerated all tabular predictions and reused the frozen Kev predictions. A separate CPU smoke test reloaded the staged Kev weights and reproduced one archived prediction per head. Neither check retrained models.

The [CoreWeave CPU replay](coreweave.md) first verified portability for the fixed recipe, LightGBM, and CatBoost. The [full CoreWeave comparison](coreweave-comparison.md) then refit or initialized all families on Linux and reproduced every test top choice. Both checks used the same wells and plates. Neither extends the biological evaluation.

The [follow-up results](follow-up.md) report the Kev training audit, the TabICLv2 checkpoints, and the separate Aitslab segmentation test.
