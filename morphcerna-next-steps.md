# morphcerna: Next Steps and Research Implementation Plan

**Status:** Kev and TabICLv2 models verified. First independent segmentation test completed. Independent focus and publication remain open.
**Project:** https://github.com/d33bs/morphcerna
**Package foundation:** https://github.com/CU-DBMI/template-uv-python-research-software

## 1. Objective and scope

Determine whether fine-tuned pretrained decision models improve microscopy focus assessment, segmentation algorithm selection, and parameter configuration relative to fixed recipes and conventional machine learning.

Deliver a reproducible **research demonstration package**, not a production deployment. Publish eligible trained model artifacts to Hugging Face with model cards and exact references in the project; publish a static interactive report on GitHub Pages.

## 2. Completed pilot and limitations

CoreWeave SUNK job 263 reproduced the workstation comparison of LightGBM, CatBoost, TabPFN v2, Kev-derived, and a fixed recipe. It ran in 11m 30s on eight CPUs without a GPU. Checksums and saved predictions were verified; 59 tests passed.

| Model                   | Nuclei instance F1 | Focus macro F1 |
| ----------------------- | -----------------: | -------------: |
| Fixed recipe            |              0.797 |          0.541 |
| LightGBM                |          **0.804** |          0.580 |
| CatBoost                |              0.800 |      **0.733** |
| TabPFN v2               |              0.801 |      **0.733** |
| Kev-derived             |              0.790 |          0.230 |
| Validation-selected mix |              0.791 |          0.580 |

TabPFN had top-1 algorithm accuracy of 0.875; CatBoost had the lowest algorithm-selection regret; the fixed recipe had the lowest parameter-configuration regret. The selected mix's paired difference versus fixed was -0.007 (95% plate interval -0.014 to +0.002). The pilot did **not** establish improved end-to-end segmentation. Focus was assessed on 48 images from 12 wells; segmentation on 32 fields from four held-out plates. These are small, separate panels and do not establish cross-instrument transfer or whether focus screening improves segmentation.

Existing outputs: `docs/src/coreweave-comparison.md` and `runs/coreweave-263/site/visual-report/index.html`. Sources: [BBBC006v1](https://bbbc.broadinstitute.org/BBBC006) and [BBBC039v1](https://bbbc.broadinstitute.org/BBBC039).

## 3. Versioned decision specifications

Define a machine-readable specification for each task with: task ID/version, intended scientific use, input feature schema, allowed outputs, oracle/label generation, train/validation/test splits, loss and metrics, calibration and abstention rules, provenance, and known limits. Use constrained outputs, not free-form prose.

### Task 1: Focus assessment

- **Decision:** in focus / out of focus, with probabilities and optional review flag.
- **Inputs:** CP Anywhere measurements, sharpness/texture/intensity features and permissible acquisition metadata.
- **Metrics:** macro F1, out-of-focus recall, false-accept rate, calibration, performance at unseen offsets.
- **Boundary:** do not claim broader image-quality detection without labels for other defects.

### Task 2: Segmentation algorithm selection

- **Decision:** choose from a versioned catalog of supported segmentation methods.
- **Inputs:** image measurements, scientific objective, focus decision and allowed algorithms.
- **Labels:** best evaluated method using independent reference masks, with tie-handling defined in advance.
- **Metrics:** top-1 accuracy, regret relative to best tested method, downstream instance F1.

### Task 3: Parameter configuration

- **Decision:** choose a valid preset/configuration for the selected algorithm.
- **Inputs:** image measurements, scientific objective, selected method, supported configuration catalog.
- **Labels:** measured performance of candidate configurations against independent masks.
- **Metrics:** configuration regret, downstream instance F1, invalid-choice rate, improvement over defaults.

Never expose ground-truth masks, oracle scores, or post-segmentation performance as model inputs when making pre-segmentation decisions.

## 4. Model matrix

| Approach     | Training / adaptation                               | Research role                              |
| ------------ | --------------------------------------------------- | ------------------------------------------ |
| Fixed recipe | None                                                | Reference baseline                         |
| LightGBM     | Supervised tabular                                  | Conventional efficient baseline            |
| CatBoost     | Supervised tabular                                  | Second tree-ensemble baseline              |
| TabPFN v2    | Pretrained tabular, existing setup                  | Foundation-model baseline                  |
| Kev-derived  | Verify and fine-tune shared backbone + 3 task heads | Decision-model architecture study          |
| TabICLv2     | Evaluate pretrained and task-fine-tuned variants    | Independent pretrained tabular model study |

Use the same CP Anywhere measurements, label construction, splits, and available decision-time information. Record serialization and preprocessing differences. Include frozen-vs-fine-tuned ablations; do not assume architectural equivalence where it does not exist.

## 5. Priority A — Verify and complete Kev fine-tuning

**Verified:** Job `263` saved a genuinely fine-tuned shared Kev-derived model, not a heads-only model. The tensor audit compared the saved update with the pinned upstream adapter: all 14 final-layer LoRA tensors changed. The artifact also contains all three task heads. The rest of the pretrained backbone stayed frozen. Job `272` trained a separate heads-only control and exactly reproduced job `263`'s three prediction arrays from the original artifact.

- [x] Identify exact upstream Kev checkpoint, revision, architecture, and license.
- [x] Inspect current training scripts, logs, optimizer parameter groups, checkpoint tensors and model loading code.
- [x] Verify one shared backbone across three heads.
- [x] Compare saved adapter tensors against the pinned upstream weights; verify all three serialized heads.
- [x] Run the paired frozen-backbone + trained-heads control against the fine-tuned model. All 32 segmentation outcomes tied. Focus macro F1 was 0.200 versus 0.230 (heads only versus fine-tuned); the paired well interval for the gain includes zero.
- [x] Run the original pretrained Kev pointer model on all three pilot tasks and on the independent segmentation cohort. Its pointer head is not part of the three-head artifact.
- [x] Save seeds, losses, training receipts, revision hashes, predictions and measured runtimes.
- [x] Reload the original artifact in a fresh process and reproduce all three full prediction arrays.

**Gate passed:** The trained artifact is `runs/coreweave-263/benchmark/kev3/three-heads.safetensors`. It contains the LoRA update and all three heads. It needs the pinned Qwen and Kev upstream weights at load time.

### Follow-up: keep Kev's original pointer head

- Compare the untouched pointer with two runs that update its existing head and leave the backbone and LoRA frozen. Keep prompts, option order, starting weights, and training budget matched.
- Compare exact-winner targets with targets that give similar credit to settings with similar instance F1. Focus uses the original binary label in both runs.
- Select on validation only. Keep the untouched pointer if no checkpoint improves the validation score. Report comparison with the fixed recipe and tree baselines by task. Treat the old test results as diagnostic; use a new acquisition before claiming an improvement over traditional models.
- Run model tests, training, and evaluation on CoreWeave.

CoreWeave job `288` fitted both variants. Job `292` passed the three targeted
tests, reloaded the selected weights, matched the saved validation predictions,
and verified the output checksums. Exact-winner training selected epoch 3:
validation overall F1 rose from 0.791137 to 0.791149. Utility-weighted training
selected the untouched pointer. On the previously inspected test split, the
exact-winner checkpoint lowered focus macro F1 from 0.323 to 0.305. Algorithm
F1 (0.815), settings F1 (0.756), and all 32 segmentation chain scores tied the
original. The fixed recipe's chain F1 was 0.797 versus 0.795 for both pointers.
This does not justify replacing the original pointer.

### Follow-up: fit small corrections without changing Kev weights

The correction adds a learned linear adjustment to each frozen Kev score.
The matched linear control uses the same features and labels but does not use
Kev. Each correction must improve its validation task score by at least 0.005.
Validation selected corrections for focus and configuration and kept the original
pointer for algorithm selection. CoreWeave job `300` reproduced the fitted JSON,
predictions, and metrics from job `298` byte for byte. The full suite passed all
78 tests on CoreWeave job `302`.

On the previously inspected pilot test, corrected focus macro F1 rose from
0.323 to 0.733. Both the linear control and CatBoost scored 0.733. The correction
raised configuration F1 from 0.756 to 0.770, still below the fixed recipe's 0.772.
Algorithm F1 stayed at 0.815. The corrected chain scored 0.7945, below the linear
control (0.7988), fixed recipe (0.7972), and LightGBM (0.8042). The paired chain
difference versus the fixed recipe was −0.0028 (plate-grouped 95% interval:
−0.0064 to +0.0008).

The focus gain does not demonstrate an advantage from Kev. Keep the linear
control in future comparisons. Use untouched acquisitions to test whether model
changes transfer before selecting a replacement.

CoreWeave jobs `306` and `309` applied both saved models to the previously scored
Aitslab panel without refitting. The panel has 10 fields from five acquisitions
and no focus labels. The corrected Kev chain scored 0.792, below original Kev
(0.821) and the fixed recipe (0.833), but above the linear control (0.684).
Corrected Kev and original Kev chose the same algorithm on all 10 fields.
The drop from original Kev came from the configuration correction. The
correction lost to the fixed recipe on eight of 10 fields. Do not promote this
correction based on the pilot. CoreWeave job `308` passed all 79 tests.

## 6. Priority B — Add and fine-tune TabICLv2

Reference: https://github.com/soda-inria/tabicl

- [x] Pin the upstream checkpoint and runtime. CoreWeave job `275` verified CPU fine-tuning for this pilot.
- [x] Establish a pretrained baseline on all three tasks.
- [x] Fine-tune separate task predictors on training rows. Select checkpoints on validation log loss.
- [x] Compare on the original test set and the separate segmentation cohort. Neither showed better top choices after TabICLv2 adaptation.
- [x] Copy the selected checkpoints, verify their hashes, and reproduce all original test choices in a fresh local process. The focus and algorithm checkpoints contain changed weights. Validation retained the original configuration weights.
- [x] Record CPU runtime in the [follow-up results](docs/src/follow-up.md).
- [ ] Measure GPU training cost only if a GPU run is needed and authorized.

A shared three-head TabICLv2 design is optional; its primary value is testing a different pretrained **tabular** decision-model base. If fine-tuning is unsupported or too costly, report the limitation and retain the pretrained baseline.

## 7. Priority C — Strengthen evaluation

- [x] Test frozen models on the complete published Aitslab-bioimaging1 test panel. No new annotation or refitting was needed.
- [x] Add independent human focus labels for external video transfer. A separate fluorescence focus panel remains open.
- [ ] Keep related fields, plates and focus planes grouped appropriately; prevent duplicates and preprocessing leakage.
- [x] Freeze the original development split and upstream archive hash. Save external predictions before opening reference masks.
- [ ] Evaluate each task separately before the chained `focus → algorithm → parameters → segmentation` workflow.
- [ ] Distinguish forced-choice scores from confidence-gated/manual-review behavior.
- [ ] Report paired uncertainty intervals, per-dataset outcomes, regret, calibration and error categories.
- [ ] Test unseen focal offsets and, if independent data permit, other microscopes/assays.
- [x] Trace the original mix's shortfall to the changed configuration. The algorithm stayed the same on all 32 fields. Configuration regret reversed between validation and test.
- [x] Report the negative transfer result and its limits. The fixed recipe scored 0.833. All seven fitted or context-based arms scored 0.792. These ten fields have no focus labels.

Prioritize independent acquisition conditions over additional fields from the same source.

### Independent focus: Arcadia video transfer

CoreWeave job `346` scored seven frozen models on the [Arcadia focus study](https://doi.org/10.57844/arcadia-d86f-498c).
The published stack has 180 frames from six original videos: three brightfield
and three differential interference contrast (DIC). The scoring rule used the
majority of four human ratings and excluded 14 ties. The remaining 166 frames
included 72 in focus and 94 out of focus. No model fit or threshold change used
this panel. The run saved all prediction hashes before reading the ratings.

| Model | Focus macro F1 | Brightfield | DIC |
| --- | ---: | ---: | ---: |
| CatBoost | 0.588 | 0.783 | 0.278 |
| Fixed recipe | 0.449 | 0.341 | 0.278 |
| LightGBM | 0.449 | 0.341 | 0.278 |
| Kev with learned correction | 0.362 | 0.341 | 0.381 |
| Matched linear model | 0.362 | 0.341 | 0.381 |
| Original Kev | 0.303 | 0.325 | 0.278 |
| TabPFN | 0.303 | 0.325 | 0.278 |

Original Kev called every frame in focus. The correction and its matched
linear control called every frame out of focus. CatBoost also called every DIC
frame in focus. These scores describe transfer across imaging modalities, not
fluorescence focus accuracy or 166 independent specimens. The videos do not
have nucleus instance masks. Keep the existing segmentation results separate.

All 85 tests passed on CoreWeave. A second scoring process reproduced metrics
byte for byte. Checksummed results are in `runs/coreweave-346/panel/`.
The source [repository](https://github.com/Arcadia-Science/2023-focus-filtering/tree/f2d454aa036ac17d2e0eea11332da6de35534b4e)
provides an MIT code license. This project does not redistribute the stack or
individual ratings.

### Focus adaptation across imaging modalities

CoreWeave job `363` fitted three focus predictors on the original fluorescence
training rows and five Arcadia videos per fold. Each fit excluded one entire
video. The comparison used the same training examples and row weights for all
three models. The linear control used the same features as corrected Kev but
omitted the frozen pointer scores. No model used video IDs as features.

| Focus model | Macro F1 | Brightfield | DIC |
| --- | ---: | ---: | ---: |
| CatBoost with mixed training | 0.867 | 0.904 | 0.827 |
| Linear model with mixed training | 0.680 | 0.839 | 0.381 |
| Kev with mixed training | 0.655 | 0.806 | 0.456 |
| CatBoost trained only on fluorescence | 0.588 | 0.783 | 0.278 |
| Kev corrected on fluorescence only | 0.362 | 0.341 | 0.381 |

Mixed training improved Kev over its original correction. The matched linear
model scored higher overall, while Kev scored higher on DIC. CatBoost with
the same training rows scored highest overall and in both modalities.
Arcadia was previously inspected, so the six excluded-video folds are a
development comparison, not a fresh test. The result does not establish
fluorescence transfer or a gain from Kev over the strongest traditional model.

The job passed all 87 tests. Separate processes reloaded the six sets of fitted
models and reproduced scores and predictions byte for byte. See `runs/coreweave-363/`.

### Fine-tune Kev's original focus head

CoreWeave job `366` used the same training rows, video splits, and weights as
job `363`. It updated Kev's original query and key tensors for 24 steps per
fold. It kept the backbone and input format unchanged. One variant minimized
focus classification loss. The other also penalized changes from the original
probabilities. Each fit excluded the video it scored.

| Focus model | Macro F1 | Brightfield | DIC |
| --- | ---: | ---: | ---: |
| Original Kev | 0.303 | 0.325 | 0.278 |
| Native focus head | 0.379 | 0.470 | 0.278 |
| Native focus head with prior penalty | 0.345 | 0.414 | 0.278 |
| Kev with mixed-data correction | 0.655 | 0.806 | 0.456 |
| CatBoost with mixed training | 0.867 | 0.904 | 0.827 |

The native focus head improved brightfield but identified none of the 51
out-of-focus DIC frames with consensus labels. Both fits changed all four
query and key tensors in every fold. Separate processes reloaded the weights
and reproduced predictions and metrics byte for byte. All 88 tests passed.
The twelve native checkpoints and scores are in `runs/coreweave-366/`.

These are development results on previously inspected videos. Do not replace
the mixed-data CatBoost reference or claim a gain on fresh acquisitions.
These focus-only checkpoints do not establish segmentation performance.

### Test focus information in frozen Kev states

CoreWeave job `370` fitted nonlinear focus readouts with the same samples,
weights, and excluded-video split as job `363`. The three readouts used
microscopy measurements alone, frozen Kev states alone, or both. All used
the same training rule. None updated the Kev backbone or pointer head.

| Focus model | Macro F1 | Brightfield | DIC |
| --- | ---: | ---: | ---: |
| Measurements only | 0.728 | 0.807 | 0.640 |
| Kev states only | 0.690 | 0.867 | 0.502 |
| Measurements and Kev states | 0.719 | 0.892 | 0.496 |
| CatBoost with mixed training | 0.867 | 0.904 | 0.827 |

Kev states improved the nonlinear readout on brightfield but reduced its
score on DIC and overall. CatBoost remained the strongest focus reference.
The 18 fitted readouts stayed on CoreWeave because they store transformed
training rows. Scores and predictions are in `runs/coreweave-370/result/`.
All 90 tests passed, and a second load reproduced scores and predictions
byte for byte. This is a development result on previously inspected videos.

### Independent focus panel: light-sheet z-sweep

Arcadia videos were used for development, so they cannot serve as a fresh
focus test again. The next panel is the small light-sheet test set from
Li, Chen et al., "Deep learning-based autofocus method enhances image
quality in light-sheet fluorescence microscopy"
([Biomedical Optics Express](https://doi.org/10.1364/boe.427099),
[figshare test_small.zip](https://doi.org/10.6084/m9.figshare.18515108.v1),
[CC0 through Dryad](https://doi.org/10.5061/dryad.s7h44j1mb)). It holds 30
image series x 51 planes with published defocus offsets from -50 to +50
micrometers in 2 micrometer steps (folder 26 is the published 0 um focus).
No frozen arm had previously seen any of it. A quick probe confirmed the
image gradient sharpness peaks exactly at the 0 um folder in the probed
series.

Binary in-focus labels are a fixed derived mapping, recorded per plane:
in focus iff |offset| <= 2 micrometers; class 0 is in focus. Publisher
labels are the z offsets themselves. Grouping is by image series. The
experiment `experiments/lsfm_focus.py` freezes predictions the same way as
the Arcadia panel: original Kev pointer, the two frozen corrections
(`residual`, `tabular-linear`), and the four tabular baselines, then scores
macro F1/Brier/recall plus a threshold-free check - the micrometers
between each series' argmax in-focus probability and the published focus.
CoreWeave job `385` finished the frozen comparison on eight CPUs (jobs
`383`-`385` after staging retries; verified prediction and output digests,
and a second score pass reproduced the metrics byte for byte). On the
1,530 planes with 90 labeled in-focus planes:

| Focus model | Macro F1 | OOF Brier | Argmax error (um) |
| --- | ---: | ---: | ---: |
| tabular-linear control | 0.466 | 0.570 | 6.7 |
| LightGBM | 0.442 | 0.806 | 36.7 |
| residual correction | 0.414 | 0.769 | 7.7 |
| fixed recipe | 0.410 | 0.928 | 45.5 |
| TabPFN | 0.400 | 0.952 | 14.1 |
| CatBoost | 0.394 | 0.734 | 11.7 |
| original Kev pointer | 0.112 | 0.911 | 26.2 |

No adapted arm outperforms the traditional comparators on macro F1. A
series-level bootstrap (1,500 resamples, seed 237) gives the linear control
vs the fixed recipe +0.058 with a 95% interval [-0.005, +0.126] that still
touches zero, and shows the Kev-dependent residual correction hurts against
its matched control (-0.052, [-0.068, -0.036]).

The one transferable observation: the two correction-trained arms locate
the true focal plane well, at 6.7 um (linear control) and 7.7 um (residual)
mean distance from the published 0 um folder when ranking each series'
planes, while the frozen pilot baselines place the in-focus probability
peak 12-46 um away and the untouched pointer 26 um away. Since the
matched control without Kev probabilities is the best, this location skill
comes from the correction training, not from Kev states. Ranking without
choosing carries defocus information, but it does not become a better
binary focus decision on this modality, and the original pointer itself
remains unusable. This panel is light-sheet fluorescence from one
instrument family and has 90 in-focus planes, so modality and imbalance
both limit what transfers.

### Kromp transfer: a new segmentation panel

CoreWeave jobs `315` and `319` compared six frozen models on all 37 publisher
test fields from [Kromp et al.](https://doi.org/10.1038/s41597-020-00608-w)
([BioStudies S-BSST265](https://www.ebi.ac.uk/biostudies/studies/S-BSST265), CC0).
No model refit or selection used these fields. The run saved prediction hashes
before reading reference masks. Decoding connected regions of each mask value
reproduced the paper's 7,813 nuclei across 79 images, with 5,135 on the test split.

| Model | Algorithm F1 | Configuration F1 | Chain F1 |
| --- | ---: | ---: | ---: |
| Original Kev | 0.690 | 0.621 | 0.660 |
| Kev with learned correction | 0.690 | 0.639 | 0.637 |
| Linear control | 0.657 | 0.639 | 0.615 |
| Fixed recipe | 0.690 | 0.647 | 0.647 |
| LightGBM | 0.697 | 0.640 | 0.644 |
| CatBoost | 0.690 | 0.639 | 0.632 |

Original Kev chose the same algorithm as the fixed recipe on every field.
It won on 23 fields, tied on 13, and lost on one. The gain came from its choice
of configuration for the selected algorithm, not from algorithm selection.
The learned correction reduced chain F1 again despite raising conditional
configuration F1, which averages across both algorithms. This suggests that
training should measure the settings used by the selected algorithm directly.
The panel provides no focus labels or field-level specimen IDs. We report
descriptive scores without a specimen-level confidence interval.

### Train on the algorithm that runs

CoreWeave job `324` fitted configuration corrections on the original pilot
training split. The routed variant used only the algorithm that original Kev
selected. Kev selected Otsu connected components on all 120 training fields,
so the routed variant left watershed unchanged. A pooled control used both
algorithms. Both needed a validation chain F1 gain of at least 0.005 over
original Kev. Only the routed variant passed (0.804 versus 0.798).

| Panel | Routed chain F1 | Original Kev | Fixed recipe | LightGBM |
| --- | ---: | ---: | ---: | ---: |
| Previously inspected pilot test | 0.796 | 0.795 | 0.797 | 0.804 |
| Previously inspected Aitslab | 0.792 | 0.821 | 0.833 | 0.792 |
| Previously inspected Kromp | 0.638 | 0.660 | 0.647 | 0.644 |

The routed correction did not transfer. The pilot test gain over Kev was
0.0016, with a plate-grouped 95% interval of −0.0027 to +0.0076. Focus and
algorithm selection did not change. CoreWeave job `325` passed all 82 tests.
Jobs `326`–`328` reproduced the fitted artifact and pilot predictions byte for
byte. The artifact and all four score sets are in `runs/coreweave-324/`.

Keep original Kev as the reference. The next adaptation needs development
data from distinct acquisitions, not another fit on the same pilot plates.
Reserve a separate acquisition for the final evaluation.

### Train on two sources and leave the third out

CoreWeave job `332` added one previously inspected source to the original
120 BBBC039 training fields. The fit gave each source equal weight and used
the same penalty and target for every comparison. The original Kev algorithm
choices stayed fixed. Neither run used its evaluation source for fitting or
selection. The two evaluation panels were already inspected in earlier runs,
so these results are diagnostic, not a fresh confirmation.

| Evaluation panel | Added training source | Pilot-only correction | Two-source Kev correction | Matched linear correction | Original Kev | Fixed recipe |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Aitslab | Kromp (37 fields) | 0.7920 | 0.8250 | 0.8306 | 0.8209 | 0.8333 |
| Kromp | Aitslab (10 fields) | 0.6374 | 0.6291 | 0.6291 | 0.6596 | 0.6474 |

Adding Kromp improved the Aitslab chain relative to the pilot-only fit,
but the matched linear correction and fixed recipe still scored higher.
Adding Aitslab decreased the Kromp chain score relative to the pilot-only
fit. These runs did not change focus or algorithm selection. Keep original
Kev and the fixed recipe as references. Do not select a model from these
two panel scores. Use another acquisition for a final comparison.

All 83 tests passed on CoreWeave. Separate fit and scoring processes
reproduced both models, predictions, and metrics byte for byte. The frozen
prediction command rejected an attempt to evaluate a training source.
Artifacts and scores are in `runs/coreweave-332/`.

## 8. Priority D — Measure compute and reproducibility

- [ ] Benchmark model load time, CPU/GPU inference latency, batch throughput, peak RAM/VRAM and artifact sizes.
- [ ] Separate CP Anywhere feature extraction time from decision inference.
- [ ] Use documented hardware, batch sizes, warm-up and software versions.
- [x] Rebuild pilot and external metrics from saved predictions. Verify checksums and run automated tests.

No production service or million-image deployment is in scope; performance measurements remain a research outcome.

## 9. Research package structure

Continue from the existing project and the [CU-DBMI Copier/uv template](https://github.com/CU-DBMI/template-uv-python-research-software). Preserve existing `uv`, pytest, Ruff, pre-commit, CI, documentation, citation and agent-guidance conventions. Avoid unnecessary restructuring.

Suggested modules (adapt to what already exists):

```text
src/morphcerna/
  decisions/       # versioned specs, outputs, validation
  models/          # kev, tabicl, tabpfn, lightgbm, catboost
  data/            # datasets, features, split manifests
  evaluation/      # task metrics, chained outcomes, intervals
  reporting/       # frozen visual report generation
  artifacts/       # model registry, revision/hash resolution
experiments/       # configs and reproducible training scripts
tests/
docs/src/
runs/              # locally generated, not necessarily committed
```

Demonstrate a local Python API such as `morphcerna.analyze(image, objective="nuclei", model="kev")` returning QC, algorithm, parameters, uncertainty and provenance. Treat this as a target interface, not an assertion that it already exists.

## 10. Priority E — Hugging Face model publication

- [ ] Publish every **trained, redistributable** model or model bundle with a model card. Reference upstream unmodified third-party weights rather than republishing them unnecessarily.
- [ ] Publish the Kev shared-backbone checkpoint with all three heads together, if successfully trained.
- [ ] Publish separate task-specific TabICLv2 artifacts; publish LightGBM/CatBoost and any adapted TabPFN artifacts when permitted.
- [ ] Include base model and dataset licenses, training procedure, feature schema, task outputs, test metrics, uncertainty, limits, intended research use, hardware, checksums and citations.
- [ ] Record exact Hugging Face repository IDs and immutable revisions in a machine-readable morphcerna model registry.
- [ ] Test fresh downloads, integrity checks, offline cache loading and representative inference.
- [ ] Update `CITATION.cff`, README and documentation with artifact references.

Suggested identifiers (subject to actual organization ownership and permissions):

```text
<organization>/morphcerna-kev-multitask
<organization>/morphcerna-tabicl-focus
<organization>/morphcerna-tabicl-algorithm
<organization>/morphcerna-tabicl-parameters
<organization>/morphcerna-lightgbm-focus
<organization>/morphcerna-lightgbm-algorithm
<organization>/morphcerna-lightgbm-parameters
<organization>/morphcerna-catboost-focus
<organization>/morphcerna-catboost-algorithm
<organization>/morphcerna-catboost-parameters
```

## 11. Priority F — Publish interactive results

- [x] Build the single-page report as the GitHub Pages homepage, using a frozen snapshot in the repository.
- [ ] Confirm report visibility, enable Pages, and verify the first deployment.
- [ ] Add newly evaluated models to the same nuclei-mask and focus comparisons.
- [ ] Preserve human annotations, side-by-side outlines, confidence, failure examples and review flags.
- [ ] Clearly show that browser visuals do **not** run models in-browser.
- [ ] Link written comparisons, source datasets, model cards and exact revisions.
- [ ] Verify mobile/offline behavior and publish frozen metrics checksums.

## 12. Proposed seven-day follow-up sprint

| Day | Work                                                  | Deliverable                                           |
| --- | ----------------------------------------------------- | ----------------------------------------------------- |
| 1   | Kev audit and provenance                              | Verified training status, checkpoint and architecture |
| 2   | Kev shared-backbone fine-tuning or documented blocker | Reproducible Kev experiment                           |
| 3   | TabICLv2 baseline and fine-tuning                     | Pretrained and adapted artifacts                      |
| 4   | Unified held-out benchmark                            | Predictions, metrics, checksums                       |
| 5   | Independent-data evaluation and failure analysis      | Scientific comparison with uncertainty                |
| 6   | Hugging Face model cards and publication preparation  | Validated model repositories                          |
| 7   | Publish model artifacts, GitHub Pages and docs        | Reproducible public research release                  |

Protect evaluation quality over schedule. Report incomplete experiments or negative findings explicitly rather than weakening test splits or overclaiming improvements.

## 13. Definition of done

- [x] Kev provenance and genuine fine-tuning verified. A fresh process reproduced all three heads.
- [x] TabICLv2 pretrained and fine-tuned comparisons completed. The selected model files are verified locally.
- [ ] Existing baselines and new models evaluated under common versioned decision specifications.
- [ ] Held-out task and chained results include uncertainty, calibration and generalization limits.
- [ ] Tests pass; saved predictions, metrics and checkpoints reproduce.
- [ ] All eligible trained models published to Hugging Face with complete model cards.
- [ ] morphcerna package references exact model revisions.
- [ ] Interactive report published to GitHub Pages.
- [ ] Research package remains local/reproducible, with **no production deployment**.

## 14. Research questions

1. Does genuinely fine-tuning Kev improve over a frozen backbone and trained heads?
1. Does one shared Kev backbone help or hurt three-task decision quality?
1. Does fine-tuned TabICLv2 improve over its pretrained baseline and conventional models?
1. Which approach generalizes to unfamiliar imaging conditions?
1. Do better individual decisions translate to better segmentation than a fixed recipe?
1. Are gains large enough to justify model complexity and compute cost?

A finding that fixed recipes or conventional models perform equally well is a valid research result.
