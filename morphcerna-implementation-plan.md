# morphcerna: Seven-Day Research Implementation Plan

**Status:** Local pilot complete. See [measured results](docs/src/results.md). Hugging Face publication and public source references are pending.
**Scope:** Reproducible decision-model research and a runnable demonstration package, **not production deployment**.
**Project template:** https://github.com/CU-DBMI/template-uv-python-research-software

## 1. Objective

Evaluate whether a small, fine-tuned, Kev-like decision model with a shared backbone and three task-specific heads can improve microscopy segmentation decisions compared with conventional tabular methods. Compare against LightGBM, CatBoost, and TabPFN on identical CP Anywhere-derived measurements, data splits, and downstream evaluation. Select the best model for each task based on evidence, not architecture preference.

The research output is a **Python demonstration package** that reproduces measurements, training, inference, evaluation, and reports. **Do not deploy the package as a hosted application, API, or production service.** Publish all trained model artifacts that licensing permits to **Hugging Face**, with versioned model cards, provenance, and references from the GitHub project.

## 2. Decision tasks and contracts

Define task specifications in `specs/` as versioned YAML/JSON Schema documents. Each spec declares the decision context, prediction target, admissible inputs, output schema, label construction, loss, metrics, uncertainty and abstention rules, and intended downstream action. Treat all decisions as **recommendations**; the demo must not silently run or change experiments.

### Task 1: Whole-image quality control

- **Unit:** image or field of view (FOV), with plate/batch aggregation only as an additional report.
- **Inputs:** image acquisition metadata and pre-segmentation whole-image statistics/features from CP Anywhere and other reproducible feature extractors (e.g., focus, illumination, saturation, intensity distributions, channel information).
- **Outputs:** quality category or issue flags, probabilities/confidence, `review`/`abstain` option, and evidence-linked feature summaries.
- **Labels:** independent QC annotations or validated benchmark QC criteria; do not equate a heuristic score with independent ground truth.
- **Metrics:** macro F1, balanced accuracy, per-class precision/recall, calibration, and out-of-domain performance.

### Task 2: Segmentation algorithm selection

- **Unit:** FOV plus scientific objective, supported object type, and candidate algorithm set.
- **Inputs:** task-1 quality features and admissible pre-segmentation image measurements; optionally calibrated QC prediction. Never use ground-truth masks or downstream scores as inference inputs.
- **Outputs:** ranked supported algorithms, estimated utility or success probabilities, confidence, and abstention when no candidate is suitable.
- **Labels:** evaluate each eligible algorithm under a predefined and equal tuning budget on training/validation data with reference masks; define the oracle winner using a declared utility and tie-breaking rule.
- **Metrics:** top-1/top-k agreement with the oracle, regret relative to oracle, downstream segmentation quality, calibration, and performance under held-out imaging conditions.

### Task 3: Segmentation parameter configuration

- **Unit:** FOV + selected algorithm + explicit parameter search space.
- **Inputs:** available pre-segmentation features, chosen algorithm, constraints, and optional upstream predictions.
- **Outputs:** typed, validated algorithm parameters; estimated utility/confidence; fallback configuration or abstention.
- **Labels:** benchmark-derived parameter choices from an explicit, reproducible search on training/validation data, with evaluation on untouched test conditions.
- **Metrics:** downstream segmentation quality and regret against an oracle configuration; parameter validity, runtime, and failure rate. Parameter classification/ranking over a bounded search space is the seven-day default; continuous optimization is a stretch goal.

### Shared contract example

```json
{
  "schema_version": "0.1",
  "image_id": "example-fov",
  "feature_schema_version": "0.1",
  "task": "algorithm_selection",
  "model_id": "publisher/model@revision",
  "decision": {"algorithm": "watershed"},
  "candidates": [{"algorithm": "watershed", "score": 0.72}],
  "confidence": 0.72,
  "abstained": false,
  "warnings": [],
  "provenance": {"dataset": "example", "feature_extractor": "cp-anywhere@version"}
}
```

The example is illustrative, not a claim that a trained model achieves 0.72 confidence. Include explicit feature missingness and schema checks.

## 3. Experimental design

### Datasets

- Inventory public microscopy datasets with independently annotated instance masks and, where possible, independent FOV QC labels. Record licenses, channel types, biological systems, acquisition settings, mask quality, and download references.
- Prioritize a small, heterogeneous subset of existing benchmark datasets that can be processed within seven days. No new manual annotation effort.
- Use RxRx19a, if included, only for unlabeled transfer or distribution-shift analysis unless independent segmentation labels are available.
- Avoid treating masks generated by a tested algorithm as independent reference labels.

### Split and leakage rules

- Split by plate, experiment, acquisition condition, or source dataset as appropriate; keep correlated FOVs and images from the same acquisition group together.
- Hold out at least one imaging condition or dataset for generalization tests where feasible.
- Fit preprocessing, feature selection, label generation/tuning decisions, and calibration on training/validation partitions only.
- Define algorithm and configuration oracle labels from reference-mask evaluation **without exposing test reference masks during training or selection**. On test data, use reference masks only for evaluation and retrospective oracle comparison.
- Use identical feature matrices, label definitions, seeds, budgets, and held-out splits across models wherever the architectures allow.
- Report per-dataset results and confidence intervals; avoid reporting only pooled averages.

## 4. Model approaches

| Candidate | Training design                                                                | Research question                                                                                      |
| --------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------ |
| Kev-like  | One fine-tuned shared backbone with three specialized heads                    | Can shared decision representations improve three related tasks and reduce duplicated model footprint? |
| LightGBM  | Separate task-specific models                                                  | How strong is a fast CPU-friendly gradient-boosted tree baseline?                                      |
| CatBoost  | Separate task-specific models                                                  | Do categorical metadata and tabular modeling improve generalization?                                   |
| TabPFN    | Task-specific predictors, following supported API and dataset-size constraints | How well does pretrained tabular inference perform with limited labeled data?                          |

**Kev checkpoint gate:** Identify the exact upstream project, checkpoint, license, architecture, supported input format, fine-tuning mechanism, and CPU inference support before implementation. “Kev-like” is a working description, not a verified model family. If a shared multi-head architecture is unsupported, document a minimal adapter or a bounded fallback, without misrepresenting its origin.

All candidates receive the same standardized structured feature inputs as the primary experiment. Raw-image encoders are out of scope unless needed for a clearly labeled exploratory ablation. Train a shared Kev backbone with task-specific heads and losses; track task-level validation metrics to detect negative transfer. Where feasible, compare against three independent Kev heads/models as an ablation, not a required deliverable.

A model may win one task and lose another. Report the best per-task selection and the performance of the end-to-end decision chain. Include simple default/rule-based baselines so improvements have practical meaning.

## 5. Evaluation and reporting

- **Task metrics:** QC macro F1 and calibration; algorithm top-k accuracy and regret; configuration validity and downstream segmentation score.
- **Segmentation metrics:** instance-level F1 or average precision at specified IoU thresholds, plus Dice/IoU where meaningful. State object-matching rules and metric aggregation.
- **Generalization:** source dataset, held-out acquisition condition, channel composition, cell type, and shift severity where metadata allows.
- **Efficiency:** feature-extraction time separately from model inference; CPU wall time per FOV, peak RAM, model size, and throughput for batches. Benchmark on named hardware with warmup and repeated trials.
- **Training diagnostics:** train/validation losses, per-head losses, early stopping, overfitting gaps, class balance, learning rate, and seed variation.
- **Decision reliability:** calibration, uncertainty/abstention coverage, invalid recommendations, upstream error propagation, and failure cases.
- **Statistical rigor:** paired evaluation on the same FOVs, bootstrap intervals grouped by acquisition unit, and explicit limitations for small test sets.
- **Outputs:** machine-readable metrics (CSV/Parquet/JSON), plots, experiment manifests, decision examples, failure gallery, and concise research report.

**Success:** reproducible evidence comparing the architectures and a demonstrable three-stage inference path. A negative result for Kev is valid. Do not promise superiority or production readiness.

## 6. Package scaffold and reproducibility

Initialize from the [CU-DBMI Copier/uv research-software template](https://github.com/CU-DBMI/template-uv-python-research-software), choosing **pure Python** (`use_rust=false`) unless an independently justified compiled extension is needed. Preserve the template's `uv` dependency management, lockfile, `src/` layout, pytest, pre-commit/format/type checks, documentation, CI, `CITATION.cff`, and `AGENTS.md` conventions. Follow its local agent skills for test-driven development, incremental changes, privacy/licensing, and review.

Suggested additions:

```text
morphcerna/
├── AGENTS.md
├── CITATION.cff
├── README.md
├── pyproject.toml
├── uv.lock
├── specs/
│   ├── image_qc.yaml
│   ├── algorithm_selection.yaml
│   └── parameter_configuration.yaml
├── src/morphcerna/
│   ├── features.py
│   ├── datasets.py
│   ├── schemas.py
│   ├── decisions.py
│   ├── models/{kev,lightgbm,catboost,tabpfn}.py
│   ├── evaluation.py
│   ├── reporting.py
│   └── cli.py
├── experiments/
│   ├── manifests/
│   ├── train.py
│   ├── benchmark.py
│   └── reproduce.py
├── model_cards/
├── docs/
│   ├── methodology.md
│   ├── datasets.md
│   ├── results.md
│   └── models.md
└── tests/
```

Directory names are proposed and should be adapted to the generated template rather than replacing its existing scaffolding. Keep large datasets, checkpoints, and generated outputs out of Git. Pin Python dependencies and training configurations; record seeds, dataset checksums or versions, code commit, feature schema, hardware, model checkpoint revisions, and experiment identifiers.

Example demonstration API (subject to final spec):

```python
from morphcerna import evaluate_image

result = evaluate_image(
    image="example.ome.tif",
    objective="nuclei_instance_segmentation",
    models="published-research-models",
)
print(result)
```

The demonstration loads the referenced models and returns a QC assessment, algorithm ranking, and valid configuration proposal. It need not run segmentation automatically. Support per-image calls and streaming/batch execution without retaining all images in memory. No hosted API, scheduler, LangChain/LangGraph dependency, container deployment, or production integration is required.

## 7. Hugging Face publication plan

**Publish every trained model artifact for which publication is legally permitted**, including the shared Kev model with its three heads, each LightGBM task model, each CatBoost task model, and each TabPFN task artifact where the underlying license and serialization approach allow redistribution. For TabPFN, distinguish between a newly trained/fine-tuned checkpoint and a fitted configuration or adapter that relies on an external pretrained checkpoint. Do not re-upload third-party weights without permission.

For each published artifact:

1. Use a versioned Hugging Face model repository and immutable commit revision in the project manifest.
1. Include a `README.md` model card with model summary, task, architecture, training procedure, dataset references, evaluation splits, per-dataset metrics, limitations, bias/domain-shift risks, license, and intended/non-intended uses.
1. Upload weights or supported serialized artifacts, preprocessing configuration, feature schema, output schema, class/algorithm vocabulary, dependency versions, and minimal CPU inference example.
1. Record source checkpoint and upstream model license, dataset licenses, training code Git commit, seed, and reproducibility instructions.
1. Reference the corresponding Hugging Face URLs and exact revisions in `docs/models.md`, `README.md`, and machine-readable `models.json` in the GitHub project.
1. Include checksums and validate a clean-environment load/predict smoke test for each published artifact.
1. Add citations to source datasets, CP Anywhere, model libraries, and relevant papers. Link the GitHub `CITATION.cff` and any research report or DOI once available.

**Publication gate:** If licenses, privacy, or redistribution terms prevent public release, document the restriction and publish a model card/metadata or reproduction recipe where allowed; do not claim restricted weights were deployed. Model publication to Hugging Face is **artifact hosting**, not deployment of a running inference service.

## 8. Seven-day execution schedule

| Day | Main work                                                                                                                     | Exit criterion                                                      |
| --- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| 1   | Generate package from CU-DBMI template; verify Kev checkpoint; freeze task specs, candidate algorithms, and dataset shortlist | Reproducible scaffold, verified model feasibility, versioned specs  |
| 2   | Build dataset adapters, pre-segmentation CP Anywhere feature extraction, split manifests, and oracle-label generation         | Audited feature tables and reference-mask-based evaluation pipeline |
| 3   | Train and tune LightGBM/CatBoost; evaluate TabPFN within documented constraints                                               | Three tabular baseline result sets                                  |
| 4   | Implement and fine-tune shared Kev backbone with three heads; log per-head learning curves                                    | Loadable Kev checkpoint and reproducible training manifest          |
| 5   | Run paired held-out evaluations, downstream segmentation comparisons, and failure analysis                                    | Task and end-to-end benchmark tables                                |
| 6   | Test CPU inference, memory, batch throughput, calibration, and unseen imaging conditions; prepare cards                       | Benchmarks, package demo, draft model cards                         |
| 7   | Freeze results; publish eligible artifacts to Hugging Face; pin references; run clean-install reproduction; write report      | Public research package and linked, documented model artifacts      |

**Time-boxing:** If the Kev checkpoint cannot be validated by the end of day 1, keep the benchmark and demonstration package moving with the three tabular methods; clearly mark Kev as blocked rather than fabricating a result. If full tuning is too costly, reduce search grids consistently and document the budget. If publication is blocked, release only permissible metadata and record outstanding items.

## 9. Acceptance checklist

- [x] Package initialized from the CU-DBMI Copier template with `uv` and project-local agent guidance.
- [x] Three versioned decision specs and validated input/output contracts.
- [x] Independently annotated BBBC039 nuclei, with held-out plates. BBBC006 tests held-out wells and focal offsets, not an independent instrument.
- [x] Reproducible CP Anywhere feature extraction and leakage-safe splits.
- [x] LightGBM, CatBoost, TabPFN, and a Kev-derived three-head model evaluated.
- [x] Per-task metrics, algorithm-to-configuration results, and failure cases. Joint QC-to-segmentation performance remains unmeasured because the datasets lack joint labels.
- [x] CPU latency and memory reported separately from image feature-extraction cost.
- [x] Runnable local Python demonstration package, with tests and documentation, **not deployed**.
- [x] Build an interactive visual report with held-out images, reference masks, model outlines, and focus choices. See the [preview and publication procedure](docs/src/visual-report-build.md).
- [ ] GitHub Pages deployment deferred. Use the local preview for now.
- [x] Verify a [frozen CPU replay on CoreWeave SUNK](docs/src/coreweave.md) before any larger run.
- [x] Fit or initialize all four model families and the fixed recipe on SUNK. Verify the [three-task comparison](docs/src/coreweave-comparison.md) from saved validation and test predictions.
- [ ] Upload the reviewed model bundles after authorization, after the visual report. They are staged with model cards, source attribution, and checksums.
- [ ] Add verified, immutable Hub revisions to the project and model manifest after upload. No public release is claimed.
- [x] Limitations, negative findings, and uncompleted work documented in the [pilot results](docs/src/results.md).

## 10. References and standards

- CU-DBMI Python research-software template: https://github.com/CU-DBMI/template-uv-python-research-software
- Hugging Face model cards: https://huggingface.co/docs/hub/model-cards
- Hugging Face model card metadata: https://huggingface.co/docs/hub/model-cards-annotated
- Google Model Cards (Mitchell et al., 2019): https://arxiv.org/abs/1810.03993
- Datasheets for Datasets (Gebru et al.): https://arxiv.org/abs/1803.09010
- JSON Schema: https://json-schema.org/
- MLflow tracking (optional; plain manifests acceptable): https://mlflow.org/docs/latest/ml/tracking/

### Current best-practice interpretation

There is no single universal standard for specifying scientific decision models. Use **versioned machine-readable input/output contracts**, explicit target/utility definitions, leakage-safe evaluation protocols, reproducible training manifests, and **model cards** for each published artifact. These combine established software interface practices with current model-documentation and research reproducibility conventions. Do not claim a single standards body certifies the complete workflow.
