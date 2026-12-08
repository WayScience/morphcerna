"""Check and summarize a completed comparison from saved predictions."""

import argparse
import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from experiments.benchmark import _chosen, _metrics, _paths, _validate_groups
from morphcerna.datasets import sha256
from morphcerna.evaluation import grouped_interval
from morphcerna.experiment import QC_CLASSES, Record
from morphcerna.models import CLASS_COUNTS
from morphcerna.schemas import TASKS

FAMILIES = ("fixed", "lightgbm", "catboost", "tabpfn", "kev3")
TOLERANCE = 1e-7


def _require_match(observed: Any, expected: Any, context: str) -> None:  # noqa: ANN401
    if isinstance(observed, dict) and isinstance(expected, dict):
        if observed.keys() == expected.keys():
            for key, value in observed.items():
                _require_match(value, expected[key], f"{context}.{key}")
            return
    elif isinstance(observed, list) and isinstance(expected, list):
        if len(observed) == len(expected):
            for i, (a, b) in enumerate(zip(observed, expected, strict=True)):
                _require_match(a, b, f"{context}[{i}]")
            return
    elif isinstance(observed, float) and isinstance(expected, float):
        if isclose(observed, expected, rel_tol=TOLERANCE, abs_tol=TOLERANCE):
            return
    elif observed == expected:
        return
    raise ValueError(f"recorded metrics do not match predictions: {context}")


def _probabilities(path: Path, counts: dict[str, int]) -> dict[str, NDArray]:
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(TASKS):
            raise ValueError(f"wrong prediction heads: {path.name}")
        result = {task: saved[task] for task in TASKS}
    for task, values in result.items():
        if (
            values.shape != (counts[task], CLASS_COUNTS[task])
            or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))
            or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError(f"invalid predictions: {path.name}/{task}")
    return result


def _read_partition(run: Path, split: str, expected: dict) -> list[Record]:
    records = _paths(run, split)
    ids = {(row["dataset"], row["image_id"]) for row in records}
    counts = Counter(row["dataset"] for row in records)
    if len(ids) != len(records) or counts != expected["rows"]:
        raise ValueError(f"sample identity or source counts differ: {split}")
    if sha256(run / f"{split}.jsonl") != expected["sha256"]:
        raise ValueError(f"sample table hash differs: {split}")
    return records


def _scores(run: Path, rows: list[Record]) -> tuple[dict, dict]:
    counts = {"image_qc": 0, "algorithm_selection": 0, "parameter_configuration": 0}
    for row in rows:
        counts["image_qc"] += row["qc_label"] is not None
        counts["algorithm_selection"] += bool(row["utilities"])
        counts["parameter_configuration"] += len(row["utilities"])
    split = rows[0]["split"]
    predictions = {
        name: _probabilities(run / "predictions" / f"{name}-{split}.npz", counts)
        for name in FAMILIES
    }
    return {name: _metrics(rows, p) for name, p in predictions.items()}, predictions


def _paired(score: dict, fixed: dict) -> dict:
    actual, baseline = (p["per_field"] for p in (score, fixed))
    if len(actual) != len(baseline):
        raise ValueError("paired comparison has a missing or unexpected sample")
    groups = [row["group"] for row in actual]
    differences = []
    for a, b in zip(actual, baseline, strict=True):
        if (a["image_id"], a["group"]) != (b["image_id"], b["group"]):
            raise ValueError("paired comparison has misaligned sample identities")
        differences.append(a["instance_f1"] - b["instance_f1"])
    values = np.array(differences)
    score["paired_delta_vs_fixed"] = float(values.mean())
    score["paired_delta_ci95_grouped"] = grouped_interval(values, groups)
    return {
        "gain": int(np.count_nonzero(values > 0)),
        "tie": int(np.count_nonzero(values == 0)),
        "loss": int(np.count_nonzero(values < 0)),
        "by_plate": {
            g: float(values[np.array(groups) == g].mean()) for g in sorted(set(groups))
        },
    }


def _focus_paired(rows: list[Record], candidate: NDArray, fixed: NDArray) -> dict:
    """Resample whole wells in pairs for the difference in focus macro F1."""
    qc = [
        (row["group"], row["qc_label"]) for row in rows if row["qc_label"] is not None
    ]
    wells = sorted({well for well, _ in qc})
    by_well = np.array([wells.index(well) for well, _ in qc])
    labels = np.array([QC_CLASSES.index(label or "") for _, label in qc])
    codes = np.stack([candidate.argmax(axis=1), fixed.argmax(axis=1)])
    counts = np.zeros((len(codes), len(wells), len(QC_CLASSES), len(QC_CLASSES)))
    for i, predicted in enumerate(codes):
        np.add.at(counts[i], (by_well, labels, predicted), 1)

    def macro(confusion: NDArray) -> NDArray:
        correct = np.diagonal(confusion, axis1=-2, axis2=-1)
        total = confusion.sum(axis=-2) + confusion.sum(axis=-1)
        return (2 * correct / np.maximum(total, 1)).mean(axis=-1)

    estimate = macro(counts.sum(axis=1))
    interval = None
    if len(wells) > 1:
        samples = np.random.default_rng(237).integers(
            len(wells), size=(1500, len(wells))
        )
        resampled = macro(counts[:, samples].sum(axis=2))
        interval = np.quantile(resampled[0] - resampled[1], [0.025, 0.975]).tolist()
    return {
        "macro_f1_delta_vs_fixed": float(estimate[0] - estimate[1]),
        "ci95_grouped": interval,
        "wells": len(wells),
    }


def verify(run: Path) -> dict:
    """Read every saved head and reconstruct validation selection and test scores."""
    receipt = json.loads((run / "metrics.json").read_text())
    expected = receipt["split_audit"]["tables"]
    splits = ("train", "validation", "test")
    if expected.keys() != set(splits):
        raise ValueError("unexpected split ledger")
    train, val, test = (
        _read_partition(run, split, expected[split]) for split in splits
    )
    _validate_groups(train, val, test)
    val_results, _ = _scores(run, val)
    _require_match(val_results, receipt["validation"], "validation")
    # Preserve tie precedence from the evaluator, not the verifier's display order.
    selected = _chosen({k: val_results[k] for k in receipt["validation"]})
    _require_match(selected, receipt["selected_on_validation"], "selection")
    _require_match(
        selected, json.loads((run / "selection.json").read_text()), "selection_file"
    )
    test_results, outputs = _scores(run, test)
    mixed = _metrics(test, {t: outputs[selected[t]][t] for t in TASKS})
    baseline = test_results["fixed"]["BBBC039v1"]
    all_results = {**test_results, "composed": mixed}
    paired = {k: _paired(m["BBBC039v1"], baseline) for k, m in all_results.items()}
    _require_match(test_results, receipt["test"], "test")
    _require_match(mixed, receipt["composed_test"], "composed_test")
    failures = sorted(
        mixed["BBBC039v1"]["per_field"], key=lambda r: (-r["regret"], r["image_id"])
    )[:12]
    with (run / "failure-cases.csv").open(newline="") as stream:
        _require_match(
            list(csv.DictReader(stream)),
            [{k: str(v) for k, v in r.items()} for r in failures],
            "failure_csv",
        )
    focus_comparisons = {name: output["image_qc"] for name, output in outputs.items()}
    focus_comparisons["composed"] = focus_comparisons[selected["image_qc"]]
    return {
        "selected": selected,
        "paired_counts": paired,
        "paired_focus": {
            name: _focus_paired(test, values, focus_comparisons["fixed"])
            for name, values in focus_comparisons.items()
        },
        "test_table_sha256": expected["test"]["sha256"],
    }


def main() -> None:
    """Rebuild the metrics from a checked archive; keep original files unchanged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    result = verify(options.run)
    with options.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print("Verified five families, three heads, mixed decisions and failure rows")


if __name__ == "__main__":
    main()
