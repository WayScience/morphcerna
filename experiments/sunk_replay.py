"""Replay fixed and tree decisions from frozen test inputs without fitting."""

import argparse
import json
import platform
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from experiments.benchmark import _metrics, _paths, _worker
from morphcerna.datasets import sha256
from morphcerna.decisions import evaluate_image
from morphcerna.experiment import Record
from morphcerna.schemas import TASKS

FAMILIES = ("fixed", "lightgbm", "catboost")
PROBABILITY_ATOL = 1e-6
FEATURE_RTOL = 1e-5
FEATURE_ATOL = 1e-8


def _reorder(rows: list[dict], ids: list[str]) -> list[dict]:
    by_id = {r["image_id"]: r for r in rows}
    if len(by_id) != len(rows) or len(set(ids)) != len(ids) or by_id.keys() != set(ids):
        raise ValueError("sample identities do not match the frozen run")
    return [by_id[key] for key in ids]


def _compare_probabilities(expected: NDArray, actual: NDArray) -> dict:
    if expected.shape != actual.shape or not np.allclose(
        actual, expected, rtol=0, atol=PROBABILITY_ATOL
    ):
        raise ValueError("probability drift exceeds the replay gate")
    if not np.array_equal(expected.argmax(axis=1), actual.argmax(axis=1)):
        raise ValueError("decision changed despite probabilities within tolerance")
    return {
        "rows": len(actual),
        "max_abs_error": float(np.abs(expected - actual).max()),
    }


def _smoke(run: Path, records: list[Record], evidence: Path) -> dict:
    start = perf_counter()
    images = list(evidence.glob("*.tif"))
    if len(images) != 1:
        raise ValueError("expected exactly one real smoke TIFF")
    image = images[0]
    reference = next(r for r in records if r["image_id"] == image.stem)
    result = evaluate_image(image, models=run / "models" / "fixed")
    actual = {item["feature"]: item["value"] for item in result["image_qc"]["evidence"]}
    expected = reference["features"]
    if actual.keys() != expected.keys():
        raise ValueError("feature vocabulary changed")
    for key, value in expected.items():
        observed = actual[key]
        if value is None or observed is None:
            matches = value is None and observed is None
        else:
            matches = np.isclose(observed, value, rtol=FEATURE_RTOL, atol=FEATURE_ATOL)
        if not matches:
            raise ValueError(f"smoke feature drift: {key} ({observed} != {value})")
    return {
        "image_id": image.stem,
        "image_sha256": sha256(image),
        "feature_count": len(actual),
        "seconds": perf_counter() - start,
        "recommendations": result,
    }


def _scientific_gate(result: dict, original: dict) -> None:
    seg = result["BBBC039v1"]
    frozen = original["BBBC039v1"]
    keys = (
        "group",
        "algorithm",
        "configuration_index",
        "instance_f1",
        "oracle_f1",
        "regret",
    )
    ids = [r["image_id"] for r in frozen["per_field"]]
    rows = _reorder(seg["per_field"], ids)
    for row, expected in zip(rows, frozen["per_field"], strict=True):
        if any(row[key] != expected[key] for key in keys):
            raise ValueError(f"segmentation changed: {row['image_id']}")
    if seg["chain_mean_f1"] != frozen["chain_mean_f1"]:
        raise ValueError("segmentation mean changed")
    actual_qc, expected_qc = (d["BBBC006v1"]["overall"] for d in (result, original))
    if actual_qc["macro_f1"] != expected_qc["macro_f1"]:
        raise ValueError("focus macro F1 changed")


def _replay_family(
    run: Path, output: Path, family: str, rows: list, original: dict
) -> dict:
    prediction = output / f"{family}.npz"
    _worker(
        "score-family", run, family, "--partition", "test", "--out", str(prediction)
    )
    with (
        np.load(prediction, allow_pickle=False) as actual,
        np.load(run / "references" / f"{family}.npz", allow_pickle=False) as expected,
    ):
        parity = {
            task: _compare_probabilities(expected[task], actual[task]) for task in TASKS
        }
        result = _metrics(rows, {task: actual[task] for task in TASKS})
    _scientific_gate(result, original)
    return {
        "parity": parity,
        "scores": result,
        "timing": json.loads(prediction.with_suffix(".json").read_text()),
    }


def main() -> None:
    """Check one real TIFF then score the complete frozen test table."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--local-check", action="store_true")
    args = p.parse_args()
    run, output = args.inputs.resolve(), args.output.resolve()
    if any((run / f"{s}.jsonl").exists() for s in ("train", "validation")):
        raise ValueError("replay directory must not contain fit partitions")
    frozen = json.loads((run / "metrics.json").read_text())
    test_hash = sha256(run / "test.jsonl")
    if test_hash != frozen["split_audit"]["tables"]["test"]["sha256"]:
        raise ValueError("frozen test table checksum mismatch")
    records = _paths(run, "test")
    output.mkdir()
    print("Checking real TIFF and three frozen fixed heads", flush=True)
    smoke = _smoke(run, records, run / "smoke")
    (output / "smoke.json").write_text(json.dumps(smoke, indent=2, allow_nan=False))
    results = {}
    for family in FAMILIES:
        print(f"Scoring and validating frozen {family}", flush=True)
        results[family] = _replay_family(
            run, output, family, records, frozen["test"][family]
        )
    receipt = {
        "scope": "local smoke" if args.local_check else "SUNK CPU pilot",
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "max_rss_bytes_coordinator": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "dependencies": {
            name: version(name)
            for name in ("cp-anywhere", "numpy", "scipy", "lightgbm", "catboost")
        },
        "test_sha256": test_hash,
        "source_metrics_sha256": sha256(run / "metrics.json"),
        "probability_atol": PROBABILITY_ATOL,
        "feature_rtol": FEATURE_RTOL,
        "feature_atol": FEATURE_ATOL,
        "sample_rows": len(records),
        "families": results,
    }
    (output / "replay.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
    print("Replay validation passed", flush=True)


if __name__ == "__main__":
    main()
