"""Tests for scoring later arms on the pilot test fields."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark import _metrics
from experiments.pilot_arms import QC, SEG, pilot_test_records, score_arms
from morphcerna.experiment import ALGORITHMS, GRID, Record
from morphcerna.features import FEATURE_MAP

FIELDS = 6
CONFIGURATIONS = sum(len(GRID[name]) for name in ALGORITHMS)


def _record(index: int) -> Record:
    best = index % 2
    utilities = {
        name: [
            float((int(name == ALGORITHMS[best]) + int(j == index % 3)) / 2)
            for j in range(len(GRID[name]))
        ]
        for name in ALGORITHMS
    }
    return Record(
        dataset="synthetic",
        image_id=f"test-{index}",
        group=f"plate-{index % 3}",
        split="test",
        condition="synthetic",
        features={name: float(index % 2 + index / 100) for name in FEATURE_MAP},
        feature_seconds=0.0,
        utilities=utilities,
        segment_seconds={},
        qc_label=("in_focus", "out_of_focus")[index % 2],
    )


def _probabilities(rng: np.random.Generator, rows: int, classes: int) -> np.ndarray:
    raw = rng.random((rows, classes)) + 0.1
    return raw / raw.sum(axis=1, keepdims=True)


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    records = [_record(i) for i in range(FIELDS)]
    (tmp_path / "test.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records)
    )
    rng = np.random.default_rng(3)
    classes = len(GRID[ALGORITHMS[0]])
    fixed = {
        "image_qc": _probabilities(rng, FIELDS, 2),
        "algorithm_selection": _probabilities(rng, FIELDS, len(ALGORITHMS)),
        "parameter_configuration": _probabilities(
            rng, FIELDS * len(ALGORITHMS), classes
        ),
    }
    (tmp_path / "predictions").mkdir()
    np.savez_compressed(
        tmp_path / "predictions" / "fixed-test.npz",
        image_qc=fixed["image_qc"],
        algorithm_selection=fixed["algorithm_selection"],
        parameter_configuration=fixed["parameter_configuration"],
    )
    receipt = {
        "test": {"fixed": _metrics(records, fixed)},
        "split_audit": {"tables": {"test": {"sha256": "abc"}}},
    }
    (tmp_path / "metrics.json").write_text(json.dumps(receipt))
    return tmp_path


def _stored_fixed(bench: Path) -> dict:
    return json.loads((bench / "metrics.json").read_text())["test"]["fixed"]


def _arm(bench: Path, seed: int) -> dict[str, np.ndarray]:
    with np.load(bench / "predictions" / "fixed-test.npz") as fixed:
        shapes = {task: fixed[task].shape for task in fixed.files}
    rng = np.random.default_rng(seed)
    return {task: _probabilities(rng, *shape) for task, shape in shapes.items()}


def test_an_arm_equal_to_fixed_has_no_difference(bench: Path) -> None:
    with np.load(bench / "predictions" / "fixed-test.npz") as fixed:
        same = {task: fixed[task] for task in fixed.files}
    result = score_arms(bench, {"same": same})["same"]
    assert result[SEG]["paired_delta_vs_fixed"] == 0.0
    assert QC in result


def test_other_arms_are_paired_against_fixed_by_field(bench: Path) -> None:
    result = score_arms(bench, {"other": _arm(bench, 11)})["other"]
    fields = result[SEG]["per_field"]
    assert [row["image_id"] for row in fields] == [f"test-{i}" for i in range(FIELDS)]
    delta = np.mean(
        [
            a["instance_f1"] - b["instance_f1"]
            for a, b in zip(fields, _stored_fixed(bench)[SEG]["per_field"], strict=True)
        ]
    )
    assert result[SEG]["paired_delta_vs_fixed"] == pytest.approx(delta)
    low, high = result[SEG]["paired_delta_ci95_grouped"]
    assert low <= result[SEG]["paired_delta_vs_fixed"] <= high


def test_arms_without_a_focus_step_report_no_focus_score(bench: Path) -> None:
    outputs = {"algorithm_selection": _arm(bench, 5)["algorithm_selection"]}
    result = score_arms(bench, {"nimble": outputs}, with_focus=False)["nimble"]
    assert QC not in result
    assert SEG in result


def test_scores_that_do_not_match_the_receipt_are_refused(bench: Path) -> None:
    receipt = json.loads((bench / "metrics.json").read_text())
    receipt["test"]["fixed"][SEG]["chain_mean_f1"] += 0.01
    (bench / "metrics.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="do not reproduce"):
        score_arms(bench, {"other": _arm(bench, 1)})


def test_the_test_inputs_follow_the_record_order(bench: Path) -> None:
    records, inputs = pilot_test_records(bench)
    assert len(records) == FIELDS
    assert inputs["algorithm_selection"].shape == (FIELDS, len(FEATURE_MAP))
    assert inputs["parameter_configuration"].shape[0] == FIELDS * len(ALGORITHMS)


def test_saved_predictions_are_scored_like_any_other_arm(
    bench: Path, tmp_path: Path
) -> None:
    from experiments.pilot_arms import main

    saved = tmp_path / "saved.npz"
    np.savez_compressed(saved, **_arm(bench, 21))  # ty: ignore[invalid-argument-type]
    out = tmp_path / "stored.json"
    import sys

    sys.argv = [
        "pilot_arms",
        "stored",
        str(bench),
        str(out),
        "--predictions",
        "saved",
        str(saved),
    ]
    main()
    result = json.loads(out.read_text())
    assert result["test_table_sha256"] == "abc"
    assert "diagnostic only" in result["scope"]
    expected = score_arms(bench, {"saved": _arm(bench, 21)})["saved"]
    assert result["results"]["saved"][SEG]["chain_mean_f1"] == pytest.approx(
        expected[SEG]["chain_mean_f1"]
    )
    assert QC in result["results"]["saved"]
