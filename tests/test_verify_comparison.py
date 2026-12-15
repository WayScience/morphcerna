"""Archived predictions must cover every row and preserve paired identities."""

from pathlib import Path

import numpy as np
import pytest

from experiments.verify_comparison import _focus_paired, _paired, _probabilities
from morphcerna.experiment import Record


def test_probabilities_reject_wrong_row_count_and_nonfinite(tmp_path: Path) -> None:
    scores = tmp_path / "heads.npz"
    counts = {"image_qc": 1, "algorithm_selection": 1, "parameter_configuration": 1}
    binary = np.array([[0.25, 0.75]])
    parameters = np.full((1, 6), 1 / 6)
    for values in (np.repeat(binary, 2, axis=0), np.array([[np.nan, 1.0]])):
        np.savez(
            scores,
            image_qc=values,
            algorithm_selection=binary,
            parameter_configuration=parameters,
            allow_pickle=False,
        )
        with pytest.raises(
            ValueError, match=r"invalid predictions: heads\.npz/image_qc"
        ):
            _probabilities(scores, counts)


def test_pairs_fail_when_a_sample_is_missing_or_reordered() -> None:
    a = {"image_id": "field-a", "group": "plate-a", "instance_f1": 0.0}
    b = {"image_id": "field-b", "group": "plate-b", "instance_f1": 1.0}
    reference = {"per_field": [a, b]}
    assert _paired({"per_field": [a, b]}, reference)["tie"] == len(
        reference["per_field"]
    )
    with pytest.raises(ValueError, match="misaligned sample identities"):
        _paired({"per_field": [b, a]}, reference)
    with pytest.raises(ValueError, match="missing or unexpected sample"):
        _paired({"per_field": [a]}, reference)


def test_focus_interval_resamples_whole_wells() -> None:
    rows = [
        Record(
            image_id=f"{well}-{label}",
            group=well,
            qc_label=label,
            split="test",
            dataset="example",
            condition="example",
            feature_seconds=0.0,
            features={},
            utilities={},
            segment_seconds={},
        )
        for well in ("a", "b")
        for label in ("in_focus", "out_of_focus")
    ]
    correct = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    wrong = correct[:, ::-1]
    assert _focus_paired(rows, correct, wrong) == {
        "macro_f1_delta_vs_fixed": 1.0,
        "ci95_grouped": [1.0, 1.0],
        "wells": 2,
    }
    assert _focus_paired(rows[:2], correct[:2], wrong[:2])["ci95_grouped"] is None
