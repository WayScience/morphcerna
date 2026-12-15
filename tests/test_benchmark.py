"""Protect a completed benchmark from accidental reruns."""

from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark import _evaluate, _save_predictions
from morphcerna.schemas import TASKS


def test_saved_predictions_roundtrip_and_refuse_overwrite(tmp_path: Path) -> None:
    outputs = {task: np.array([[0.2, 0.8]]) for task in TASKS}
    path = tmp_path / "predictions.npz"
    _save_predictions(path, outputs)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == set(TASKS)
        for task, values in outputs.items():
            np.testing.assert_array_equal(saved[task], values)
    with pytest.raises(FileExistsError):
        _save_predictions(path, outputs)


def test_completed_report_blocks_evaluation_before_reading_inputs(
    tmp_path: Path,
) -> None:
    report = tmp_path / "metrics.json"
    report.write_text("{}\n")
    selection = tmp_path / "selection.json"
    selection.write_text('{"image_qc": "lightgbm"}\n')

    with pytest.raises(FileExistsError, match=r"metrics\.json"):
        _evaluate(tmp_path, ("fixed",), with_kev=False)

    assert report.read_text() == "{}\n"
    assert selection.read_text() == '{"image_qc": "lightgbm"}\n'
    assert not (tmp_path / "failure-cases.csv").exists()
