"""Tests for scoring more models on frozen panels."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from experiments import fill_gaps
from experiments.fill_gaps import (
    FINETUNED,
    PRETRAINED,
    _difference,
    chain,
    compose,
    tabicl_arms,
)

ROWS = 4


def _probabilities(seed: int, classes: int = 2) -> np.ndarray:
    values = np.random.default_rng(seed).random((ROWS, classes)) + 0.1
    return values / values.sum(axis=1, keepdims=True)


def _save(
    path: Path, seed: int, tasks: tuple[str, ...] = fill_gaps.SEGMENTATION
) -> None:
    arrays = {task: _probabilities(seed + i) for i, task in enumerate(tasks)}
    np.savez_compressed(path, **arrays)  # ty: ignore[invalid-argument-type]


def test_the_mix_takes_each_task_from_the_arm_validation_chose() -> None:
    arms: dict[str, dict[str, NDArray]] = {
        "fixed": {
            "algorithm_selection": np.zeros(1),
            "parameter_configuration": np.ones(1),
        },
        "catboost": {
            "algorithm_selection": np.full(1, 2.0),
            "parameter_configuration": np.full(1, 3.0),
        },
    }
    selected = {"algorithm_selection": "fixed", "parameter_configuration": "catboost"}
    mix = compose(selected, arms, fill_gaps.SEGMENTATION)
    assert mix["algorithm_selection"][0] == 0
    assert mix["parameter_configuration"][0] == 3  # noqa: PLR2004


def test_tabicl_selected_uses_fitted_weights_only_where_validation_kept_them(
    tmp_path: Path,
) -> None:
    (tmp_path / "tabicl").mkdir()
    tasks = (fill_gaps.FOCUS, *fill_gaps.SEGMENTATION)
    _save(tmp_path / "tabicl" / f"{PRETRAINED}.npz", 1, tasks)
    _save(tmp_path / "tabicl" / f"{FINETUNED}.npz", 50, tasks)
    arms = tabicl_arms(tmp_path, tasks)
    pretrained = np.load(tmp_path / "tabicl" / f"{PRETRAINED}.npz")
    finetuned = np.load(tmp_path / "tabicl" / f"{FINETUNED}.npz")
    chosen = arms["tabicl-validation-selected"]
    assert np.array_equal(chosen["image_qc"], finetuned["image_qc"])
    assert np.array_equal(
        chosen["algorithm_selection"], finetuned["algorithm_selection"]
    )
    assert np.array_equal(
        chosen["parameter_configuration"], pretrained["parameter_configuration"]
    )
    assert np.array_equal(arms["tabicl-pretrained"]["image_qc"], pretrained["image_qc"])


def test_the_difference_is_the_largest_probability_gap() -> None:
    left = {"a": np.array([0.2, 0.8])}
    assert _difference(left, {"a": np.array([0.2, 0.75])}, "m") == pytest.approx(0.05)
    with pytest.raises(ValueError, match="different tasks"):
        _difference(left, {"b": np.array([0.2, 0.8])}, "m")


@pytest.fixture
def panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Namespace:
    """A synthetic panel with stored predictions; scoring itself is stubbed."""
    source = tmp_path / "panel"
    source.mkdir()
    (source / "oracle.json").write_text(json.dumps([{}] * ROWS))
    (source / "metrics.json").write_text(
        json.dumps(
            {"results": {name: {"chain_mean_f1": 0.5} for name in fill_gaps.EXISTING}}
        )
    )
    for i, name in enumerate(fill_gaps.EXISTING):
        _save(source / f"{name}.npz", i)
    work = tmp_path / "work"
    work.mkdir()
    _save(work / "kev3.npz", 9)
    (tmp_path / "selected.json").write_text(
        json.dumps(
            {
                "selected_on_validation": {
                    "image_qc": "lightgbm",
                    "algorithm_selection": "fixed",
                    "parameter_configuration": "catboost",
                }
            }
        )
    )
    monkeypatch.setattr(fill_gaps, "_validate_predictions", lambda *_: None)
    monkeypatch.setattr(
        fill_gaps,
        "score_predictions",
        lambda rows, arms: {name: {"chain_mean_f1": 0.5} for name in arms},
    )
    return Namespace(
        panel=source,
        work=work,
        existing=source,
        reference=None,
        tolerate=[],
        selected=tmp_path / "selected.json",
        out=tmp_path / "fill.json",
    )


def test_new_models_and_the_mix_are_scored_and_written(panel: Namespace) -> None:
    chain(panel)
    written = json.loads(panel.out.read_text())
    assert set(written["results"]) == {"kev3", "composed", "fixed"}
    assert written["existing_models_rescored_equal"] == list(fill_gaps.EXISTING)


def test_an_existing_model_that_no_longer_scores_the_same_stops_the_run(
    panel: Namespace,
) -> None:
    stored = json.loads((panel.panel / "metrics.json").read_text())
    stored["results"]["catboost"]["chain_mean_f1"] = 0.9
    (panel.panel / "metrics.json").write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="catboost no longer scores"):
        chain(panel)


def test_predictions_that_differ_from_stored_ones_stop_the_run(
    panel: Namespace, tmp_path: Path
) -> None:
    reference = tmp_path / "reference"
    reference.mkdir()
    _save(reference / "kev3.npz", 77)
    panel.reference = reference
    with pytest.raises(ValueError, match="kev3"):
        chain(panel)


def test_a_known_difference_is_recorded_not_hidden(
    panel: Namespace, tmp_path: Path
) -> None:
    reference = tmp_path / "reference"
    reference.mkdir()
    _save(reference / "kev3.npz", 77)
    panel.reference = reference
    panel.tolerate = ["kev3"]
    chain(panel)
    written = json.loads(panel.out.read_text())
    assert written["known_differences"]["kev3"] > fill_gaps.TOLERANCE
    assert written["checks_max_prediction_difference"]["kev3"] > fill_gaps.TOLERANCE
