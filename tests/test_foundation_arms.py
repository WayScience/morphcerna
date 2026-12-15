"""Foundation arms: predict frozen panels with stub estimators and score."""

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from experiments import foundation_arms as module
from experiments import lsfm_focus
from experiments.foundation_arms import focus_predict, predict
from morphcerna.datasets import sha256


class _Stub2:
    """Two-class deterministic stub with the predict_proba contract."""

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.tile([0.25, 0.75], (x.shape[0], 1))


class _Stub6:
    """Six-class deterministic stub over the configuration grid."""

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.tile([0.1, 0.15, 0.2, 0.25, 0.14, 0.16], (x.shape[0], 1))


@dataclass
class _Args:
    panel: Path
    dest: Path


def _dest(tmp_path: Path, tasks: tuple[str, ...]) -> Path:
    dest = tmp_path / "run"
    for arm in module.ARMS:
        for task in tasks:
            path = dest / "models/foundation" / arm / task
            path.mkdir(parents=True)
            stub = _Stub6() if task == module.TASKS[1] else _Stub2()
            with (path / "estimator.pkl").open("xb") as stream:
                pickle.dump(stub, stream)
    return dest


def _chain_panel(tmp_path: Path) -> Path:
    run = tmp_path / "panel"
    run.mkdir()
    rows = 6
    rng = np.random.default_rng(237)
    algorithm = rng.normal(size=(rows, 11))
    configuration = np.hstack(
        [rng.normal(size=(rows * 2, 11)), np.tile([[0.0], [1.0]], (rows, 1))]
    )
    np.savez_compressed(
        run / "inputs.npz",
        algorithm_selection=algorithm,
        parameter_configuration=configuration,
    )
    oracle = [
        {
            "dataset": "pilot",
            "image_id": f"field-{index}",
            "group": f"well-{index % 2}",
            "split": "test",
            "condition": "brightfield",
            "features": [0.0] * 11,
            "feature_seconds": 0.0,
            "utilities": {
                "otsu_components": [0.5, 0.6, 0.62, 0.64, 0.66, 0.7],
                "otsu_watershed": [0.4, 0.5, 0.55, 0.6, 0.72, 0.8],
            },
            "segment_seconds": {
                "otsu_components": [0.0] * 6,
                "otsu_watershed": [0.0] * 6,
            },
            "qc_label": None,
        }
        for index in range(rows)
    ]
    panel_receipt = {"input_sha256": sha256(run / "inputs.npz")}
    (run / "panel.json").write_text(json.dumps(panel_receipt))
    (run / "oracle.json").write_text(json.dumps(oracle))
    np.savez_compressed(
        run / "fixed.npz",
        algorithm_selection=np.tile([0.4, 0.6], (rows, 1)),
        parameter_configuration=np.tile([1 / 6] * 6, (rows * 2, 1)),
    )
    return run


def test_predict_scores_frozen_chain(tmp_path: Path) -> None:
    panel = _chain_panel(tmp_path)
    args = _Args(panel=panel, dest=_dest(tmp_path, (*module.TASKS, module.FOCUS_TASK)))
    predict(args)
    results = json.loads((panel / "foundation-metrics.json").read_text())["results"]
    assert set(results) == {"fixed", *module.ARMS}
    assert [row["instance_f1"] for row in results["tabm"]["per_field"]] == [0.6] * 6
    assert results["tabm"]["chain_mean_f1"] > results["fixed"]["chain_mean_f1"]
    assert results["tabm"]["paired_delta_vs_fixed"] > 0
    assert results["tabm"]["paired_vs_fixed"]["gain"] >= 1


def test_focus_predict_scores_lsfm(tmp_path: Path) -> None:
    run = tmp_path / "panel"
    run.mkdir()
    folders, images = lsfm_focus.FOLDERS, lsfm_focus.IMAGES
    rows = folders * images
    planes = [{"offset_um": 0.0, "series": 1 + index % images} for index in range(rows)]
    np.savez_compressed(
        run / "inputs.npz",
        image_qc=np.random.default_rng(1).normal(size=(rows, 11)),
    )
    (run / "panel.json").write_text(
        json.dumps(
            {
                "input_sha256": sha256(run / "inputs.npz"),
                "tolerance_um": 2.0,
                "planes": planes,
            }
        )
    )
    np.savez_compressed(run / "fixed.npz", image_qc=np.tile([0.4, 0.6], (rows, 1)))
    args = _Args(panel=run, dest=_dest(tmp_path, (module.FOCUS_TASK,)))
    focus_predict(args)
    stats = json.loads((run / "foundation-metrics.json").read_text())["scores"]
    assert set(stats["models"]) == {"fixed", *module.ARMS}


def test_frozen_inputs_are_checksummed(tmp_path: Path) -> None:
    run = _chain_panel(tmp_path)
    panel = json.loads((run / "panel.json").read_text())
    panel["input_sha256"] = "mismatch"
    (run / "panel.json").write_text(json.dumps(panel))
    args = _Args(panel=run, dest=_dest(tmp_path, (*module.TASKS, module.FOCUS_TASK)))
    with pytest.raises(ValueError, match="frozen panel inputs differ"):
        predict(args)
