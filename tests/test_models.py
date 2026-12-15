"""Training partitions, class alignment, and native persistence."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tifffile

from morphcerna.experiment import ALGORITHMS, GRID, Record, training_arrays
from morphcerna.features import FEATURE_MAP
from morphcerna.models import load_model, train_models


def _record(index: int, split: str, group: str | None = None) -> Record:
    algorithm = index % 2
    parameter = index % 2
    utilities = {
        name: [
            float((int(name == ALGORITHMS[algorithm]) + int(j == parameter)) / 2)
            for j in range(len(GRID[name]))
        ]
        for name in ALGORITHMS
    }
    return Record(
        dataset="synthetic",
        image_id=f"{split}-{index}",
        group=group or f"{split}-{index}",
        split=split,
        condition="synthetic",
        features={name: float(index % 2 + index / 100) for name in FEATURE_MAP},
        feature_seconds=0.0,
        utilities=utilities,
        segment_seconds={},
        qc_label=("in_focus", "out_of_focus")[index % 2],
    )


@pytest.mark.parametrize(
    "family,extension", [("lightgbm", ".txt"), ("catboost", ".cbm")]
)
def test_native_models_roundtrip_and_class_alignment(
    tmp_path: Path, family: str, extension: str
) -> None:
    pytest.importorskip(family)
    train = [_record(i, "train") for i in range(8)]
    validation = [_record(i, "validation") for i in range(4)]
    train_models(train, validation, tmp_path / "models", (family,))
    for task, n_classes in (
        ("image_qc", 2),
        ("algorithm_selection", 2),
        ("parameter_configuration", 6),
    ):
        path = tmp_path / "models" / family / task
        assert list(path.glob(f"*{extension}"))
        loaded = load_model(path)
        x, _ = training_arrays(validation, task, "validation")
        probabilities = loaded.predict_proba(x)
        np.testing.assert_allclose(probabilities, load_model(path).predict_proba(x))
        assert probabilities.shape == (len(x), n_classes)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        assert np.all(probabilities >= 0)
        metadata = json.loads((path / "metadata.json").read_text())
        assert metadata["training_count"] == len(
            training_arrays(train, task, "train")[1]
        )
        assert metadata["validation_count"] == len(x)
        assert metadata["temperature"] > 0
        assert metadata["tuning"]["criterion"] == "validation_accuracy"
        if task == "parameter_configuration":
            assert metadata["missing_classes"] == [2, 3, 4, 5]
            np.testing.assert_array_equal(probabilities[:, 2:], 0)


@pytest.mark.parametrize(
    "problem", ["wrong_train_split", "wrong_validation_split", "group_overlap"]
)
def test_rejects_partition_leakage_before_output(tmp_path: Path, problem: str) -> None:
    train = [_record(0, "train")]
    validation = [_record(1, "validation")]
    if problem == "wrong_train_split":
        train.append(_record(2, "test"))
    elif problem == "wrong_validation_split":
        validation.append(_record(2, "test"))
    else:
        validation[0]["group"] = train[0]["group"]
    output = tmp_path / "models"
    with pytest.raises(ValueError, match=r"partition|overlap"):
        train_models(train, validation, output, ("lightgbm",))
    assert not output.exists()


def test_tabpfn_requires_external_checkpoint_before_output(tmp_path: Path) -> None:
    output = tmp_path / "models"
    with pytest.raises((FileNotFoundError, ValueError)):
        train_models(
            [_record(0, "train"), _record(1, "train")],
            [_record(0, "validation")],
            output,
            ("tabpfn",),
            checkpoint=tmp_path / "absent.ckpt",
        )
    assert not output.exists()


def test_tabpfn_rejects_unpinned_checkpoint_before_output(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.ckpt"
    checkpoint.write_bytes(b"not a real checkpoint")
    checkpoint.with_name(checkpoint.name + ".sha256").write_text("0" * 64)
    output = tmp_path / "models"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        train_models(
            [_record(0, "train"), _record(1, "train")],
            [_record(0, "validation")],
            output,
            ("tabpfn",),
            checkpoint=checkpoint,
        )
    assert not output.exists()


def test_fixed_baseline_roundtrip(tmp_path: Path) -> None:
    train = [_record(i, "train") for i in range(8)]
    validation = [_record(i, "validation") for i in range(4)]
    output = tmp_path / "models"
    train_models(train, validation, output, ("fixed",))
    for task in ("image_qc", "algorithm_selection", "parameter_configuration"):
        x, _ = training_arrays(validation, task, "validation")
        probabilities = load_model(output / "fixed" / task).predict_proba(x)
        assert probabilities.shape == (
            len(x),
            6 if task == "parameter_configuration" else 2,
        )
        np.testing.assert_array_equal(probabilities.sum(axis=1), 1)


def test_cli_uses_frozen_validation_selection(tmp_path: Path) -> None:
    train = [_record(i, "train") for i in range(8)]
    validation = [_record(i, "validation") for i in range(4)]
    train_models(train, validation, tmp_path / "models", ("fixed",))
    tasks = ("image_qc", "algorithm_selection", "parameter_configuration")
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps(dict.fromkeys(tasks, "fixed")))
    image = tmp_path / "DNA field.tif"
    tifffile.imwrite(image, np.arange(4096, dtype=np.uint16).reshape(64, 64))

    output = subprocess.run(
        ["morphcerna", "evaluate", str(image), "--selection", str(selection)],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    decisions = json.loads(output.stdout)
    assert [decisions[t]["model_id"] for t in tasks] == [
        f"fixed/{t}@local" for t in tasks
    ]
    assert (
        decisions["parameter_configuration"]["decision"]["algorithm"]
        == (decisions["algorithm_selection"]["decision"]["algorithm"])
    )
