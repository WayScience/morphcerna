"""Exercise the external segmentation protocol without bundling upstream images."""

import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from experiments.transfer import (
    aits_fields,
    decode_rgb_instances,
    score_predictions,
    verify_predictions,
)
from morphcerna.datasets import sha256
from morphcerna.experiment import ALGORITHMS, Record


def test_rgb_mask_preserves_touching_instances_and_background() -> None:
    rgb = np.array([[[0, 0, 0], [0, 0, 128], [0, 64, 0], [0, 0, 128]]], dtype=np.uint8)
    np.testing.assert_array_equal(decode_rgb_instances(rgb), [[0, 1, 2, 1]])


def _png(values: np.ndarray) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(values).save(stream, format="PNG")
    return stream.getvalue()


def test_verifier_refuses_different_prediction_bytes(tmp_path: Path) -> None:
    path = tmp_path / "fixed.npz"
    path.write_bytes(b"not the frozen predictions")
    with pytest.raises(ValueError, match="prediction hash differs: fixed"):
        verify_predictions({"fixed": path}, {"fixed": "0" * 64})


def test_archive_pins_bytes_and_loads_pixels_without_opening_masks(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "test_nuclei.zip"
    stem = "MFGTMPcx7_170702090001_B22f15d0"
    with ZipFile(archive, "w") as data:
        data.writestr(
            f"test_nuclei/images/{stem}.png", _png(np.ones((2, 2), dtype=np.uint8))
        )
        data.writestr(f"test_nuclei/annotations/{stem}_objects.png", b"invalid PNG")
    rows = list(aits_fields(archive, expected=sha256(archive), with_masks=False))
    assert [(r.image_id, r.group, r.mask) for r in rows] == [
        (stem, "170702090001", None)
    ]
    with pytest.raises(ValueError, match="archive SHA-256"):
        list(aits_fields(archive, expected="0" * 64, with_masks=False))


def test_scores_require_exact_task_shapes_and_keep_paired_reversals() -> None:
    rows = [
        Record(
            dataset="example",
            image_id="f1",
            group="plate",
            split="test",
            condition="example",
            features={},
            feature_seconds=0.0,
            qc_label=None,
            utilities={a: [0.1, 0.9, 0.2, 0.2, 0.2, 0.2] for a in ALGORITHMS},
            segment_seconds={},
        ),
    ]
    fixed = {
        "algorithm_selection": np.array([[1.0, 0.0]]),
        "parameter_configuration": np.eye(6)[[0, 0]],
    }
    other = {**fixed, "parameter_configuration": np.eye(6)[[1, 1]]}
    results = score_predictions(rows, {"fixed": fixed, "other": other})
    assert results["other"]["paired_vs_fixed"]["gain"] == 1
    assert results["other"]["paired_delta_vs_fixed"] == pytest.approx(0.8)
    assert results["other"]["paired_delta_ci95_grouped"] is None
    with pytest.raises(ValueError, match="invalid predictions"):
        score_predictions(
            rows, {"fixed": {**fixed, "parameter_configuration": np.eye(6)[[1]]}}
        )
