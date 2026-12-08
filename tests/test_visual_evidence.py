"""The report must use matching, frozen microscopy evidence."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.visual_evidence import (
    _focus_choices,
    _read_focus_scores,
    _segmentation_choice,
    _thumbnail,
)
from morphcerna.segmentation import GRID, instance_f1, segment


def test_overlay_matches_the_recorded_grid_choice(tmp_path: Path) -> None:
    pixels = np.zeros((32, 64), dtype=np.uint16)
    pixels[3:18, 6:25] = 1000
    algorithm = "otsu_components"
    parameters = GRID[algorithm][0]
    mask = segment(pixels, algorithm, parameters)
    choice = {
        "algorithm": algorithm,
        "configuration_index": 0,
        "instance_f1": instance_f1(mask, mask),
    }
    size = (32, 16)
    overlay = tmp_path / "outline.png"
    result = _segmentation_choice(pixels, mask, choice, size, overlay)
    assert result["parameters"] == parameters
    with Image.open(overlay) as image:
        alpha = np.asarray(image.convert("RGBA"))[:, :, 3]
        assert image.size == size
        assert 0 < np.count_nonzero(alpha) < alpha.size
    assert _thumbnail(pixels, size, (0, 1000)).size == size

    choice["instance_f1"] = 0.0
    with pytest.raises(ValueError, match="frozen instance F1"):
        _segmentation_choice(pixels, mask, choice, size, tmp_path / "bad.png")
    assert not (tmp_path / "bad.png").exists()


def test_focus_report_can_read_benchmark_predictions_without_models(
    tmp_path: Path,
) -> None:
    stored = tmp_path / "predictions"
    stored.mkdir()
    scores = np.array([[0.2, 0.8]])
    np.savez(stored / "lightgbm-test.npz", image_qc=scores, allow_pickle=False)
    np.testing.assert_array_equal(
        _read_focus_scores(tmp_path, "lightgbm", tmp_path), scores
    )


def test_focus_predictions_keep_row_order_and_validate_probabilities() -> None:
    scores = np.array([[0.8, 0.2], [0.1, 0.9], [0.4, 0.6]])
    ids = ["well-z16", "well-z07", "another-z00"]
    results = _focus_choices(ids, scores)
    assert list(results) == ids
    assert results["well-z16"] == {"choice": "in_focus", "confidence": 0.8}
    assert results["well-z07"] == {"choice": "out_of_focus", "confidence": 0.9}
    with pytest.raises(ValueError, match="focus probability"):
        _focus_choices(ids, scores[::-1, :1])
    with pytest.raises(ValueError, match="duplicate focus"):
        _focus_choices([*ids[:2], ids[0]], scores)
