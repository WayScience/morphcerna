"""Segmentation candidate and instance matching contracts."""

import numpy as np
import pytest

from morphcerna.segmentation import GRID, instance_f1, segment


def test_one_prediction_cannot_match_two_reference_objects() -> None:
    reference = np.array([[3, 3, 9, 9]], dtype=np.int32)
    prediction = np.array([[4, 4, 4, 4]], dtype=np.int32)
    assert instance_f1(reference, prediction) == pytest.approx(2 / 3)


def test_empty_masks_match_only_each_other() -> None:
    empty = np.zeros((2, 2), dtype=np.int32)
    assert instance_f1(empty, empty) == 1
    assert instance_f1(empty, np.ones_like(empty)) == 0


def test_equal_candidate_budgets_and_integer_label_images() -> None:
    image = np.zeros((32, 32), dtype=np.uint16)
    image[5:14, 5:14] = 2048
    image[18:27, 18:27] = 1024
    for configs in GRID.values():
        assert len(configs) == 6  # noqa: PLR2004
    for name, configs in GRID.items():
        labels = segment(image, name, configs[0])
        assert labels.shape == image.shape
        assert labels.dtype.kind in "iu"
        np.testing.assert_array_equal(np.unique(labels), [0, 1, 2])


def test_invalid_configuration_is_rejected() -> None:
    image = np.zeros((2, 2), dtype=np.uint16)
    with pytest.raises(ValueError, match="configuration"):
        segment(image, "otsu_components", {"min_area": -1, "threshold_scale": 1})
