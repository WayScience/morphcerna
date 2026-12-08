"""Test dataset invariants without bundling upstream images."""

import numpy as np
import pytest

from morphcerna.datasets import assign_plate_splits, decode_bbbc039_mask


def test_split_assignment_holds_entire_plates_out() -> None:
    plate_ids = [*"abcdef", "a", "b"]
    result = assign_plate_splits(plate_ids)
    assert result == assign_plate_splits(reversed(plate_ids))
    assert sorted(result) == sorted(set(plate_ids))
    assert set(result.values()) == {"train", "validation", "test"}
    with pytest.raises(ValueError, match="plates"):
        assign_plate_splits(["a", "b"])


def test_distinct_touching_colors_and_disconnected_pixels_are_instances() -> None:
    raw = np.zeros((5, 5, 3), dtype=np.uint8)
    raw[0, 0, 0] = raw[1, 1, 0] = raw[4, 4, 0] = 1
    raw[0, 1, 0] = 2
    raw[3, 3, 1] = 255
    labels = decode_bbbc039_mask(raw)
    assert labels[0, 0] == labels[1, 1] != 0
    assert len({labels[0, 0], labels[0, 1], labels[4, 4]}) == 3  # noqa: PLR2004
    assert labels[3, 3] == 0
