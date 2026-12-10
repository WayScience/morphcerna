"""Check defocus sweep parsing, labels, and argmax scoring."""

import numpy as np
import pytest

from experiments.lsfm_focus import (
    FOLDERS,
    IMAGES,
    ZERO_FOLDER,
    defocus_errors,
    labels_at,
    offsets_um,
    panel_members,
)


def _sweep_names() -> list[str]:
    return [
        f"test_small/{folder}/{series:03d}_{folder}.tiff"
        for folder in range(1, FOLDERS + 1)
        for series in range(1, IMAGES + 1)
    ]


def test_offsets_reach_the_publisher_sweep_range() -> None:
    sweep = (ZERO_FOLDER - 1) * 2.0
    offsets = offsets_um(FOLDERS, ZERO_FOLDER, 2.0)
    assert offsets[0] == -sweep and offsets[ZERO_FOLDER - 1] == 0.0
    assert offsets[-1] == sweep
    with pytest.raises(ValueError, match="folder"):
        offsets_um(FOLDERS, 0, 2.0)


def test_panel_members_parse_a_complete_sweep_and_reject_gaps() -> None:
    pairs = panel_members(_sweep_names())
    assert len(pairs) == FOLDERS * IMAGES and pairs[0] == (1, "001")
    with pytest.raises(ValueError, match="complete"):
        panel_members(_sweep_names()[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        panel_members(_sweep_names() + _sweep_names()[-1:])
    broken = list(_sweep_names())
    broken[25] = "test_small/26/001_25.tiff"
    with pytest.raises(ValueError, match="suffix"):
        panel_members(broken)


def test_labels_map_offsets_to_in_focus_within_tolerance() -> None:
    offsets = np.array([0.0, 2.0, 6.0, -2.0, -4.0])
    assert labels_at(offsets, 2.0).tolist() == [0, 0, 1, 0, 1]
    with pytest.raises(ValueError, match="tolerance"):
        labels_at(offsets, 0.0)


def _focus_matrix(in_focus: int) -> np.ndarray:
    values = np.full((FOLDERS * IMAGES, 2), 0.5)
    for rank in range(IMAGES):
        values[(in_focus - 1) * IMAGES + rank, 0] = 1.0
    return values


def test_defocus_errors_measure_argmax_distance_from_true_focus() -> None:
    offsets = np.repeat(offsets_um(FOLDERS, ZERO_FOLDER, 2.0), IMAGES)
    perfect = _focus_matrix(ZERO_FOLDER)
    shifted = _focus_matrix(ZERO_FOLDER - 5)
    assert defocus_errors({"image_qc": perfect}, offsets) == [0.0] * IMAGES
    assert defocus_errors({"image_qc": shifted}, offsets) == [10.0] * IMAGES
    with pytest.raises(ValueError, match="cover"):
        defocus_errors({"image_qc": perfect[:-1]}, offsets)
