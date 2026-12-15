"""Exercise BBBC038 stage1 decoding, pairing, and reference mask checks."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from experiments.bbbc038_transfer import dsb_fields
from morphcerna.datasets import sha256


def _write_png(zipped: ZipFile, name: str, values: np.ndarray) -> None:
    stream = BytesIO()
    Image.fromarray(values).save(stream, format="PNG")
    zipped.writestr(name, stream.getvalue())


def _archive(tmp_path: Path, name: str) -> Path:
    archive = tmp_path / name
    uniform = np.full((2, 2, 4), (7, 7, 7, 255), dtype=np.uint8)
    varied = np.array([[[3, 10, 30, 255]]], dtype=np.uint8)
    mask_a = np.array([[255, 0], [0, 0]], dtype=np.uint8)
    mask_b = np.array([[0, 0], [0, 255]], dtype=np.uint8)
    mask_c = np.array([[255]], dtype=np.uint8)
    with ZipFile(archive, "w") as zipped:
        _write_png(zipped, "a/images/a.png", uniform)
        _write_png(zipped, "a/masks/1.png", mask_a)
        _write_png(zipped, "a/masks/2.png", mask_b)
        _write_png(zipped, "c/images/c.png", varied)
        _write_png(zipped, "c/masks/9.png", mask_c)
    return archive


def test_dsb_fields_pair_images_masks_and_grayscale(tmp_path: Path) -> None:
    archive = _archive(tmp_path, "stage1_train.zip")
    expected = sha256(archive)
    rows = {
        field.image_id: field
        for field in dsb_fields(archive, expected=expected, with_masks=True)
    }
    np.testing.assert_array_equal(rows["a"].pixels, [[7.0, 7.0], [7.0, 7.0]])
    np.testing.assert_array_equal(rows["a"].mask, [[1, 0], [0, 2]])
    expected_rgb_mean = (3 + 10 + 30) / 3
    np.testing.assert_array_almost_equal(
        rows["c"].pixels, [[expected_rgb_mean]], decimal=6
    )
    np.testing.assert_array_equal(rows["c"].mask, [[1]])
    assert rows["c"].group == "specimen-unresolved"
    assert rows["c"].condition == "diverse-staining"
    raw = list(dsb_fields(archive, expected=expected, with_masks=False))
    assert all(field.mask is None for field in raw)
    with pytest.raises(ValueError, match="SHA-256"):
        list(dsb_fields(archive, expected="0" * 64, with_masks=True))


def test_dsb_fields_reject_overlaps_and_unpaired_members(tmp_path: Path) -> None:
    image = np.zeros((1, 1, 4), dtype=np.uint8)
    image[..., 3] = 255
    same = np.array([[255]], dtype=np.uint8)
    overlapping = tmp_path / "overlapping.zip"
    with ZipFile(overlapping, "w") as zipped:
        _write_png(zipped, "a/images/a.png", image)
        _write_png(zipped, "a/masks/1.png", same)
        _write_png(zipped, "a/masks/2.png", same)
    with pytest.raises(ValueError, match="overlap"):
        list(dsb_fields(overlapping, expected=sha256(overlapping), with_masks=True))

    unpaired = tmp_path / "unpaired.zip"
    with ZipFile(unpaired, "w") as zipped:
        _write_png(zipped, "a/images/a.png", image)
        _write_png(zipped, "b/masks/1.png", same)
    with pytest.raises(ValueError, match="unpaired"):
        list(dsb_fields(unpaired, expected=sha256(unpaired), with_masks=True))
