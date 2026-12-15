"""Exercise HeLaCytoNuc pairing, channel choice, and reference label checks."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from experiments.helacytonuc_transfer import fields
from morphcerna.datasets import sha256


def _write_tif(zipped: ZipFile, name: str, values: np.ndarray, mode: str) -> None:
    stream = BytesIO()
    Image.fromarray(values, mode=mode).save(stream, format="TIFF")
    zipped.writestr(name, stream.getvalue())


def test_helacytonuc_fields_use_blue_channel_and_labels(tmp_path: Path) -> None:
    archive = tmp_path / "HeLaCytoNuc_test.zip"
    red, green, blue = (20, 0, 5), (40, 0, 90), (60, 0, 210)
    rgb = np.full((1, 3, 3), (0, 0, 0), dtype=np.uint8)
    rgb[0, 0] = red
    rgb[0, 1] = green
    rgb[0, 2] = blue
    labels = np.array([[0, 1, 2]], dtype=np.uint8)
    with ZipFile(archive, "w") as zipped:
        _write_tif(zipped, "images/1.tif", rgb, "RGB")
        _write_tif(zipped, "nuclei_masks/1.tif", labels, "L")
        _write_tif(zipped, "cytoplasm_masks/1.tif", labels, "L")
    expected = sha256(archive)
    (field,) = list(fields(archive, expected=expected, with_masks=True))
    np.testing.assert_array_equal(field.pixels, [[5, 90, 210]])
    np.testing.assert_array_equal(field.mask, [[0, 1, 2]])
    assert field.image_id == "1" and field.group == "specimen-unresolved"
    (raw,) = list(fields(archive, expected=expected, with_masks=False))
    assert raw.mask is None
    with pytest.raises(ValueError, match="SHA-256"):
        list(fields(archive, expected="0" * 64, with_masks=True))


def test_helacytonuc_fields_reject_missing_members(tmp_path: Path) -> None:
    archive = tmp_path / "gap.zip"
    rgb = np.zeros((1, 2, 3), dtype=np.uint8)
    labels = np.zeros((1, 2), dtype=np.uint8)
    with ZipFile(archive, "w") as zipped:
        _write_tif(zipped, "images/1.tif", rgb, "RGB")
        _write_tif(zipped, "nuclei_masks/1.tif", labels, "L")
        _write_tif(zipped, "cytoplasm_masks/1.tif", labels, "L")
        _write_tif(zipped, "images/2.tif", rgb, "RGB")
        _write_tif(zipped, "nuclei_masks/2.tif", labels, "L")
    with pytest.raises(ValueError, match="unpaired"):
        list(fields(archive, expected=sha256(archive), with_masks=True))
