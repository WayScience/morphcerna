"""Exercise publisher split and mask isolation for the Kromp transfer panel."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from experiments.kromp_transfer import kromp_fields
from morphcerna.datasets import sha256


def test_kromp_uses_publisher_test_and_keeps_instances(tmp_path: Path) -> None:
    archive = tmp_path / "dataset.zip"
    with ZipFile(archive, "w") as data:
        data.writestr(
            "image_description.csv",
            "Image_Name;Train-/Testset split;Testset class\na;test;NB-I\nb;train;-\n",
        )
        raw_rgb = np.repeat(np.array([[3, 4, 5]], dtype=np.uint8)[..., None], 3, axis=2)
        labels = np.array([[3, 0, 3]], dtype=np.uint16)
        for folder, values in (("rawimages", raw_rgb), ("groundtruth", labels)):
            stream = BytesIO()
            Image.fromarray(values).save(stream, format="TIFF")
            data.writestr(f"{folder}/a.tif", stream.getvalue())
            data.writestr(f"{folder}/b.tif", b"not read")
    expected = sha256(archive)
    (raw,) = kromp_fields(archive, expected=expected, with_masks=False)
    assert (raw.image_id, raw.condition, raw.mask) == ("a", "NB-I", None)
    np.testing.assert_array_equal(raw.pixels, [[3, 4, 5]])
    (annotated,) = kromp_fields(archive, expected=expected, with_masks=True)
    np.testing.assert_array_equal(annotated.mask, [[1, 0, 2]])
    assert annotated.group == "specimen-unresolved"
    with pytest.raises(ValueError, match="SHA-256"):
        list(kromp_fields(archive, expected="0" * 64, with_masks=True))
