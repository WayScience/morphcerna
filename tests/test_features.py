"""Ensure CP Anywhere feature extraction is pre-segmentation and strict."""

import numpy as np
import pytest
import tifffile

from morphcerna.features import FEATURE_MAP, extract_features, read_image


def test_cp_anywhere_features_round_trip_from_tiff(tmp_path) -> None:  # noqa: ANN001
    image = np.arange(4096, dtype=np.uint16).reshape(64, 64)
    path = tmp_path / "example.tif"
    tifffile.imwrite(path, image)
    features = extract_features(read_image(path))
    assert list(features) == list(FEATURE_MAP)
    assert features["focus_score"] == pytest.approx(682.8333333333334)
    assert features["intensity_median"] == pytest.approx(2047.5)
    assert all(value is None or np.isfinite(value) for value in features.values())


def test_multichannel_input_requires_explicit_plane() -> None:
    with pytest.raises(ValueError, match="2D"):
        extract_features(np.zeros((2, 64, 64), dtype=np.uint16))
