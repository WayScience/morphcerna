"""Prespecified, mask-free microscopy measurements."""

from math import isfinite
from pathlib import Path

import numpy as np
import tifffile
from cp_anywhere import _native
from numpy.typing import NDArray

FEATURE_SCHEMA_VERSION = "0.1"
FEATURE_EXTRACTOR = "cp-anywhere@0.0.7+morphcerna@0.1"
FEATURE_MAP = {
    "focus_score": "ImageQuality_FocusScore_DNA",
    "local_focus_20": "ImageQuality_LocalFocusScore_DNA_20",
    "correlation_20": "ImageQuality_Correlation_DNA_20",
    "percent_minimal": "ImageQuality_PercentMinimal_DNA",
    "percent_maximal": "ImageQuality_PercentMaximal_DNA",
    "power_log_log_slope": "ImageQuality_PowerLogLogSlope_DNA",
    "intensity_median": "Median",
    "intensity_mad": "MAD",
    "intensity_p05": "P05",
    "intensity_p95": "P95",
    "near_zero_fraction": "NearZero",
}


def read_image(path: str | Path) -> NDArray:
    """Read a TIFF; callers must select one DNA plane before extraction."""
    return tifffile.imread(path)


def extract_features(image: NDArray) -> dict[str, float | None]:
    """Measure a DNA plane without segmentation or acquisition labels."""
    if (
        image.ndim != 2  # noqa: PLR2004
        or not image.size
        or image.dtype.kind not in "uif"
        or not np.isfinite(image).all()
    ):
        raise ValueError("expected a finite, nonempty numeric 2D DNA image")
    pixels = np.ascontiguousarray(image, dtype=np.float64)
    # Call only the pinned MeasureImageQuality kernel, not assess_image, which
    # also computes a pre-declump foreground mask and a heuristic QC verdict.
    measurements = _native.measure_image_quality(
        pixels, "DNA", [20], True, False, None, image.dtype == np.float32
    )
    p05, median, p95 = np.quantile(pixels, [0.05, 0.5, 0.95])
    measurements.update(
        Median=float(median),
        MAD=float(np.median(np.abs(pixels - median))),
        P05=float(p05),
        P95=float(p95),
        NearZero=float(np.mean(pixels <= pixels.min() + 0.01 * np.ptp(pixels))),
    )
    return {
        feature: value if value is not None and isfinite(value) else None
        for feature, name in FEATURE_MAP.items()
        for value in [measurements.get(name)]
    }
