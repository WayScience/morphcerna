"""Bounded nuclei segmentation candidates and mask-based evaluation."""

from itertools import product
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, sparse
from scipy.sparse.csgraph import maximum_bipartite_matching
from skimage import filters, morphology, segmentation

DIMENSIONS = 2


class Parameters(TypedDict):
    """Prespecified threshold and minimum object size in pixels."""

    threshold_scale: float
    min_area: int


GRID: dict[str, tuple[Parameters, ...]] = {
    algorithm: tuple(
        Parameters(threshold_scale=scale, min_area=area)
        for scale, area in product((0.8, 1.0, 1.2), (24, 48))
    )
    for algorithm in ("otsu_components", "otsu_watershed")
}


def segment(
    image: NDArray, algorithm: str, parameters: Parameters
) -> NDArray[np.int32]:
    """Apply one grid entry explicitly; recommendations never call this function."""
    if algorithm not in GRID or parameters not in GRID[algorithm]:
        raise ValueError("unsupported algorithm or configuration")
    if image.ndim != DIMENSIONS or not image.size or not np.isfinite(image).all():
        raise ValueError("expected a finite, nonempty 2D image")
    if image.min() == image.max():
        return np.zeros(image.shape, dtype=np.int32)

    # Scale the threshold above the fifth-percentile background, not zero.
    background = np.quantile(image, 0.05)
    otsu = filters.threshold_otsu(image)
    threshold = background + parameters["threshold_scale"] * (otsu - background)
    foreground = image > threshold
    if algorithm == "otsu_watershed":
        distance = ndimage.distance_transform_edt(foreground)
        # Fixed prominence; both candidates vary the same two grid parameters.
        peaks = morphology.h_maxima(distance, 1) & foreground
        markers, _ = ndimage.label(peaks)
        labels = segmentation.watershed(-distance, markers, mask=foreground)
    else:
        labels, _ = ndimage.label(foreground)
    counts = np.bincount(labels.ravel())
    keep = counts >= parameters["min_area"]
    keep[0] = False
    renumber = np.where(keep, np.cumsum(keep), 0).astype(np.int32)
    return renumber[labels]


def instance_f1(
    reference: NDArray, prediction: NDArray, *, iou_threshold: float = 0.5
) -> float:
    """Instance F1 with maximum-cardinality one-to-one IoU matching."""
    if reference.shape != prediction.shape or not 0 < iou_threshold <= 1:
        raise ValueError("mask shapes must match and IoU threshold must be in (0, 1]")
    if any(m.dtype.kind not in "iu" or np.any(m < 0) for m in (reference, prediction)):
        raise ValueError("instance masks must contain nonnegative integer labels")

    # Compact sparse label IDs, reserving index zero even when no pixel is background.
    ref_ids = np.union1d(np.unique(reference), [0])
    pred_ids = np.union1d(np.unique(prediction), [0])
    ref = np.searchsorted(ref_ids, reference.ravel())
    pred = np.searchsorted(pred_ids, prediction.ravel())
    denominator = len(ref_ids) + len(pred_ids) - 2
    if denominator == 0:
        return 1.0

    overlaps = (ref != 0) & (pred != 0)
    shape = (len(ref_ids), len(pred_ids))
    table = (
        sparse.coo_matrix(
            (
                np.ones(int(overlaps.sum()), dtype=np.int64),
                (ref[overlaps], pred[overlaps]),
            ),
            shape=shape,
        )
        .tocsr()
        .tocoo()
    )
    union = (
        np.bincount(ref, minlength=shape[0])[table.row]
        + np.bincount(pred, minlength=shape[1])[table.col]
        - table.data
    )
    eligible = table.data >= iou_threshold * union
    graph = sparse.csr_matrix(
        (np.ones(int(eligible.sum())), (table.row[eligible], table.col[eligible])),
        shape=shape,
    )
    matches = maximum_bipartite_matching(graph)
    return float(2 * (matches >= 0).sum() / denominator)
