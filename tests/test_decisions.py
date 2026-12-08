"""A three-stage recommendation never executes segmentation."""

from pathlib import Path

import numpy as np
import tifffile

from morphcerna import evaluate_image
from morphcerna.schemas import TASKS, validate_recommendation


def test_default_runs_all_three_tasks_with_valid_contracts(tmp_path: Path) -> None:
    path = tmp_path / "nuclei.tif"
    tifffile.imwrite(path, np.arange(4096, dtype=np.uint16).reshape(64, 64))
    result = evaluate_image(path)
    assert list(result) == list(TASKS)
    for recommendation in result.values():
        validate_recommendation(recommendation)
    assert result["image_qc"]["abstained"]
    assert result["algorithm_selection"]["decision"]["algorithm"] == "otsu_watershed"
    assert result["parameter_configuration"]["decision"]["parameters"]["min_area"] == 24  # noqa: PLR2004
    assert list(tmp_path.iterdir()) == [path]
