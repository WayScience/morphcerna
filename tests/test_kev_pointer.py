"""The zero-shot pointer sees measurements and allowed choices, not outcomes."""

import numpy as np

from experiments.kev_pointer import decision_record
from morphcerna.experiment import ALGORITHMS
from morphcerna.features import FEATURE_MAP
from morphcerna.segmentation import GRID


def test_parameter_record_uses_exact_grid_order() -> None:
    row = np.array([*[3.0] * len(FEATURE_MAP), 1.0])
    record = decision_record(row, "parameter_configuration")
    assert set(record) == {"state", "questions"}
    assert ALGORITHMS[1] in record["state"]
    options = record["questions"][0]["options"]
    assert options == [
        f"Threshold scale {entry['threshold_scale']}; "
        f"minimum area {entry['min_area']} pixels"
        for entry in GRID[ALGORITHMS[1]]
    ]
