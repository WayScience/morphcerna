"""Exercise a complete features-to-utility record on one known input."""

import numpy as np

from morphcerna.datasets import Field
from morphcerna.experiment import field_record, training_arrays


def test_held_out_mask_scores_never_enter_training_matrix() -> None:
    image = np.arange(4096, dtype=np.uint16).reshape(64, 64)
    mask = np.zeros_like(image)
    mask[20:35, 20:35] = 4
    field = Field("example", "id", "plate", "test", "condition", image, mask)
    record = field_record(field)
    assert set(record["utilities"]) == {"otsu_components", "otsu_watershed"}
    assert "instance_f1" not in record["features"]
    assert not training_arrays([record], "algorithm_selection", "train")[0].size
    x, y = training_arrays([record], "parameter_configuration", "test")
    assert x.shape == (2, len(record["features"]) + 1)
    assert y.shape == (2,)
