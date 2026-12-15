"""Utility targets and checkpoint selection for native Kev tuning."""

import numpy as np
import pytest

from experiments.pointer_tuning import checkpoint_index, targets


def test_soft_target_treats_tied_settings_equally() -> None:
    utility = np.array([[0.90, 0.90, 0.60], [0.10, 0.15, 0.14]])
    expected = targets(utility, temperature=0.03)
    np.testing.assert_allclose(expected.sum(axis=1), 1)
    assert expected[0, 0] == expected[0, 1] > expected[0, 2]
    assert expected[1, 0] < expected[1, 2] < expected[1, 1]
    np.testing.assert_array_equal(targets(utility), [[1, 0, 0], [0, 1, 0]])


def test_checkpoint_keeps_earlier_model_on_a_validation_tie() -> None:
    assert checkpoint_index([0.7, 0.69, 0.7]) == 0
    assert checkpoint_index([0.7, 0.71, 0.71]) == 1
    with pytest.raises(ValueError, match="finite"):
        checkpoint_index([0.7, float("nan")])
