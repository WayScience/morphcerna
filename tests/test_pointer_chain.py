"""Keep configuration learning aligned to the selected algorithm."""

import numpy as np
import pytest

from experiments import pointer_chain


def test_selected_rows_follow_field_major_order() -> None:
    policy = np.array([[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]])
    np.testing.assert_array_equal(pointer_chain.selected_rows(policy), [1, 2, 4])
    with pytest.raises(ValueError, match="algorithm probabilities"):
        pointer_chain.selected_rows(np.array([[0.1, 0.2]]))


def test_routed_fit_ignores_targets_for_algorithms_not_run() -> None:
    policy = np.tile([0.8, 0.2], (3, 1))
    x = np.tile([[0.0], [1.0]], (3, 1))
    prior = np.tile([0.6, 0.4], (6, 1))
    target = np.tile([[0.0, 1.0], [1.0, 0.0]], (3, 1))
    model = pointer_chain.fit_settings(x, prior, target, policy, penalty=0.1)
    target[1::2] = [0.0, 1.0]
    assert model == pointer_chain.fit_settings(x, prior, target, policy, penalty=0.1)
    np.testing.assert_array_equal(
        pointer_chain.predict_settings(model, x, prior).argmax(axis=1),
        [1, 0, 1, 0, 1, 0],
    )
