"""Tests for folding Nimble's choice probabilities into panel predictions."""

import numpy as np
import pytest

from experiments.nimble_arm import algorithm_probabilities


def _answer(row: int, weights: dict[str, float]) -> dict:
    return {
        "row": row,
        "response": {"answers": {"decision": {"probabilities": weights}}},
    }


def test_choices_sum_within_each_algorithm() -> None:
    requests = {
        "0": _answer(
            0,
            {
                "otsu-components-default": 0.1,
                "otsu-components-tight": 0.2,
                "otsu-watershed-default": 0.3,
                "otsu-watershed-tight": 0.4,
            },
        )
    }
    result = algorithm_probabilities(requests, 1)
    assert result.shape == (1, 2)
    assert np.allclose(result.sum(axis=1), 1)
    assert np.allclose(result[0], [0.3, 0.7])


def test_out_of_order_answers_are_rejected() -> None:
    requests = {"0": _answer(1, {"otsu-components-default": 1.0})}
    with pytest.raises(ValueError, match="out of order"):
        algorithm_probabilities(requests, 1)


def test_unknown_choice_is_rejected() -> None:
    requests = {"0": _answer(0, {"mystery-default": 1.0})}
    with pytest.raises(ValueError, match="unknown Nimble choice"):
        algorithm_probabilities(requests, 1)


def test_plain_algorithm_labels_need_no_variant_suffix() -> None:
    requests = {
        "0": _answer(0, {"otsu-components": 0.25, "otsu-watershed": 0.75}),
    }
    result = algorithm_probabilities(requests, 1)
    assert np.allclose(result[0], [0.25, 0.75])
