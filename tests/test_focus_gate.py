"""Tests for the AutoSegment focus gate."""

import numpy as np
import pytest

from experiments.focus_gate import IN_FOCUS, OUT_OF_FOCUS, decide, fit_gate, one_hot


def test_the_gate_finds_the_threshold_and_direction_that_separate_the_classes() -> None:
    scores = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    sharp_is_high = np.array([OUT_OF_FOCUS] * 3 + [IN_FOCUS] * 3)
    gate = fit_gate(scores, sharp_is_high)
    assert 3.0 < gate["threshold"] < 10.0  # noqa: PLR2004
    assert gate["lower_is_blurred"] is True
    assert gate["train_macro_f1"] == pytest.approx(1.0)
    flipped = fit_gate(scores, 1 - sharp_is_high)
    assert flipped["lower_is_blurred"] is False


def test_a_missing_focus_score_counts_as_out_of_focus() -> None:
    labels = decide(np.array([5.0, np.nan, 20.0]), 10.0, lower_is_blurred=True)
    assert labels.tolist() == [OUT_OF_FOCUS, OUT_OF_FOCUS, IN_FOCUS]


def test_the_decisions_become_hard_probabilities() -> None:
    p = one_hot(np.array([IN_FOCUS, OUT_OF_FOCUS, OUT_OF_FOCUS]))
    assert p.sum(axis=1).tolist() == [1.0, 1.0, 1.0]
    assert p.argmax(axis=1).tolist() == [IN_FOCUS, OUT_OF_FOCUS, OUT_OF_FOCUS]


def test_a_gate_cannot_be_fitted_without_two_distinct_scores() -> None:
    with pytest.raises(ValueError, match="two distinct"):
        fit_gate(np.array([1.0, 1.0, np.nan]), np.array([0, 1, 1]))
