"""Tests for the Nimble prompt shared by fine-tuning and scoring."""

import math

import pytest

from experiments.nimble_prompt import (
    CHOICES,
    FOCUS_CHOICES,
    FOCUS_QUESTIONS,
    MEASUREMENT_NAMES,
    QUESTIONS,
    STATE_NAMES,
    focus_request,
    request,
    state_text,
)
from morphcerna.experiment import ALGORITHMS, QC_CLASSES
from morphcerna.features import FEATURE_MAP


def test_every_measurement_is_named_in_the_order_of_its_matrix_column() -> None:
    """Column 0 of every model input is the focus score, and so on (FEATURE_MAP)."""
    assert list(MEASUREMENT_NAMES) == list(FEATURE_MAP)
    assert STATE_NAMES[0] == "focus score"


def test_a_value_is_written_next_to_the_name_of_its_own_feature() -> None:
    row = [float(i + 1) for i in range(len(FEATURE_MAP))]
    sentence = state_text(row)
    for column, key in enumerate(FEATURE_MAP):
        assert f"{MEASUREMENT_NAMES[key]} {row[column]:.5g}" in sentence


def test_the_state_text_has_the_expected_layout() -> None:
    row = [1.5, 0.25, 123456.789, 1e-4, 2e-4, -3.1, 400.0, 70.0, 140.0, 490.0, 0.001]
    assert state_text(row).startswith(
        "DNA channel measurements for one microscopy field: focus score 1.5, "
        "blur local scale 0.25; correlation 1.2346e+05; "
    )


def test_the_focus_question_follows_the_project_focus_order() -> None:
    assert tuple(c.replace("-", "_") for c in FOCUS_CHOICES) == QC_CLASSES
    assert set(FOCUS_QUESTIONS["decision"]["criteria"]) == set(FOCUS_CHOICES)
    assert set(focus_request([0.5] * 11)) == {"state", "questions"}
    assert focus_request([0.5] * 11)["state"] == request([0.5] * 11)["state"]


def test_choices_follow_the_project_algorithm_order() -> None:
    assert tuple(c.replace("-", "_") for c in CHOICES) == ALGORITHMS
    assert set(QUESTIONS["decision"]["criteria"]) == set(CHOICES)


def test_missing_measurements_are_named_not_guessed() -> None:
    row = [1.0] * 10 + [math.nan]
    assert state_text(row).endswith("near-zero fraction missing.")


def test_wrong_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected 11"):
        state_text([1.0, 2.0])


def test_request_carries_no_labels_or_identifiers() -> None:
    assert set(request([0.5] * 11)) == {"state", "questions"}
