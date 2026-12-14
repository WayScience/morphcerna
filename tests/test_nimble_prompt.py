"""Tests for the Nimble prompt shared by fine-tuning and scoring."""

import math

import pytest

from experiments.nimble_prompt import (
    CHOICES,
    QUESTIONS,
    STATE_NAMES,
    request,
    state_text,
)
from morphcerna.experiment import ALGORITHMS


def _two_choice_job_formula(row: list[float]) -> str:
    """The sentence the zero-shot two-choice run (job 522) sent, written out."""
    return (
        "DNA channel measurements for one microscopy field: "
        + STATE_NAMES[0]
        + " "
        + f"{row[0]:.5g}"
        + ", "
        + "; ".join(f"{n} {v:.5g}" for n, v in zip(STATE_NAMES[1:], row[1:]))
        + "."
    )


def test_state_text_matches_what_the_zero_shot_run_sent() -> None:
    row = [1.5, 0.25, 123456.789, 1e-4, 2e-4, -3.1, 400.0, 70.0, 140.0, 490.0, 0.001]
    assert state_text(row) == _two_choice_job_formula(row)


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
