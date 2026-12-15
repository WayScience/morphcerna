"""Tests for scoring Nimble's answers to the focus question."""

import numpy as np
import pytest

from experiments.nimble_focus import answer_counts, probabilities
from experiments.nimble_prompt import FOCUS_CHOICES
from morphcerna.experiment import QC_CLASSES


def _answers(rows: list[tuple[float, float]], task: str = "image_qc") -> dict:
    return {
        "task": task,
        "requests": {
            str(i): {
                "row": i,
                "response": {
                    "answers": {
                        "decision": {
                            "probabilities": {
                                FOCUS_CHOICES[0]: sharp,
                                FOCUS_CHOICES[1]: blurred,
                            }
                        }
                    }
                },
            }
            for i, (sharp, blurred) in enumerate(rows)
        },
    }


def test_the_two_choices_become_the_projects_focus_classes_in_order() -> None:
    values = probabilities(_answers([(0.9, 0.1), (0.2, 0.2)]), 2)
    assert values.shape == (2, len(QC_CLASSES))
    assert values[0].argmax() == QC_CLASSES.index("in_focus")
    assert values.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert values[1].tolist() == [0.5, 0.5]


def test_answers_to_the_algorithm_question_are_refused() -> None:
    with pytest.raises(ValueError, match="not for the focus question"):
        probabilities(_answers([(0.5, 0.5)], task="algorithm_selection"), 1)


def test_a_missing_answer_stops_the_scoring() -> None:
    with pytest.raises(ValueError, match="expected 3 Nimble answers"):
        probabilities(_answers([(0.5, 0.5)]), 3)


def test_an_answer_with_other_choices_is_refused() -> None:
    answers = _answers([(0.5, 0.5)])
    decision = answers["requests"]["0"]["response"]["answers"]["decision"]
    decision["probabilities"] = {"sharp": 0.5, "blurred": 0.5}
    with pytest.raises(ValueError, match="unexpected focus choices"):
        probabilities(answers, 1)


def test_answers_out_of_order_are_refused() -> None:
    answers = _answers([(0.9, 0.1), (0.1, 0.9)])
    answers["requests"]["1"]["row"] = 5
    with pytest.raises(ValueError, match="out of order"):
        probabilities(answers, 2)


def test_the_class_counts_say_what_nimble_actually_answered() -> None:
    counts = answer_counts(np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]]))
    assert counts == {"in_focus": 1, "out_of_focus": 2}
