"""CPU portability checks catch reorderings and scientific drift."""

import numpy as np
import pytest

from experiments.sunk_replay import _compare_probabilities, _reorder


def test_align_requires_exact_sample_ids() -> None:
    rows = [{"image_id": "b"}, {"image_id": "a"}]
    assert _reorder(rows, ["a", "b"]) == rows[::-1]
    with pytest.raises(ValueError, match="sample identities"):
        _reorder(rows, ["a", "c"])
    with pytest.raises(ValueError, match="sample identities"):
        _reorder([*rows, rows[0]], ["a", "b"])


def test_probability_gate_checks_choice_even_within_tolerance() -> None:
    reference = np.array([[0.5, 0.5], [0.1, 0.9]])
    result = _compare_probabilities(reference, reference.copy())
    assert result == {"rows": 2, "max_abs_error": 0.0}
    changed = reference.copy()
    changed[0] += [-1e-9, 1e-9]
    with pytest.raises(ValueError, match="decision changed"):
        _compare_probabilities(reference, changed)
    with pytest.raises(ValueError, match="probability drift"):
        _compare_probabilities(reference, np.array([[0.7, 0.3], [0.1, 0.9]]))
