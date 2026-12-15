"""Check the nonlinear focus probe and its saved-state contract."""

import json

import numpy as np
import pytest

from experiments.focus_kernel import fit_probe, predict_probe


def test_probe_learns_nonlinear_focus_rule_from_saved_state() -> None:
    features = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    labels = np.array([0, 1, 1, 0])
    blocks = [features]
    model = fit_probe(blocks, labels, np.ones(len(labels)))
    restored = json.loads(json.dumps(model, allow_nan=False))
    query = [features * 0.9]
    scores = predict_probe(restored, query)
    np.testing.assert_array_equal(scores.argmax(axis=1), labels)
    np.testing.assert_allclose(scores.sum(axis=1), 1)
    with pytest.raises(ValueError, match="blocks"):
        predict_probe(restored, [*query, *query])


def test_probe_ignores_unavailable_measurements() -> None:
    x = np.array([[0.0, np.nan], [1.0, np.nan]])
    model = fit_probe([x], np.array([0, 1]), np.ones(2))
    expected = predict_probe(model, [x])
    np.testing.assert_array_equal(expected, predict_probe(model, [np.nan_to_num(x)]))
