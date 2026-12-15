"""Behavior of a small correction fitted around frozen pointer scores."""

import numpy as np
import pytest

from experiments import pointer_residual


def test_fitted_correction_can_override_a_wrong_pointer_prior() -> None:
    x = np.array([[-3.0], [-2.0], [2.0], [3.0]])
    prior = np.tile([0.65, 0.35], (4, 1))
    targets = np.eye(2)[[0, 0, 1, 1]]
    artifact = pointer_residual.fit_correction(x, prior, targets, penalty=0.1)
    prediction = pointer_residual.predict_correction(artifact, x, prior)
    np.testing.assert_array_equal(prediction.argmax(axis=1), [0, 0, 1, 1])
    np.testing.assert_allclose(prediction.sum(axis=1), 1)


def test_tabular_control_ignores_pointer_scores_with_missing_features() -> None:
    x = np.array([[np.nan, 0.0], [np.nan, 1.0], [np.nan, 2.0]])
    prior = np.tile([0.65, 0.35], (3, 1))
    targets = np.array([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]])
    artifact = pointer_residual.fit_correction(
        x, prior, targets, penalty=0.1, use_prior=False
    )
    scores = pointer_residual.predict_correction(artifact, x, prior)
    np.testing.assert_array_equal(
        scores, pointer_residual.predict_correction(artifact, x, prior[:, ::-1])
    )
    assert scores[0, 1] < scores[1, 1] < scores[2, 1]


def test_invalid_prior_is_rejected() -> None:
    x = np.ones((2, 1))
    with pytest.raises(ValueError, match="probabilities"):
        pointer_residual.fit_correction(x, np.ones((2, 2)), np.eye(2), penalty=0.1)


def test_weighted_fit_equals_replicating_rows() -> None:
    x = np.array([[-2.0], [0.0], [4.0]])
    prior = np.tile([0.6, 0.4], (3, 1))
    labels = np.eye(2)[[0, 1, 0]]
    counts = np.array([1, 3, 2])
    idx = np.repeat(np.arange(len(x)), counts)
    weighted = pointer_residual.fit_correction(
        x, prior, labels, penalty=0.1, row_weights=counts
    )
    repeated = pointer_residual.fit_correction(
        x[idx], prior[idx], labels[idx], penalty=0.1
    )
    np.testing.assert_allclose(
        pointer_residual.predict_correction(weighted, x, prior),
        pointer_residual.predict_correction(repeated, x, prior),
        rtol=0,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="row weights"):
        pointer_residual.fit_correction(
            x, prior, labels, penalty=0.1, row_weights=np.zeros(len(x))
        )


def test_selection_ignores_negligible_validation_gain() -> None:
    assert pointer_residual.choose(0.75, {0.1: 0.754, 1.0: 0.749}) is None
    assert pointer_residual.choose(0.75, {0.1: 0.759, 1.0: 0.759}) == 1.0


def test_frozen_inference_does_not_make_missing_focus_scores() -> None:
    algorithm = "algorithm_selection"
    settings = "parameter_configuration"
    x = {algorithm: np.zeros((1, 1)), settings: np.zeros((2, 1))}
    p = {algorithm: np.array([[1.0, 0.0]]), settings: np.eye(6)[[0, 0]]}
    model = pointer_residual.fit_correction(
        x[settings], p[settings], np.eye(6)[[1, 1]], penalty=0.1, use_prior=False
    )
    result = pointer_residual.apply_frozen(
        {"image_qc": None, algorithm: None, settings: model}, x, p
    )
    assert result.keys() == p.keys()
    np.testing.assert_array_equal(result[algorithm], p[algorithm])
    np.testing.assert_array_equal(result[settings].argmax(axis=1), [1, 1])
    with pytest.raises(ValueError, match="task set"):
        pointer_residual.apply_frozen({algorithm: None}, x, p)
