"""Paired metrics respond to actual choices, not just label agreement."""

import numpy as np
import pytest

from morphcerna.evaluation import grouped_interval, segmentation_metrics
from morphcerna.experiment import Record


def test_chain_charges_for_selected_algorithm_and_selected_parameters() -> None:
    row = Record(
        dataset="test",
        image_id="one",
        group="plate",
        split="test",
        condition="real",
        features={},
        feature_seconds=0,
        qc_label=None,
        segment_seconds={},
        utilities={
            "otsu_components": [0.5] * 6,
            "otsu_watershed": [0.2, 0.9] + [0.4] * 4,
        },
    )
    result = segmentation_metrics([row], np.array([[0.6, 0.4]]), np.eye(6)[[4, 0]])
    assert result["chain_mean_f1"] == pytest.approx(0.5)
    assert result["chain_regret"] == pytest.approx(0.4)
    assert result["algorithm_top1"] == 0
    assert result["algorithm_top2"] == 1
    assert result["parameter_validity"] == 1


def test_cluster_bootstrap_resamples_groups_together() -> None:
    interval = grouped_interval(np.array([0.1, 0.9, 0.5]), ["a", "a", "b"])
    assert interval is not None
    np.testing.assert_allclose(interval, [0.5, 0.5])
    assert grouped_interval(np.array([0.1, 0.9]), ["a", "a"]) is None
