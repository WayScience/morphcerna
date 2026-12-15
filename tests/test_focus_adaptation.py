"""Training must not use held-out focus frames or overweight long videos."""

import numpy as np
import pytest

from experiments.focus_adaptation import balance, video_folds


def test_video_folds_hold_out_every_frame_once() -> None:
    groups = np.array(["b", "a", "b", "c", "a"])
    folds = video_folds(groups)
    assert list(folds) == ["a", "b", "c"]
    np.testing.assert_array_equal(sum(folds.values()), 1)
    for video, test in folds.items():
        np.testing.assert_array_equal(test, groups == video)
    with pytest.raises(ValueError, match="at least two"):
        video_folds(np.array(["a", "a"]))


def test_weighting_balances_modalities_and_videos() -> None:
    mode = np.array(["BF", "BF", "BF", "DIC", "DIC"])
    group = np.array(["a", "a", "b", "c", "c"])
    np.testing.assert_allclose(balance(mode, group), [0.125, 0.125, 0.25, 0.25, 0.25])
    with pytest.raises(ValueError, match="one modality"):
        balance(mode, np.array(["a", "a", "b", "a", "a"]))
