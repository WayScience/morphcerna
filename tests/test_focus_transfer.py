"""Check frame alignment and consensus for external focus scoring."""

import numpy as np
import pytest

from experiments.focus_transfer import consensus, series_ids


def test_consensus_aligns_frames_and_excludes_tied_votes() -> None:
    votes = [{3: 1, 1: 0, 2: n} for n in (0, 1, 0, 1)]
    np.testing.assert_array_equal(consensus(votes, 3), [1, -1, 0])
    votes[0].pop(2)
    with pytest.raises(ValueError, match="frame"):
        consensus(votes, 3)


def test_series_ids_use_original_acquisitions_and_reject_repeat_frames() -> None:
    a = "sample_001.nd2 (series 1)"
    b = "sample_002.nd2 (series 1)"
    assert series_ids([f"t:1/20 - {a}", f"t:2/20 - {a}", f"t:1/20 - {b}"]) == [a, a, b]
    with pytest.raises(ValueError, match="duplicate"):
        series_ids([f"t:1/20 - {a}", f"t:1/20 - {a}"])
