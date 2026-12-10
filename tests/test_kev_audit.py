"""The Kev audit must distinguish head fitting from changed adapter weights."""

import numpy as np
import pytest
from numpy.typing import NDArray

from experiments.kev_audit import compare_adapter

KEY = "base_model.model.layers.23.self_attn.q_proj.lora_A.weight"
SAVED = "backbone." + KEY.replace(".weight", ".default.weight")


def test_adapter_update_is_proven_by_tensor_difference() -> None:
    before: dict[str, NDArray] = {KEY: np.array([0.125, 0.5], dtype=np.float32)}
    after: dict[str, NDArray] = {SAVED: np.array([0.25, 0.5], dtype=np.float32)}
    assert compare_adapter(before, after)[SAVED]["changed_elements"] == 1


def test_unchanged_adapter_is_not_a_fine_tune() -> None:
    before = {KEY: np.array([0.125, 0.5], dtype=np.float32)}
    with pytest.raises(ValueError, match="no adapter tensor changed"):
        compare_adapter(before, {SAVED: before[KEY]})


def test_unknown_adapter_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="unexpected adapter"):
        compare_adapter({}, {SAVED: np.array([0.25])})
