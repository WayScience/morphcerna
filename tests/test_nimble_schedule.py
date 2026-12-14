"""Tests for the Nimble fine-tune's selection rule and learning-rate schedule."""

from itertools import pairwise

import pytest

from experiments.nimble_schedule import choose_best, lr_factor


def test_schedule_warms_up_then_decays_to_zero() -> None:
    factors = [lr_factor(step, warmup=2, total=10) for step in range(10)]
    assert factors[:2] == [0.5, 1.0]
    assert factors[2] == pytest.approx(1.0)
    assert all(a >= b for a, b in pairwise(factors[2:]))
    assert factors[-1] == pytest.approx(1 / 8)
    assert lr_factor(10, warmup=2, total=10) == 0.0


def test_schedule_rejects_a_warmup_longer_than_the_run() -> None:
    with pytest.raises(ValueError, match="warmup"):
        lr_factor(0, warmup=10, total=10)


def _row(lr: float, epoch: int, nll: float, brier: float = 0.1) -> dict:
    return {"lr": lr, "epoch": epoch, "val_nll": nll, "val_brier": brier}


def test_choose_best_takes_the_lowest_validation_nll() -> None:
    history = [_row(1e-5, 0, 0.1), _row(1e-5, 1, 0.5), _row(2e-5, 2, 0.4)]
    assert choose_best(history) == _row(2e-5, 2, 0.4)


def test_choose_best_breaks_ties_by_brier_then_fewer_epochs_then_lower_rate() -> None:
    low, high = 1e-5, 2e-5
    by_brier = choose_best([_row(low, 2, 0.4, 0.2), _row(high, 1, 0.4, 0.1)])
    assert by_brier == _row(high, 1, 0.4, 0.1)
    by_epoch = choose_best([_row(low, 2, 0.4), _row(high, 1, 0.4)])
    assert by_epoch == _row(high, 1, 0.4)
    by_rate = choose_best([_row(high, 1, 0.4), _row(low, 1, 0.4)])
    assert by_rate == _row(low, 1, 0.4)


def test_the_untrained_starting_model_is_never_selected() -> None:
    with pytest.raises(ValueError, match="no trained epochs"):
        choose_best([_row(1e-5, 0, 0.0)])
