"""Selection rule and learning-rate schedule for the Nimble fine-tune."""

from collections.abc import Sequence


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warmup to the base rate, then linear decay to zero."""
    if not 0 < warmup < total:
        raise ValueError("warmup must be positive and shorter than the run")
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / (total - warmup))


def choose_best(history: Sequence[dict]) -> dict:
    """Pick the trained epoch with the lowest validation NLL.

    Ties go to the lower Brier score, then fewer epochs, then the lower rate.
    Epoch 0 is the untrained starting model and is never selected.
    """
    trained = [row for row in history if row["epoch"] > 0]
    if not trained:
        raise ValueError("no trained epochs to choose from")
    return min(
        trained,
        key=lambda r: (r["val_nll"], r["val_brier"], r["epoch"], r["lr"]),
    )
