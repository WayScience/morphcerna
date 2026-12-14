"""Prompt text shared by Nimble training and scoring (standard library only).

The two-choice question and the measurement sentence must stay identical in
fine-tuning and in scoring, so both read them from here.
"""

import math
from collections.abc import Sequence

STATE_NAMES: tuple[str, ...] = (
    "blur local scale",
    "correlation",
    "focus score",
    "minimal percentage",
    "maximal percentage",
    "power log-log slope",
    "median intensity",
    "median absolute deviation",
    "5th percentile",
    "95th percentile",
    "near-zero fraction",
)
# Same order as morphcerna.experiment.ALGORITHMS: components, then watershed.
CHOICES: tuple[str, ...] = ("otsu-components", "otsu-watershed")
QUESTIONS: dict[str, dict] = {
    "decision": {
        "type": "choice",
        "instructions": (
            "Which segmentation decision should run on this DNA field to maximize "
            "instance segmentation accuracy?"
        ),
        "criteria": {
            "otsu-components": (
                "Otsu threshold, then label connected components "
                "(touching nuclei stay merged)"
            ),
            "otsu-watershed": (
                "Otsu threshold, then split touching nuclei with a "
                "distance-transform watershed"
            ),
        },
    },
}


def _number(value: float) -> str:
    return f"{value:.5g}" if math.isfinite(value) else "missing"


def state_text(values: Sequence[float]) -> str:
    """Describe one field's frozen measurements in words."""
    if len(values) != len(STATE_NAMES):
        raise ValueError(f"expected {len(STATE_NAMES)} measurements")
    first = f"{STATE_NAMES[0]} {_number(values[0])}"
    rest = "; ".join(
        f"{name} {_number(value)}"
        for name, value in zip(STATE_NAMES[1:], values[1:], strict=True)
    )
    return f"DNA channel measurements for one microscopy field: {first}, {rest}."


def request(values: Sequence[float]) -> dict:
    """Build the decision request for one field, with no labels or identifiers."""
    return {"state": state_text(values), "questions": QUESTIONS}
