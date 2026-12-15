"""Prompt text shared by Nimble training and scoring (standard library only).

The two-choice question and the measurement sentence must stay identical in
fine-tuning and in scoring, so both read them from here.
"""

import math
from collections.abc import Sequence

# How each measurement is named in the prompt, keyed by the project's feature name.
# The keys follow morphcerna.features.FEATURE_MAP in order, because the model inputs
# are matrix columns in that order; a test checks this. This module cannot import
# morphcerna: the serving environment has only the experiments folder.
MEASUREMENT_NAMES: dict[str, str] = {
    "focus_score": "focus score",
    "local_focus_20": "blur local scale",
    "correlation_20": "correlation",
    "percent_minimal": "minimal percentage",
    "percent_maximal": "maximal percentage",
    "power_log_log_slope": "power log-log slope",
    "intensity_median": "median intensity",
    "intensity_mad": "median absolute deviation",
    "intensity_p05": "5th percentile",
    "intensity_p95": "95th percentile",
    "near_zero_fraction": "near-zero fraction",
}
STATE_NAMES: tuple[str, ...] = tuple(MEASUREMENT_NAMES.values())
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


# Same order as morphcerna.experiment.QC_CLASSES: in focus, then out of focus.
FOCUS_CHOICES: tuple[str, ...] = ("in-focus", "out-of-focus")
FOCUS_QUESTIONS: dict[str, dict] = {
    "decision": {
        "type": "choice",
        "instructions": "Is this DNA field in focus or out of focus?",
        "criteria": {
            "in-focus": (
                "Sharp image: nuclear edges are crisp and fine detail is visible"
            ),
            "out-of-focus": (
                "Blurred image: nuclear edges are soft and fine detail is lost"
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


def focus_request(values: Sequence[float]) -> dict:
    """Build the focus request for one field, with no labels or identifiers."""
    return {"state": state_text(values), "questions": FOCUS_QUESTIONS}
