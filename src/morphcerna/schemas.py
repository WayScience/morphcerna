"""Load and validate version 0.1 recommendation contracts."""

import json
from importlib.resources import files
from typing import Any

from jsonschema import Draft202012Validator, ValidationError

TASKS = ("image_qc", "algorithm_selection", "parameter_configuration")
SCHEMA_VERSION = "0.1"
_SCHEMAS = {"input": "input.v0.1.json", "recommendation": "recommendation.v0.1.json"}


def _read_spec(filename: str) -> dict[str, Any]:
    """Read a JSON artifact bundled with the package."""
    resource = files("morphcerna").joinpath("specs", filename)
    return json.loads(resource.read_text(encoding="utf-8"))


def load_schema(kind: str) -> dict[str, Any]:
    """Load the version 0.1 input or recommendation JSON Schema."""
    try:
        filename = _SCHEMAS[kind]
    except KeyError as error:
        raise ValueError(f"Unknown schema kind: {kind}") from error
    return _read_spec(filename)


def load_task_spec(task: str) -> dict[str, Any]:
    """Load the version 0.1 static specification for a decision task."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    return _read_spec(f"{task}.v0.1.json")


def validate_input(data: dict[str, Any]) -> None:
    """Raise ValidationError when an inference input breaks its contract."""
    Draft202012Validator(load_schema("input")).validate(data)


def validate_recommendation(
    data: dict[str, Any], input_data: dict[str, Any] | None = None
) -> None:
    """Validate a recommendation and optional links to its input features."""
    Draft202012Validator(load_schema("recommendation")).validate(data)
    if input_data is None:
        return
    validate_input(input_data)
    for key in ("image_id", "task", "feature_schema_version"):
        if data[key] != input_data[key]:
            raise ValidationError(f"Recommendation {key} differs from input")
    _validate_evidence(data, input_data)
    if not data["abstained"]:
        _validate_context(data, input_data)


def _validate_evidence(data: dict[str, Any], input_data: dict[str, Any]) -> None:
    """Check evidence values against the input measurement dictionary."""
    for item in data["evidence"]:
        feature = item["feature"]
        if (
            feature not in input_data["features"]
            or item["value"] != input_data["features"][feature]
        ):
            raise ValidationError(f"Evidence differs from input feature: {feature}")


def _validate_context(data: dict[str, Any], input_data: dict[str, Any]) -> None:
    """Check that the decision uses the input's candidate and class context."""
    context = input_data["context"]
    if data["task"] == "algorithm_selection":
        if data["decision"]["algorithm"] not in context["candidate_algorithms"]:
            raise ValidationError("Decision algorithm is not an input candidate")
    elif data["task"] == "parameter_configuration":
        decision = data["decision"]
        if decision["algorithm"] != context["selected_algorithm"]:
            raise ValidationError("Decision algorithm differs from selected algorithm")
        if decision["class_id"] != context["class_id"]:
            raise ValidationError("Decision class ID differs from input class ID")
