"""Contracts for version 0.1 recommendation inputs and outputs."""

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator, ValidationError

from morphcerna.schemas import (
    TASKS,
    load_schema,
    load_task_spec,
    validate_input,
    validate_recommendation,
)

FEATURES = {
    "focus_score": 0.8,
    "local_focus_20": None,
    "intensity_median": 42.0,
}


def input_for(task: str) -> dict:
    contexts = {
        "image_qc": {"acquisition_criteria_id": "focus-qc-v1"},
        "algorithm_selection": {
            "object_type": "nuclei_instance_segmentation",
            "candidate_algorithms": ["otsu_components", "otsu_watershed"],
        },
        "parameter_configuration": {
            "object_type": "nuclei_instance_segmentation",
            "selected_algorithm": "otsu_components",
            "class_id": "nuclei-A",
        },
    }
    return {
        "schema_version": "0.1",
        "feature_schema_version": "0.1",
        "image_id": "fov-1",
        "task": task,
        "features": deepcopy(FEATURES),
        "context": contexts[task],
    }


def output_for(task: str) -> dict:
    decisions = {
        "image_qc": {"quality": "in_focus"},
        "algorithm_selection": {"algorithm": "otsu_components"},
        "parameter_configuration": {
            "algorithm": "otsu_components",
            "class_id": "nuclei-A",
            "parameters": {"threshold_scale": 1.0, "min_area": 24},
        },
    }
    return {
        "schema_version": "0.1",
        "feature_schema_version": "0.1",
        "image_id": "fov-1",
        "task": task,
        "model_id": "publisher/model@revision",
        "decision": decisions[task],
        "candidates": [],
        "probabilities": None,
        "confidence": None,
        "evidence": [{"feature": "focus_score", "value": 0.8}],
        "warnings": [],
        "provenance": {"dataset": "benchmark-v1", "feature_extractor": "cp@1"},
        "abstained": False,
    }


def test_packaged_schemas_and_task_specs() -> None:
    assert TASKS == ("image_qc", "algorithm_selection", "parameter_configuration")
    for kind in ("input", "recommendation"):
        schema = load_schema(kind)
        Draft202012Validator.check_schema(schema)
        assert schema["$id"].endswith("/0.1")
    for task in TASKS:
        spec = load_task_spec(task)
        assert spec["schema_version"] == "0.1"
        assert spec["task"] == task
        for field in (
            "unit",
            "decision_context",
            "target",
            "inputs",
            "outputs",
            "label_provenance",
            "loss",
            "metrics",
            "abstention_rule",
            "downstream_action",
        ):
            assert spec[field]
        assert spec["downstream_action"] == "recommendation_only"


@pytest.mark.parametrize("task", TASKS)
def test_valid_inputs_and_outputs(task: str) -> None:
    validate_input(input_for(task))
    validate_recommendation(output_for(task))


@pytest.mark.parametrize(
    "bad_feature", ["mask_iou", "oracle_winner", "ground_truth_mask"]
)
def test_input_rejects_leakage_features(bad_feature: str) -> None:
    data = input_for("algorithm_selection")
    data["features"][bad_feature] = 0.9
    with pytest.raises(ValidationError):
        validate_input(data)


def test_input_rejects_wrong_version_and_non_numeric_features() -> None:
    data = input_for("image_qc")
    data["feature_schema_version"] = "0.2"
    with pytest.raises(ValidationError):
        validate_input(data)
    data["feature_schema_version"] = "0.1"
    data["features"]["focus_score"] = "sharp"
    with pytest.raises(ValidationError):
        validate_input(data)


@pytest.mark.parametrize("task", TASKS)
def test_abstention_requires_null_decision_and_scores(task: str) -> None:
    data = output_for(task)
    data.update(decision=None, probabilities=None, confidence=None, abstained=True)
    validate_recommendation(data)
    data["decision"] = output_for(task)["decision"]
    with pytest.raises(ValidationError):
        validate_recommendation(data)


def test_qc_uses_only_binary_focus_categories() -> None:
    data = output_for("image_qc")
    data["decision"]["quality"] = "blurry"
    with pytest.raises(ValidationError):
        validate_recommendation(data)


def test_configuration_is_typed_and_uses_same_grid_for_both_algorithms() -> None:
    for algorithm in ("otsu_components", "otsu_watershed"):
        for scale in (0.8, 1.0, 1.2):
            for area in (24, 48):
                data = output_for("parameter_configuration")
                data["decision"]["algorithm"] = algorithm
                data["decision"]["parameters"] = {
                    "threshold_scale": scale,
                    "min_area": area,
                }
                validate_recommendation(data)
    data["decision"]["parameters"]["min_area"] = 12
    with pytest.raises(ValidationError):
        validate_recommendation(data)
    data["decision"]["parameters"]["min_area"] = "24"
    with pytest.raises(ValidationError):
        validate_recommendation(data)


def test_output_rejects_unknown_fields_and_invalid_evidence() -> None:
    data = output_for("algorithm_selection")
    data["evidence"][0]["feature"] = "mask_iou"
    with pytest.raises(ValidationError):
        validate_recommendation(data)
    data["evidence"][0] = {"feature": "focus_score", "value": 0.8, "caused": "success"}
    with pytest.raises(ValidationError):
        validate_recommendation(data)
    data["evidence"][0] = {"feature": "focus_score", "value": 0.8}
    data["extra"] = True
    with pytest.raises(ValidationError):
        validate_recommendation(data)


def test_probabilities_and_candidates_are_bounded_and_typed() -> None:
    data = output_for("algorithm_selection")
    data["probabilities"] = {"otsu_components": 0.6, "otsu_watershed": 0.4}
    data["confidence"] = 0.6
    data["candidates"] = [
        {"algorithm": "otsu_components", "estimated_utility": 0.6},
        {"algorithm": "otsu_watershed", "estimated_utility": None},
    ]
    validate_recommendation(data)
    data["probabilities"]["otsu_components"] = 1.1
    with pytest.raises(ValidationError):
        validate_recommendation(data)


def test_evidence_must_match_supplied_input() -> None:
    data = output_for("image_qc")
    validate_recommendation(data, input_for("image_qc"))
    data["evidence"][0]["value"] = 0.9
    with pytest.raises(ValidationError):
        validate_recommendation(data, input_for("image_qc"))


def test_parameter_context_uses_supported_algorithm_and_caller_class_id() -> None:
    data = input_for("parameter_configuration")
    data["context"]["selected_algorithm"] = "unknown"
    with pytest.raises(ValidationError):
        validate_input(data)
    data["context"]["selected_algorithm"] = "otsu_watershed"
    validate_input(data)
    recommendation = output_for("parameter_configuration")
    recommendation["decision"]["algorithm"] = "otsu_watershed"
    with pytest.raises(ValidationError):
        validate_recommendation(recommendation, input_for("parameter_configuration"))


def test_unknown_schema_and_task_are_rejected() -> None:
    with pytest.raises(ValueError):
        load_schema("unknown")
    with pytest.raises(ValueError):
        load_task_spec("unknown")
