"""Local three-stage recommendations; evaluation never changes an experiment."""

from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .experiment import ALGORITHMS, QC_CLASSES, feature_vector
from .features import FEATURE_EXTRACTOR, extract_features, read_image
from .schemas import SCHEMA_VERSION, TASKS, validate_recommendation
from .segmentation import GRID

OBJECTIVE = "nuclei_instance_segmentation"
DEFAULT_ALGORITHM = "otsu_watershed"
DEFAULT_CONFIG = {"threshold_scale": 1.0, "min_area": 24}


def _choices(task: str, algorithm: str) -> dict[str, dict[str, Any]]:
    if task == "image_qc":
        return {name: {"quality": name} for name in QC_CLASSES}
    if task == "algorithm_selection":
        return {name: {"algorithm": name} for name in ALGORITHMS}
    return {
        str(i): {"algorithm": algorithm, "class_id": "nuclei", "parameters": p}
        for i, p in enumerate(GRID[algorithm])
    }


class Recommender:
    """Load CPU predictors once for streaming evaluation of local TIFF files."""

    def __init__(
        self,
        models: str | Path | Mapping[str, Path] | None = None,
        *,
        checkpoint: Path | None = None,
        min_confidence: float = 0.5,
    ) -> None:
        if not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be between zero and one")
        self.min_confidence = min_confidence
        self.predictors: dict[str, Any] = {}
        self.model_ids: dict[str, str] = {}
        if models is not None:
            from .models import load_model

            for task in TASKS:
                root = (
                    models[task] if isinstance(models, Mapping) else Path(models) / task
                )
                self.predictors[task] = load_model(root, checkpoint=checkpoint)
                self.model_ids[task] = f"{root.parent.name}/{task}@local"

    def _recommend(
        self,
        task: str,
        image_id: str,
        features: dict[str, float | None],
        algorithm: str | None,
    ) -> dict[str, Any]:
        """Resolve one validated recommendation and preserve confidence semantics."""
        context = self._context(task, algorithm)
        choices = _choices(task, algorithm or DEFAULT_ALGORITHM)
        probability: dict[str, float] | None = None
        confidence = None
        decision = None
        warnings: list[str] = []
        if task == "parameter_configuration" and algorithm is None:
            warnings.append("No algorithm was selected; review before configuring it.")
        elif task in self.predictors:
            values = feature_vector(features)
            if task == "parameter_configuration":
                values.append(float(ALGORITHMS.index(algorithm or DEFAULT_ALGORITHM)))
            p = self.predictors[task].predict_proba(np.asarray([values]))[0]
            probability = dict(zip(choices, map(float, p), strict=True))
            best = max(probability, key=lambda key: probability[key])
            confidence = probability[best]
            if confidence >= self.min_confidence and any(
                v is not None for v in features.values()
            ):
                decision = choices[best]
            else:
                warnings.append(
                    "Low confidence or missing measurements; review manually."
                )
        elif task == "image_qc":
            warnings.append("No trained focus model supplied; review the measurements.")
        else:
            warnings.append("Unscored demonstration default, not a fitted prediction.")
            decision = {"algorithm": algorithm}
            if task == "parameter_configuration":
                decision.update(class_id="nuclei", parameters=dict(DEFAULT_CONFIG))

        rank = sorted(choices, key=lambda key: -(probability or {}).get(key, 0))
        score_key = "score" if task == "image_qc" else "estimated_utility"
        candidates = (
            [
                {
                    **choices[key],
                    score_key: (probability or {}).get(key)
                    if task == "image_qc"
                    else None,
                }
                for key in rank
            ]
            if decision
            else []
        )
        inputs = {
            "schema_version": SCHEMA_VERSION,
            "feature_schema_version": SCHEMA_VERSION,
            "image_id": image_id,
            "task": task,
            "features": features,
            "context": context,
        }
        result = {
            **{
                key: inputs[key]
                for key in (
                    "schema_version",
                    "feature_schema_version",
                    "image_id",
                    "task",
                )
            },
            "model_id": self.model_ids.get(task, "unscored-demo@0.1"),
            "decision": decision,
            "probabilities": probability if decision else None,
            "confidence": confidence if decision else None,
            "candidates": candidates,
            "abstained": decision is None,
            "warnings": warnings,
            "evidence": [{"feature": k, "value": v} for k, v in features.items()],
            "provenance": {
                "dataset": "user_supplied",
                "feature_extractor": FEATURE_EXTRACTOR,
            },
        }
        validate_recommendation(result, inputs)
        return result

    @staticmethod
    def _context(task: str, algorithm: str | None) -> dict[str, Any]:
        if task == "image_qc":
            return {"acquisition_criteria_id": "BBBC006-expert-focus-plane-v1"}
        if task == "algorithm_selection":
            return {"object_type": OBJECTIVE, "candidate_algorithms": list(ALGORITHMS)}
        return {
            "object_type": OBJECTIVE,
            "class_id": "nuclei",
            "selected_algorithm": algorithm or DEFAULT_ALGORITHM,
        }

    def evaluate(self, image: str | Path) -> dict[str, Any]:
        """Measure one DNA image and return recommendations without segmentation."""
        path = Path(image)
        features = extract_features(read_image(path))
        qc = self._recommend("image_qc", path.stem, features, None)
        alg = self._recommend(
            "algorithm_selection", path.stem, features, DEFAULT_ALGORITHM
        )
        selected = alg["decision"]["algorithm"] if alg["decision"] else None
        params = self._recommend(
            "parameter_configuration", path.stem, features, selected
        )
        if "image_qc" in self.predictors:
            qc["warnings"].append(
                "Focus transfer from BBBC006 to this acquisition is unverified."
            )
        return dict(zip(TASKS, (qc, alg, params), strict=True))

    def batch(self, images: Iterable[str | Path]) -> Iterator[dict[str, Any]]:
        """Yield one recommendation bundle at a time, in input order."""
        for image in images:
            yield self.evaluate(image)


def evaluate_image(
    image: str | Path,
    objective: str = OBJECTIVE,
    models: str | Path | None = None,
    *,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Recommend QC, an algorithm, and parameters for one local TIFF plane."""
    if objective != OBJECTIVE:
        raise ValueError(f"unsupported objective: {objective}")
    return Recommender(models, checkpoint=checkpoint).evaluate(image)
