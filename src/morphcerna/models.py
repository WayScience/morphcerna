"""Train and reload task-specific tabular decision models."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .experiment import ALGORITHMS, GRID, QC_CLASSES, Record, training_arrays
from .features import FEATURE_MAP
from .schemas import TASKS

CLASS_COUNTS = {"image_qc": 2, "algorithm_selection": 2, "parameter_configuration": 6}
FAMILIES = ("lightgbm", "catboost", "tabpfn", "fixed")
BINARY_CLASSES = 2
SHA256_HEX_LENGTH = 64


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checked_checkpoint(checkpoint: Path | None) -> tuple[Path, str]:
    if checkpoint is None or not checkpoint.is_file():
        raise FileNotFoundError("TabPFN requires an external checkpoint")
    sidecar = checkpoint.with_name(checkpoint.name + ".sha256")
    if not sidecar.is_file():
        raise FileNotFoundError(f"TabPFN checkpoint SHA-256 sidecar missing: {sidecar}")
    tokens = sidecar.read_text().split()
    expected = tokens[0].lower() if tokens else ""
    if len(expected) != SHA256_HEX_LENGTH or any(
        c not in "0123456789abcdef" for c in expected
    ):
        raise ValueError("invalid TabPFN checkpoint SHA-256")
    if _sha256(checkpoint) != expected:
        raise ValueError("TabPFN checkpoint SHA-256 mismatch")
    return checkpoint, expected


def _validate_partitions(train: list[Record], validation: list[Record]) -> None:
    if any(record["split"] != "train" for record in train):
        raise ValueError("train partition contains a non-train record")
    if any(record["split"] != "validation" for record in validation):
        raise ValueError("validation partition contains a non-validation record")
    groups = {(record["dataset"], record["group"]) for record in train}
    if groups & {(record["dataset"], record["group"]) for record in validation}:
        raise ValueError("train/validation acquisition group overlap")
    identities = {(record["dataset"], record["image_id"]) for record in train}
    if identities & {(record["dataset"], record["image_id"]) for record in validation}:
        raise ValueError("train/validation image overlap")


def _normalize(probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 0, 1)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _aligned(raw: NDArray, classes: list[int], count: int) -> NDArray[np.float64]:
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim == 1:
        raw = np.column_stack((1 - raw, raw))
    aligned = np.zeros((len(raw), count), dtype=np.float64)
    aligned[:, classes] = raw
    return _normalize(aligned)


def _temperature(
    probabilities: NDArray[np.float64], temperature: float
) -> NDArray[np.float64]:
    # Exact zeros stay zero, including every class absent from training.
    scaled = np.where(probabilities > 0, probabilities ** (1 / temperature), 0)
    return _normalize(scaled)


def _loss(probabilities: NDArray[np.float64], target: NDArray[np.int64]) -> float:
    return float(
        -np.log(np.maximum(probabilities[np.arange(len(target)), target], 1e-12)).mean()
    )


@dataclass
class LoadedModel:
    """Native estimator plus its complete class and calibration contract."""

    family: str
    task: str
    metadata: dict[str, Any]
    estimator: Any

    def predict_proba(self, x: NDArray) -> NDArray[np.float64]:
        """Return probabilities in the full task vocabulary order."""
        x = np.asarray(x, dtype=np.float64)
        width = len(FEATURE_MAP) + int(self.task == "parameter_configuration")
        if x.ndim != BINARY_CLASSES or x.shape[1] != width:
            raise ValueError(f"expected a 2D matrix with {width} features")
        classes = self.metadata["present_classes"]
        count = CLASS_COUNTS[self.task]
        if self.family == "fixed":
            choices = self.estimator
            if self.task == "image_qc":
                prediction = (x[:, 0] < choices["threshold"]).astype(int)
            elif self.task == "algorithm_selection":
                prediction = np.full(len(x), choices["algorithm"], dtype=int)
            else:
                indices = x[:, -1].astype(int)
                if np.any(indices < 0) or np.any(indices >= len(ALGORITHMS)):
                    raise ValueError("algorithm index outside vocabulary")
                prediction = np.asarray(choices["parameters"])[indices]
            raw = np.eye(count, dtype=np.float64)[prediction]
            return raw
        if self.family == "constant":
            raw = np.ones((len(x), 1), dtype=np.float64)
        elif self.family == "lightgbm":
            raw = self.estimator.predict(x, num_threads=2)
        elif self.family == "catboost":
            raw = self.estimator.predict_proba(x, thread_count=2)
        else:
            raw = self.estimator.predict_proba(x)
        if len(classes) == 1:
            aligned = np.zeros((len(x), count), dtype=np.float64)
            aligned[:, classes[0]] = 1
        else:
            aligned = _aligned(raw, classes, count)
        return _temperature(aligned, self.metadata["temperature"])


def _fit_tree(family: str, x: NDArray, y: NDArray, rounds: int, seed: int) -> Any:  # noqa: ANN401
    count = len(np.unique(y))
    if family == "lightgbm":
        import lightgbm as lgb

        parameters: dict[str, Any] = {
            "objective": "binary" if count == BINARY_CLASSES else "multiclass",
            "verbosity": -1,
            "num_threads": 2,
            "seed": seed,
            "num_leaves": 7,
            "min_data_in_leaf": 1,
            "learning_rate": 0.1,
            "deterministic": True,
            "force_col_wise": True,
        }
        if count > BINARY_CLASSES:
            parameters["num_class"] = count
        return lgb.train(parameters, lgb.Dataset(x, label=y), num_boost_round=rounds)
    from catboost import CatBoostClassifier

    model = CatBoostClassifier(
        iterations=rounds,
        depth=3,
        learning_rate=0.1,
        loss_function="Logloss" if count == BINARY_CLASSES else "MultiClass",
        random_seed=seed,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x, y)
    return model


def _fit_fixed(train: list[Record], task: str) -> dict[str, Any]:
    if task == "image_qc":
        x, y = training_arrays(train, task, "train")
        finite = np.isfinite(x[:, 0])
        values = np.unique(x[finite, 0])
        if len(values) < BINARY_CLASSES:
            threshold = float(values[0]) if len(values) else 0.0
        else:
            candidates = (values[:-1] + values[1:]) / 2
            threshold = float(
                max(candidates, key=lambda t: np.mean((x[:, 0] < t) == y))
            )
        return {"threshold": threshold}
    means = np.asarray(
        [
            [
                np.mean([r["utilities"][a][j] for r in train if r["utilities"]])
                for j in range(len(GRID[a]))
            ]
            for a in ALGORITHMS
        ]
    )
    parameters = np.argmax(means, axis=1).tolist()
    algorithm = int(np.argmax(means.max(axis=1)))
    return {"algorithm": algorithm, "parameters": parameters}


def train_models(  # noqa: C901, PLR0912, PLR0913, PLR0915, PLR0917
    train: list[Record],
    validation: list[Record],
    output: Path,
    families: tuple[str, ...],
    checkpoint: Path | None = None,
    seed: int = 237,
) -> None:
    """Fit on train, select and calibrate on validation, then save each task.

    Tree tuning compares two iteration budgets by validation accuracy, with the
    first candidate winning ties. Temperature minimizes validation log loss over
    a fixed grid. These choices never inspect test records or reference masks.
    """
    _validate_partitions(train, validation)
    if any(family not in FAMILIES for family in families):
        raise ValueError("unsupported model family")
    checked = _checked_checkpoint(checkpoint) if "tabpfn" in families else None
    arrays = {
        task: (
            training_arrays(train, task, "train"),
            training_arrays(validation, task, "validation"),
        )
        for task in TASKS
    }
    if any(not len(pair[0][1]) for pair in arrays.values()):
        raise ValueError("each task needs training examples")
    output = Path(output)
    for family in families:
        for task in TASKS:
            (x_train, y_train), (x_val, y_val) = arrays[task]
            classes = np.unique(y_train).astype(int).tolist()
            count = CLASS_COUNTS[task]
            if any(label < 0 or label >= count for label in classes):
                raise ValueError("target outside task vocabulary")
            candidates: list[tuple[Any, dict[str, Any], NDArray[np.float64]]] = []
            if family == "fixed":
                rule = _fit_fixed(train, task)
                model = LoadedModel(
                    "fixed",
                    task,
                    {"present_classes": classes, "temperature": 1.0},
                    rule,
                )
                candidates.append((rule, {"rule": rule}, model.predict_proba(x_val)))
            elif len(classes) == 1:
                probabilities = np.zeros((len(x_val), count))
                probabilities[:, classes[0]] = 1
                candidates.append((None, {"constant_class": classes[0]}, probabilities))
            elif family == "tabpfn":
                import torch
                from tabpfn import TabPFNClassifier

                assert checked is not None
                torch.set_num_threads(2)
                estimator = TabPFNClassifier(
                    model_path=checked[0],
                    device="cpu",
                    n_estimators=1,
                    random_state=seed,
                    n_jobs=1,
                )
                estimator.fit(x_train, y_train)
                probabilities = _aligned(estimator.predict_proba(x_val), classes, count)
                candidates.append((estimator, {"n_estimators": 1}, probabilities))
            else:
                local_y = np.searchsorted(classes, y_train)
                for rounds in (20, 40):
                    estimator = _fit_tree(family, x_train, local_y, rounds, seed)
                    raw = (
                        estimator.predict(x_val, num_threads=2)
                        if family == "lightgbm"
                        else estimator.predict_proba(x_val)
                    )
                    candidates.append(
                        (
                            estimator,
                            {"iterations": rounds},
                            _aligned(raw, classes, count),
                        )
                    )
            best = max(
                candidates,
                key=lambda item: (
                    float(np.mean(np.argmax(item[2], axis=1) == y_val))
                    if len(y_val)
                    else 0
                ),
            )
            temperatures = (0.5, 0.75, 1.0, 1.5, 2.0)
            temperature = (
                min(temperatures, key=lambda t: _loss(_temperature(best[2], t), y_val))
                if len(y_val)
                else 1.0
            )
            calibrated = _temperature(best[2], temperature)
            metadata: dict[str, Any] = {
                "family": family,
                "task": task,
                "seed": seed,
                "feature_names": [*FEATURE_MAP]
                + (["algorithm_index"] if task == "parameter_configuration" else []),
                "class_count": count,
                "class_labels": (
                    list(QC_CLASSES)
                    if task == "image_qc"
                    else list(ALGORITHMS)
                    if task == "algorithm_selection"
                    else list(range(count))
                ),
                "algorithm_order": list(ALGORITHMS),
                "parameter_grid": {name: list(GRID[name]) for name in ALGORITHMS},
                "present_classes": classes,
                "missing_classes": sorted(set(range(count)) - set(classes)),
                "training_count": len(y_train),
                "validation_count": len(y_val),
                "training_class_counts": np.bincount(y_train, minlength=count).tolist(),
                "validation_class_counts": np.bincount(y_val, minlength=count).tolist(),
                "validation_loss": _loss(calibrated, y_val) if len(y_val) else None,
                "validation_accuracy": float(
                    np.mean(np.argmax(calibrated, axis=1) == y_val)
                )
                if len(y_val)
                else None,
                "temperature": temperature,
                "tuning": {
                    "criterion": "validation_accuracy",
                    "candidates": [item[1] for item in candidates],
                    "selected": best[1],
                },
            }
            if checked and family == "tabpfn":
                metadata["checkpoint_sha256"] = checked[1]
            path = output / family / task
            path.mkdir(parents=True, exist_ok=True)
            if family == "lightgbm" and best[0] is not None:
                best[0].save_model(str(path / "model.txt"))
            elif family == "catboost" and best[0] is not None:
                best[0].save_model(str(path / "model.cbm"))
            elif family == "tabpfn":
                np.savez_compressed(path / "context.npz", x=x_train, y=y_train)
            elif family == "fixed":
                (path / "rule.json").write_text(json.dumps(best[0], sort_keys=True))
            (path / "metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True)
            )


def load_model(path: Path, *, checkpoint: Path | None = None) -> LoadedModel:
    """Load a native artifact; verify TabPFN weights before restoring context."""
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text())
    family, task = metadata["family"], metadata["task"]
    if family not in FAMILIES or task not in TASKS:
        raise ValueError("unsupported saved model")
    if family == "fixed":
        estimator = json.loads((path / "rule.json").read_text())
    elif len(metadata["present_classes"]) == 1:
        return LoadedModel("constant", task, metadata, None)
    elif family == "lightgbm":
        import lightgbm as lgb

        estimator = lgb.Booster(model_file=str(path / "model.txt"))
    elif family == "catboost":
        from catboost import CatBoostClassifier

        estimator = CatBoostClassifier()
        estimator.load_model(str(path / "model.cbm"))
    else:
        import torch
        from tabpfn import TabPFNClassifier

        checked = _checked_checkpoint(checkpoint)
        if checked[1] != metadata["checkpoint_sha256"]:
            raise ValueError("TabPFN checkpoint differs from fitted context")
        with np.load(path / "context.npz", allow_pickle=False) as context:
            x, y = context["x"], context["y"]
        torch.set_num_threads(2)
        estimator = TabPFNClassifier(
            model_path=checked[0],
            device="cpu",
            n_estimators=1,
            random_state=metadata["seed"],
            n_jobs=1,
        )
        estimator.fit(x, y)
    return LoadedModel(family, task, metadata, estimator)
