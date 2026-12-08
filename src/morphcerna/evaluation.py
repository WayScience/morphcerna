"""Evaluate calibrated choices against locked annotations, not proxy labels."""

from collections import defaultdict
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import xlogy

from .experiment import ALGORITHMS, Record


def grouped_interval(
    values: NDArray, groups: list[str], *, draws: int = 1500, seed: int = 237
) -> list[float] | None:
    """Percentile interval from resampling whole acquisition groups."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for value, group in zip(values, groups, strict=True):
        grouped[group].append(float(value))
    if len(grouped) < 2:  # noqa: PLR2004
        return None
    rng = np.random.default_rng(seed)
    blocks = [np.array(grouped[key]) for key in sorted(grouped)]
    sizes = np.array([len(block) for block in blocks])
    sums = np.array([block.sum() for block in blocks])
    indices = rng.integers(len(blocks), size=(draws, len(blocks)))
    estimates = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def probabilistic_metrics(y: NDArray, p: NDArray) -> dict[str, Any]:
    """Score top-choice probabilities and report a prespecified coverage curve."""
    confidence = p.max(axis=1)
    labels = p.argmax(axis=1)
    correctness = labels == y
    expected = np.eye(p.shape[1])[y]
    squared = np.square(p - expected).sum(axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum(
        float(
            chosen.mean() * abs(confidence[chosen].mean() - correctness[chosen].mean())
        )
        for index in range(10)
        if (chosen := bins == index).any()
    )
    return {
        "accuracy": float(correctness.mean()),
        "brier_multiclass": float(squared.mean()),
        "log_loss": float(-xlogy(expected, np.clip(p, 1e-12, 1)).sum(axis=1).mean()),
        "ece_10_equal_width": ece,
        "coverage": [
            {
                "threshold": t,
                "coverage": float(keep.mean()),
                "accuracy": float(correctness[keep].mean()) if keep.any() else None,
            }
            for t in (0.5, 0.7, 0.9)
            for keep in [confidence >= t]
        ],
    }


def qc_metrics(y: NDArray, scores: NDArray) -> dict[str, Any]:
    """Report per-class focus accuracy alongside calibration metrics."""
    predictions = scores.argmax(axis=1)
    support = np.bincount(y, minlength=2)
    predicted = np.bincount(predictions, minlength=2)
    correct = np.bincount(y[y == predictions], minlength=2)
    precision = correct / np.maximum(predicted, 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(predicted + support, 1)
    return {
        **probabilistic_metrics(y, scores),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "n": int(support[i]),
            }
            for i, name in enumerate(("in_focus", "out_of_focus"))
        },
    }


def segmentation_metrics(
    records: list[Record], algorithm_p: NDArray, config_p: NDArray
) -> dict[str, Any]:
    """Measure downstream utility for conditional and chained model choices."""
    utility = np.asarray([[row["utilities"][a] for a in ALGORITHMS] for row in records])
    best_by_algorithm = utility.max(axis=2)
    algorithm_oracle = best_by_algorithm.argmax(axis=1)
    config_oracle = utility.argmax(axis=2)
    index = np.arange(len(records))
    algorithm = algorithm_p.argmax(axis=1)
    config = config_p.argmax(axis=1).reshape(len(records), len(ALGORITHMS))
    chain = utility[index, algorithm, config[index, algorithm]]
    best = best_by_algorithm.max(axis=1)
    groups = [row["group"] for row in records]
    config_scores = utility[index[:, None], np.arange(len(ALGORITHMS)), config]
    return {
        "n": len(records),
        "n_groups": len(set(groups)),
        "algorithm_top1": float((algorithm == algorithm_oracle).mean()),
        "algorithm_top2": 1.0,  # Exactly two supported candidates.
        "algorithm_regret": float((best - best_by_algorithm[index, algorithm]).mean()),
        "algorithm_calibration": probabilistic_metrics(algorithm_oracle, algorithm_p),
        "parameter_accuracy": float((config == config_oracle).mean()),
        "parameter_validity": 1.0,  # Predictions index the validated, fixed grid.
        "parameter_mean_f1": float(config_scores.mean()),
        "parameter_regret": float((best_by_algorithm - config_scores).mean()),
        "parameter_calibration": probabilistic_metrics(config_oracle.ravel(), config_p),
        "chain_mean_f1": float(chain.mean()),
        "chain_mean_f1_ci95_grouped": grouped_interval(chain, groups),
        "chain_regret": float((best - chain).mean()),
        # Preparation raises on failures instead of silently dropping rows.
        "scored_candidates_failed": 0,
        "mean_oracle_f1": float(best.mean()),
        "per_field": [
            {
                "image_id": row["image_id"],
                "group": row["group"],
                "algorithm": ALGORITHMS[algorithm[i]],
                "configuration_index": int(config[i, algorithm[i]]),
                "instance_f1": float(chain[i]),
                "oracle_f1": float(best[i]),
                "regret": float(best[i] - chain[i]),
                "algorithm_confidence": float(algorithm_p[i].max()),
                "parameter_confidence": float(
                    config_p.reshape(utility.shape)[i, algorithm[i]].max()
                ),
                "segment_seconds": row["segment_seconds"].get(
                    ALGORITHMS[algorithm[i]], [None] * 6
                )[config[i, algorithm[i]]],
            }
            for i, row in enumerate(records)
        ],
    }
