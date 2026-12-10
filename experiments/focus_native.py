"""Fine-tune native Kev query/key weights on focus data from three modalities."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file  # ty: ignore[import-not-found]
from torch.nn import functional as F

from experiments.focus_adaptation import MODALITIES, _source, balance, video_folds
from experiments.focus_transfer import TASK, _inputs
from experiments.pointer_residual import _write_json
from experiments.pointer_tuning import _cached, _head, _logits, _outputs
from experiments.transfer import _read_probabilities
from morphcerna.datasets import sha256
from morphcerna.evaluation import qc_metrics

STEPS = 24
LR = 2e-5
ANCHOR = 1.0
ARMS = {"native": 0.0, "native-anchored": ANCHOR}


def adapt_head(  # noqa: PLR0913
    head: torch.nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    mass: torch.Tensor,
    *,
    anchor: float,
    steps: int,
    lr: float,
) -> None:
    """Update the original head with weighted labels and optional prior retention."""
    head.train()
    with torch.no_grad():
        prior = (_logits(head, features) / head.temperature).softmax(1)
    weights = mass / mass.sum()
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        log_p = (_logits(head, features) / head.temperature).log_softmax(1)
        loss = F.nll_loss(log_p, labels, reduction="none")
        kl = F.kl_div(log_p, prior, reduction="none").sum(dim=1)
        ((loss + anchor * kl) * weights).sum().backward()
        optimizer.step()
    head.eval()


def _features(cache: Path, inputs: Path, count: int) -> torch.Tensor:
    data = _cached(cache, inputs)[TASK]
    if len(data) != count or not np.isfinite(data).all():
        raise ValueError("focus states do not align with input rows")
    return torch.from_numpy(data)


def _check_initial(
    initial: torch.nn.Module, features: torch.Tensor, expected: np.ndarray
) -> None:
    np.testing.assert_allclose(
        _outputs(initial, {TASK: features})[TASK], expected, atol=1e-6, rtol=0
    )


def _fit(args: argparse.Namespace) -> None:
    x, y, modes, groups, frozen = _source(args.panel, args.data)
    initial = _head(args)
    features = _features(
        args.panel / "pointer-cache.npz", args.panel / "inputs.npz", len(x)
    )
    pilot_labels = _read_probabilities(args.pilot_inputs)[f"{TASK}_y"]
    pilot_features = _features(args.pilot_cache, args.pilot_inputs, len(pilot_labels))
    _check_initial(initial, features, frozen["kev-pointer"])
    _check_initial(initial, pilot_features, _read_probabilities(args.pilot_prior)[TASK])
    args.output.mkdir()
    receipt = {"steps": STEPS, "lr": LR, "anchors": ARMS, "folds": {}}
    for number, (video, held) in enumerate(video_folds(groups).items()):
        train = ~held & (y >= 0)
        if set(modes[train]) != set(MODALITIES):
            raise ValueError("both modalities must appear in training")
        f = torch.cat((pilot_features, features[train]))
        labels = torch.from_numpy(np.r_[pilot_labels, y[train]]).long()
        mass = torch.from_numpy(
            np.r_[
                np.full(len(pilot_labels), 1 / len(pilot_labels)),
                balance(modes[train], groups[train]),
            ]
        ).float()
        folder = args.output / str(number)
        folder.mkdir()
        receipt["folds"][str(number)] = _fit_fold(initial, f, labels, mass, folder) | {
            "held_video": video,
            "held_frames": (np.flatnonzero(held) + 1).tolist(),
            "training_frames": (np.flatnonzero(train) + 1).tolist(),
        }
    _write_json(args.output / "fit.json", receipt)


def _fit_fold(
    initial: torch.nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    mass: torch.Tensor,
    folder: Path,
) -> dict:
    audit = {}
    original = initial.state_dict()
    for arm, anchor in ARMS.items():
        model = deepcopy(initial)
        adapt_head(model, features, labels, mass, anchor=anchor, steps=STEPS, lr=LR)
        trained = model.state_dict()
        changed = sorted(
            k for k in original if not torch.equal(trained[k], original[k])
        )
        if not changed or not all(torch.isfinite(v).all() for v in trained.values()):
            raise ValueError("expected finite and changed native weights")
        checkpoint = folder / f"{arm}.safetensors"
        save_file(trained, checkpoint)
        audit[arm] = {"sha256": sha256(checkpoint), "changed_tensors": changed}
    return audit


def _predict(args: argparse.Namespace) -> dict:
    manifest, x = _inputs(args.panel)
    groups = np.array([r["video"] for r in manifest["frames"]])
    features = _features(
        args.panel / "pointer-cache.npz", args.panel / "inputs.npz", len(x)
    )
    head = _head(args)
    receipt = json.loads((args.model / "fit.json").read_text())
    predictions = {arm: np.empty((len(x), 2), dtype=np.float32) for arm in ARMS}
    for number, (video, held) in enumerate(video_folds(groups).items()):
        record = receipt["folds"][str(number)]
        if (
            record["held_video"] != video
            or record["held_frames"] != (np.flatnonzero(held) + 1).tolist()
            or set(record["held_frames"]) & set(record["training_frames"])
        ):
            raise ValueError("invalid held-out fold")
        for arm in ARMS:
            path = args.model / str(number) / f"{arm}.safetensors"
            if sha256(path) != record[arm]["sha256"]:
                raise ValueError("native checkpoint checksum differs")
            head.load_state_dict(load_file(path))
            predictions[arm][held] = _outputs(head, {TASK: features[held]})[TASK]
    return predictions


def _evaluate(args: argparse.Namespace) -> None:
    predictions = _predict(args)
    _, y, modes, groups, frozen = _source(args.panel, args.data)
    for arm in ("mixed-kev", "mixed-linear", "mixed-catboost"):
        p = _read_probabilities(args.controls / f"{arm}.npz")[TASK]
        if p.shape != (len(y), 2):
            raise ValueError("matched controls have different frame counts")
        frozen[arm] = p
    outputs = frozen | predictions
    masks = {"overall": y >= 0} | {
        mode: (modes == mode) & (y >= 0) for mode in MODALITIES
    }
    masks.update({v: held & (y >= 0) for v, held in video_folds(groups).items()})
    args.output.mkdir()
    for arm, p in predictions.items():
        with (args.output / f"{arm}.npz").open("xb") as stream:
            np.savez_compressed(stream, image_qc=p)
    _write_json(
        args.output / "metrics.json",
        {
            "scope": "previously inspected Arcadia; leave-one-video-out diagnostic",
            "scores": {
                scope: {arm: qc_metrics(y[keep], p[keep]) for arm, p in outputs.items()}
                for scope, keep in masks.items()
            },
        },
    )


def main() -> None:
    """Train and reload the native pointer head without changing the backbone."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    fit, evaluate = (sub.add_parser(s) for s in ("fit", "evaluate"))
    for stage in (fit, evaluate):
        for name in ("panel", "data", "output", "adapter", "upstream"):
            stage.add_argument(name, type=Path)
        stage.add_argument("--threads", type=int, default=1)
    for name in ("pilot_inputs", "pilot_cache", "pilot_prior"):
        fit.add_argument(name, type=Path)
    for name in ("model", "controls"):
        evaluate.add_argument(name, type=Path)
    args = parser.parse_args()
    (_fit if args.stage == "fit" else _evaluate)(args)


if __name__ == "__main__":
    main()
