"""Fine-tune the original Kev pointer head without replacing its decision path."""

import argparse
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from experiments.kev_pointer import TASKS, UPSTREAM_CODE, _load, decision_record
from morphcerna.datasets import sha256
from morphcerna.evaluation import qc_metrics, segmentation_metrics
from morphcerna.experiment import ALGORITHMS, Record, read_records, training_arrays

if TYPE_CHECKING:
    from torch.optim import Optimizer

SEED = 237
UTILITY_TEMPERATURE = 0.03
MATRIX_DIMENSIONS = 2
TRAIN_BATCH_ROWS = 32


def targets(utility: NDArray, *, temperature: float | None = None) -> NDArray:
    """Return hard winner labels or reward near-best and tied choices equally."""
    if (
        utility.ndim != MATRIX_DIMENSIONS
        or not utility.size
        or not np.isfinite(utility).all()
    ):
        raise ValueError("expected a finite utility matrix")
    if temperature is None:
        return np.eye(utility.shape[1])[utility.argmax(axis=1)]
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    weight = np.exp((utility - utility.max(axis=1, keepdims=True)) / temperature)
    return weight / weight.sum(axis=1, keepdims=True)


def checkpoint_index(scores: list[float]) -> int:
    """Choose the best validation checkpoint; preserve the earlier one on ties."""
    if not scores or not np.isfinite(scores).all():
        raise ValueError("checkpoint scores must be finite and nonempty")
    return int(np.argmax(scores))


def utilities(rows: list[Record], task: str, split: str) -> NDArray:
    """Extract targets in the same order as the frozen task matrices."""
    _, labels = training_arrays(rows, task, split)
    if task == "image_qc":
        return np.eye(2)[labels]
    seg = [r["utilities"] for r in rows if r["utilities"]]
    if task == "algorithm_selection":
        values = [[max(row[a]) for a in ALGORITHMS] for row in seg]
    elif task == "parameter_configuration":
        values = [row[a] for row in seg for a in ALGORITHMS]
    else:
        raise ValueError(f"unknown task: {task}")
    result = np.asarray(values)
    if not np.array_equal(result.argmax(axis=1), labels):
        raise ValueError("utility rows do not match task labels")
    return result


def _rows(path: Path, split: str) -> list[Record]:
    rows = read_records(path)
    if not rows or {r["split"] for r in rows} != {split}:
        raise ValueError(f"expected only {split} records")
    return rows


def _check_development(train: list[Record], val: list[Record]) -> None:
    def groups(rows: list[Record]) -> set[tuple[str, str]]:
        return {(r["dataset"], r["group"]) for r in rows}

    if groups(train) & groups(val):
        raise ValueError("an acquisition group crosses train and validation")


def _capture(args: argparse.Namespace) -> None:
    """Cache the exact upstream states consumed by the pointer head."""
    from experiments.kev_pointer import HEAD_SHA256

    args.device = args.device or "cpu"
    torch, upstream, tok, model = _load(args)
    if args.device != "cpu":
        model.to(args.device)
        model.device = args.device
    with np.load(args.inputs, allow_pickle=False) as data, torch.inference_mode():
        result = {}
        for task in TASKS:
            if task not in data.files:
                continue
            encoded = [
                upstream.admit(model, tok, decision_record(x, task)) for x in data[task]
            ]
            if not encoded:
                raise ValueError(f"empty pointer task: {task}")
            collected = []
            for start in range(0, len(encoded), args.batch_size):
                batch = encoded[start : start + args.batch_size]
                specs = []
                for enc in batch:
                    ids, pos, [branch] = upstream.rows_of(enc)
                    specs.append((ids, pos, branch))
                hidden = model._rows_hidden(
                    [
                        (ids + branch["ids"], pos + branch["pos"])
                        for ids, pos, branch in specs
                    ]
                )
                pooled = torch.stack(
                    [
                        state[
                            [len(ids) + i for i in [branch["decide"], *branch["opts"]]]
                        ]
                        for state, (ids, _, branch) in zip(hidden, specs, strict=True)
                    ]
                )
                if start == 0:
                    expected = model.probs(batch[0])[0].cpu()
                    actual = model.head(pooled[0, 0], pooled[0, 1:]).softmax(0).cpu()
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
                collected.append(pooled.cpu().numpy())
            result[task] = np.concatenate(collected)
            print(f"Cached {len(encoded)} {task} rows", flush=True)
        if not result:
            raise ValueError("no pointer tasks found")
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **result)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "inputs_sha256": sha256(args.inputs),
                "cache_sha256": sha256(args.output),
                "head_sha256": HEAD_SHA256,
                "upstream_revision": UPSTREAM_CODE,
                "temperature": model.head.temperature,
                "device": args.device,
            },
            indent=2,
        )
        + "\n"
    )


def _cached(path: Path, inputs: Path) -> dict:
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["inputs_sha256"] != sha256(inputs) or receipt["cache_sha256"] != sha256(
        path
    ):
        raise ValueError("pointer features do not match frozen inputs")
    with np.load(path, allow_pickle=False) as features:
        return {name: features[name] for name in features.files}


def _head(args: argparse.Namespace) -> Any:  # noqa: ANN401
    import importlib
    import sys

    import torch

    from experiments.kev_pointer import HEAD_SHA256, _verify_upstream

    _verify_upstream(args.upstream)
    path = args.adapter / "head.pt"
    if sha256(path) != HEAD_SHA256:
        raise ValueError("pointer head hash differs from upstream")
    sys.path.insert(0, str(args.upstream.resolve()))
    checkpoint = importlib.import_module("kev.checkpoint").Checkpoint(str(args.adapter))
    state = checkpoint.meta.head
    head = importlib.import_module("kev.model").PointerHead(
        state["q.weight"].shape[1], checkpoint.meta.head_dim
    )
    head.load_state_dict(state)
    head.temperature = checkpoint.meta.temperature
    torch.set_num_threads(args.threads)
    return head.eval()


def _logits(head: Any, features: Any) -> Any:  # noqa: ANN401
    return (head.k(features[:, 1:]) * head.q(features[:, :1])).sum(-1) * head.scale


def _scores(rows: list[Record], split: str, outputs: dict) -> dict:
    _, y = training_arrays(rows, "image_qc", split)
    qc = qc_metrics(y, outputs["image_qc"])
    seg = segmentation_metrics(
        [row for row in rows if row["utilities"]],
        outputs["algorithm_selection"],
        outputs["parameter_configuration"],
    )
    components = [
        qc["macro_f1"],
        seg["mean_oracle_f1"] - seg["algorithm_regret"],
        seg["parameter_mean_f1"],
    ]
    return {"overall": float(np.mean(components)), "focus": qc, "segmentation": seg}


def _outputs(head: Any, features: dict) -> dict:  # noqa: ANN401
    import torch

    with torch.no_grad():
        return {
            task: (_logits(head, x) / head.temperature).softmax(1).numpy()
            for task, x in features.items()
        }


def _train_epoch(
    head: Any,  # noqa: ANN401
    optimizer: "Optimizer",
    features: dict,
    labels: dict,
    rng: np.random.Generator,
) -> None:
    import torch

    steps = min(
        *map(len, labels.values()),
        (max(map(len, labels.values())) + TRAIN_BATCH_ROWS - 1) // TRAIN_BATCH_ROWS,
    )
    batches = [
        np.array_split(rng.permutation(len(labels[task])), steps) for task in TASKS
    ]
    for samples in zip(*batches, strict=True):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for task, indices in zip(TASKS, samples, strict=True):
            logits = _logits(head, features[task][indices]).log_softmax(-1)
            losses.append(-(labels[task][indices] * logits).sum(-1).mean())
        torch.stack(losses).mean().backward()
        optimizer.step()


def _fit(args: argparse.Namespace) -> None:
    import copy

    import torch
    from safetensors.torch import save_file  # ty: ignore[import-not-found]

    train, val = _rows(args.train, "train"), _rows(args.validation, "validation")
    _check_development(train, val)
    run = args.run
    initial = _head(args)
    work = {}
    for rows, split in ((train, "train"), (val, "validation")):
        input_path = run / f"kev-input-{split}.npz"
        cached = _cached(args.cache / f"{split}.npz", input_path)
        with np.load(input_path, allow_pickle=False) as data:
            for task in TASKS:
                x, y = training_arrays(rows, task, split)
                np.testing.assert_array_equal(data[task], x)
                np.testing.assert_array_equal(data[f"{task}_y"], y)
        work[split] = {task: torch.from_numpy(cached[task]) for task in TASKS}
    val_features = work["validation"]
    baseline_outputs = _outputs(initial, val_features)
    baseline = _scores(val, "validation", baseline_outputs)
    args.output.mkdir()
    logs = {"original": [baseline]}
    for objective in ("hard", "utility"):
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        head = copy.deepcopy(initial)
        labels = {
            task: torch.from_numpy(
                targets(
                    utilities(train, task, "train"),
                    temperature=(
                        UTILITY_TEMPERATURE
                        if objective == "utility" and task != "image_qc"
                        else None
                    ),
                )
            ).float()
            for task in TASKS
        }
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
        logs[objective] = []
        for epoch in range(1, args.epochs + 1):
            _train_epoch(head, optimizer, work["train"], labels, rng)
            outputs = _outputs(head, val_features)
            score = _scores(val, "validation", outputs)
            logs[objective].append(score)
            state = head.state_dict()
            if all(torch.equal(v, initial.state_dict()[k]) for k, v in state.items()):
                raise ValueError("no original pointer-head tensors updated")
            weights = args.output / f"{objective}-epoch{epoch}.safetensors"
            save_file(state, weights)
            with weights.with_suffix(".npz").open("xb") as stream:
                np.savez_compressed(stream, **outputs)
            print(
                f"{objective} epoch {epoch} validation overall {score['overall']:.6f}",
                flush=True,
            )
    selected = {}
    for objective in ("hard", "utility"):
        epoch = checkpoint_index(
            [baseline["overall"], *(m["overall"] for m in logs[objective])]
        )
        name = f"{objective}-epoch{epoch}.safetensors"
        selected[objective] = {
            "epoch": epoch,
            "file": name if epoch else None,
            "sha256": sha256(args.output / name) if epoch else None,
        }
    (args.output / "fit.json").write_text(
        json.dumps(
            {
                "upstream": UPSTREAM_CODE,
                "seed": SEED,
                "temperature": initial.temperature,
                "lr": args.lr,
                "utility_temperature": UTILITY_TEMPERATURE,
                "selected": selected,
                "training_rows": {task: len(work["train"][task]) for task in TASKS},
                "train_sha256": sha256(args.train),
                "validation_sha256": sha256(args.validation),
                "validation": logs,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _predict(args: argparse.Namespace) -> None:
    import torch
    from safetensors.torch import load_file  # ty: ignore[import-not-found]

    head = _head(args)
    if args.objective != "original":
        fit = json.loads((args.artifact / "fit.json").read_text())
        selection = fit["selected"][args.objective]
        if selection["file"]:
            path = args.artifact / selection["file"]
            if sha256(path) != selection["sha256"]:
                raise ValueError("adapted pointer checkpoint digest differs")
            head.load_state_dict(load_file(path))
        head.temperature = fit["temperature"]
    features = {
        k: torch.from_numpy(x) for k, x in _cached(args.cache, args.inputs).items()
    }
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **_outputs(head, features))


def main() -> None:
    """Run one stage with the same pinned upstream head and prompts."""
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--base", type=Path, required=True)
    capture.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    capture.add_argument("--batch-size", type=int, default=8)
    fit = commands.add_parser("fit")
    for name in ("run", "train", "validation", "cache"):
        fit.add_argument(f"--{name}", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=4)
    fit.add_argument("--lr", type=float, default=2e-5)
    predict = commands.add_parser("predict")
    predict.add_argument("--artifact", type=Path, required=True)
    predict.add_argument(
        "--objective", choices=("original", "hard", "utility"), required=True
    )
    predict.add_argument("--cache", type=Path, required=True)
    for command in (capture, predict):
        command.add_argument("--inputs", type=Path, required=True)
    for command in (capture, fit, predict):
        command.add_argument("--adapter", type=Path, required=True)
        command.add_argument("--upstream", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or (args.stage == "capture" and args.batch_size < 1):
        parser.error("threads and batch size must be positive")
    if args.stage == "fit" and (
        args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0
    ):
        parser.error("epochs and learning rate must be finite and positive")
    if args.stage == "capture":
        _capture(args)
    elif args.stage == "fit":
        _fit(args)
    else:
        _predict(args)


if __name__ == "__main__":
    main()
