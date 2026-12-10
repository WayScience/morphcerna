"""Fit or replay task-specific TabICLv2 models on the frozen numeric inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tabicl import (  # ty: ignore[import-not-found]
    FinetunedTabICLClassifier,
    TabICLClassifier,
)

TASKS = {"image_qc": 2, "algorithm_selection": 2, "parameter_configuration": 6}
SEED = 237
REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
CHECKPOINT_HASH = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _changed(base: Path, result: Path) -> int:
    original = torch.load(base, map_location="cpu", weights_only=True)["state_dict"]
    trained = torch.load(result, map_location="cpu", weights_only=True)["state_dict"]
    if original.keys() != trained.keys():
        raise ValueError("fine-tuned checkpoint architecture differs from pretrained")
    return sum(not torch.equal(original[k], v) for k, v in trained.items())


def fit_models(
    checkpoint: Path, train_path: Path, val_path: Path, output: Path
) -> None:
    """Fit each task on development rows only and record actual weight updates."""
    output.mkdir()
    with (
        np.load(train_path, allow_pickle=False) as train,
        np.load(val_path, allow_pickle=False) as val,
    ):
        for task in TASKS:
            start = perf_counter()
            model = FinetunedTabICLClassifier(
                model_path=checkpoint,
                allow_auto_download=False,
                device="cpu",
                amp=False,
                epochs=2,
                time_limit=120,
                n_estimators_finetune=1,
                n_estimators_validation=1,
                n_estimators_inference=1,
                early_stopping=False,
                save_interval=1,
                random_state=SEED,
                eval_metric="log_loss",
                verbose=True,
                extra_classifier_kwargs={
                    "n_jobs": torch.get_num_threads(),
                    "use_amp": False,
                    "use_fa3": False,
                },
            )
            folder = output / task
            model.fit(
                train[task],
                train[f"{task}_y"],
                X_val=val[task],
                y_val=val[f"{task}_y"],
                output_dir=folder,
            )
            hashes = {
                p.name: {
                    "sha256": digest(p),
                    "changed_tensors": _changed(checkpoint, p),
                }
                for p in sorted(folder.glob("*.ckpt"))
            }
            if not hashes:
                raise ValueError(f"no checkpoints saved for {task}")
            (folder / "receipt.json").write_text(
                json.dumps(
                    {
                        "checkpoint_revision": REVISION,
                        "checkpoint_sha256": CHECKPOINT_HASH,
                        "seed": SEED,
                        "epochs_budget": 2,
                        "device": "cpu",
                        "seconds": perf_counter() - start,
                        "files": hashes,
                        "train_rows": len(train[task]),
                        "validation_rows": len(val[task]),
                    },
                    indent=2,
                )
            )


def predict(
    checkpoint: Path, train_path: Path, query_path: Path, fitted: Path, output: Path
) -> None:
    """Load each arm from bytes; emit probabilities and load/batch/warm timings."""
    output.mkdir()
    with (
        np.load(train_path, allow_pickle=False) as train,
        np.load(query_path, allow_pickle=False) as query,
    ):
        requested = set(query.files) & TASKS.keys()
        if not requested or any(not len(query[key]) for key in requested):
            raise ValueError("TabICL needs at least one nonempty task input")
        for arm in ("pretrained", "finetuned"):
            results, timing = {}, {}
            for task, classes in TASKS.items():
                if task not in requested:
                    continue
                path = (
                    checkpoint if arm == "pretrained" else fitted / task / "best.ckpt"
                )
                if arm == "finetuned":
                    receipt = json.loads((path.parent / "receipt.json").read_text())
                    if digest(path) != receipt["files"][path.name]["sha256"]:
                        raise ValueError(
                            f"TabICL fitted checkpoint digest differs: {task}"
                        )
                start = perf_counter()
                model = TabICLClassifier(
                    model_path=path,
                    allow_auto_download=False,
                    device="cpu",
                    n_estimators=1,
                    random_state=SEED,
                    n_jobs=torch.get_num_threads(),
                    use_amp=False,
                    use_fa3=False,
                )
                model.fit(train[task], train[f"{task}_y"])
                load_seconds = perf_counter() - start
                start = perf_counter()
                raw = model.predict_proba(query[task])
                seconds = perf_counter() - start
                values = np.zeros((len(raw), classes))
                values[:, np.asarray(model.classes_, dtype=int)] = raw
                results[task] = values
                model.predict_proba(query[task][:1])
                samples = []
                for row in query[task][:7]:
                    start = perf_counter()
                    model.predict_proba(row[None])
                    samples.append(perf_counter() - start)
                timing[task] = {
                    "load_seconds": load_seconds,
                    "batch_seconds": seconds,
                    "batch_rows": len(raw),
                    "warm_samples_seconds": samples,
                }
            np.savez_compressed(output / f"{arm}.npz", allow_pickle=False, **results)
            (output / f"{arm}.json").write_text(
                json.dumps(timing, indent=2, allow_nan=False)
            )


def main() -> None:
    """Select a stage and verify the pinned upstream checkpoint."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "predict"))
    p.add_argument("checkpoint", type=Path)
    p.add_argument("train", type=Path)
    p.add_argument("query", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fitted", type=Path)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if digest(args.checkpoint) != CHECKPOINT_HASH:
        raise ValueError("TabICL upstream checkpoint digest differs")
    if args.stage == "fit":
        fit_models(args.checkpoint, args.train, args.query, args.output)
    else:
        if args.fitted is None:
            p.error("predict needs --fitted")
        predict(args.checkpoint, args.train, args.query, args.fitted, args.output)


if __name__ == "__main__":
    main()
