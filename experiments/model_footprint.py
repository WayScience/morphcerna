"""Measure what each model needs at prediction time: storage and peak memory.

Storage is the size of the files a model loads to make predictions (weights,
fitted files, and the context rows an in-context model reads). It leaves out
training data and Python packages, except for the AutoSegment package itself,
which is the shipped model.

Peak memory is the highest resident memory of a fresh process that loads the
model and predicts the pilot test rows for one task. The worker runs once per
model and task, so each reading is independent of the others.
"""

import argparse
import json
import pickle
import platform
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

TASKS = ("image_qc", "algorithm_selection", "parameter_configuration")
SEED = 237
CLASSES = {"image_qc": 2, "algorithm_selection": 2, "parameter_configuration": 6}
FULL = "all-models-20261208T223605Z-QmLKKyGV"
BENCH = f"{FULL}/benchmark"
QWEN = f"{FULL}/weights/qwen"
ADAPTER = f"{FULL}/weights/adapter"
TABICL = "tabicl-20261209T030441Z"
TABICL_CHECKPOINT = f"{TABICL}/tabicl-classifier-v2-20260212.ckpt"
TABICL_CONTEXT = f"{BENCH}/kev-input-train.npz"
FOUNDATION = "foundation-arms.c1YbU9aX/models/models/foundation"
TABPFN_CONTEXT = [f"{BENCH}/models/tabpfn/{task}/context.npz" for task in TASKS]
# Files each model loads, relative to the morphcerna home on the cluster.
MANIFEST: dict[str, list[str]] = {
    "fixed": [f"{BENCH}/models/fixed"],
    "lightgbm": [f"{BENCH}/models/lightgbm"],
    "catboost": [f"{BENCH}/models/catboost"],
    "tabpfn": [
        f"{BENCH}/models/tabpfn",
        f"{BENCH}/tabpfn-v2-classifier-v2_default.ckpt",
    ],
    "tabicl-pretrained": [TABICL_CHECKPOINT, TABICL_CONTEXT],
    "tabicl-validation-selected": [
        f"{TABICL}/fitted/image_qc/best.ckpt",
        f"{TABICL}/fitted/algorithm_selection/best.ckpt",
        TABICL_CHECKPOINT,
        TABICL_CONTEXT,
    ],
    "tabdpt": [f"{FOUNDATION}/tabdpt"],
    "realmlp": [f"{FOUNDATION}/realmlp"],
    "tabm": [f"{FOUNDATION}/tabm"],
    "mitra": ["mitra-cpu.aK7pQ2sW/mitra-checkpoint/model.safetensors", *TABPFN_CONTEXT],
    "kev3": [QWEN, ADAPTER, f"{BENCH}/kev3/three-heads.safetensors"],
    "heads-only": [
        QWEN,
        ADAPTER,
        "kev-control-20261209T030032Z/control/three-heads.safetensors",
    ],
    "kev-pointer": [QWEN, ADAPTER, "pointer-tuning-20261209T182950/head.pt"],
    "residual": [
        QWEN,
        ADAPTER,
        "pointer-tuning-20261209T182950/head.pt",
        "pointer-residual.IJbVnkz4/correction.json",
    ],
    "tabular-linear": [
        QWEN,
        ADAPTER,
        "pointer-tuning-20261209T182950/head.pt",
        "pointer-residual.IJbVnkz4/correction.json",
    ],
    "autosegment": [
        "foundation-arms.c1YbU9aX/foundation-env/lib/python3.11/site-packages/cp_anywhere"
    ],
    "nimble": ["nimble-stack.aee2bfbb/nimble/merged"],
    "nimble2choice": ["nimble-stack.aee2bfbb/nimble/merged"],
    "nimbleft": ["nimble-ft-20261214T045423Z/merged-ft"],
}


def _files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    skip = {".cache", "__pycache__"}
    return sorted(
        p
        for p in path.rglob("*")
        if p.is_file()
        and not p.name.startswith("._")
        and not skip.intersection(p.relative_to(path).parts)
    )


def sizes(args: argparse.Namespace) -> None:
    """Write the byte size of every file each model loads."""
    result = {}
    for model, entries in MANIFEST.items():
        files = {}
        for entry in entries:
            for path in _files(args.base / entry):
                files[str(path.relative_to(args.base))] = path.stat().st_size
        result[model] = {"bytes": sum(files.values()), "files": files}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print({model: value["bytes"] for model, value in result.items()})


def sizes_safe(args: argparse.Namespace) -> None:
    """Size the pickle-free files of RealMLP, TabM and TabDPT.

    TabDPT also reads the upstream weights file to predict, so its size counts
    here even though it is not ours to share.
    """
    result = {}
    for family in ("realmlp", "tabm", "tabdpt"):
        files = {
            str(path.relative_to(args.safe)): path.stat().st_size
            for path in _files(args.safe / family)
        }
        if family == "tabdpt":
            files["upstream/" + args.upstream.name] = args.upstream.stat().st_size
        result[family] = {"bytes": sum(files.values()), "files": files}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print({model: value["bytes"] for model, value in result.items()})


def weights_only(args: argparse.Namespace) -> None:
    """Size the tensors inside TabICL checkpoints, apart from any training state."""
    import torch

    found = {}
    for relative in args.checkpoints:
        state = torch.load(args.base / relative, map_location="cpu", weights_only=True)
        tensors = state["state_dict"]
        found[relative] = sum(t.numel() * t.element_size() for t in tensors.values())
    with args.out.open("x") as stream:
        json.dump(found, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(found)


def _rss_bytes() -> int:
    """Peak memory of this process plus its largest finished helper process.

    Some models (Mitra) fine-tune in a child process, so the parent alone
    would understate what they need. The two peaks overlap in time because
    the parent waits for the child, so adding them is the right bound.
    """
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    helpers = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return (own + helpers) * (1 if platform.system() == "Darwin" else 1024)


def _impute(x: np.ndarray) -> np.ndarray:
    medians = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    return np.where(np.isfinite(x), x, medians)


def _predict_safe(args: argparse.Namespace, x: np.ndarray) -> int:
    from experiments.safe_weights import load

    model = load(args.safe / args.family / args.task, args.tabdpt_weights)
    return len(model.predict_proba(_impute(x)))


def _predict_tabular(args: argparse.Namespace, x: np.ndarray) -> int:
    if args.safe is not None:
        return _predict_safe(args, x)
    source = (
        args.models / "models/foundation" / args.family / args.task / "estimator.pkl"
    )
    with source.open("rb") as stream:
        model = pickle.load(stream)
    return len(model.predict_proba(_impute(x)))


def _predict_tabicl(args: argparse.Namespace) -> int:
    import torch
    from tabicl import TabICLClassifier  # ty: ignore[import-not-found]

    path = args.checkpoint
    if args.family == "tabicl-finetuned":
        path = args.fitted / args.task / "best.ckpt"
    with np.load(args.train) as train, np.load(args.query) as query:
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
        model.fit(train[args.task], train[f"{args.task}_y"])
        return len(model.predict_proba(query[args.task]))


def _predict_mitra(args: argparse.Namespace, x: np.ndarray) -> int:
    from mitra_finetune import MitraFinetune  # ty: ignore[import-not-found]

    with np.load(args.context / args.task / "context.npz") as context:
        train_x, train_y = context["x"], context["y"]
    model = MitraFinetune(checkpoint_dir=str(args.checkpoint), time_limit=900)
    model.fit(_impute(train_x), train_y.astype(np.int64))
    return len(model.predict_proba(_impute(x)))


def peak(args: argparse.Namespace) -> None:
    """Load one model, predict one task, and print the process's peak memory."""
    started = perf_counter()
    if args.family.startswith("tabicl"):
        rows = _predict_tabicl(args)
    else:
        with np.load(args.inputs) as data:
            x = data[args.task]
        if args.family == "mitra":
            rows = _predict_mitra(args, x)
        else:
            rows = _predict_tabular(args, x)
    print(
        json.dumps(
            {
                "family": args.family,
                "task": args.task,
                "rows": rows,
                "peak_rss_bytes": _rss_bytes(),
                "seconds": round(perf_counter() - started, 1),
            }
        )
    )


def main() -> None:
    """Run one stage from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    safe = sub.add_parser("sizes-safe")
    safe.add_argument("safe", type=Path)
    safe.add_argument("upstream", type=Path)
    safe.add_argument("out", type=Path)
    size = sub.add_parser("sizes")
    size.add_argument("base", type=Path)
    size.add_argument("out", type=Path)
    weights = sub.add_parser("weights-only")
    weights.add_argument("base", type=Path)
    weights.add_argument("out", type=Path)
    weights.add_argument("checkpoints", nargs="+")
    worker = sub.add_parser("peak")
    worker.add_argument("family")
    worker.add_argument("task", choices=TASKS)
    for name in (
        "inputs",
        "models",
        "checkpoint",
        "fitted",
        "train",
        "query",
        "context",
        "safe",
        "tabdpt-weights",
    ):
        worker.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    stages = {
        "sizes": sizes,
        "sizes-safe": sizes_safe,
        "weights-only": weights_only,
        "peak": peak,
    }
    stages[args.stage](args)


if __name__ == "__main__":
    main()
