"""Stage and upload the morphcerna models to Hugging Face.

    python -m experiments.hf_release stage <source dir> <upload dir> <runs dir>
    python -m experiments.hf_release stage-update <source dir> <upload dir> ...
    python -m experiments.hf_release update <upload dir> <repo id>
    python -m experiments.hf_release upload <upload dir> <repo id>

`stage` copies each trained file the way the model loads it, checks it against
the hash its own run recorded, replaces the one private path that the Nimble
adapter carries, and writes the model card and checksums. `upload` sends the
folder and then proves the upload: every file's SHA-256 on the hub must match
the local one.
"""

import argparse
import hashlib
import importlib
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType

TASKS = ("image_qc", "algorithm_selection", "parameter_configuration")
NIMBLE_BASE = "bespokelabs/Bespoke-Nimble-9B-v3"
PRIVATE_MARKERS = ("/mnt/home", "/Users/", "dave.bunten", "/private/var")
SMALL_MODELS = ("fixed", "lightgbm", "catboost")
# Two adapters, one per question; the key is the subfolder, the value the staged dir
# and, in `PREFIX`, how its own training record names its files.
ADAPTERS = {"algorithm": "nimble-ft", "focus": "nimble-ft-focus"}
PREFIX = {"algorithm": "ft", "focus": "ft-focus"}
CONFIG = "adapter_config.json"
FOUNDATION = ("realmlp", "tabm", "tabdpt")  # saved as safetensors plus JSON
MITRA_README = """# Mitra-v2 results (no weights)

Mitra-v2 was not saved as a fitted model. It fine-tunes inside each prediction
call from the pretrained `autogluon/mitra-classifier-2` checkpoint (Apache-2.0),
using the training rows in `../tabpfn-context`, so there is nothing of ours to
upload but the results.

- `pilot-mitra-metrics.json`, `aits-mitra-metrics.json`: scores on the pilot test
  fields and on Aitslab.
- `kromp-mitra.json`, `bbbc038-mitra.json`, `helacytonuc-mitra.json`,
  `lsfm-mitra.json`: scores on the other independent sets.
- `refit-check.json`: the first Mitra fit was lost, so it was fitted again. The
  refit made the same choice as the first fit on the share of fields shown here.
"""
SAFE_README = """# {name}

One folder per task. Each holds `model.safetensors` (numbers only) and
`model.json` (settings, in plain text). **There are no pickles.** Nothing in
these files can run code when you open it.

Load them with `../code/safe_weights.py`:

```python
from pathlib import Path
from safe_weights import load

model = load(Path("{family}/image_qc"))
probabilities = model.predict_proba(rows)  # rows: (n, 11) array of measurements
```

{details}

We converted these from the fitted pickles we first made. For every task we then
predicted four frozen panels from the new files alone, without importing
pytabkit, and compared with the pickle's predictions. See
`../safe-weights/verify-receipt.json` for the largest difference and the number
of changed choices, and `../safe-weights/export-receipt.json` for the hash of
each source pickle.

Apache-2.0. Use the 11 feature columns in `../tabpfn-context/*/metadata.json`.
"""
SAFE_DETAILS = {
    "realmlp": (
        "RealMLP TD runs on NumPy alone. The tensors are the network weights; "
        "`model.json` holds the layer sizes and scale factors."
    ),
    "tabm": (
        "TabM runs on NumPy alone (SciPy for the normal quantile function). "
        "The tensors are the 32-member ensemble weights and the quantile table "
        "that maps each measurement to a normal score."
    ),
    "tabdpt": (
        "TabDPT is an in-context model. `model.safetensors` holds only the "
        "training rows (`x`) and labels (`y`) we gave it. **The model weights are "
        "not here.** They are upstream's `tabdpt1_3.safetensors` from "
        "`Layer6/TabDPT` (Apache-2.0); `model.json` records the revision and the "
        "SHA-256, and the loader refuses a different file. It needs the `tabdpt` "
        "package."
    ),
}
ADAPTER_README = """# Nimble fine-tuned adapters

Two LoRA adapters (rank 16) on Bespoke-Nimble-9B-v3, each for one question
asked from the 11 measurements of a field:

- `algorithm/`: which segmentation algorithm to run.
- `focus/`: is the field in focus or out of focus.

**CC BY-NC 4.0: non-commercial use only.** Credit Bespoke Labs. We changed their
model.

They were trained on the shipped Nimble model after its own adapter was merged
into Qwen3.5-9B, so load them on that merged model, not on the plain Qwen model.
Each folder's `config.json`, `history.json` and `selection.json` record the
training. The learning rate and epoch were chosen on validation fields only. The
test fields and the independent panels were not used to fit or choose
(`selection.json` says so).

The measurements are written into the prompt by name, in the order of the model's
input columns (focus score, local focus score, correlation, ...). An earlier
version of these adapters named three of them in the wrong order. They were
trained again, and these are the corrected ones.

Each `adapter_config.json` originally named a path on a private computer as its
base model. We replaced that one field with `bespokelabs/Bespoke-Nimble-9B-v3`.
The weights are unchanged and match the hash in `train.sha256`.
"""


def _hub() -> ModuleType:
    """Import huggingface_hub when a command needs it; the tests swap it out."""
    return importlib.import_module("huggingface_hub")


def sha256(path: Path) -> str:
    """Hash a file in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _folder(files: dict[str, Path], folder: str, root: Path, *, skip: str = "") -> None:
    """Add every file under `root` to the repository folder, keeping its layout."""
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != skip:
            files[f"{folder}/{path.relative_to(root)}"] = path


def safe_layout(source: Path) -> dict[str, Path]:
    """The pickle-free RealMLP, TabM and TabDPT files, their receipts and loader."""
    files: dict[str, Path] = {}
    for family in FOUNDATION:
        _folder(files, family, source / "safe" / family)
    for name in ("export-receipt.json", "verify-receipt.json"):
        files[f"safe-weights/{name}"] = source / "safe" / name
    files["code/safe_weights.py"] = source / "code/safe_weights.py"
    return files


def check_safe_hashes(source: Path) -> dict[str, bool]:
    """Compare each safe file with the hash the export step wrote down."""
    receipts = json.loads((source / "safe/export-receipt.json").read_text())
    recorded = {}
    for entry in receipts:
        folder = source / "safe" / entry["family"] / entry["task"]
        name = f"safe/{entry['family']}/{entry['task']}"
        recorded[name] = (
            sha256(folder / "model.safetensors") == entry["safetensors_sha256"]
            and sha256(folder / "model.json") == entry["settings_sha256"]
        )
    verify_receipt = json.loads((source / "safe/verify-receipt.json").read_text())
    recorded["safe/loaded-without-pytabkit"] = not verify_receipt[
        "pickle_library_imported"
    ]
    return recorded


def layout(source: Path) -> dict[str, Path]:
    """Every file that goes to the hub, by its path in the repository."""
    files: dict[str, Path] = {}
    models = source / "models"
    for family in (*SMALL_MODELS, "tabpfn"):
        _folder(
            files, "tabpfn-context" if family == "tabpfn" else family, models / family
        )
    _folder(files, "kev-fine-tuned", source / "kev3")
    _folder(files, "kev-frozen-backbone", source / "kev-control")
    files["kev-pointer/head.pt"] = source / "head.pt"
    files["kev-residual/correction.json"] = source / "residual/correction.json"
    _folder(files, "tabicl-fine-tuned", source / "tabicl")
    files.update(safe_layout(source))
    _folder(files, "mitra-results", source / "mitra")
    files.update(adapter_layout(source))
    return files


def adapter_layout(source: Path) -> dict[str, Path]:
    """The two Nimble adapters, each with its own training record."""
    files: dict[str, Path] = {}
    for sub, root in ADAPTERS.items():
        for name in ("adapter_model.safetensors", CONFIG):
            files[f"nimble-fine-tuned-adapter/{sub}/{name}"] = (
                source / root / "best-adapter" / name
            )
        for name in ("config.json", "history.json", "selection.json", "train.sha256"):
            files[f"nimble-fine-tuned-adapter/{sub}/{name}"] = source / root / name
    return files


def check_adapter_hashes(source: Path) -> dict[str, bool]:
    """Compare each adapter with the hash its own training run recorded."""
    recorded = {}
    for sub, root in ADAPTERS.items():
        train = {
            line.split()[1]: line.split()[0]
            for line in (source / root / "train.sha256").read_text().splitlines()
        }
        adapter = f"{PREFIX[sub]}/best-adapter/adapter_model.safetensors"
        recorded[f"nimble-adapter/{sub}"] = (
            sha256(source / root / "best-adapter/adapter_model.safetensors")
            == train[adapter]
        )
    return recorded


def check_recorded_hashes(source: Path) -> dict[str, bool]:
    """Compare each trained file with the hash its own run wrote down."""
    kev = json.loads((source / "kev3/receipt.json").read_text())
    control = json.loads((source / "kev-control/receipt.json").read_text())
    recorded = {
        "kev3": sha256(source / "kev3/three-heads.safetensors")
        == kev["weights_sha256"],
        "kev-control": sha256(source / "kev-control/three-heads.safetensors")
        == control["weights_sha256"],
    }
    for task in TASKS:
        receipt = json.loads((source / f"tabicl/{task}/receipt.json").read_text())
        wanted = receipt["files"]["best.ckpt"]["sha256"]
        recorded[f"tabicl/{task}"] = (
            sha256(source / f"tabicl/{task}/best.ckpt") == wanted
        )
    recorded.update(check_adapter_hashes(source))
    return recorded


def scrub_adapter_config(text: str) -> tuple[str, str]:
    """Point the adapter at its public base model; return the new text and old path."""
    config = json.loads(text)
    original = config["base_model_name_or_path"]
    config["base_model_name_or_path"] = NIMBLE_BASE
    return json.dumps(config, indent=2) + "\n", original


def private_paths(folder: Path) -> list[str]:
    """Text files that still name a private path."""
    found = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.stat().st_size > 5_000_000:  # noqa: PLR2004
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if any(marker in text for marker in PRIVATE_MARKERS):
            found.append(str(path.relative_to(folder)))
    return found


def _write_adapters(upload: Path, files: dict[str, Path]) -> str:
    """Replace each adapter config's private base path and add the folder note."""
    original = ""
    for sub in ADAPTERS:
        folder = upload / "nimble-fine-tuned-adapter" / sub
        text, original = scrub_adapter_config(
            (folder / "adapter_config.json").read_text()
        )
        (folder / "adapter_config.json").write_text(text)
        trained = sha256(files[f"nimble-fine-tuned-adapter/{sub}/{CONFIG}"])
        (folder / "adapter_config.original.sha256").write_text(
            f"{trained}  adapter_config.json as trained "
            "(its base path was a private cluster path)\n"
        )
    (upload / "nimble-fine-tuned-adapter/README.md").write_text(ADAPTER_README)
    return original


def write_safe_readmes(upload: Path) -> None:
    """Add the folder note to each pickle-free model folder."""
    names = {"realmlp": "RealMLP TD", "tabm": "TabM", "tabdpt": "TabDPT 1.3"}
    for family in FOUNDATION:
        (upload / family / "README.md").write_text(
            SAFE_README.format(
                name=names[family], family=family, details=SAFE_DETAILS[family]
            )
        )


def stage(source: Path, upload: Path, card: str, licenses: str) -> dict:
    """Build the upload folder; refuse if any file fails its recorded hash."""
    if not card.startswith("---\nlicense:"):
        raise ValueError(
            "the card must start with its YAML front matter (licence, tags)"
        )
    recorded = {**check_recorded_hashes(source), **check_safe_hashes(source)}
    if not all(recorded.values()):
        raise ValueError(f"files differ from their recorded hashes: {recorded}")
    files = layout(source)
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    if upload.exists():
        shutil.rmtree(upload)
    for name, path in files.items():
        target = upload / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    original = _write_adapters(upload, files)
    (upload / "mitra-results/README.md").write_text(MITRA_README)
    write_safe_readmes(upload)
    (upload / "README.md").write_text(card)
    (upload / "LICENSES.md").write_text(licenses)
    leaked = private_paths(upload)
    if leaked:
        raise ValueError(f"private paths remain in {leaked}")
    sums = [
        f"{sha256(path)}  {path.relative_to(upload)}"
        for path in sorted(upload.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (upload / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return {
        "files": len(sums) + 1,
        "recorded_hashes_ok": recorded,
        "original_base": original,
    }


def stage_update(source: Path, upload: Path, card: str, licenses: str) -> dict:
    """Stage the pickle-free models, the Nimble adapters, and the two text files.

    The adapters are included when the source holds them.
    """
    if not card.startswith("---\nlicense:"):
        raise ValueError("the card must start with its YAML front matter")
    with_adapters = all((source / root).is_dir() for root in ADAPTERS.values())
    recorded = check_safe_hashes(source)
    files = safe_layout(source)
    if with_adapters:
        recorded.update(check_adapter_hashes(source))
        files.update(adapter_layout(source))
    if not all(recorded.values()):
        raise ValueError(f"files differ from their recorded hashes: {recorded}")
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    if upload.exists():
        shutil.rmtree(upload)
    for name, path in files.items():
        target = upload / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    if with_adapters:
        _write_adapters(upload, files)
    write_safe_readmes(upload)
    (upload / "README.md").write_text(card)
    (upload / "LICENSES.md").write_text(licenses)
    leaked = private_paths(upload)
    if leaked:
        raise ValueError(f"private paths remain in {leaked}")
    count = sum(1 for path in upload.rglob("*") if path.is_file())
    return {"files": count, "recorded_hashes_ok": recorded}


def _remote_matches(repo: str, name: str, wanted: str) -> bool:
    """Whether the file on the hub has this SHA-256."""
    hub = _hub()
    HfApi, hf_hub_download = hub.HfApi, hub.hf_hub_download

    info = HfApi().model_info(repo, files_metadata=True)
    entry = next(s for s in info.siblings or [] if s.rfilename == name)
    if entry.lfs is not None:  # large files: the hub stores their SHA-256
        return entry.lfs.sha256 == wanted
    return sha256(Path(hf_hub_download(repo, name, repo_type="model"))) == wanted


def update(folder: Path, repo: str) -> dict:
    """Add the staged files, remove the pickles, and prove the repository.

    Files that are not in `folder` stay as they are, except the RealMLP, TabM and
    Nimble adapter folders, which are replaced whole when `folder` has them.
    `SHA256SUMS` is rewritten and every line of it is then checked against the
    hub.
    """
    hub = _hub()
    CommitOperationAdd = hub.CommitOperationAdd
    CommitOperationDelete = hub.CommitOperationDelete
    HfApi, hf_hub_download = hub.HfApi, hub.hf_hub_download

    api = HfApi()
    before = {s.rfilename for s in api.model_info(repo).siblings or []}
    before.discard(".gitattributes")
    added = {str(p.relative_to(folder)): p for p in folder.rglob("*") if p.is_file()}
    # A folder is replaced whole only when the staged files include it.
    staged = {name.split("/")[0] for name in added}
    replaced = {"realmlp", "tabm", "nimble-fine-tuned-adapter"} & staged
    gone = sorted(
        name for name in before if name.split("/")[0] in replaced and name not in added
    )
    sums = {}
    old = Path(hf_hub_download(repo, "SHA256SUMS", repo_type="model")).read_text()
    for line in old.splitlines():
        digest, _, name = line.partition("  ")
        sums[name] = digest
    for name in gone:
        sums.pop(name, None)
    for name, path in added.items():
        sums[name] = sha256(path)
    text = "".join(f"{sums[name]}  {name}\n" for name in sorted(sums))
    operations: list = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
        for name, path in sorted(added.items())
    ]
    operations.append(
        CommitOperationAdd(path_in_repo="SHA256SUMS", path_or_fileobj=text.encode())
    )
    operations += [CommitOperationDelete(path_in_repo=name) for name in gone]
    api.create_commit(
        repo_id=repo,
        repo_type="model",
        operations=operations,
        commit_message="Replace pickles with safetensors, retrained Nimble adapters",
    )
    after = {s.rfilename for s in api.model_info(repo).siblings or []}
    after.discard(".gitattributes")
    expected = set(sums) | {"SHA256SUMS"}
    if after != expected:
        raise ValueError(
            f"file lists differ: only remote {sorted(after - expected)}, "
            f"only listed {sorted(expected - after)}"
        )
    bad = [name for name in sorted(sums) if not _remote_matches(repo, name, sums[name])]
    if bad:
        raise ValueError(f"uploaded bytes differ for {bad}")
    print(f"verified {len(sums)} files on {repo}; removed {len(gone)}")
    return {"verified": len(sums), "removed": gone}


def upload(folder: Path, repo: str) -> None:
    """Create the public repo, upload the folder, and prove every byte arrived."""
    HfApi = _hub().HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        repo_type="model",
        folder_path=str(folder),
        delete_patterns=["nimble-fine-tuned-adapter/*"],  # replaced, not added to
        commit_message="Add morphcerna decision models",
    )
    verify(folder, repo)


def verify(folder: Path, repo: str) -> None:
    """The hub must hold exactly these files, with the same SHA-256 for each."""
    HfApi = _hub().HfApi

    info = HfApi().model_info(repo, files_metadata=True)
    remote = {
        s.rfilename: s for s in info.siblings or [] if s.rfilename != ".gitattributes"
    }
    local = {str(p.relative_to(folder)): p for p in folder.rglob("*") if p.is_file()}
    if remote.keys() != local.keys():
        raise ValueError(
            f"file lists differ: only remote {sorted(remote.keys() - local.keys())}, "
            f"only local {sorted(local.keys() - remote.keys())}"
        )
    bad = []
    for name, path in local.items():
        lfs = remote[name].lfs
        if lfs is not None:  # large files: the hub stores their SHA-256
            same = lfs.sha256 == sha256(path)
        else:  # small files: download and compare
            hf_hub_download = _hub().hf_hub_download

            same = sha256(
                Path(hf_hub_download(repo, name, repo_type="model"))
            ) == sha256(path)
        if not same:
            bad.append(name)
    if bad:
        raise ValueError(f"uploaded bytes differ for {bad}")
    print(f"verified {len(local)} files on {repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    update_stage = sub.add_parser("stage-update")
    update_stage.add_argument("source", type=Path)
    update_stage.add_argument("out", type=Path)
    update_stage.add_argument("--card", type=Path, required=True)
    update_stage.add_argument("--licenses", type=Path, required=True)
    update_parser = sub.add_parser("update")
    update_parser.add_argument("folder", type=Path)
    update_parser.add_argument("repo")
    stage_parser = sub.add_parser("stage")
    stage_parser.add_argument("source", type=Path)
    stage_parser.add_argument("out", type=Path)
    stage_parser.add_argument("--card", type=Path, required=True)
    stage_parser.add_argument("--licenses", type=Path, required=True)
    upload_parser = sub.add_parser("upload")
    upload_parser.add_argument("folder", type=Path)
    upload_parser.add_argument("repo")
    args = parser.parse_args()
    if args.stage in ("stage", "stage-update"):
        make = stage if args.stage == "stage" else stage_update
        result = make(
            args.source, args.out, args.card.read_text(), args.licenses.read_text()
        )
        print(json.dumps(result, indent=2))
    elif args.stage == "update":
        update(args.folder, args.repo)
    else:
        upload(args.folder, args.repo)


if __name__ == "__main__":
    sys.exit(main())
