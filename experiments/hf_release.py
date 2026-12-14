"""Stage and upload the morphcerna models to Hugging Face.

    python -m experiments.hf_release stage <source dir> <upload dir> <runs dir>
    python -m experiments.hf_release upload <upload dir> <repo id>

`stage` copies each trained file the way the model loads it, checks it against
the hash its own run recorded, replaces the one private path that the Nimble
adapter carries, and writes the model card and checksums. `upload` sends the
folder and then proves the upload: every file's SHA-256 on the hub must match
the local one.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

TASKS = ("image_qc", "algorithm_selection", "parameter_configuration")
NIMBLE_BASE = "bespokelabs/Bespoke-Nimble-9B-v3"
PRIVATE_MARKERS = ("/mnt/home", "/Users/", "dave.bunten", "/private/var")
SMALL_MODELS = ("fixed", "lightgbm", "catboost")
PICKLED = ("realmlp", "tabm")  # fitted Python objects; loading one runs code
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
PICKLE_README = """# {name}: fitted Python objects

Each `estimator.pkl` is a Python pickle of a fitted pytabkit model. **Loading a
pickle can run code in it. Load these only if you trust this repository, and
compare the SHA-256 in `SHA256SUMS` first.** They need pytabkit 1.8.0, torch
2.8.0, scikit-learn 1.9.1 and numpy 2.4.6 to load. We checked that no file
names a private path. We could not check what the objects do on load the way we
could for the tensor-only `.pt` and `.ckpt` files.

Apache-2.0. Trained on the same rows as the other models; use the 11 feature
columns in `../tabpfn-context/*/metadata.json`.
"""
ADAPTER_README = """# Nimble fine-tuned adapter

A LoRA adapter (rank 16) that teaches Bespoke-Nimble-9B-v3 to pick the
segmentation algorithm from the 11 measurements. **CC BY-NC 4.0: non-commercial
use only.** Credit Bespoke Labs. We changed their model.

It was trained on the shipped Nimble model after its own adapter was merged into
Qwen3.5-9B, so load it on that merged model, not on the plain Qwen model.
`config.json`, `history.json` and `selection.json` record the training; the
learning rate and epoch were chosen on validation fields only. The test fields
and the independent panels were not used to fit or choose
(`selection.json` says so).

`adapter_config.json` originally named a path on a private computer as its
base model. We replaced that one field with `bespokelabs/Bespoke-Nimble-9B-v3`.
The weights are unchanged and match the hash in `train.sha256`.
"""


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
    for family in PICKLED:
        _folder(files, family, source / "foundation" / family)
    _folder(files, "mitra-results", source / "mitra")
    adapter = source / "nimble-ft"
    folder = "nimble-fine-tuned-adapter"
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        files[f"{folder}/{name}"] = adapter / "best-adapter" / name
    for name in ("config.json", "history.json", "selection.json", "train.sha256"):
        files[f"{folder}/{name}"] = adapter / name
    return files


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
    train = {
        line.split()[1]: line.split()[0]
        for line in (source / "nimble-ft/train.sha256").read_text().splitlines()
    }
    adapter = "ft/best-adapter/adapter_model.safetensors"
    recorded["nimble-adapter"] = (
        sha256(source / "nimble-ft/best-adapter/adapter_model.safetensors")
        == train[adapter]
    )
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


def stage(source: Path, upload: Path, card: str, licenses: str) -> dict:
    """Build the upload folder; refuse if any file fails its recorded hash."""
    if not card.startswith("---\nlicense:"):
        raise ValueError(
            "the card must start with its YAML front matter (licence, tags)"
        )
    recorded = check_recorded_hashes(source)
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
    config = upload / "nimble-fine-tuned-adapter/adapter_config.json"
    text, original = scrub_adapter_config(config.read_text())
    config.write_text(text)
    (upload / "nimble-fine-tuned-adapter/adapter_config.original.sha256").write_text(
        f"{sha256(files['nimble-fine-tuned-adapter/adapter_config.json'])}  "
        "adapter_config.json as trained (its base path was a private cluster path)\n"
    )
    (upload / "nimble-fine-tuned-adapter/README.md").write_text(ADAPTER_README)
    (upload / "mitra-results/README.md").write_text(MITRA_README)
    for family, name in (("realmlp", "RealMLP TD"), ("tabm", "TabM")):
        (upload / family / "README.md").write_text(PICKLE_README.format(name=name))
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


def upload(folder: Path, repo: str) -> None:
    """Create the public repo, upload the folder, and prove every byte arrived."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        repo_type="model",
        folder_path=str(folder),
        commit_message="Add morphcerna decision models",
    )
    verify(folder, repo)


def verify(folder: Path, repo: str) -> None:
    """The hub must hold exactly these files, with the same SHA-256 for each."""
    from huggingface_hub import HfApi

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
            from huggingface_hub import hf_hub_download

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
    stage_parser = sub.add_parser("stage")
    stage_parser.add_argument("source", type=Path)
    stage_parser.add_argument("out", type=Path)
    stage_parser.add_argument("--card", type=Path, required=True)
    stage_parser.add_argument("--licenses", type=Path, required=True)
    upload_parser = sub.add_parser("upload")
    upload_parser.add_argument("folder", type=Path)
    upload_parser.add_argument("repo")
    args = parser.parse_args()
    if args.stage == "stage":
        result = stage(
            args.source, args.out, args.card.read_text(), args.licenses.read_text()
        )
        print(json.dumps(result, indent=2))
    else:
        upload(args.folder, args.repo)


if __name__ == "__main__":
    sys.exit(main())
