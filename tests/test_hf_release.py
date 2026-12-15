"""Tests for the Hugging Face release builder."""

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from experiments import hf_release
from experiments.hf_release import (
    NIMBLE_BASE,
    TASKS,
    check_recorded_hashes,
    check_safe_hashes,
    layout,
    private_paths,
    scrub_adapter_config,
    sha256,
    stage,
    stage_update,
)

CARD = "---\nlicense: other\n---\n# card\n"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, data: bytes | str) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = data.encode() if isinstance(data, str) else data
    path.write_bytes(raw)
    return raw


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A small tree shaped like the trained files, with matching receipts."""
    root = tmp_path / "src"
    for family in ("fixed", "lightgbm", "catboost", "tabpfn"):
        for task in TASKS:
            _write(root / "models" / family / task / "metadata.json", "{}")
            _write(root / "models" / family / task / "payload.bin", f"{family}{task}")
    for name, folder in (("kev3", "kev3"), ("kev-control", "kev-control")):
        weights = _write(root / folder / "three-heads.safetensors", name)
        _write(
            root / folder / "receipt.json",
            json.dumps({"weights_sha256": _digest(weights)}),
        )
    _write(root / "head.pt", "head")
    receipts = []
    for family in ("realmlp", "tabm", "tabdpt"):
        for task in TASKS:
            weights = _write(
                root / "safe" / family / task / "model.safetensors", f"{family}{task}"
            )
            settings = _write(root / "safe" / family / task / "model.json", "{}")
            receipts.append(
                {
                    "family": family,
                    "task": task,
                    "safetensors_sha256": _digest(weights),
                    "settings_sha256": _digest(settings),
                }
            )
    _write(root / "safe/export-receipt.json", json.dumps(receipts))
    _write(
        root / "safe/verify-receipt.json",
        json.dumps({"pickle_library_imported": False, "panels": {}}),
    )
    _write(root / "code/safe_weights.py", "# loader\n")
    _write(root / "mitra/refit-check.json", "{}")
    _write(root / "residual/correction.json", "{}")
    for task in TASKS:
        ckpt = _write(root / "tabicl" / task / "best.ckpt", f"ckpt-{task}")
        receipt = {"files": {"best.ckpt": {"sha256": _digest(ckpt)}}}
        _write(root / "tabicl" / task / "receipt.json", json.dumps(receipt))
    for sub, folder, prefix in (
        ("algorithm", "nimble-ft", "ft"),
        ("focus", "nimble-ft-focus", "ft-focus"),
    ):
        adapter = _write(root / folder / "best-adapter/adapter_model.safetensors", sub)
        config = {"base_model_name_or_path": "/mnt/home/someone/merged", "r": 16}
        _write(root / folder / "best-adapter/adapter_config.json", json.dumps(config))
        for name in ("config.json", "history.json", "selection.json"):
            _write(root / folder / name, "{}")
        _write(
            root / folder / "train.sha256",
            f"{_digest(adapter)}  {prefix}/best-adapter/adapter_model.safetensors\n",
        )
    return root


def test_every_trained_family_has_a_folder_in_the_repository(source: Path) -> None:
    folders = {name.split("/")[0] for name in layout(source)}
    assert folders == {
        "fixed",
        "lightgbm",
        "catboost",
        "tabpfn-context",
        "kev-fine-tuned",
        "kev-frozen-backbone",
        "kev-pointer",
        "kev-residual",
        "tabicl-fine-tuned",
        "nimble-fine-tuned-adapter",
        "realmlp",
        "tabm",
        "tabdpt",
        "safe-weights",
        "code",
        "mitra-results",
    }


def test_files_match_the_hashes_their_own_runs_recorded(source: Path) -> None:
    assert all(check_recorded_hashes(source).values())
    _write(source / "kev3/three-heads.safetensors", "changed after training")
    assert check_recorded_hashes(source)["kev3"] is False


def test_the_adapter_config_loses_its_private_base_path() -> None:
    text, original = scrub_adapter_config(
        json.dumps({"base_model_name_or_path": "/mnt/home/someone/merged", "r": 16})
    )
    assert original == "/mnt/home/someone/merged"
    assert json.loads(text) == {"base_model_name_or_path": NIMBLE_BASE, "r": 16}


def test_staging_builds_the_folder_and_checksums_every_file(
    source: Path, tmp_path: Path
) -> None:
    out = tmp_path / "upload"
    result = stage(source, out, CARD, "# licences\n")
    assert (out / "README.md").read_text() == CARD
    assert (out / "LICENSES.md").exists()
    sums = {}
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        sums[name] = digest
    files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert set(sums) == files - {"SHA256SUMS"}
    assert all(sha256(out / name) == digest for name, digest in sums.items())
    assert result["files"] == len(files)
    for sub in ("algorithm", "focus"):
        config = json.loads(
            (out / f"nimble-fine-tuned-adapter/{sub}/adapter_config.json").read_text()
        )
        assert config["base_model_name_or_path"] == NIMBLE_BASE
    assert private_paths(out) == []


def test_staging_refuses_a_file_that_differs_from_its_recorded_hash(
    source: Path, tmp_path: Path
) -> None:
    _write(source / "tabicl/image_qc/best.ckpt", "edited")
    with pytest.raises(ValueError, match="recorded hashes"):
        stage(source, tmp_path / "upload", CARD, "licences")


def test_a_private_path_in_the_card_stops_the_release(
    source: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="private paths remain"):
        stage(
            source, tmp_path / "upload", CARD + "see /mnt/home/someone/run", "licences"
        )


def test_verify_refuses_a_file_list_that_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.txt").write_text("a")

    class Sibling:
        rfilename = "b.txt"
        lfs = None

    class Info:
        def __init__(self) -> None:
            self.siblings = [Sibling()]

    class Api:
        def model_info(self, *_: object, **__: object) -> Info:
            return Info()

    fake = types.ModuleType("huggingface_hub")
    fake.HfApi = Api  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    with pytest.raises(ValueError, match="file lists differ"):
        hf_release.verify(tmp_path, "someone/repo")


def test_the_release_has_no_pickles_and_mitra_says_it_has_no_weights(
    source: Path, tmp_path: Path
) -> None:
    out = tmp_path / "upload"
    stage(source, out, CARD, "licences")
    assert [p for p in out.rglob("*") if p.suffix in {".pkl", ".pickle"}] == []
    for family in ("realmlp", "tabm", "tabdpt"):
        note = (out / family / "README.md").read_text()
        assert "There are no pickles" in note
        assert (out / family / "image_qc/model.safetensors").exists()
        assert (out / family / "image_qc/model.json").exists()
    assert "The model weights are not here" in (out / "tabdpt/README.md").read_text()
    assert (
        "nothing of ours to\nupload but the results"
        in (out / "mitra-results/README.md").read_text()
    )


def test_a_card_without_its_front_matter_is_refused(
    source: Path, tmp_path: Path
) -> None:
    flattened = (
        "______\n\nlicense: other\n\n# card\n"  # what a markdown formatter makes of it
    )
    with pytest.raises(ValueError, match="front matter"):
        stage(source, tmp_path / "upload", flattened, "licences")


def test_the_card_in_the_repository_has_its_front_matter() -> None:
    card = (Path(__file__).parents[1] / "docs/hub/README.md").read_text()
    assert card.startswith("---\nlicense:")


def test_a_changed_focus_adapter_is_refused_like_any_other_file(
    source: Path, tmp_path: Path
) -> None:
    _write(source / "nimble-ft-focus/best-adapter/adapter_model.safetensors", "edited")
    with pytest.raises(ValueError, match="recorded hashes"):
        stage(source, tmp_path / "upload", CARD, "licences")


def test_both_adapters_are_published_in_their_own_subfolder(source: Path) -> None:
    names = layout(source)
    for sub in ("algorithm", "focus"):
        assert f"nimble-fine-tuned-adapter/{sub}/adapter_model.safetensors" in names
        assert f"nimble-fine-tuned-adapter/{sub}/train.sha256" in names


def test_a_safe_file_changed_after_export_is_refused(
    source: Path, tmp_path: Path
) -> None:
    _write(source / "safe/tabm/image_qc/model.safetensors", "edited")
    assert check_safe_hashes(source)["safe/tabm/image_qc"] is False
    with pytest.raises(ValueError, match="recorded hashes"):
        stage_update(source, tmp_path / "upload", CARD, "licences")


def test_a_model_that_needed_pytabkit_to_load_is_refused(
    source: Path, tmp_path: Path
) -> None:
    receipt = {"pickle_library_imported": True, "panels": {}}
    _write(source / "safe/verify-receipt.json", json.dumps(receipt))
    with pytest.raises(ValueError, match="recorded hashes"):
        stage_update(source, tmp_path / "upload", CARD, "licences")


def test_the_update_stage_holds_only_the_safe_files_and_two_text_files(
    source: Path, tmp_path: Path
) -> None:
    out = tmp_path / "upload"
    result = stage_update(source, out, CARD, "# licences\n")
    top = {p.relative_to(out).parts[0] for p in out.rglob("*") if p.is_file()}
    assert top == {
        "realmlp",
        "tabm",
        "tabdpt",
        "safe-weights",
        "code",
        "nimble-fine-tuned-adapter",
        "README.md",
        "LICENSES.md",
    }
    assert result["files"] == len([p for p in out.rglob("*") if p.is_file()])


class _FakeHub:
    """Just enough of the hub for `update`: a dict of files and a commit log."""

    def __init__(self, files: dict[str, bytes], directory: Path) -> None:
        self.files = files
        self.directory = directory
        self.commits: list[tuple[list[str], list[str]]] = []

    def module(self) -> types.ModuleType:
        hub = self

        class Add:
            def __init__(self, path_in_repo: str, path_or_fileobj: str | bytes) -> None:
                self.path_in_repo = path_in_repo
                self.data = (
                    path_or_fileobj
                    if isinstance(path_or_fileobj, bytes)
                    else Path(path_or_fileobj).read_bytes()
                )

        class Delete:
            def __init__(self, path_in_repo: str) -> None:
                self.path_in_repo = path_in_repo

        class Sibling:
            def __init__(self, name: str) -> None:
                self.rfilename = name
                self.lfs = None

        class Api:
            def model_info(self, *_: object, **__: object) -> types.SimpleNamespace:
                names = [".gitattributes", *hub.files]
                return types.SimpleNamespace(siblings=[Sibling(n) for n in names])

            def create_commit(self, *, operations: list, **_: object) -> None:
                adds = [o for o in operations if isinstance(o, Add)]
                removed = [o for o in operations if isinstance(o, Delete)]
                for operation in removed:
                    del hub.files[operation.path_in_repo]
                for operation in adds:
                    hub.files[operation.path_in_repo] = operation.data
                hub.commits.append(
                    ([a.path_in_repo for a in adds], [r.path_in_repo for r in removed])
                )

        def download(_repo: str, name: str, **_: object) -> str:
            path = hub.directory / "downloaded" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(hub.files[name])
            return str(path)

        fake = types.ModuleType("huggingface_hub")
        fake.HfApi = Api  # ty: ignore[unresolved-attribute]
        fake.CommitOperationAdd = Add  # ty: ignore[unresolved-attribute]
        fake.CommitOperationDelete = Delete  # ty: ignore[unresolved-attribute]
        fake.hf_hub_download = download  # ty: ignore[unresolved-attribute]
        return fake


def test_the_update_swaps_pickles_for_safetensors_and_keeps_the_rest(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = b"kept"
    files = {
        "fixed/image_qc/payload.bin": kept,
        "realmlp/README.md": b"old note",
        "realmlp/image_qc/estimator.pkl": b"pickle",
        "tabm/image_qc/estimator.pkl": b"pickle",
        "README.md": b"old card",
        "SHA256SUMS": (
            f"{_digest(kept)}  fixed/image_qc/payload.bin\n"
            f"{_digest(b'pickle')}  realmlp/image_qc/estimator.pkl\n"
            f"{_digest(b'pickle')}  tabm/image_qc/estimator.pkl\n"
        ).encode(),
    }
    hub = _FakeHub(files, tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub.module())
    out = tmp_path / "upload"
    stage_update(source, out, CARD, "licences")
    result = hf_release.update(out, "someone/repo")
    assert result["removed"] == [
        "realmlp/image_qc/estimator.pkl",
        "tabm/image_qc/estimator.pkl",
    ]
    assert not [name for name in hub.files if name.endswith(".pkl")]
    assert hub.files["fixed/image_qc/payload.bin"] == kept
    assert hub.files["README.md"] == CARD.encode()
    assert "realmlp/image_qc/model.safetensors" in hub.files
    sums = dict(
        line.split("  ", 1)[::-1]
        for line in hub.files["SHA256SUMS"].decode().splitlines()
    )
    assert sums["fixed/image_qc/payload.bin"] == _digest(kept)
    assert "realmlp/image_qc/estimator.pkl" not in sums
    assert all(_digest(hub.files[name]) == digest for name, digest in sums.items())


def test_the_update_stage_adds_both_adapters_with_a_clean_base_path(
    source: Path, tmp_path: Path
) -> None:
    out = tmp_path / "upload"
    result = stage_update(source, out, CARD, "licences")
    assert result["recorded_hashes_ok"]["nimble-adapter/focus"] is True
    for sub in ("algorithm", "focus"):
        config = json.loads(
            (out / f"nimble-fine-tuned-adapter/{sub}/adapter_config.json").read_text()
        )
        assert config["base_model_name_or_path"] == NIMBLE_BASE
        assert (
            out / f"nimble-fine-tuned-adapter/{sub}/adapter_config.original.sha256"
        ).exists()
    assert "CC BY-NC 4.0" in (out / "nimble-fine-tuned-adapter/README.md").read_text()


def test_the_update_stage_without_adapters_leaves_the_old_adapter_alone(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    shutil.rmtree(source / "nimble-ft")
    shutil.rmtree(source / "nimble-ft-focus")
    out = tmp_path / "upload"
    stage_update(source, out, CARD, "licences")
    assert not (out / "nimble-fine-tuned-adapter").exists()
    files = {
        "nimble-fine-tuned-adapter/adapter_model.safetensors": b"old adapter",
        "realmlp/image_qc/estimator.pkl": b"pickle",
        "SHA256SUMS": (
            f"{_digest(b'old adapter')}  "
            "nimble-fine-tuned-adapter/adapter_model.safetensors\n"
            f"{_digest(b'pickle')}  realmlp/image_qc/estimator.pkl\n"
        ).encode(),
    }
    hub = _FakeHub(files, tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub.module())
    result = hf_release.update(out, "someone/repo")
    assert "nimble-fine-tuned-adapter/adapter_model.safetensors" in hub.files
    assert result["removed"] == ["realmlp/image_qc/estimator.pkl"]
