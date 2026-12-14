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
    layout,
    private_paths,
    scrub_adapter_config,
    sha256,
    stage,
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
    for family in ("realmlp", "tabm"):
        for task in TASKS:
            _write(
                root / "foundation" / family / task / "estimator.pkl", f"{family}{task}"
            )
    _write(root / "mitra/refit-check.json", "{}")
    _write(root / "residual/correction.json", "{}")
    for task in TASKS:
        ckpt = _write(root / "tabicl" / task / "best.ckpt", f"ckpt-{task}")
        receipt = {"files": {"best.ckpt": {"sha256": _digest(ckpt)}}}
        _write(root / "tabicl" / task / "receipt.json", json.dumps(receipt))
    adapter = _write(root / "nimble-ft/best-adapter/adapter_model.safetensors", "lora")
    config = {"base_model_name_or_path": "/mnt/home/someone/merged", "r": 16}
    _write(root / "nimble-ft/best-adapter/adapter_config.json", json.dumps(config))
    for name in ("config.json", "history.json", "selection.json"):
        _write(root / "nimble-ft" / name, "{}")
    _write(
        root / "nimble-ft/train.sha256",
        f"{_digest(adapter)}  ft/best-adapter/adapter_model.safetensors\n",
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
    config = json.loads(
        (out / "nimble-fine-tuned-adapter/adapter_config.json").read_text()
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


def test_pickled_models_carry_a_warning_and_mitra_says_it_has_no_weights(
    source: Path, tmp_path: Path
) -> None:
    out = tmp_path / "upload"
    stage(source, out, CARD, "licences")
    for family in ("realmlp", "tabm"):
        warning = (out / family / "README.md").read_text()
        assert "Loading a\npickle can run code" in warning
        assert (out / family / "image_qc/estimator.pkl").exists()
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
