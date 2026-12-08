"""Build the browser report without microscopy libraries, data archives, or models."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from string import Template

TEMPLATE_DIR = Path(__file__).with_name("visual_site")
ASSET_PATH = re.compile(r"assets/[qs][0-9]+(?:-[0-9]+|-reference)?\.png")


def _inline_json(payload: dict) -> str:
    content = json.dumps(
        payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    return content.translate(
        str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026"})
    )


def _validate_assets(root: Path, assets: dict[str, str]) -> None:
    for name, expected in assets.items():
        if not ASSET_PATH.fullmatch(name):
            raise ValueError(f"unsafe preview path: {name}")
        path = root / name
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise ValueError(f"missing or indirect preview: {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"preview checksum mismatch: {name}")


def _references(snapshot: dict) -> set[str]:
    paths = {field["image"] for field in snapshot["focus"]}
    for field in snapshot["segmentation"]:
        paths.update((field["image"], field["reference"]))
        paths.update(choice["outline"] for choice in field["choices"].values())
    return paths


def render(snapshot_dir: Path, output: Path) -> None:
    """Build only the allowlisted preview files and the interactive page."""
    snapshot = json.loads((snapshot_dir / "snapshot.json").read_text())
    if snapshot["schema"] != 1 or not snapshot["focus"] or not snapshot["segmentation"]:
        raise ValueError("unsupported or empty visual snapshot")
    assets = snapshot.pop("assets")
    if _references(snapshot) != assets.keys():
        raise ValueError("preview references do not match the asset manifest")
    _validate_assets(snapshot_dir, assets)
    page = Template((TEMPLATE_DIR / "index.html").read_text()).substitute(
        report_data=_inline_json(snapshot),
        styles=(TEMPLATE_DIR / "report.css").read_text(),
        script=(TEMPLATE_DIR / "report.js").read_text(),
    )
    output.mkdir(parents=True)
    (output / "assets").mkdir()
    for asset in assets:
        shutil.copyfile(snapshot_dir / asset, output / asset)
    (output / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    """Build a standalone copy suitable for a GitHub Pages project subpath."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    render(options.snapshot, options.output)


if __name__ == "__main__":
    main()
