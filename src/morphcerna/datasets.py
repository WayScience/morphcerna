"""Read the published data without extracting entire archives."""

import csv
import hashlib
import io
import json
import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image
from skimage.measure import label

BBBC039_SHA256 = {
    "images.zip": "6f30a5d4fe38c928ded972704f085975f8dc0d65d9aa366df00e5a9d449fddd7",
    "masks.zip": "f9e6043d8ca56344a4886f96a700d804d6ee982f31e2b2cd3194af2a053c2710",
    "metadata.zip": "a2c1f900bed9ba92a99553efd4c2ae98598433691c7401d818653ab61110deb2",
}
SPLIT_SEED = 237


@dataclass(frozen=True)
class Field:
    """A measured field and its separate evaluation-only annotation."""

    dataset: str
    image_id: str
    group: str
    split: str
    condition: str
    pixels: NDArray
    mask: NDArray | None = None
    qc_label: str | None = None


def assign_plate_splits(plates: Iterable[str]) -> dict[str, str]:
    """Assign whole plates using an ordering-independent seed."""
    groups = sorted(set(plates))
    if len(groups) < 3:  # noqa: PLR2004
        raise ValueError("at least three plates are required")
    random.Random(SPLIT_SEED).shuffle(groups)
    held_out = max(1, round(0.2 * len(groups)))
    return {
        group: "test" if i < held_out else "validation" if i < 2 * held_out else "train"
        for i, group in enumerate(groups)
    }


def decode_bbbc039_mask(mask: NDArray) -> NDArray:
    """Match the data author's procedure: connected equal-color red pixels."""
    if mask.ndim != 3 or not mask.shape[2]:  # noqa: PLR2004
        raise ValueError("expected BBBC039 RGB annotation")
    return label(mask[:, :, 0], background=0, connectivity=2)


def sha256(path: Path) -> str:
    """Digest data using bounded memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bbbc039(root: Path, split: str, *, with_masks: bool = True) -> Iterator[Field]:
    """Yield a plate-disjoint partition of the independently annotated fields."""
    with ZipFile(root / "metadata.zip") as manifest:
        data = manifest.read("metadata/filenames_and_plates.csv").decode()
        mapping = dict(csv.reader(io.StringIO(data, newline="")))
    assignment = assign_plate_splits(mapping.values())
    with ZipFile(root / "images.zip") as images, ZipFile(root / "masks.zip") as masks:
        for name, plate in sorted(mapping.items()):
            if assignment[plate] != split:
                continue
            stem = Path(name).stem
            pixels = tifffile.imread(io.BytesIO(images.read(f"images/{stem}.tif")))
            reference = None
            if with_masks:
                with Image.open(io.BytesIO(masks.read(f"masks/{name}"))) as png:
                    reference = decode_bbbc039_mask(np.asarray(png))
            yield Field(
                "BBBC039v1", stem, plate, split, "u2os_screen", pixels, reference
            )


def bbbc006(root: Path, split: str) -> Iterator[Field]:
    """Yield DNA fields labeled by the BBBC006 expert-defined plane range."""
    rows = json.loads((root / "panel.json").read_text())
    seen: dict[str, str] = {}
    for row in rows:
        if seen.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError("BBBC006 well crosses partitions")
        if row["split"] == split:
            path = root / row["path"]
            if sha256(path) != row["sha256"]:
                raise ValueError(f"BBBC006 checksum mismatch: {path.name}")
            condition = "held_out_z" if row["plane"] in (7, 24) else "train_z"
            yield Field(
                "BBBC006v1",
                row["image_id"],
                row["group"],
                split,
                condition,
                tifffile.imread(path),
                qc_label=row["label"],
            )
