"""Acquire a bounded, deterministic BBBC006 focus panel over ZIP ranges."""

import argparse
import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from remotezip import RemoteZip

SOURCE = "https://data.broadinstitute.org/bbbc/BBBC006/BBBC006_v1_images_z_"
WELLS = [f"{row}{column:02d}" for row in "abcdefghijklmnop" for column in range(1, 25)]
SEED = 237
IN_FOCUS_MIN, IN_FOCUS_MAX = 11, 23


def fetch_plane(root: Path, plane: int, wells: dict[str, str]) -> list[dict]:
    """Read only one Hoechst field per selected well from an official archive."""
    url = f"{SOURCE}{plane:02d}.zip"
    with RemoteZip(url, timeout=30) as archive:
        members = {}
        for name in archive.namelist():
            match = re.search(r"_([a-p]\d{2})_s1_w1[^/]*\.tif$", name, re.IGNORECASE)
            if match:
                well = match[1].lower()
                if well in members:
                    raise ValueError(f"duplicate acquisition: {well}")
                members[well] = name
        rows = []
        for well, split in wells.items():
            if plane in (7, 24) and split != "test":
                continue
            name = members[well]
            path = root / f"z{plane:02d}-{well}.tif"
            if not path.exists():
                path.write_bytes(archive.read(name))
            rows.append(
                {
                    "image_id": path.stem,
                    "path": path.name,
                    "group": well,
                    "split": split,
                    "plane": plane,
                    "label": "in_focus"
                    if IN_FOCUS_MIN <= plane <= IN_FOCUS_MAX
                    else "out_of_focus",
                    "source": url,
                    "member": name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        return rows


def main() -> None:
    """Fetch the fixed panel and write its identifiers and content digests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    root.mkdir(parents=True, exist_ok=True)
    sample = random.Random(SEED).sample(WELLS, 48)
    splits = dict(
        zip(sample, ["train"] * 28 + ["validation"] * 8 + ["test"] * 12, strict=True)
    )
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(fetch_plane, root, z, splits) for z in (0, 16, 7, 24)
        ]
        rows = [row for future in futures for row in future.result()]
    (root / "panel.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Fetched {len(rows)} BBBC006 fields from {len(sample)} wells")


if __name__ == "__main__":
    main()
