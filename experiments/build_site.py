"""Build the documentation and the interactive results as one Pages site."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.visual_report import render

DOCS = Path(__file__).resolve().parents[1] / "docs"


def main() -> None:
    """Build into a new directory, including the static visual report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path, default=DOCS / "report-data")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    with TemporaryDirectory() as temporary:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-W",
                "-d",
                temporary,
                str(DOCS / "src"),
                str(output),
            ],
            check=True,
            timeout=180,
        )
    render(args.snapshot, output / "visual-report")
    (output / ".nojekyll").touch()


if __name__ == "__main__":
    main()
