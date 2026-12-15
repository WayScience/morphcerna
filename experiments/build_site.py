"""Build the single-page results site from the versioned report snapshot."""

import argparse
import gzip
import json
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE.parent / "docs" / "report-data" / "full-results.json.gz"
TEMPLATE = HERE / "full_results.html"
PLOTLY = HERE / "vendor" / "plotly-gl3d.min.js"
PLOTS = HERE / "plots.js"


def render(snapshot: Path, template: Path = TEMPLATE) -> str:
    """Render the frozen tables and previews with the current template."""
    with gzip.open(snapshot, mode="rt", encoding="utf-8") as stream:
        data = json.load(stream)
    # The plot library and the plot script are code, not results, so they come
    # from the repository rather than from the saved snapshot.
    data["plotly_js"] = PLOTLY.read_text(encoding="utf-8")
    data["plot_script"] = PLOTS.read_text(encoding="utf-8")
    return Template(template.read_text(encoding="utf-8")).substitute(data)


def build(
    output: Path, *, snapshot: Path = SNAPSHOT, template: Path = TEMPLATE
) -> None:
    """Publish only the report at the site root, not the source or datasets."""
    html = render(snapshot, template)
    output.mkdir(parents=True)
    (output / "index.html").write_text(html, encoding="utf-8")
    (output / ".nojekyll").touch()


def main() -> None:
    """Build the Pages artifact into a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    build(args.output, snapshot=args.snapshot)


if __name__ == "__main__":
    main()
