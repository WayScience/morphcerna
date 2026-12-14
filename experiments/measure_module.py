"""Run a module's command line in this process and print its peak memory.

    measure_module.py <module> [arguments ...] --family <name>

The module runs exactly as `python -m <module>` would. When it finishes, one
JSON line gives the process's peak resident memory, in the same format as the
per-task workers in `model_footprint.py`.
"""

import json
import platform
import resource
import runpy
import sys


def main() -> None:
    """Run the module, then report this process's peak memory."""
    module, *rest = sys.argv[1:]
    family = rest.pop(rest.index("--family") + 1)
    rest.remove("--family")
    sys.argv = [module, *rest]
    runpy.run_module(module, run_name="__main__")
    peak = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    )
    print(
        json.dumps(
            {
                "family": family,
                "task": "all",
                "rows": None,
                "peak_rss_bytes": peak * (1 if platform.system() == "Darwin" else 1024),
            }
        )
    )


if __name__ == "__main__":
    main()
