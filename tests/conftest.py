"""
conftest.py for pytest configuration.
"""

from importlib.util import find_spec

import pytest

# These tests import experiment code that needs the optional "benchmark"
# extra (torch, catboost, scikit-learn). Skip collecting them when it is absent.
NEEDS_BENCHMARK_EXTRA = (
    "test_focus_adaptation.py",
    "test_focus_kernel.py",
    "test_focus_native.py",
)
collect_ignore = (
    []
    if all(find_spec(name) for name in ("torch", "catboost", "sklearn"))
    else list(NEEDS_BENCHMARK_EXTRA)
)


@pytest.fixture
def my_data() -> str:
    return "Hello, differently!"
