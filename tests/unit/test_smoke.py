
import importlib

import precisionmed


def test_package_import():
    assert precisionmed is not None


def test_core_dependencies():
    modules = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "duckdb",
        "pydantic",
    ]

    for module in modules:
        assert importlib.import_module(module)
