"""Every module in the package imports; catches stale import paths and missing __init__.py after a restructure."""
import importlib
import pkgutil

import pytest

import screen_replacement

MODULES = sorted(m.name for m in pkgutil.walk_packages(screen_replacement.__path__, "screen_replacement."))


def test_the_package_has_modules_to_import():
    assert "screen_replacement.run" in MODULES
    assert "screen_replacement.detection.detector" in MODULES


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)
