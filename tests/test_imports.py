"""Every module in the package imports; catches stale import paths and missing __init__.py after a restructure."""
import importlib
import pkgutil

import screen_replacement

MODULES = sorted(m.name for m in pkgutil.walk_packages(screen_replacement.__path__, "screen_replacement."))


def test_every_module_imports():
    assert "screen_replacement.run" in MODULES and "screen_replacement.detection.detector" in MODULES  # the search found them
    for name in MODULES:
        importlib.import_module(name)
