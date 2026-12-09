from pathlib import Path

import pytest

from screen_replacement.settings import RESULTS_ENV, results_root


@pytest.mark.parametrize("setting, expected", [
    pytest.param(None, Path("results"), id="defaults to results"),
    pytest.param("/tmp/screen-results", Path("/tmp/screen-results"), id="set by the environment variable"),
])
def test_results_root(monkeypatch, setting, expected):
    if setting is None:
        monkeypatch.delenv(RESULTS_ENV, raising=False)
    else:
        monkeypatch.setenv(RESULTS_ENV, setting)
    assert results_root() == expected
