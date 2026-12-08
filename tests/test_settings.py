from pathlib import Path

from screen_replacement.settings import RESULTS_ENV, results_root


def test_results_root_defaults_to_results(monkeypatch):
    monkeypatch.delenv(RESULTS_ENV, raising=False)
    assert results_root() == Path("results")


def test_results_root_can_be_set_with_an_environment_variable(monkeypatch):
    monkeypatch.setenv(RESULTS_ENV, "/tmp/screen-results")
    assert results_root() == Path("/tmp/screen-results")
