import os
from pathlib import Path

RESULTS_ENV = "SCREEN_REPLACEMENT_RESULTS"


def results_root():
    """Where run folders live. One setting, so a different location (a mounted volume, a bucket sync dir) is configuration."""
    return Path(os.environ.get(RESULTS_ENV, "results"))
