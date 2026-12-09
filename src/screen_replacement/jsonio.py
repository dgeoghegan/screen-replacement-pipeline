import json
from pathlib import Path


def write_json(path, data):
    """Every results file is written the same way, so diffs and byte-for-byte comparisons between runs are stable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return path
