"""Index of the runs under a results root: which are comparable, and what changed between consecutive runs.

A run's folder name is only its storage key; the run id is read from record.json.

Instrument fields (images_sha, gt_sha, scorer_version, mock) decide the segment: runs in different segments are not
comparable. Subject fields (commit, detector, parameters, prompts, weights, environment) never split a segment; they
are reported as what changed since the previous run in the same segment, so a score jump has a visible cause.

Usage: python -m screen_replacement.reporting.index [--root results]
"""
import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from screen_replacement.settings import results_root

SCHEMA_VERSION = 1
INDEX_NAME = "index.json"
REQUIRED_SECTIONS = ("run", "scoring", "headline", "cost")
SUBJECT_FIELDS = (  # (name in the index, key in the record's run block), in reporting order
    ("commit", "git_commit"),
    ("detector", "detector"),
    ("params", "detector_params"),
    ("prompts", "prompts_sha"),
    ("weights", "weights_sha"),
)


def load_runs(root):
    """(folder, record) for every usable run folder, plus the folders that were skipped and why."""
    runs, skipped = [], []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        path = folder / "record.json"
        if not path.exists():
            skipped.append({"folder": folder.name, "reason": "no record.json"})
            continue
        try:
            record = json.loads(path.read_text())
        except json.JSONDecodeError:
            skipped.append({"folder": folder.name, "reason": "record.json is not valid JSON"})
            continue
        missing = [section for section in REQUIRED_SECTIONS if section not in record]
        if missing:
            skipped.append({"folder": folder.name, "reason": f"record.json lacks {', '.join(missing)}"})
            continue
        runs.append((folder.name, record))
    return runs, skipped


def segment_id(mock, instrument):
    key = json.dumps([mock, instrument["images_sha"], instrument["gt_sha"], instrument["scorer_version"]])
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def environment_changes(old, new):
    """{item: [old, new]} for every difference in Python, the requirements hash and the tracked packages."""
    def flatten(environment):
        environment = environment or {}
        return {"python": environment.get("python"), "requirements_sha": environment.get("requirements_sha"),
                **(environment.get("packages") or {})}

    before, after = flatten(old), flatten(new)
    return {key: [before.get(key), after.get(key)] for key in {**before, **after} if before.get(key) != after.get(key)}


def run_entry(folder, record):
    run, scoring, headline, cost = record["run"], record["scoring"], record["headline"], record["cost"]
    instrument = {"images_sha": run.get("images_sha"), "gt_sha": scoring["gt_sha"],
                  "scorer_version": scoring["scorer_version"]}
    mock, dirty = bool(run.get("mock")), bool(run.get("git_dirty"))
    complete = headline["errors"] == 0
    return {
        "folder": folder,
        "run_id": run["run_id"],
        "started_at": run.get("started_at"),
        "git_commit": run.get("git_commit"),
        "git_dirty": dirty,
        "mock": mock,
        "detector": run.get("detector"),
        "instrument": instrument,
        "segment": segment_id(mock, instrument),
        "complete": complete,
        "official": not mock and not dirty and complete,
        "headline": {key: headline.get(key) for key in
                     ("tvs", "matched", "missed", "false_positives", "mean_iou", "success", "errors")},
        "cost": {"gemini_calls": cost["gemini_calls"], "tokens": cost["tokens"]["total"],
                 "runtime_seconds": run.get("runtime_seconds")},
        "duplicate_run_id": False,
        "changed_since_previous": None,
    }


def build_index(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"results root not found: {root}")
    loaded, skipped = load_runs(root)
    loaded.sort(key=lambda item: (item[1]["run"].get("started_at") or "", item[0]))

    entries, previous = [], {}
    for folder, record in loaded:
        entry = run_entry(folder, record)
        before = previous.get(entry["segment"])
        if before is not None:
            changed = [name for name, key in SUBJECT_FIELDS if before["run"].get(key) != record["run"].get(key)]
            changes = environment_changes(before["run"].get("environment"), record["run"].get("environment"))
            if changes:
                changed.append("environment")
                entry["environment_changes"] = changes
            entry["changed_since_previous"] = changed
        previous[entry["segment"]] = record
        entries.append(entry)

    counts = Counter(entry["run_id"] for entry in entries)
    warnings = []
    for run_id, count in counts.items():
        if count > 1:
            folders = [e["folder"] for e in entries if e["run_id"] == run_id]
            warnings.append(f"run_id {run_id} appears in {count} folders: {', '.join(folders)}")
            for entry in entries:
                entry["duplicate_run_id"] |= entry["run_id"] == run_id

    segments = {}
    for entry in entries:
        segment = segments.setdefault(entry["segment"], {
            "segment": entry["segment"], "mock": entry["mock"], "instrument": entry["instrument"], "runs": 0,
            "official_runs": 0, "first_started": entry["started_at"], "last_started": entry["started_at"]})
        segment["runs"] += 1
        segment["official_runs"] += entry["official"]
        segment["last_started"] = entry["started_at"]

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "runs": entries,
        "segments": list(segments.values()),
        "skipped": skipped,
        "warnings": warnings,
    }


def write_index(root, index=None):
    path = Path(root) / INDEX_NAME
    path.write_text(json.dumps(index or build_index(root), indent=2, sort_keys=True) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="default: the results root setting")
    args = ap.parse_args(argv)
    root = args.root or results_root()
    path = write_index(root)
    index = json.loads(path.read_text())
    print(f"{len(index['runs'])} run(s) in {len(index['segments'])} segment(s); {len(index['skipped'])} skipped; "
          f"wrote {path}")
    for warning in index["warnings"]:
        print(f"warning: {warning}")


if __name__ == "__main__":
    main()
