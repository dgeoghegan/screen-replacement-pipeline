"""Specification for reporting/publish.py: copy a finished run to a destination and refresh that destination's index.

Local directories only for now. The destination is a string so another kind (s3://) can slot in later.
"""
import json

import pytest

from screen_replacement.reporting.publish import main, publish


def make_run(root, name="20261208T000000"):
    run = root / name
    (run / "previews").mkdir(parents=True)
    (run / "record.json").write_text(json.dumps({
        "schema_version": 1,
        "run": {"run_id": name, "started_at": "2026-12-08T00:00:00+00:00", "git_commit": "c1", "git_dirty": False,
                "mock": False, "detector": "d", "detector_params": {}, "images_sha": "i", "environment": {}},
        "scoring": {"gt_sha": "g", "scorer_version": 1, "match_min_iou": 0.1, "thresholds": [0.5]},
        "headline": {"tvs": 1, "matched": 1, "missed": 0, "false_positives": 0, "mean_iou": 0.9,
                     "success": {"0.5": 1}, "errors": 0},
        "cost": {"gemini_calls": 0, "tokens": {"prompt": 0, "candidates": 0, "total": 0}},
    }))
    (run / "predictions.json").write_text("{}")
    (run / "previews" / "a.jpg").write_bytes(b"jpeg")
    return run


def test_publish_copies_the_whole_run_folder_into_the_destination(tmp_path):
    run = make_run(tmp_path / "src")
    published = publish(run, tmp_path / "site")
    assert published == tmp_path / "site" / run.name
    assert (published / "predictions.json").exists() and (published / "previews" / "a.jpg").read_bytes() == b"jpeg"


def test_publish_refreshes_the_index_at_the_destination(tmp_path):
    publish(make_run(tmp_path / "src"), tmp_path / "site")
    index = json.loads((tmp_path / "site" / "index.json").read_text())
    assert [r["folder"] for r in index["runs"]] == ["20261208T000000"]


def test_publishing_two_runs_lists_both(tmp_path):
    publish(make_run(tmp_path / "src", "20261208T000000"), tmp_path / "site")
    publish(make_run(tmp_path / "src", "20261208T010000"), tmp_path / "site")
    index = json.loads((tmp_path / "site" / "index.json").read_text())
    assert len(index["runs"]) == 2


def test_publishing_the_same_run_again_updates_it(tmp_path):
    run = make_run(tmp_path / "src")
    publish(run, tmp_path / "site")
    (run / "predictions.json").write_text('{"changed": true}')
    publish(run, tmp_path / "site")
    assert (tmp_path / "site" / run.name / "predictions.json").read_text() == '{"changed": true}'


def test_a_file_url_is_accepted(tmp_path):
    run = make_run(tmp_path / "src")
    publish(run, f"file://{tmp_path / 'site'}")
    assert (tmp_path / "site" / run.name / "record.json").exists()


def test_an_s3_destination_says_it_is_not_implemented_yet(tmp_path):
    with pytest.raises(NotImplementedError, match="s3"):
        publish(make_run(tmp_path / "src"), "s3://bucket/runs")


def test_a_run_without_a_record_is_refused(tmp_path):
    empty = tmp_path / "src" / "run"
    empty.mkdir(parents=True)
    with pytest.raises(ValueError, match="record.json"):
        publish(empty, tmp_path / "site")


def test_main_publishes_a_run(tmp_path, capsys):
    run = make_run(tmp_path / "src")
    main(["--run-dir", str(run), "--to", str(tmp_path / "site")])
    assert (tmp_path / "site" / run.name / "record.json").exists() and run.name in capsys.readouterr().out


def test_publish_also_builds_the_pages_at_the_destination(tmp_path):
    run = make_run(tmp_path / "src")
    publish(run, tmp_path / "site")
    assert (tmp_path / "site" / "index.html").exists() and (tmp_path / "site" / run.name / "index.html").exists()
