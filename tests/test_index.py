"""Specification for reporting/index.py: list the runs under a results root and say which are comparable.

Instrument fields (images_sha, gt_sha, scorer_version, mock) decide the segment: runs in different segments are
not comparable. Subject fields (commit, prompts, weights, parameters, environment) never split a segment; they
are reported as what changed since the previous run in the segment.
"""
import json

import pytest

from screen_replacement.reporting.index import build_index, main, write_index
from screen_replacement.settings import RESULTS_ENV

ENVIRONMENT = {"python": "3.12.13", "requirements_sha": "r1", "packages": {"numpy": "2.0.2", "torch": "2.11.0"}}


def record_doc(run_id="20261208T000000", started_at="2026-12-08T00:00:00+00:00", mock=False, dirty=False,
               commit="c1", images_sha="i1", gt_sha="g1", scorer_version=1, prompts_sha="p1", weights_sha="w1",
               detector="yolo+gemini", params=None, environment=None, mean_iou=0.9, errors=0, runtime=10.0,
               calls=5, tokens=1000, tvs=4):
    return {
        "schema_version": 1,
        "run": {"run_id": run_id, "started_at": started_at, "git_commit": commit, "git_dirty": dirty, "mock": mock,
                "detector": detector, "detector_params": params if params is not None else {"yolo_confidence": 0.3},
                "prompts_sha": prompts_sha, "weights_sha": weights_sha, "images_sha": images_sha,
                "runtime_seconds": runtime, "environment": environment or ENVIRONMENT},
        "scoring": {"gt_sha": gt_sha, "scorer_version": scorer_version, "match_min_iou": 0.1,
                    "thresholds": [0.5, 0.75, 0.9, 0.95, 0.99]},
        "headline": {"tvs": tvs, "matched": tvs, "missed": 0, "false_positives": 0, "mean_iou": mean_iou,
                     "success": {"0.5": tvs}, "errors": errors},
        "cost": {"gemini_calls": calls, "tokens": {"prompt": 0, "candidates": 0, "total": tokens}},
    }


def write_run(root, folder, **changes):
    (root / folder).mkdir(parents=True)
    (root / folder / "record.json").write_text(json.dumps(record_doc(**changes)))


def stamp(minute):
    return f"2026-12-08T00:{minute:02d}:00+00:00"


def runs_by_folder(root):
    return {run["folder"]: run for run in build_index(root)["runs"]}


# ---- listing ----------------------------------------------------------------

def test_runs_are_listed_oldest_first(tmp_path):
    write_run(tmp_path, "b", run_id="rb", started_at=stamp(5))
    write_run(tmp_path, "a", run_id="ra", started_at=stamp(9))
    assert [r["run_id"] for r in build_index(tmp_path)["runs"]] == ["rb", "ra"]


def test_the_run_id_comes_from_the_record_and_the_folder_is_only_the_storage_key(tmp_path):
    write_run(tmp_path, "try", run_id="20261208T123456")
    run = build_index(tmp_path)["runs"][0]
    assert (run["run_id"], run["folder"]) == ("20261208T123456", "try")


def test_a_run_carries_its_headline_cost_and_identity(tmp_path):
    write_run(tmp_path, "a", mean_iou=0.87, tvs=3, calls=7, tokens=2500, runtime=41.5, commit="abc")
    run = build_index(tmp_path)["runs"][0]
    assert run["headline"]["mean_iou"] == 0.87 and run["headline"]["tvs"] == 3
    assert run["cost"] == {"gemini_calls": 7, "tokens": 2500, "runtime_seconds": 41.5}
    assert (run["git_commit"], run["mock"], run["git_dirty"]) == ("abc", False, False)


def test_files_and_hidden_folders_at_the_root_are_not_runs(tmp_path):
    write_run(tmp_path, "a")
    (tmp_path / "index.json").write_text("{}")
    (tmp_path / ".cache").mkdir()
    assert [r["folder"] for r in build_index(tmp_path)["runs"]] == ["a"]
    assert build_index(tmp_path)["skipped"] == []


def test_a_missing_root_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_index(tmp_path / "nope")


# ---- folders that are not usable runs ---------------------------------------

def test_a_folder_without_a_record_is_skipped_and_reported(tmp_path):
    write_run(tmp_path, "good")
    (tmp_path / "half").mkdir()
    index = build_index(tmp_path)
    assert [r["folder"] for r in index["runs"]] == ["good"]
    assert index["skipped"] == [{"folder": "half", "reason": "no record.json"}]


def test_an_unreadable_record_is_skipped_and_reported(tmp_path):
    write_run(tmp_path, "good")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "record.json").write_text('{"run": ')
    index = build_index(tmp_path)
    assert [s["folder"] for s in index["skipped"]] == ["bad"] and "JSON" in index["skipped"][0]["reason"]


def test_a_record_missing_required_sections_is_skipped_and_reported(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "record.json").write_text(json.dumps({"schema_version": 1, "run": {"run_id": "x"}}))
    skipped = build_index(tmp_path)["skipped"]
    assert skipped[0]["folder"] == "old" and "scoring" in skipped[0]["reason"]


# ---- segments: the instrument fields ----------------------------------------

def test_runs_measured_the_same_way_share_a_segment(tmp_path):
    write_run(tmp_path, "a", started_at=stamp(1))
    write_run(tmp_path, "b", started_at=stamp(2), commit="c2", mean_iou=0.95)
    runs = runs_by_folder(tmp_path)
    assert runs["a"]["segment"] == runs["b"]["segment"]


@pytest.mark.parametrize("field, value", [("images_sha", "i2"), ("gt_sha", "g2"), ("scorer_version", 2)])
def test_changing_an_instrument_field_starts_a_new_segment(tmp_path, field, value):
    write_run(tmp_path, "a", started_at=stamp(1))
    write_run(tmp_path, "b", started_at=stamp(2), **{field: value})
    runs = runs_by_folder(tmp_path)
    assert runs["a"]["segment"] != runs["b"]["segment"]


def test_mock_and_real_runs_never_share_a_segment(tmp_path):
    write_run(tmp_path, "real", started_at=stamp(1))
    write_run(tmp_path, "mock", started_at=stamp(2), mock=True)
    runs = runs_by_folder(tmp_path)
    assert runs["real"]["segment"] != runs["mock"]["segment"]


@pytest.mark.parametrize("field, value", [
    ("commit", "c2"), ("prompts_sha", "p2"), ("weights_sha", "w2"), ("detector", "other"),
    ("params", {"yolo_confidence": 0.5}),
    ("environment", {"python": "3.12.13", "requirements_sha": "r2", "packages": {"numpy": "2.1.0", "torch": "2.11.0"}}),
])
def test_changing_a_subject_field_does_not_start_a_new_segment(tmp_path, field, value):
    write_run(tmp_path, "a", started_at=stamp(1))
    write_run(tmp_path, "b", started_at=stamp(2), **{field: value})
    runs = runs_by_folder(tmp_path)
    assert runs["a"]["segment"] == runs["b"]["segment"]


def test_segments_are_summarised(tmp_path):
    write_run(tmp_path, "a", started_at=stamp(1))
    write_run(tmp_path, "b", started_at=stamp(2))
    write_run(tmp_path, "c", started_at=stamp(3), gt_sha="g2")
    segments = build_index(tmp_path)["segments"]
    assert [s["runs"] for s in segments] == [2, 1]
    assert segments[0]["instrument"] == {"images_sha": "i1", "gt_sha": "g1", "scorer_version": 1}
    assert (segments[0]["first_started"], segments[0]["last_started"]) == (stamp(1), stamp(2))


# ---- what changed since the previous run in the segment ---------------------

def test_the_first_run_of_a_segment_has_no_previous_run(tmp_path):
    write_run(tmp_path, "a")
    assert runs_by_folder(tmp_path)["a"]["changed_since_previous"] is None


def test_an_identical_follow_up_run_changed_nothing(tmp_path):
    write_run(tmp_path, "a", started_at=stamp(1))
    write_run(tmp_path, "b", started_at=stamp(2))
    assert runs_by_folder(tmp_path)["b"]["changed_since_previous"] == []


@pytest.mark.parametrize("field, value, expected", [
    ("commit", "c2", "commit"), ("prompts_sha", "p2", "prompts"), ("weights_sha", "w2", "weights"),
    ("detector", "other", "detector"), ("params", {"yolo_confidence": 0.5}, "params"),
])
def test_each_subject_change_is_named(tmp_path, field, value, expected):
    write_run(tmp_path, "a", started_at=stamp(1))
    write_run(tmp_path, "b", started_at=stamp(2), **{field: value})
    assert runs_by_folder(tmp_path)["b"]["changed_since_previous"] == [expected]


def test_a_library_upgrade_is_reported_with_the_old_and_new_versions(tmp_path):
    upgraded = {"python": "3.12.13", "requirements_sha": "r2", "packages": {"numpy": "2.1.0", "torch": "2.11.0"}}
    write_run(tmp_path, "a", started_at=stamp(1))
    write_run(tmp_path, "b", started_at=stamp(2), environment=upgraded)
    run = runs_by_folder(tmp_path)["b"]
    assert run["changed_since_previous"] == ["environment"]
    assert run["environment_changes"] == {"requirements_sha": ["r1", "r2"], "numpy": ["2.0.2", "2.1.0"]}


def test_several_changes_are_all_listed(tmp_path):
    write_run(tmp_path, "a", started_at=stamp(1))
    write_run(tmp_path, "b", started_at=stamp(2), commit="c2", prompts_sha="p2")
    assert runs_by_folder(tmp_path)["b"]["changed_since_previous"] == ["commit", "prompts"]


def test_the_previous_run_is_the_previous_one_in_the_same_segment(tmp_path):
    write_run(tmp_path, "a", started_at=stamp(1))
    write_run(tmp_path, "other", started_at=stamp(2), gt_sha="g2", commit="zzz")
    write_run(tmp_path, "b", started_at=stamp(3), commit="c2")
    assert runs_by_folder(tmp_path)["b"]["changed_since_previous"] == ["commit"]


# ---- which runs count in a trend --------------------------------------------

def test_a_clean_complete_real_run_is_official(tmp_path):
    write_run(tmp_path, "a")
    run = runs_by_folder(tmp_path)["a"]
    assert (run["complete"], run["official"]) == (True, True)


@pytest.mark.parametrize("changes", [{"dirty": True}, {"mock": True}, {"errors": 1}])
def test_dirty_mock_and_incomplete_runs_are_not_official(tmp_path, changes):
    write_run(tmp_path, "a", **changes)
    assert runs_by_folder(tmp_path)["a"]["official"] is False


def test_a_run_with_errors_is_incomplete(tmp_path):
    write_run(tmp_path, "a", errors=2)
    assert runs_by_folder(tmp_path)["a"]["complete"] is False


# ---- duplicates --------------------------------------------------------------

def test_two_folders_with_the_same_run_id_are_both_kept_and_flagged(tmp_path):
    write_run(tmp_path, "a", run_id="same", started_at=stamp(1))
    write_run(tmp_path, "a-copy", run_id="same", started_at=stamp(2))
    index = build_index(tmp_path)
    assert len(index["runs"]) == 2 and all(r["duplicate_run_id"] for r in index["runs"])
    assert "same" in index["warnings"][0] and "a-copy" in index["warnings"][0]


def test_unique_run_ids_are_not_flagged(tmp_path):
    write_run(tmp_path, "a", run_id="r1")
    write_run(tmp_path, "b", run_id="r2", started_at=stamp(1))
    index = build_index(tmp_path)
    assert not any(r["duplicate_run_id"] for r in index["runs"]) and index["warnings"] == []


# ---- writing the index -------------------------------------------------------

def test_write_index_creates_a_sorted_json_file_at_the_root(tmp_path):
    write_run(tmp_path, "a")
    path = write_index(tmp_path)
    text = path.read_text()
    assert path == tmp_path / "index.json" and text.endswith("\n")
    assert text == json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n"
    assert "generated_at" in json.loads(text)


def test_rebuilding_the_index_does_not_treat_the_index_as_a_run(tmp_path):
    write_run(tmp_path, "a")
    write_index(tmp_path)
    assert len(build_index(tmp_path)["runs"]) == 1


def test_main_builds_the_index_for_the_given_root(tmp_path, capsys):
    write_run(tmp_path, "a")
    main(["--root", str(tmp_path)])
    assert (tmp_path / "index.json").exists() and "1 run" in capsys.readouterr().out


def test_main_defaults_to_the_results_root_setting(tmp_path, monkeypatch):
    write_run(tmp_path, "a")
    monkeypatch.setenv(RESULTS_ENV, str(tmp_path))
    main([])
    assert (tmp_path / "index.json").exists()
