"""Specification for detection/detect.py: run a detector over images and write predictions.json.

The detector is injected, so these tests need no YOLO weights, Gemini key or network.
"""
import importlib.metadata
import json
import os
import platform
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytest

from screen_replacement.detection.detect import (
    build_predictions,
    environment_info,
    git_state,
    hash_files,
    main,
    package_version,
    predict_image,
    predicted_quad,
)
from screen_replacement.llm.gemini import GeminiError

TL, TR, BR, BL = [100, 100], [300, 100], [300, 200], [100, 200]


def write_image(path, width=640, height=480):
    cv2.imwrite(str(path), np.zeros((height, width, 3), np.uint8))
    return str(path)


def detector_returning(*detections):
    def detect(image_path, run_id="", mock=False):
        return list(detections)
    return detect


def detector_raising(error):
    def detect(image_path, run_id="", mock=False):
        raise error
    return detect


# ---- predicted_quad --------------------------------------------------------

def test_quad_in_canonical_order_becomes_floats():
    assert predicted_quad([TL, TR, BR, BL]) == [[100.0, 100.0], [300.0, 100.0], [300.0, 200.0], [100.0, 200.0]]


def test_counterclockwise_quad_from_the_gemini_fallback_is_reordered():
    assert predicted_quad([TL, BL, BR, TR]) == predicted_quad([TL, TR, BR, BL])


def test_shuffled_quad_is_reordered():
    assert predicted_quad([BR, TL, BL, TR]) == predicted_quad([TL, TR, BR, BL])


def test_quad_values_are_rounded_to_two_decimals():
    assert predicted_quad([[100.123456, 100], TR, BR, BL])[0] == [100.12, 100.0]


# ---- predict_image ---------------------------------------------------------

def test_detection_becomes_a_tv_with_the_confirm_confidence(tmp_path):
    path = write_image(tmp_path / "a.jpg", 640, 480)
    detect = detector_returning({"quad": [TL, TR, BR, BL], "confirm_confidence": 0.93, "tv_confidence": 0.5})
    entry = predict_image(path, detect, run_id="r")
    assert entry == {
        "image_size": [640, 480],
        "status": "ok",
        "tvs": [{"quad": predicted_quad([TL, TR, BR, BL]), "confidence": 0.93,
                 "bbox": None, "detector_confidence": 0.5, "reasoning": None}],
    }


def test_detector_fields_are_passed_through_for_later_analysis(tmp_path):
    bbox = {"x1": 50, "y1": 60, "x2": 350, "y2": 260}
    detect = detector_returning({"quad": [TL, TR, BR, BL], "bbox": bbox, "tv_confidence": 0.85,
                                 "reasoning": "YOLO conf=0.85", "confirm_confidence": 0.99})
    tv = predict_image(write_image(tmp_path / "a.jpg"), detect, run_id="r")["tvs"][0]
    assert (tv["bbox"], tv["detector_confidence"], tv["reasoning"]) == (bbox, 0.85, "YOLO conf=0.85")
    assert tv["confidence"] == 0.99


def test_missing_detector_fields_are_recorded_as_null(tmp_path):
    detect = detector_returning({"quad": [TL, TR, BR, BL]})
    tv = predict_image(write_image(tmp_path / "a.jpg"), detect, run_id="r")["tvs"][0]
    assert (tv["bbox"], tv["detector_confidence"], tv["reasoning"], tv["confidence"]) == (None, None, None, None)


def test_confidence_falls_back_to_the_detector_confidence(tmp_path):
    path = write_image(tmp_path / "a.jpg")
    detect = detector_returning({"quad": [TL, TR, BR, BL], "tv_confidence": 0.8})
    assert predict_image(path, detect, run_id="r")["tvs"][0]["confidence"] == 0.8


def test_no_detections_is_an_ok_image_with_no_tvs(tmp_path):
    entry = predict_image(write_image(tmp_path / "a.jpg"), detector_returning(), run_id="r")
    assert (entry["status"], entry["tvs"]) == ("ok", [])


def test_detection_without_a_quad_is_not_a_prediction(tmp_path):
    detect = detector_returning({"bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}, "tv_confidence": 0.9})
    assert predict_image(write_image(tmp_path / "a.jpg"), detect, run_id="r")["tvs"] == []


def test_gemini_error_marks_the_image_as_an_error_not_a_miss(tmp_path):
    entry = predict_image(write_image(tmp_path / "a.jpg"), detector_raising(GeminiError("quota")), run_id="r")
    assert entry["status"] == "error"
    assert "quota" in entry["detail"]
    assert entry["tvs"] == []
    assert entry["image_size"] == [640, 480]


def test_other_exceptions_are_not_swallowed(tmp_path):
    with pytest.raises(RuntimeError):
        predict_image(write_image(tmp_path / "a.jpg"), detector_raising(RuntimeError("bug")), run_id="r")


def test_unreadable_image_is_an_error(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image")
    entry = predict_image(str(bad), detector_returning(), run_id="r")
    assert entry["status"] == "error"
    assert "read" in entry["detail"]


# ---- hashing and git state -------------------------------------------------

def test_hash_files_is_stable_and_sensitive_to_content(tmp_path):
    (tmp_path / "a.txt").write_text("one")
    (tmp_path / "b.txt").write_text("two")
    first = hash_files([tmp_path / "a.txt", tmp_path / "b.txt"])
    assert first == hash_files([tmp_path / "a.txt", tmp_path / "b.txt"])
    (tmp_path / "b.txt").write_text("changed")
    assert first != hash_files([tmp_path / "a.txt", tmp_path / "b.txt"])


def test_hash_files_does_not_depend_on_argument_order(tmp_path):
    (tmp_path / "a.txt").write_text("one")
    (tmp_path / "b.txt").write_text("two")
    assert hash_files([tmp_path / "a.txt", tmp_path / "b.txt"]) == hash_files([tmp_path / "b.txt", tmp_path / "a.txt"])


def test_hash_files_depends_on_file_names(tmp_path):
    (tmp_path / "a.txt").write_text("same")
    (tmp_path / "b.txt").write_text("same")
    assert hash_files([tmp_path / "a.txt"]) != hash_files([tmp_path / "b.txt"])


def make_repo(path):
    """A throwaway repository with one committed file; independent of the user's git configuration."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                              cwd=path, env=env, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q", "--template=")
    (path / "tracked.txt").write_text("one")
    git("add", "tracked.txt")
    git("commit", "-q", "-m", "first")
    return git


def test_git_state_is_the_head_commit_and_clean_right_after_committing(tmp_path, monkeypatch):
    git = make_repo(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert git_state() == (git("rev-parse", "HEAD"), False)


def test_git_state_is_dirty_after_editing_a_tracked_file(tmp_path, monkeypatch):
    git = make_repo(tmp_path)
    (tmp_path / "tracked.txt").write_text("two")
    monkeypatch.chdir(tmp_path)
    assert git_state() == (git("rev-parse", "HEAD"), True)


def test_git_state_ignores_untracked_files(tmp_path, monkeypatch):
    make_repo(tmp_path)
    (tmp_path / "scratch.txt").write_text("not tracked")
    monkeypatch.chdir(tmp_path)
    assert git_state()[1] is False


def test_git_state_outside_a_repository_has_no_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))  # do not find a repository above tmp_path
    monkeypatch.chdir(tmp_path)
    assert git_state() == (None, False)


# ---- environment -----------------------------------------------------------

def test_package_version_reports_an_installed_package():
    assert package_version("numpy") == importlib.metadata.version("numpy")


def test_package_version_is_none_for_a_package_that_is_not_installed():
    assert package_version("surely-not-an-installed-package") is None


def test_environment_info_records_python_and_tracked_package_versions():
    info = environment_info()
    assert info["python"] == platform.python_version()
    assert info["packages"]["numpy"] == importlib.metadata.version("numpy")
    assert {"torch", "ultralytics", "opencv-python", "google-genai"} <= set(info["packages"])


def test_environment_info_hashes_the_requirements_file(tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("numpy==2.0.2\n")
    assert environment_info(requirements)["requirements_sha"] == hash_files([requirements])


def test_environment_info_without_a_requirements_file_records_null(tmp_path):
    assert environment_info(tmp_path / "missing.txt")["requirements_sha"] is None


# ---- build_predictions -----------------------------------------------------

def test_build_predictions_keys_images_by_filename(tmp_path):
    paths = [write_image(tmp_path / "a.jpg"), write_image(tmp_path / "b.jpg")]
    doc = build_predictions(paths, detector_returning(), {"run_id": "r"}, run_id="r")
    assert doc["schema_version"] == 1
    assert doc["run"]["run_id"] == "r"
    assert sorted(doc["images"]) == ["a.jpg", "b.jpg"]


# ---- command line ----------------------------------------------------------

def test_main_writes_predictions_json(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "a.jpg")
    out = tmp_path / "results" / "predictions.json"
    detect = detector_returning({"quad": [TL, TR, BR, BL], "confirm_confidence": 0.9})
    main(["--images", str(images), "--out", str(out)], detector=detect)
    doc = json.loads(out.read_text())
    assert doc["images"]["a.jpg"]["tvs"][0]["quad"] == predicted_quad([TL, TR, BR, BL])
    assert {"run_id", "git_commit", "git_dirty", "images_sha", "started_at"} <= set(doc["run"])


def test_main_records_when_the_run_finished_and_how_long_it_took(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "a.jpg")
    out = tmp_path / "p.json"
    main(["--images", str(images), "--out", str(out)], detector=detector_returning())
    run = json.loads(out.read_text())["run"]
    assert run["finished_at"] >= run["started_at"]
    assert isinstance(run["runtime_seconds"], float) and run["runtime_seconds"] >= 0


def test_main_records_the_environment(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "a.jpg")
    out = tmp_path / "p.json"
    main(["--images", str(images), "--out", str(out)], detector=detector_returning())
    environment = json.loads(out.read_text())["run"]["environment"]
    assert environment["python"] == platform.python_version()
    assert "numpy" in environment["packages"]


def test_main_only_selects_images_by_name(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "alpha.jpg")
    write_image(images / "beta.jpg")
    out = tmp_path / "predictions.json"
    main(["--images", str(images), "--out", str(out), "--only", "alpha"], detector=detector_returning())
    assert list(json.loads(out.read_text())["images"]) == ["alpha.jpg"]


def test_main_passes_mock_to_the_detector(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "a.jpg")
    seen = []

    def detect(image_path, run_id="", mock=False):
        seen.append(mock)
        return []

    main(["--images", str(images), "--out", str(tmp_path / "p.json"), "--mock"], detector=detect)
    assert seen == [True]


def test_main_output_is_sorted_json_with_a_trailing_newline(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "a.jpg")
    out = tmp_path / "p.json"
    main(["--images", str(images), "--out", str(out)], detector=detector_returning())
    text = out.read_text()
    assert text.endswith("\n")
    assert text == json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n"


def test_main_records_which_images_the_run_selected(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "alpha.jpg")
    write_image(images / "beta.jpg")
    everything, subset = tmp_path / "all.json", tmp_path / "subset.json"
    main(["--images", str(images), "--out", str(everything)], detector=detector_returning())
    main(["--images", str(images), "--out", str(subset), "--only", "alpha"], detector=detector_returning())
    assert json.loads(everything.read_text())["run"]["selected_images"] == ["alpha.jpg", "beta.jpg"]
    assert json.loads(subset.read_text())["run"]["selected_images"] == ["alpha.jpg"]


# ---- retrying failed images at the end of the run ----------------------------

def flaky_detector(failures):
    """Raises GeminiError for the first N calls on each named image, then returns a TV."""
    calls = defaultdict(int)

    def detect(image_path, run_id="", mock=False):
        name = Path(image_path).name
        calls[name] += 1
        if calls[name] <= failures.get(name, 0):
            raise GeminiError("503 overloaded")
        return [{"quad": [TL, TR, BR, BL], "confirm_confidence": 0.9}]

    detect.calls = calls
    return detect


def two_images(tmp_path):
    return [write_image(tmp_path / "a.jpg"), write_image(tmp_path / "b.jpg")]


def build_with_retries(tmp_path, failures, passes, pause=7):
    detect, sleeps = flaky_detector(failures), []
    doc = build_predictions(two_images(tmp_path), detect, {"run_id": "r"}, "r",
                            retry_passes=passes, retry_pause=pause, sleep=sleeps.append)
    return doc, detect, sleeps


def test_an_image_that_failed_is_retried_after_the_rest_have_run(tmp_path):
    doc, detect, sleeps = build_with_retries(tmp_path, {"b.jpg": 1}, passes=2)
    assert doc["images"]["b.jpg"]["status"] == "ok" and len(doc["images"]["b.jpg"]["tvs"]) == 1
    assert (doc["run"]["retried_images"], doc["run"]["retry_passes_used"]) == (["b.jpg"], 1)
    assert sleeps == [7]


def test_images_that_succeeded_are_not_run_again(tmp_path):
    _, detect, _ = build_with_retries(tmp_path, {"b.jpg": 1}, passes=2)
    assert (detect.calls["a.jpg"], detect.calls["b.jpg"]) == (1, 2)


def test_an_image_that_keeps_failing_stops_after_the_last_pass_and_stays_an_error(tmp_path):
    doc, detect, sleeps = build_with_retries(tmp_path, {"b.jpg": 99}, passes=2)
    assert doc["images"]["b.jpg"]["status"] == "error"
    assert detect.calls["b.jpg"] == 3
    assert (doc["run"]["retry_passes_used"], doc["run"]["retried_images"]) == (2, ["b.jpg"])
    assert sleeps == [7, 7]


def test_no_failures_means_no_pause_and_no_retry_record(tmp_path):
    doc, _, sleeps = build_with_retries(tmp_path, {}, passes=2)
    assert sleeps == [] and doc["run"]["retry_passes_used"] == 0 and doc["run"]["retried_images"] == []


def test_zero_retry_passes_disables_retrying(tmp_path):
    doc, detect, sleeps = build_with_retries(tmp_path, {"b.jpg": 1}, passes=0)
    assert doc["images"]["b.jpg"]["status"] == "error" and detect.calls["b.jpg"] == 1 and sleeps == []


def test_an_unreadable_image_is_not_retried(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image")
    detect, sleeps = flaky_detector({}), []
    doc = build_predictions([str(bad)], detect, {"run_id": "r"}, "r", retry_passes=2, retry_pause=7, sleep=sleeps.append)
    assert doc["images"]["bad.jpg"]["status"] == "error" and sleeps == [] and detect.calls["bad.jpg"] == 0


def test_main_retries_failed_images_and_accepts_the_pass_count_and_pause(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "a.jpg")
    out = tmp_path / "p.json"
    main(["--images", str(images), "--out", str(out), "--retry-passes", "1", "--retry-pause", "0"],
         detector=flaky_detector({"a.jpg": 1}))
    doc = json.loads(out.read_text())
    assert doc["images"]["a.jpg"]["status"] == "ok" and doc["run"]["retried_images"] == ["a.jpg"]


def test_main_with_no_retry_passes_leaves_the_failure_in_place(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "a.jpg")
    out = tmp_path / "p.json"
    main(["--images", str(images), "--out", str(out), "--retry-passes", "0"], detector=flaky_detector({"a.jpg": 1}))
    assert json.loads(out.read_text())["images"]["a.jpg"]["status"] == "error"


def test_main_without_out_writes_under_the_results_root_setting(tmp_path, monkeypatch):
    from screen_replacement.settings import RESULTS_ENV

    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "a.jpg")
    monkeypatch.setenv(RESULTS_ENV, str(tmp_path / "store"))
    main(["--images", str(images)], detector=detector_returning())
    (written,) = (tmp_path / "store").glob("*/predictions.json")
    assert json.loads(written.read_text())["run"]["run_id"] == written.parent.name
