"""Specification for detection/detect.py: run a detector over images and write predictions.json.

The detector is injected, so these tests need no YOLO weights, Gemini key or network.
"""
import json

import cv2
import numpy as np
import pytest

from screen_replacement.detection.detect import (
    build_predictions,
    git_state,
    hash_files,
    main,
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
        "tvs": [{"quad": predicted_quad([TL, TR, BR, BL]), "confidence": 0.93}],
    }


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


def test_git_state_reports_a_commit_and_a_dirty_flag():
    commit, dirty = git_state()
    assert isinstance(dirty, bool)
    assert commit is None or (len(commit) == 40 and set(commit) <= set("0123456789abcdef"))


# ---- build_predictions -----------------------------------------------------

def test_build_predictions_keys_images_by_filename(tmp_path):
    paths = [write_image(tmp_path / "a.jpg"), write_image(tmp_path / "b.jpg")]
    doc = build_predictions(paths, detector_returning(), {"run_id": "r"}, run_id="r")
    assert doc["schema_version"] == 1
    assert doc["run"] == {"run_id": "r"}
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
