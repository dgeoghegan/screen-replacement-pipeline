"""Specification for keeping each run's crop and debug images.

The detector writes them to a shared folder (<source root>/<image stem>/...) that every run overwrites.
detect.py copies the files an image's detection just wrote into the run's own folder, as downscaled previews.
"""
import json
import os
import time

import cv2
import numpy as np

from screen_replacement.detection.detect import PREVIEW_MAX_WIDTH, build_predictions, main, save_previews


def write_jpg(path, width=400, height=300):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((height, width, 3), 120, np.uint8))
    return path


def age(path, seconds):
    old = time.time() - seconds
    os.utime(path, (old, old))


# ---- save_previews ----------------------------------------------------------

def test_files_written_since_the_start_are_copied_under_the_image_name(tmp_path):
    source, crops = tmp_path / "tmp-crops", tmp_path / "run" / "crops"
    write_jpg(source / "room" / "room_yolo_debug.jpg")
    names = save_previews("room", time.time() - 5, crops, source)
    assert names == ["crops/room/room_yolo_debug.jpg"]
    assert (crops / "room" / "room_yolo_debug.jpg").exists()


def test_files_from_an_earlier_run_are_not_copied(tmp_path):
    source, crops = tmp_path / "tmp-crops", tmp_path / "run" / "crops"
    old = write_jpg(source / "room" / "room_old.jpg")
    write_jpg(source / "room" / "room_new.jpg")
    age(old, 3600)
    assert save_previews("room", time.time() - 60, crops, source) == ["crops/room/room_new.jpg"]


def test_wide_images_are_scaled_down_keeping_their_proportions(tmp_path):
    source, crops = tmp_path / "tmp-crops", tmp_path / "run" / "crops"
    write_jpg(source / "room" / "big.jpg", width=PREVIEW_MAX_WIDTH * 2, height=PREVIEW_MAX_WIDTH)
    save_previews("room", time.time() - 5, crops, source)
    height, width = cv2.imread(str(crops / "room" / "big.jpg")).shape[:2]
    assert (width, height) == (PREVIEW_MAX_WIDTH, PREVIEW_MAX_WIDTH // 2)


def test_small_images_keep_their_size(tmp_path):
    source, crops = tmp_path / "tmp-crops", tmp_path / "run" / "crops"
    write_jpg(source / "room" / "small.jpg", width=400, height=300)
    save_previews("room", time.time() - 5, crops, source)
    assert cv2.imread(str(crops / "room" / "small.jpg")).shape[:2] == (300, 400)


def test_other_images_and_other_file_types_are_not_copied(tmp_path):
    source, crops = tmp_path / "tmp-crops", tmp_path / "run" / "crops"
    write_jpg(source / "other" / "other_debug.jpg")
    (source / "room").mkdir(parents=True)
    (source / "room" / "notes.txt").write_text("x")
    assert save_previews("room", time.time() - 5, crops, source) == []
    assert not (crops / "other").exists()


def test_an_image_with_no_files_gets_no_previews(tmp_path):
    assert save_previews("room", time.time() - 5, tmp_path / "run" / "crops", tmp_path / "nothing-here") == []


def test_the_names_come_back_sorted(tmp_path):
    source, crops = tmp_path / "tmp-crops", tmp_path / "run" / "crops"
    for name in ("b.jpg", "a.jpg", "c.jpg"):
        write_jpg(source / "room" / name)
    assert save_previews("room", time.time() - 5, crops, source) == [f"crops/room/{n}" for n in ("a.jpg", "b.jpg", "c.jpg")]


# ---- wired into the run -------------------------------------------------------

def fake_detector_writing_crops(source):
    """Like the real detector: leaves its debug images in <source>/<stem>/ and returns one TV."""
    def detect(image_path, run_id="", mock=False):
        stem = os.path.basename(image_path).rsplit(".", 1)[0]
        write_jpg(source / stem / f"{stem}_highlighted_0.jpg")
        return [{"quad": [[100, 100], [300, 100], [300, 200], [100, 200]], "confirm_confidence": 0.9}]
    return detect


def make_image(path):
    write_jpg(path, width=640, height=480)
    return str(path)


def test_build_predictions_copies_each_images_files_and_lists_them(tmp_path):
    source, run_dir = tmp_path / "tmp-crops", tmp_path / "run"
    paths = [make_image(tmp_path / "a.jpg"), make_image(tmp_path / "b.jpg")]
    doc = build_predictions(paths, fake_detector_writing_crops(source), {"run_id": "r"}, "r",
                            artifacts_dir=run_dir / "crops", crops_root=source)
    assert doc["images"]["a.jpg"]["artifacts"] == ["crops/a/a_highlighted_0.jpg"]
    assert (run_dir / "crops" / "b" / "b_highlighted_0.jpg").exists()


def test_without_an_artifacts_folder_nothing_is_copied_or_listed(tmp_path):
    source = tmp_path / "tmp-crops"
    doc = build_predictions([make_image(tmp_path / "a.jpg")], fake_detector_writing_crops(source), {"run_id": "r"}, "r")
    assert "artifacts" not in doc["images"]["a.jpg"]


def test_a_second_run_keeps_the_first_runs_previews(tmp_path):
    source = tmp_path / "tmp-crops"
    paths = [make_image(tmp_path / "a.jpg")]
    for run_name in ("run1", "run2"):
        build_predictions(paths, fake_detector_writing_crops(source), {"run_id": run_name}, run_name,
                          artifacts_dir=tmp_path / run_name / "crops", crops_root=source)
    assert (tmp_path / "run1" / "crops" / "a" / "a_highlighted_0.jpg").exists()
    assert (tmp_path / "run2" / "crops" / "a" / "a_highlighted_0.jpg").exists()


def test_main_keeps_previews_inside_the_runs_folder(tmp_path):
    source, images = tmp_path / "tmp-crops", tmp_path / "images"
    make_image(images / "a.jpg")
    out = tmp_path / "results" / "20261208T000000" / "predictions.json"
    main(["--images", str(images), "--out", str(out)], detector=fake_detector_writing_crops(source), crops_root=source)
    assert (out.parent / "crops" / "a" / "a_highlighted_0.jpg").exists()
    assert json.loads(out.read_text())["images"]["a.jpg"]["artifacts"] == ["crops/a/a_highlighted_0.jpg"]
