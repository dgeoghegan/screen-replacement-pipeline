"""Specification for keeping each run's crop and debug images.

The detector writes them to a shared folder (<source root>/<image stem>/...) that every run overwrites.
detect.py copies the files an image's detection just wrote into the run's own folder, as downscaled previews.
"""
import json
import os
import time

import cv2
import numpy as np

from screen_replacement.detection.detect import build_predictions, main, save_previews


def write_jpg(path, width=400, height=300):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((height, width, 3), 120, np.uint8))
    return path


# ---- save_previews ----------------------------------------------------------

def test_an_image_with_no_files_gets_no_previews(tmp_path):
    assert save_previews("room", time.time() - 5, tmp_path / "run" / "crops", tmp_path / "nothing-here") == []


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
