"""Runs the whole pipeline in mock mode.

Mock mode ignores the image and returns canned Gemini responses, so this checks that the pieces are wired
together (ingest, detect, refine, replace, save, log), not that screens are found correctly.
"""
import json
import sys

import cv2
import numpy as np


def run_pipeline(tmp_path, monkeypatch, photo_names, *extra_args):
    """Runs run.main() in mock mode on synthetic photos; returns the output folder."""
    from screen_replacement import run  # imported here so a broken import fails the test, not collection

    monkeypatch.chdir(tmp_path)  # run.py reads assets/ and writes logs/ relative to the working directory
    (tmp_path / "assets").mkdir()
    cv2.imwrite(str(tmp_path / "assets" / "replacement.jpg"), np.full((90, 160, 3), (40, 120, 220), np.uint8))

    photos = tmp_path / "photos"
    photos.mkdir()
    gradient = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (480, 1))
    for name in photo_names:
        cv2.imwrite(str(photos / name), cv2.merge([gradient, gradient[::-1], gradient]))

    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run", "--input_dir", str(photos), "--output_dir", str(out), "--mock", *extra_args])
    run.main()
    return out


def logged_results(tmp_path):
    rows = [json.loads(line) for line in (tmp_path / "logs" / "image_results.jsonl").read_text().splitlines()]
    return sorted((r["image"], r["status"]) for r in rows)


def test_pipeline_runs_end_to_end_with_canned_responses(tmp_path, monkeypatch):
    out = run_pipeline(tmp_path, monkeypatch, ["room.jpg"])
    assert [p.name for p in out.iterdir()] == ["room_replaced.jpg"]
    assert logged_results(tmp_path) == [("room.jpg", "success")]


def test_only_processes_images_whose_name_contains_the_text(tmp_path, monkeypatch):
    out = run_pipeline(tmp_path, monkeypatch, ["kitchen.jpg", "living_room.jpg"], "--only", "living")
    assert [p.name for p in out.iterdir()] == ["living_room_replaced.jpg"]
    assert logged_results(tmp_path) == [("living_room.jpg", "success")]
