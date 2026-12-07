"""Runs the whole pipeline in mock mode.

Mock mode ignores the image and returns canned Gemini responses, so this checks that the pieces are wired
together (ingest, detect, refine, replace, save, log), not that screens are found correctly.
"""
import json
import sys

import cv2
import numpy as np


def test_pipeline_runs_end_to_end_with_canned_responses(tmp_path, monkeypatch):
    from screen_replacement import run  # imported here so a broken import fails this test, not collection

    monkeypatch.chdir(tmp_path)  # run.py reads assets/ and writes logs/ relative to the working directory
    (tmp_path / "assets").mkdir()
    cv2.imwrite(str(tmp_path / "assets" / "replacement.jpg"), np.full((90, 160, 3), (40, 120, 220), np.uint8))

    photos = tmp_path / "photos"
    photos.mkdir()
    gradient = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (480, 1))
    cv2.imwrite(str(photos / "room.jpg"), cv2.merge([gradient, gradient[::-1], gradient]))

    monkeypatch.setattr(sys, "argv", ["run", "--input_dir", str(photos), "--output_dir", str(tmp_path / "out"), "--mock"])
    run.main()

    assert [p.name for p in (tmp_path / "out").iterdir()] == ["room_replaced.jpg"]
    rows = [json.loads(line) for line in (tmp_path / "logs" / "image_results.jsonl").read_text().splitlines()]
    assert [(r["image"], r["status"]) for r in rows] == [("room.jpg", "success")]
