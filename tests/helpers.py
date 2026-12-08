"""Builders for ground-truth and predictions documents, so each test states only what it varies."""
import re

EXTERNAL_RESOURCE = re.compile(
    r"""\b(?:src|href|action|poster)\s*=\s*["']\s*(?:https?:)?//"""  # an attribute that points off the page's host
    r"""|<link\b|@import\b"""  # stylesheets and imports
    r"""|url\(\s*["']?\s*(?:https?:)?//"""  # CSS url(...) to another host
    r"""|<script\b[^>]*\bsrc\b""",  # scripts must be inline
    re.IGNORECASE,
)


def assert_no_external_resources(markup):
    """The page loads nothing from outside. A URL written as visible text (an error message, a note) is fine."""
    found = EXTERNAL_RESOURCE.search(markup)
    assert found is None, f"external resource: {found.group(0)}"


def rectangle(x0, y0, x1, y1):
    """Axis-aligned quad as TL, TR, BR, BL."""
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def ground_truth_tv(quad, truncated=(), occluded=False, reflection=False):
    return {"quad": quad, "truncated": list(truncated), "occluded": occluded, "reflection": reflection}


def ground_truth_for_image(w, h, *tvs):
    return {"image_size": [w, h], "labeled_at": "2026-01-01T00:00:00Z", "tvs": list(tvs)}


def ground_truth_for_skipped_image(w, h):
    return {"image_size": [w, h], "labeled_at": "2026-01-01T00:00:00Z", "skipped": True}


def prediction_for_image(w, h, *quads, status="ok"):
    entry = {"image_size": [w, h], "status": status, "tvs": [{"quad": q, "confidence": 0.9} for q in quads]}
    if status != "ok":
        entry["detail"] = "boom"
    return entry


def predictions_doc(images, selected=None):
    run = {"run_id": "test", "git_commit": "abc1234", "git_dirty": False, "detector": "fake"}
    if selected is not None:
        run["selected_images"] = list(selected)
    return {"schema_version": 1, "run": run, "images": images}
