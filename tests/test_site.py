"""Specification for reporting/site.py: static HTML pages for the runs and their kept images.

Pages use only relative links and no external resources, so a results folder can be opened from disk, served with
python -m http.server, or copied to a bucket unchanged.
"""
import json
import re

from screen_replacement.reporting.index import build_index
from helpers import assert_no_external_resources

from screen_replacement.reporting.site import (
    build_site,
    main,
    render_index_page,
    render_run_page,
    stage_label,
)

STEM = "room"


def row_of(page, folder):
    """The runs-table row for one run, so assertions cannot be satisfied by text elsewhere on the page."""
    found = re.search(rf'<tr><td><a href="{re.escape(folder)}/index.html">.*?</tr>', page, re.S)
    assert found, f"no row for {folder}"
    return found.group(0)


def changed_cell(row):
    """The 'Changed since previous run' cell: the first muted cell of a runs-table row."""
    return re.search(r'<td class="muted">([^<]*)</td>', row).group(1)


def section_of(page, image_name):
    found = re.search(rf'<section class="image"><h2>{re.escape(image_name)}</h2>.*?</section>', page, re.S)
    assert found, f"no section for {image_name}"
    return found.group(0)


def record_for(images=None, mean_iou=0.912, **run_changes):
    images = images if images is not None else {STEM + ".jpg": {}}
    per_image = {}
    for name, extra in images.items():
        per_image[name] = {"status": "ok", "iou": 0.912, "ious": [0.912], "missed": 0, "false_positives": 0,
                           "gemini_calls": 3, "tokens": {"prompt": 0, "candidates": 0, "total": 1200},
                           "route": {"bbox_source": "yolo", "quad_source": "cv2", "tries": 1, "retries": 0,
                                     "confirm_calls": 1}, **extra}
    return {
        "schema_version": 1,
        "run": {"run_id": "20261208T000000", "started_at": "2026-12-08T00:00:00+00:00", "git_commit": "abc1234",
                "git_dirty": False, "mock": False, "detector": "yolo+gemini", "runtime_seconds": 12.3,
                "images_sha": "i1", "environment": {}, **run_changes},
        "scoring": {"gt_sha": "g1", "scorer_version": 1, "match_min_iou": 0.1, "thresholds": [0.5]},
        "headline": {"tvs": 1, "matched": 1, "missed": 0, "false_positives": 0, "mean_iou": mean_iou,
                     "success": {"0.5": 1, "0.9": 1}, "errors": 0},
        "cost": {"gemini_calls": 3, "tokens": {"prompt": 0, "candidates": 0, "total": 1200}},
        "per_image": per_image,
    }


def predictions_for(artifacts_by_image):
    return {"images": {name: {"artifacts": files} for name, files in artifacts_by_image.items()}}


def crop(name, stem=STEM):
    return f"crops/{stem}/{stem}_{name}.jpg"


# ---- labels for the kept images -----------------------------------------------

def test_stage_labels_describe_what_each_image_shows():
    assert stage_label("room_yolo_debug.jpg", "room") == "YOLO boxes"
    assert stage_label("room_p1_attempt0.jpg", "room") == "crop, try 1"
    assert stage_label("room_p1_attempt2_edges.jpg", "room") == "edges, try 3"
    assert stage_label("room_highlighted_1.jpg", "room") == "quad check, try 2"


def test_an_unrecognised_file_is_labelled_with_its_own_name():
    assert stage_label("mystery.jpg", "room") == "mystery.jpg"


# ---- the run page -------------------------------------------------------------

def test_run_page_shows_the_run_identity_and_headline():
    page = render_run_page(record_for(mean_iou=0.777), predictions_for({}))
    assert "20261208T000000" in page and "abc1234" in page
    assert "0.777" in page and "1200" in page  # the headline mean differs from every per-image IoU


def test_run_page_shows_each_image_with_its_own_iou_and_route():
    page = render_run_page(record_for({"room.jpg": {"iou": 0.321}}, mean_iou=0.777), predictions_for({}))
    section = section_of(page, "room.jpg")
    assert "IoU 0.321" in section and "YOLO box" in section and "OpenCV quad" in section


def test_gemini_routes_are_described():
    route = {"bbox_source": "gemini_fallback", "quad_source": "gemini", "tries": 1, "retries": 0, "confirm_calls": 1}
    page = render_run_page(record_for({"room.jpg": {"route": route}}), predictions_for({}))
    assert "Gemini box" in page and "Gemini quad" in page


def test_an_image_without_a_route_says_so():
    page = render_run_page(record_for({"room.jpg": {"route": None}}), predictions_for({}))
    assert "route unknown" in page


def test_each_kept_image_is_a_lazy_thumbnail_that_can_be_expanded():
    files = [crop("yolo_debug"), crop("highlighted_0")]
    page = render_run_page(record_for(), predictions_for({"room.jpg": files}))
    assert len(re.findall(r"<img ", page)) == 2
    assert 'src="crops/room/room_yolo_debug.jpg"' in page and 'loading="lazy"' in page
    assert 'data-full="crops/room/room_yolo_debug.jpg"' in page
    assert "<dialog" in page


def test_kept_images_are_ordered_by_stage():
    files = [crop("highlighted_0"), crop("p1_attempt0_edges"), crop("yolo_debug"), crop("p1_attempt0")]
    page = render_run_page(record_for(), predictions_for({"room.jpg": files}))
    order = [page.index(label) for label in ("YOLO boxes", "crop, try 1", "edges, try 1", "quad check, try 1")]
    assert order == sorted(order)


def test_an_image_with_no_kept_images_says_so():
    page = render_run_page(record_for(), predictions_for({"room.jpg": []}))
    assert "no images kept" in page and "<img " not in page


def test_a_record_without_per_image_results_still_renders():
    record = record_for()
    del record["per_image"]
    page = render_run_page(record, None)
    assert "20261208T000000" in page and "<section" not in page


def test_a_run_without_predictions_still_renders_without_thumbnails():
    page = render_run_page(record_for(), None)
    assert "room.jpg" in page and "<img " not in page


def test_an_errored_image_shows_its_reason():
    errored = {"room.jpg": {"status": "error", "iou": None, "detail": "503 overloaded", "route": None}}
    page = render_run_page(record_for(errored), predictions_for({}))
    assert "error" in page and "503 overloaded" in page


def test_a_missed_tv_is_visible():
    page = render_run_page(record_for({"room.jpg": {"iou": 0.0, "ious": [0.0], "missed": 1}}), predictions_for({}))
    assert "missed 1" in page


def test_dynamic_text_is_escaped():
    page = render_run_page(record_for({"<script>x</script>.jpg": {}}, git_commit="<b>"), predictions_for({}))
    assert "<script>x</script>" not in page and "&lt;script&gt;" in page and "<b>" not in page


def test_file_names_in_urls_are_quoted():
    files = ["crops/my room/my room #1.jpg"]
    page = render_run_page(record_for({"my room.jpg": {}}), predictions_for({"my room.jpg": files}))
    assert 'src="crops/my%20room/my%20room%20%231.jpg"' in page


def test_page_works_without_external_resources():
    assert_no_external_resources(render_run_page(record_for(), predictions_for({"room.jpg": [crop("yolo_debug")]})))


# ---- the runs page ------------------------------------------------------------

def index_with(tmp_path, *runs):
    for folder, changes in runs:
        (tmp_path / folder).mkdir()
        record = record_for(**changes)
        (tmp_path / folder / "record.json").write_text(json.dumps(record))
    return build_index(tmp_path)


def test_runs_page_links_each_run_by_its_folder(tmp_path):
    page = render_index_page(index_with(tmp_path, ("try", {"run_id": "r-try"})))
    assert 'href="try/index.html"' in page and "r-try" in page


def test_each_run_row_shows_its_own_score_and_flags(tmp_path):
    index = index_with(tmp_path, ("a", {"run_id": "ra"}),
                       ("b", {"run_id": "rb", "mock": True, "mean_iou": 0.555, "started_at": "2026-12-08T01:00:00+00:00"}))
    page = render_index_page(index)
    row_a, row_b = row_of(page, "a"), row_of(page, "b")
    assert 'class="flag official"' in row_a and 'class="flag mock"' not in row_a and "0.912" in row_a
    assert 'class="flag mock"' in row_b and 'class="flag official"' not in row_b and "0.555" in row_b


def test_each_run_row_says_what_changed_since_the_previous_run(tmp_path):
    index = index_with(
        tmp_path, ("a", {"run_id": "ra"}),
        ("b", {"run_id": "rb", "started_at": "2026-12-08T01:00:00+00:00", "git_commit": "def5678"}),
        ("c", {"run_id": "rc", "started_at": "2026-12-08T02:00:00+00:00", "git_commit": "def5678"}))
    page = render_index_page(index)
    assert [changed_cell(row_of(page, folder)) for folder in "abc"] == ["first in its segment", "commit", "nothing"]


def test_the_badges_are_explained_in_a_legend_and_in_tooltips(tmp_path):
    page = render_index_page(index_with(tmp_path, ("a", {"mock": True, "git_dirty": True})))
    for badge in ("official", "mock", "uncommitted", "incomplete"):
        assert re.search(rf"<dt>{badge}</dt><dd>[^<]+</dd>", page)
    assert re.search(r'class="flag mock" title="[^"]+"', page)
    assert re.search(r'class="flag uncommitted" title="[^"]+"', page)


def test_the_segment_and_changes_columns_are_explained_in_the_legend(tmp_path):
    page = render_index_page(index_with(tmp_path, ("a", {})))
    for column in ("Segment", "Changed since previous run"):
        assert re.search(rf"<dt>{column}</dt><dd>[^<]+</dd>", page)


def test_the_legend_is_not_shown_when_there_are_no_runs(tmp_path):
    assert '<dl class="legend">' not in render_index_page(build_index(tmp_path))


def test_runs_page_shows_the_trend_charts_above_the_table(tmp_path):
    page = render_index_page(index_with(tmp_path, ("a", {"run_id": "ra"}),
                                        ("b", {"run_id": "rb", "started_at": "2026-12-08T01:00:00+00:00"})))
    assert 'class="trends viz-root"' in page and "<svg" in page
    assert page.index('class="trends viz-root"') < page.index("<table")


def test_runs_page_lists_skipped_folders(tmp_path):
    (tmp_path / "half").mkdir()
    page = render_index_page(index_with(tmp_path, ("a", {})))
    assert "half" in page and "no record.json" in page


def test_runs_page_with_no_runs_says_so_and_has_no_charts(tmp_path):
    page = render_index_page(build_index(tmp_path))
    assert "No runs yet" in page and "<svg" not in page


def test_runs_page_escapes_dynamic_text(tmp_path):
    page = render_index_page(index_with(tmp_path, ("a", {"run_id": "<i>x</i>"})))
    assert "<i>x</i>" not in page and "&lt;i&gt;" in page


# ---- building the site --------------------------------------------------------

def write_run_folder(root, folder, with_predictions=True, **run_changes):
    (root / folder).mkdir(parents=True)
    (root / folder / "record.json").write_text(json.dumps(record_for(**run_changes)))
    if with_predictions:
        (root / folder / "predictions.json").write_text(json.dumps(predictions_for({"room.jpg": [crop("yolo_debug")]})))


def test_build_site_writes_the_runs_page_the_run_pages_and_the_index(tmp_path):
    write_run_folder(tmp_path, "a")
    build_site(tmp_path)
    assert (tmp_path / "index.html").exists() and (tmp_path / "a" / "index.html").exists()
    assert (tmp_path / "index.json").exists()


def test_run_page_uses_the_kept_images_listed_in_predictions(tmp_path):
    write_run_folder(tmp_path, "a")
    build_site(tmp_path)
    assert 'src="crops/room/room_yolo_debug.jpg"' in (tmp_path / "a" / "index.html").read_text()


def test_a_run_without_predictions_still_gets_a_page(tmp_path):
    write_run_folder(tmp_path, "a", with_predictions=False)
    build_site(tmp_path)
    assert "room.jpg" in (tmp_path / "a" / "index.html").read_text()


def test_folders_without_a_record_get_no_page(tmp_path):
    (tmp_path / "half").mkdir()
    write_run_folder(tmp_path, "a")
    build_site(tmp_path)
    assert not (tmp_path / "half" / "index.html").exists()


def test_main_builds_the_site_and_says_where_to_look(tmp_path, capsys):
    write_run_folder(tmp_path, "a")
    main(["--root", str(tmp_path)])
    assert (tmp_path / "index.html").exists() and "index.html" in capsys.readouterr().out
