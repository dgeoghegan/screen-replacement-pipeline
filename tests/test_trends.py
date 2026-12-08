"""Specification for reporting/trends.py: a line chart per metric over the runs, drawn as inline SVG.

One line per segment (runs measured the same way). Official runs are connected; other real runs are drawn as
unconnected hollow markers that a filter shows or hides. Mock runs are never plotted. Colors follow the segment, in a
fixed order, so toggling the filter never repaints a line.
"""
import json
import math
import re
import xml.etree.ElementTree as ET

import pytest
from helpers import assert_no_external_resources

from screen_replacement.reporting.trends import (
    LABEL_WIDTH,
    MAX_SLOTS,
    METRICS,
    OTHER_SLOT,
    PLOT_LEFT,
    PLOT_RIGHT,
    chart_svg,
    metric_value,
    plotted_runs,
    segment_slots,
    trend_section,
    y_range,
    y_ticks,
)


def run(folder, mean_iou=0.9, minute=0, segment="s1", official=True, mock=False, tvs=4, success=None,
        changed=None, environment_changes=None, commit="c1", dirty=False, complete=True, day=8):
    entry = {
        "folder": folder, "run_id": f"id-{folder}", "started_at": f"2026-12-{day:02d}T00:{minute:02d}:00+00:00",
        "git_commit": commit, "git_dirty": dirty, "mock": mock, "segment": segment, "official": official,
        "complete": complete,
        "headline": {"tvs": tvs, "mean_iou": mean_iou, "errors": 0, "matched": tvs, "missed": 0,
                     "false_positives": 0,
                     "success": success if success is not None else {"0.5": tvs, "0.75": 3, "0.9": 2, "0.95": 1, "0.99": 0}},
        "changed_since_previous": changed,
    }
    if environment_changes:
        entry["environment_changes"] = environment_changes
    return entry


def parse(svg):
    return ET.fromstring(svg)


def classes(element):
    return element.get("class", "").split()


def find_all(root, tag, css_class=None):
    return [e for e in root.iter(tag) if css_class is None or css_class in classes(e)]


def points_of(svg):
    return find_all(parse(svg), "g", "point")


def center(point):
    circle = next(point.iter("circle"))
    return float(circle.get("cx")), float(circle.get("cy"))


SLOTS = {"s1": 1, "s2": 2}


# ---- values ------------------------------------------------------------------

def test_metrics_are_mean_iou_and_the_success_rate_at_each_threshold():
    assert [key for key, _ in METRICS] == ["mean_iou", "success@0.5", "success@0.75", "success@0.9", "success@0.95",
                                          "success@0.99"]


def test_mean_iou_is_read_from_the_headline():
    assert metric_value(run("a", mean_iou=0.873), "mean_iou") == 0.873


def test_a_success_rate_is_the_count_over_the_labeled_tvs():
    assert metric_value(run("a", tvs=4, success={"0.9": 3}), "success@0.9") == 0.75


def test_a_missing_threshold_counts_as_zero_successes():
    assert metric_value(run("a", tvs=4, success={}), "success@0.9") == 0.0


def test_a_run_with_no_labeled_tvs_has_no_value():
    assert metric_value(run("a", tvs=0, mean_iou=None, success={}), "mean_iou") is None
    assert metric_value(run("a", tvs=0, mean_iou=None, success={}), "success@0.5") is None


# ---- which runs, which colors -------------------------------------------------

def test_mock_runs_are_not_plotted_and_the_rest_keep_their_order():
    runs = [run("a"), run("m", mock=True), run("b", official=False)]
    index = {"runs": runs}
    assert [r["folder"] for r in plotted_runs(index)] == ["a", "b"]


def test_segments_get_slots_in_order_of_first_appearance():
    runs = [run("a", segment="x"), run("b", segment="y"), run("c", segment="x")]
    assert segment_slots(runs) == {"x": 1, "y": 2}


def test_slots_do_not_depend_on_whether_a_run_is_official():
    only_unofficial_second = [run("a", segment="x"), run("b", segment="y", official=False)]
    assert segment_slots(only_unofficial_second) == {"x": 1, "y": 2}


def test_segments_past_the_palette_share_the_other_slot():
    runs = [run(str(i), segment=f"s{i}") for i in range(MAX_SLOTS + 2)]
    slots = segment_slots(runs)
    assert [slots[f"s{i}"] for i in range(MAX_SLOTS)] == list(range(1, MAX_SLOTS + 1))
    assert slots[f"s{MAX_SLOTS}"] == slots[f"s{MAX_SLOTS + 1}"] == OTHER_SLOT


# ---- scales -------------------------------------------------------------------

def test_y_range_pads_the_data_and_stays_within_zero_and_one():
    lo, hi = y_range([0.80, 0.95])
    assert lo == pytest.approx(0.70) and hi == pytest.approx(1.0)


def test_y_range_has_a_minimum_span_so_noise_is_not_exaggerated():
    lo, hi = y_range([0.90, 0.91])
    assert hi - lo >= 0.3 - 1e-9 and 0 <= lo and hi <= 1.0


def test_y_range_of_one_value_and_of_nothing():
    lo, hi = y_range([0.5])
    assert lo < 0.5 < hi
    assert y_range([]) == (0.0, 1.0)


def test_y_ticks_step_with_the_span():
    assert y_ticks(0.0, 1.0) == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert y_ticks(0.5, 1.0) == pytest.approx([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    assert y_ticks(0.8, 1.0) == pytest.approx([0.8, 0.85, 0.9, 0.95, 1.0])


# ---- the chart ----------------------------------------------------------------

def test_the_chart_is_well_formed_svg_for_the_metric():
    svg = chart_svg([run("a"), run("b", minute=1)], "mean_iou", SLOTS)
    root = parse(svg)
    assert root.tag == "svg" and root.get("data-metric") == "mean_iou" and root.get("role") == "img"
    assert "Mean IoU" in root.get("aria-label")


def test_each_run_is_a_point_ordered_left_to_right_by_run_order():
    points = points_of(chart_svg([run("a"), run("b", minute=1), run("c", minute=2)], "mean_iou", SLOTS))
    xs = [center(p)[0] for p in points]
    assert len(points) == 3 and xs == sorted(xs) and len(set(xs)) == 3


def test_a_higher_value_is_drawn_higher_on_the_chart():
    points = points_of(chart_svg([run("low", mean_iou=0.80), run("high", mean_iou=0.95, minute=1)], "mean_iou", SLOTS))
    assert center(points[1])[1] < center(points[0])[1]  # smaller y is higher in SVG


def test_runs_without_a_value_for_the_metric_are_left_out():
    runs = [run("a"), run("none", tvs=0, mean_iou=None, success={}, minute=1)]
    assert len(points_of(chart_svg(runs, "mean_iou", SLOTS))) == 1


def test_official_runs_are_connected_by_a_line_per_segment():
    runs = [run("a"), run("b", minute=1), run("c", segment="s2", minute=2), run("d", segment="s2", minute=3)]
    lines = find_all(parse(chart_svg(runs, "mean_iou", SLOTS)), "polyline")
    assert len(lines) == 2
    assert {c for line in lines for c in classes(line) if c.startswith("seg-")} == {"seg-1", "seg-2"}


def test_a_segment_with_one_official_run_has_no_line():
    assert find_all(parse(chart_svg([run("a")], "mean_iou", SLOTS)), "polyline") == []


def test_other_runs_are_hollow_unconnected_markers_that_a_filter_can_hide():
    runs = [run("a"), run("b", minute=1), run("c", minute=2, official=False)]
    root = parse(chart_svg(runs, "mean_iou", SLOTS))
    unofficial = [p for p in find_all(root, "g", "point") if "unofficial" in classes(p)]
    assert len(unofficial) == 1
    line_points = find_all(root, "polyline")[0].get("points").split()
    assert len(line_points) == 2  # only the two official runs


def test_a_run_whose_experiment_variables_changed_is_marked_differently():
    runs = [run("a"), run("b", minute=1, changed=["commit"]), run("c", minute=2, changed=["commit", "prompts"])]
    points = points_of(chart_svg(runs, "mean_iou", SLOTS))
    assert ["changed" in classes(p) for p in points] == [False, False, True]


def test_each_run_has_a_wide_link_to_its_page_carrying_the_tooltip_text():
    runs = [run("a"), run("b", minute=1, changed=["commit", "prompts"], commit="def5678",
                          environment_changes={"numpy": ["2.0.2", "2.1.0"]})]
    hits = find_all(parse(chart_svg(runs, "mean_iou", SLOTS)), "a", "hit")
    assert [h.get("href") for h in hits] == ["a/index.html", "b/index.html"]
    assert all(float(h.find("rect").get("width")) >= 24 for h in hits)
    tip = json.loads(hits[1].get("data-tip"))
    assert tip["run"] == "id-b" and tip["value"] == "0.900" and tip["metric"] == "Mean IoU"
    joined = " ".join(tip["rows"])
    assert "def5678" in joined and "commit, prompts" in joined and "numpy 2.0.2 → 2.1.0" in joined


def test_a_first_run_in_its_segment_says_so_in_the_tooltip():
    hit = find_all(parse(chart_svg([run("a", changed=None)], "mean_iou", SLOTS)), "a", "hit")[0]
    assert "first run in its segment" in " ".join(json.loads(hit.get("data-tip"))["rows"])


def test_tooltip_rows_carry_the_flags_and_survive_markup_in_values():
    hit = find_all(parse(chart_svg([run("a", commit="<b>", dirty=True)], "mean_iou", SLOTS)), "a", "hit")[0]
    rows = " ".join(json.loads(hit.get("data-tip"))["rows"])
    assert "<b>" in rows and "uncommitted" in rows


def test_the_end_of_each_line_is_labeled_with_its_value():
    runs = [run("a", mean_iou=0.80), run("b", mean_iou=0.91, minute=1)]
    labels = find_all(parse(chart_svg(runs, "mean_iou", SLOTS)), "text", "end-label")
    assert [t.text for t in labels] == ["0.910"]


def test_an_end_label_that_would_overlap_an_earlier_one_is_dropped_and_the_earlier_one_kept():
    # enough runs that the last two points sit closer together than a label is wide, at nearly the same height
    count = math.ceil((PLOT_RIGHT - PLOT_LEFT) / (LABEL_WIDTH / 2)) + 2
    runs = [run(str(i), mean_iou=0.900, minute=i) for i in range(count - 2)]
    runs += [run("x", mean_iou=0.900, minute=count - 2), run("y", mean_iou=0.905, segment="s2", minute=count - 1)]
    root = parse(chart_svg(runs, "mean_iou", SLOTS))
    assert len(find_all(root, "g", "point")) == count  # the second line's end point is drawn
    assert [t.text for t in find_all(root, "text", "end-label")] == ["0.900"]  # its label is the one dropped


def test_end_labels_of_lines_that_end_far_apart_are_both_kept():
    runs = [run("a", mean_iou=0.80), run("b", mean_iou=0.80, minute=1),
            run("c", mean_iou=0.90, segment="s2", minute=2), run("d", mean_iou=0.90, segment="s2", minute=3)]
    assert len(find_all(parse(chart_svg(runs, "mean_iou", SLOTS)), "text", "end-label")) == 2


def test_the_axes_have_tick_labels_and_a_title():
    root = parse(chart_svg([run("a", mean_iou=0.85), run("b", mean_iou=0.95, minute=1)], "mean_iou", SLOTS))
    ticks = [t.text for t in find_all(root, "text", "tick")]
    assert "0.90" in ticks
    titles = " ".join(t.text for t in find_all(root, "text", "axis-title"))
    assert "Mean IoU" in titles and "oldest" in titles


def test_the_x_axis_is_labeled_with_the_first_and_last_run_date_in_order():
    runs = [run("a", day=7), run("b", day=8, minute=5)]
    ticks = [t.text for t in find_all(parse(chart_svg(runs, "mean_iou", SLOTS)), "text", "tick")]
    dates = [t for t in ticks if t.startswith("2026-")]
    assert dates[0].startswith("2026-12-07") and dates[-1].startswith("2026-12-08")


def test_a_chart_with_nothing_to_plot_is_empty():
    assert chart_svg([], "mean_iou", SLOTS) == ""
    assert chart_svg([run("a", tvs=0, mean_iou=None, success={})], "mean_iou", SLOTS) == ""


def test_a_single_run_draws_without_dividing_by_zero():
    assert len(points_of(chart_svg([run("a")], "mean_iou", SLOTS))) == 1


def test_the_chart_loads_nothing_from_outside():
    svg = chart_svg([run("a"), run("b", minute=1)], "mean_iou", SLOTS)
    assert_no_external_resources(svg)
    assert "<script" not in svg


# ---- the section on the page -------------------------------------------------

def index_of(*runs):
    return {"runs": list(runs)}


def section(*runs):
    return trend_section(index_of(*runs))


def test_one_filter_row_chooses_the_metric_and_whether_to_show_non_official_runs():
    html = section(run("a"), run("b", minute=1))
    assert html.count('<input type="radio" name="metric"') == len(METRICS)
    assert html.count('<input type="checkbox" id="show-unofficial"') == 1
    assert html.index('<input type="radio" name="metric"') < html.index("<svg")


def test_there_is_one_chart_per_metric():
    html = section(run("a"), run("b", minute=1))
    for key, _ in METRICS:
        assert f'data-metric="{key}"' in html


def test_a_legend_names_each_segment_when_there_are_several():
    html = section(run("a", segment="aaaa1111"), run("b", segment="bbbb2222", minute=1))
    assert "aaaa1111" in html and "bbbb2222" in html and 'class="legend"' in html


def test_a_single_series_gets_no_legend_box():
    assert 'class="legend"' not in section(run("a"), run("b", minute=1))


def test_a_note_explains_the_changed_marker():
    assert re.search(r'<p class="note">◆', section(run("a"), run("b", segment="s2", minute=1)))


def test_a_table_view_lists_every_plotted_run_with_every_metric():
    html = section(run("a", mean_iou=0.873), run("b", minute=1, official=False))
    assert "<details" in html and "Table view" in html
    assert html.count("<tr") >= 3 and "0.873" in html
    for _, label in METRICS:
        assert label in html


def test_mock_runs_are_counted_but_not_plotted():
    html = section(run("a"), run("m", mock=True, minute=1), run("n", mock=True, minute=2))
    assert "2 mock runs are not plotted" in html
    assert "id-m" not in html


def test_when_no_run_is_official_the_section_says_how_to_see_the_others():
    html = section(run("a", official=False), run("b", official=False, minute=1))
    assert "No official runs yet" in html and "Show non-official runs" in html


def test_the_no_official_runs_note_is_absent_when_there_are_official_runs():
    assert "No official runs yet" not in section(run("a"), run("b", official=False, minute=1))


def test_with_no_real_runs_the_section_says_so():
    assert "No real runs to plot yet" in section(run("m", mock=True))
    assert "No real runs to plot yet" in trend_section({"runs": []})


def palette_in(css):
    return dict(re.findall(r"--series-(\d+): (#[0-9a-f]{6});", css))


def light_and_dark_css():
    html = section(run("a"), run("b", segment="s2", minute=1))
    light, dark = html.split("prefers-color-scheme: dark", 1)
    return light, dark


def test_every_series_slot_has_a_color_in_light_and_in_dark_mode():
    light, dark = light_and_dark_css()
    expected = {str(slot) for slot in range(1, OTHER_SLOT + 1)}
    assert set(palette_in(light)) == expected and set(palette_in(dark)) == expected


# The reference categorical palette from the dataviz skill, validated for color-blind separation and contrast.
# Changing a value here means re-running its validator, so this is a deliberate lock.
REFERENCE_PALETTE = {
    "light": {"1": "#2a78d6", "2": "#eb6834", "3": "#1baf7a", "4": "#eda100", "5": "#e87ba4", "6": "#008300",
              "7": "#6250d6", "8": "#e34948", "9": "#898781"},
    "dark": {"1": "#3987e5", "2": "#d95926", "3": "#199e70", "4": "#c98500", "5": "#d55181", "6": "#008300",
             "7": "#9085e9", "8": "#e66767", "9": "#898781"},
}


def test_the_palette_is_the_validated_reference_palette():
    light, dark = light_and_dark_css()
    assert palette_in(light) == REFERENCE_PALETTE["light"]
    assert palette_in(dark) == REFERENCE_PALETTE["dark"]


def test_the_tooltip_script_writes_text_not_markup():
    html = section(run("a"), run("b", minute=1))
    assert "textContent" in html and "innerHTML" not in html


def test_the_section_loads_nothing_from_outside():
    assert_no_external_resources(section(run("a"), run("b", minute=1)))
