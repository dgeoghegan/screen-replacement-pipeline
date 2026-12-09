"""Specification for reporting/trends.py: a line chart per metric over the runs, drawn as inline SVG.

One line per segment (runs measured the same way). Official runs are connected; other real runs are drawn as
unconnected hollow markers that a filter shows or hides. Mock runs are never plotted. Colors follow the segment, in a
fixed order, so toggling the filter never repaints a line.
"""
import json
import math
import xml.etree.ElementTree as ET

import pytest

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

NO_TVS = dict(tvs=0, mean_iou=None, success={})


@pytest.mark.parametrize("a_run, metric, expected", [
    pytest.param(run("a", mean_iou=0.873), "mean_iou", 0.873, id="mean IoU is read from the headline"),
    pytest.param(run("a", tvs=4, success={"0.9": 3}), "success@0.9", 0.75, id="a success rate is count / labeled TVs"),
    pytest.param(run("a", tvs=4, success={}), "success@0.9", 0.0, id="a missing threshold counts as zero successes"),
    pytest.param(run("a", **NO_TVS), "mean_iou", None, id="no labeled TVs: no mean IoU"),
    pytest.param(run("a", **NO_TVS), "success@0.5", None, id="no labeled TVs: no success rate"),
])
def test_metric_value(a_run, metric, expected):
    assert metric_value(a_run, metric) == expected


# ---- which runs, which colors -------------------------------------------------

def test_mock_runs_are_not_plotted_and_the_rest_keep_their_order():
    runs = [run("a"), run("m", mock=True), run("b", official=False)]
    index = {"runs": runs}
    assert [r["folder"] for r in plotted_runs(index)] == ["a", "b"]


@pytest.mark.parametrize("runs", [
    pytest.param([run("a", segment="x"), run("b", segment="y"), run("c", segment="x")], id="in order of first appearance"),
    pytest.param([run("a", segment="x"), run("b", segment="y", official=False)], id="whether or not a run is official"),
])
def test_segments_get_slots_in_order_of_first_appearance(runs):
    assert segment_slots(runs) == {"x": 1, "y": 2}


def test_segments_past_the_palette_share_the_other_slot():
    runs = [run(str(i), segment=f"s{i}") for i in range(MAX_SLOTS + 2)]
    slots = segment_slots(runs)
    assert [slots[f"s{i}"] for i in range(MAX_SLOTS)] == list(range(1, MAX_SLOTS + 1))
    assert slots[f"s{MAX_SLOTS}"] == slots[f"s{MAX_SLOTS + 1}"] == OTHER_SLOT


# ---- scales -------------------------------------------------------------------

@pytest.mark.parametrize("values", [
    pytest.param([0.80, 0.95], id="data spanning 0.15 is padded"),
    pytest.param([0.90, 0.91], id="data spanning 0.01 gets the minimum span, so noise is not exaggerated"),
])
def test_y_range_pads_the_data_never_narrower_than_the_minimum_span_and_within_zero_and_one(values):
    lo, hi = y_range(values)
    assert (lo, hi) == (pytest.approx(0.70), pytest.approx(1.0))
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

def test_runs_are_drawn_left_to_right_in_run_order_and_higher_values_higher_up():
    runs = [run("a", mean_iou=0.80), run("b", mean_iou=0.95, minute=1), run("c", mean_iou=0.85, minute=2)]
    points = points_of(chart_svg(runs, "mean_iou", SLOTS))
    xs, ys = [center(p)[0] for p in points], [center(p)[1] for p in points]
    assert len(points) == 3 and xs == sorted(xs) and len(set(xs)) == 3
    assert sorted(range(3), key=lambda i: ys[i]) == [1, 2, 0]  # smaller y is higher: 0.95, then 0.85, then 0.80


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


def test_tooltip_rows_carry_the_flags_and_survive_markup_in_values():
    hit = find_all(parse(chart_svg([run("a", commit="<b>", dirty=True)], "mean_iou", SLOTS)), "a", "hit")[0]
    rows = " ".join(json.loads(hit.get("data-tip"))["rows"])
    assert "<b>" in rows and "uncommitted" in rows


def runs_whose_line_ends_nearly_touch():
    # enough runs that the last two points sit closer together than a label is wide, at nearly the same height
    count = math.ceil((PLOT_RIGHT - PLOT_LEFT) / (LABEL_WIDTH / 2)) + 2
    runs = [run(str(i), mean_iou=0.900, minute=i) for i in range(count - 2)]
    return runs + [run("x", mean_iou=0.900, minute=count - 2), run("y", mean_iou=0.905, segment="s2", minute=count - 1)]


def runs_whose_line_ends_are_far_apart():
    return [run("a", mean_iou=0.80), run("b", mean_iou=0.80, minute=1),
            run("c", mean_iou=0.90, segment="s2", minute=2), run("d", mean_iou=0.90, segment="s2", minute=3)]


@pytest.mark.parametrize("make_runs, labels", [
    pytest.param(runs_whose_line_ends_nearly_touch, ["0.900"],
                 id="overlapping labels: the later one is dropped, the earlier one kept"),
    pytest.param(runs_whose_line_ends_are_far_apart, ["0.800", "0.900"], id="labels far apart: both kept"),
])
def test_end_labels_that_would_overlap_are_dropped(make_runs, labels):
    runs = make_runs()
    root = parse(chart_svg(runs, "mean_iou", SLOTS))
    assert len(find_all(root, "g", "point")) == len(runs)  # every run is drawn; only labels are dropped
    assert [t.text for t in find_all(root, "text", "end-label")] == labels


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


# ---- the section on the page -------------------------------------------------

def index_of(*runs):
    return {"runs": list(runs)}


def section(*runs):
    return trend_section(index_of(*runs))


@pytest.mark.parametrize("runs, shows_legend", [
    pytest.param([run("a", segment="aaaa1111"), run("b", segment="bbbb2222", minute=1)], True,
                 id="several segments: a legend naming each"),
    pytest.param([run("a"), run("b", minute=1)], False, id="one series: no legend box"),
])
def test_a_legend_appears_only_when_there_are_several_segments(runs, shows_legend):
    html = section(*runs)
    assert ('class="legend"' in html) is shows_legend
    if shows_legend:
        assert all(run_["segment"] in html for run_ in runs)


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


@pytest.mark.parametrize("runs, note_shown", [
    pytest.param([run("a", official=False), run("b", official=False, minute=1)], True, id="no official run: the note appears"),
    pytest.param([run("a"), run("b", official=False, minute=1)], False, id="an official run exists: no note"),
])
def test_the_no_official_runs_note_appears_only_when_no_run_is_official(runs, note_shown):
    assert ("No official runs yet" in section(*runs)) is note_shown


def test_with_no_real_runs_the_section_says_so():
    assert "No real runs to plot yet" in section(run("m", mock=True))
    assert "No real runs to plot yet" in trend_section({"runs": []})
