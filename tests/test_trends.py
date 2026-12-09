"""Specification for reporting/trends.py: a line chart per metric over the runs, drawn as inline SVG.

One line per segment (runs measured the same way). Official runs are connected; other real runs are drawn as
unconnected hollow markers that a filter shows or hides. Mock runs are never plotted. Colors follow the segment, in a
fixed order, so toggling the filter never repaints a line.
"""
import json
import xml.etree.ElementTree as ET

import pytest

from screen_replacement.reporting.trends import (
    chart_svg,
    metric_value,
    plotted_runs,
    trend_section,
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


# ---- scales -------------------------------------------------------------------

# ---- the chart ----------------------------------------------------------------

def test_official_runs_are_connected_by_a_line_per_segment():
    runs = [run("a"), run("b", minute=1), run("c", segment="s2", minute=2), run("d", segment="s2", minute=3)]
    lines = find_all(parse(chart_svg(runs, "mean_iou", SLOTS)), "polyline")
    assert len(lines) == 2
    assert {c for line in lines for c in classes(line) if c.startswith("seg-")} == {"seg-1", "seg-2"}
    assert find_all(parse(chart_svg([run("a")], "mean_iou", SLOTS)), "polyline") == []  # one run: nothing to connect


def test_tooltip_rows_carry_the_flags_and_survive_markup_in_values():
    hit = find_all(parse(chart_svg([run("a", commit="<b>", dirty=True)], "mean_iou", SLOTS)), "a", "hit")[0]
    rows = " ".join(json.loads(hit.get("data-tip"))["rows"])
    assert "<b>" in rows and "uncommitted" in rows


def test_a_single_run_draws_without_dividing_by_zero():
    assert len(points_of(chart_svg([run("a")], "mean_iou", SLOTS))) == 1


# ---- the section on the page -------------------------------------------------

def index_of(*runs):
    return {"runs": list(runs)}


def section(*runs):
    return trend_section(index_of(*runs))

