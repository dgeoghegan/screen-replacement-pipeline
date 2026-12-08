"""Trend charts of the runs: one line chart per metric, drawn as inline SVG.

One line per segment (runs measured the same way), so a relabel or a scorer change starts a new line instead of
looking like an improvement. Official runs are connected; other real runs are hollow markers a filter can show.
Mock runs are never plotted. A segment keeps its color whatever the filter, so toggling never repaints a line.
"""
import html
import json
import math

MAX_SLOTS = 8
OTHER_SLOT = MAX_SLOTS + 1
PALETTE = {  # slot: (light, dark); the reference categorical palette, in its fixed order
    1: ("#2a78d6", "#3987e5"), 2: ("#eb6834", "#d95926"), 3: ("#1baf7a", "#199e70"), 4: ("#eda100", "#c98500"),
    5: ("#e87ba4", "#d55181"), 6: ("#008300", "#008300"), 7: ("#6250d6", "#9085e9"), 8: ("#e34948", "#e66767"),
    OTHER_SLOT: ("#898781", "#898781"),
}
METRICS = (
    ("mean_iou", "Mean IoU"),
    ("success@0.5", "IoU ≥ 0.5"),
    ("success@0.75", "IoU ≥ 0.75"),
    ("success@0.9", "IoU ≥ 0.9"),
    ("success@0.95", "IoU ≥ 0.95"),
    ("success@0.99", "IoU ≥ 0.99"),
)
EXPERIMENT_CHANGES = {"detector", "params", "prompts", "weights", "environment"}  # a bare commit change is not one

WIDTH, HEIGHT = 760, 300
LEFT, RIGHT, TOP, BOTTOM = 52, 64, 18, 46
PLOT_LEFT, PLOT_RIGHT, PLOT_TOP, PLOT_BOTTOM = LEFT, WIDTH - RIGHT, TOP, HEIGHT - BOTTOM
MIN_HIT_WIDTH = 24
LABEL_WIDTH, LABEL_HEIGHT = 46, 14
MIN_SPAN = 0.3


# ---- values and scales ---------------------------------------------------------

def metric_value(run, metric):
    headline = run["headline"]
    if metric == "mean_iou":
        return headline.get("mean_iou")
    if not headline.get("tvs"):
        return None
    return headline.get("success", {}).get(metric.split("@", 1)[1], 0) / headline["tvs"]


def plotted_runs(index):
    return [run for run in index["runs"] if not run["mock"]]


def segment_slots(runs):
    slots = {}
    for run in runs:
        if run["segment"] not in slots:
            slots[run["segment"]] = len(slots) + 1 if len(slots) < MAX_SLOTS else OTHER_SLOT
    return slots


def y_range(values):
    """Data range padded a little, never narrower than MIN_SPAN (so noise is not blown up), within [0, 1]."""
    if not values:
        return 0.0, 1.0
    lo, hi = max(0.0, min(values) - 0.1), min(1.0, max(values) + 0.05)
    if hi - lo < MIN_SPAN:
        spread = (MIN_SPAN - (hi - lo)) / 2
        lo, hi = max(0.0, lo - spread), min(1.0, hi + spread)
    if hi - lo < MIN_SPAN:
        if lo == 0.0:
            hi = min(1.0, MIN_SPAN)
        else:
            lo = max(0.0, hi - MIN_SPAN)
    return lo, hi


def y_ticks(lo, hi):
    span = hi - lo
    step = 0.2 if span > 0.6 else 0.1 if span > 0.3 + 1e-9 else 0.05
    ticks, tick = [], math.ceil(lo / step - 1e-9) * step
    while tick <= hi + 1e-9:
        ticks.append(round(tick, 4))
        tick += step
    return ticks


# ---- the SVG -------------------------------------------------------------------

def attr(value):
    return html.escape(str(value), quote=True)


def stamp(started_at):
    return f"{started_at[:10]} {started_at[11:16]}" if started_at else ""


def tooltip(run, metric_label, value):
    changes = run.get("changed_since_previous")
    if changes is None:
        change_row = "first run in its segment"
    elif not changes:
        change_row = "nothing changed since the previous run"
    else:
        change_row = "changed since previous run: " + ", ".join(changes)
    commit = f"commit {run.get('git_commit')}" + (" (uncommitted changes)" if run.get("git_dirty") else "")
    rows = [stamp(run.get("started_at")), commit, f"segment {run['segment']}", change_row]
    rows += [f"{name} {old} → {new}" for name, (old, new) in (run.get("environment_changes") or {}).items()]
    if not run["official"]:
        rows.append("not official: " + ("uncommitted changes" if run.get("git_dirty") else "errors in the run"))
    return {"run": run["run_id"], "metric": metric_label, "value": f"{value:.3f}", "rows": rows}


def chart_svg(runs, metric, slots):
    label = dict(METRICS)[metric]
    items = [(run, metric_value(run, metric)) for run in runs]
    items = [(run, value) for run, value in items if value is not None]
    if not items:
        return ""
    lo, hi = y_range([value for _, value in items])
    count = len(items)

    def x_of(i):
        return (PLOT_LEFT + PLOT_RIGHT) / 2 if count == 1 else PLOT_LEFT + i * (PLOT_RIGHT - PLOT_LEFT) / (count - 1)

    def y_of(value):
        return PLOT_BOTTOM - (value - lo) / (hi - lo) * (PLOT_BOTTOM - PLOT_TOP)

    parts = [f'<svg class="trend" data-metric="{attr(metric)}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
             f'aria-label="{attr(label)} by run, {count} runs">']
    parts.append('<g class="grid">')
    for tick in y_ticks(lo, hi):
        y = y_of(tick)
        parts.append(f'<line x1="{PLOT_LEFT}" y1="{y:.1f}" x2="{PLOT_RIGHT}" y2="{y:.1f}"/>'
                     f'<text class="tick" x="{PLOT_LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{tick:.2f}</text>')
    parts.append("</g>")
    parts.append(f'<line class="axis" x1="{PLOT_LEFT}" y1="{PLOT_BOTTOM}" x2="{PLOT_RIGHT}" y2="{PLOT_BOTTOM}"/>')
    labelled = sorted({round(i * (count - 1) / (min(5, count) - 1)) for i in range(min(5, count))}) if count > 1 else [0]
    for i in labelled:
        parts.append(f'<text class="tick" x="{x_of(i):.1f}" y="{PLOT_BOTTOM + 16}" text-anchor="middle">'
                     f'{html.escape(stamp(items[i][0].get("started_at")))}</text>')
    parts.append(f'<text class="axis-title" x="{PLOT_LEFT}" y="{PLOT_TOP - 6}">{html.escape(label)}</text>')
    parts.append(f'<text class="axis-title" x="{(PLOT_LEFT + PLOT_RIGHT) / 2}" y="{HEIGHT - 6}" text-anchor="middle">'
                 "runs, oldest → newest</text>")

    official_points = {}
    for i, (run, value) in enumerate(items):
        if run["official"]:
            official_points.setdefault(run["segment"], []).append((x_of(i), y_of(value), value))
    for segment, points in official_points.items():
        if len(points) > 1:
            coords = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
            parts.append(f'<polyline class="line seg-{slots[segment]}" points="{coords}"/>')

    for i, (run, value) in enumerate(items):
        x, y = x_of(i), y_of(value)
        css = ["point", f"seg-{slots[run['segment']]}", "official" if run["official"] else "unofficial"]
        mark = f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="4"/>'
        if EXPERIMENT_CHANGES & set(run.get("changed_since_previous") or []):
            css.append("changed")
            mark = (f'<polygon class="dot" points="{x:.1f},{y - 6:.1f} {x + 6:.1f},{y:.1f} {x:.1f},{y + 6:.1f} '
                    f'{x - 6:.1f},{y:.1f}"/>')
        parts.append(f'<g class="{" ".join(css)}" data-run="{attr(run["folder"])}">'
                     f'<circle class="ring" cx="{x:.1f}" cy="{y:.1f}" r="6.5"/>{mark}</g>')

    kept = []
    for segment, points in official_points.items():
        x, y, value = points[-1]
        if all(abs(x - kx) >= LABEL_WIDTH or abs(y - ky) >= LABEL_HEIGHT for kx, ky in kept):
            kept.append((x, y))
            parts.append(f'<text class="end-label" x="{x + 10:.1f}" y="{y + 4:.1f}">{value:.3f}</text>')

    parts.append(f'<line class="crosshair" x1="0" y1="{PLOT_TOP}" x2="0" y2="{PLOT_BOTTOM}"/>')
    width = max(MIN_HIT_WIDTH, (PLOT_RIGHT - PLOT_LEFT) / (count - 1) if count > 1 else PLOT_RIGHT - PLOT_LEFT)
    for i, (run, value) in enumerate(items):
        tip = json.dumps(tooltip(run, label, value), ensure_ascii=False)
        parts.append(
            f'<a class="hit" href="{attr(run["folder"])}/index.html" data-run="{attr(run["folder"])}" '
            f'data-tip="{attr(tip)}"><rect x="{x_of(i) - width / 2:.1f}" y="{PLOT_TOP}" width="{width:.1f}" '
            f'height="{PLOT_BOTTOM - PLOT_TOP}" fill="transparent"/></a>')
    parts.append("</svg>")
    return "".join(parts)


# ---- the section on the page ----------------------------------------------------

def palette_css():
    light = "".join(f"--series-{slot}: {colors[0]};" for slot, colors in PALETTE.items())
    dark = "".join(f"--series-{slot}: {colors[1]};" for slot, colors in PALETTE.items())
    seg = "".join(f".seg-{slot} {{ --c: var(--series-{slot}); }}" for slot in PALETTE)
    return f"""
.viz-root {{ color-scheme: light; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --text-muted: #898781; --grid: #e1e0d9; --axis: #c3c2b7; {light} }}
@media (prefers-color-scheme: dark) {{
  .viz-root {{ color-scheme: dark; --surface-1: #1a1a19; --text-primary: #f0efec; --text-secondary: #c3c2b7;
    --text-muted: #898781; --grid: #2c2c2a; --axis: #383835; {dark} }}
}}
{seg}
.trends {{ background: var(--surface-1); color: var(--text-primary); border: 1px solid var(--grid);
  border-radius: 8px; padding: 12px 16px 16px; margin: 12px 0 24px; }}
.trends h2 {{ margin: 0 0 8px; }}
.trends .filters {{ display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; margin-bottom: 10px;
  font-size: 0.85rem; color: var(--text-secondary); }}
.trends .chart {{ position: relative; }}
.trend {{ width: 100%; height: auto; display: block; }}
.trend text {{ fill: var(--text-secondary); font: 11px system-ui, sans-serif; }}
.trend .tick {{ fill: var(--text-muted); }}
.trend .grid line {{ stroke: var(--grid); stroke-width: 1; }}
.trend .axis {{ stroke: var(--axis); stroke-width: 1; }}
.trend .line {{ fill: none; stroke: var(--c); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }}
.trend .ring {{ fill: var(--surface-1); }}
.trend .dot {{ fill: var(--c); }}
.trend .unofficial .dot {{ fill: var(--surface-1); stroke: var(--c); stroke-width: 2; }}
.trend .point.unofficial {{ display: none; }}
.trends.show-unofficial .trend .point.unofficial {{ display: inline; }}
.trend .crosshair {{ stroke: var(--axis); stroke-width: 1; display: none; }}
.trend .hit:focus {{ outline: none; }}
.trend .hit:focus rect {{ stroke: var(--axis); stroke-width: 1; }}
.trends .tip {{ position: absolute; top: 4px; pointer-events: none; background: var(--surface-1);
  border: 1px solid var(--axis); border-radius: 6px; padding: 6px 8px; font-size: 0.8rem; max-width: 300px;
  color: var(--text-secondary); }}
.trends .tip[hidden] {{ display: none; }}
.trends .tip strong {{ display: block; font-size: 1rem; color: var(--text-primary); font-weight: 600; }}
.trends .legend {{ list-style: none; display: flex; flex-wrap: wrap; gap: 4px 18px; padding: 0; margin: 8px 0; font-size: 0.85rem; }}
.trends .key {{ display: inline-block; width: 16px; height: 2px; background: var(--c); vertical-align: middle; margin-right: 6px; }}
.trends .note {{ font-size: 0.8rem; color: var(--text-secondary); margin: 4px 0; }}
.trends table {{ font-size: 0.85rem; }}
"""


SCRIPT = """
(function () {
  const root = document.querySelector(".trends");
  const tip = root.querySelector(".tip");
  function show(metric) {
    root.querySelectorAll(".chart").forEach((chart) => { chart.hidden = chart.dataset.metric !== metric; });
  }
  root.querySelectorAll('input[name="metric"]').forEach((input) => {
    input.addEventListener("change", () => show(input.value));
  });
  root.querySelector("#show-unofficial").addEventListener("change", (event) => {
    root.classList.toggle("show-unofficial", event.target.checked);
  });
  function reveal(hit) {
    const chart = hit.closest(".chart");
    const rect = hit.querySelector("rect");
    const box = rect.getBoundingClientRect();
    const frame = chart.getBoundingClientRect();
    const data = JSON.parse(hit.dataset.tip);
    const cross = chart.querySelector(".crosshair");
    const middle = parseFloat(rect.getAttribute("x")) + parseFloat(rect.getAttribute("width")) / 2;
    cross.setAttribute("x1", middle);
    cross.setAttribute("x2", middle);
    cross.style.display = "block";
    const value = document.createElement("strong");
    value.textContent = data.value + "  " + data.metric;
    const lines = data.rows.map((row) => {
      const line = document.createElement("div");
      line.textContent = row;
      return line;
    });
    const title = document.createElement("div");
    title.textContent = data.run;
    tip.replaceChildren(value, title, ...lines);
    chart.appendChild(tip);
    tip.hidden = false;
    const left = box.left - frame.left + box.width / 2 + 14;
    tip.style.left = Math.min(left, frame.width - tip.offsetWidth - 4) + "px";
  }
  function hide() {
    tip.hidden = true;
    root.querySelectorAll(".crosshair").forEach((line) => { line.style.display = "none"; });
  }
  root.addEventListener("pointerover", (event) => { const hit = event.target.closest("a.hit"); if (hit) reveal(hit); });
  root.addEventListener("focusin", (event) => { const hit = event.target.closest("a.hit"); if (hit) reveal(hit); });
  root.addEventListener("pointerleave", hide);
  root.addEventListener("focusout", hide);
})();
"""


def legend(runs, slots):
    if len(slots) < 2:
        return ""
    items = []
    for segment, slot in slots.items():
        members = [run for run in runs if run["segment"] == segment]
        official = sum(run["official"] for run in members)
        items.append(f'<li class="seg-{slot}"><span class="key"></span>segment {html.escape(segment)} · '
                     f'from {html.escape(stamp(members[0].get("started_at")))} · {official} official runs</li>')
    return f'<ul class="legend">{"".join(items)}</ul>'


def table_view(runs, slots):
    header = "".join(f"<th>{html.escape(label)}</th>" for _, label in METRICS)
    rows = []
    for run in runs:
        cells = "".join(
            f"<td>{'n/a' if (v := metric_value(run, key)) is None else f'{v:.3f}'}</td>" for key, _ in METRICS)
        rows.append(f"<tr><td>{html.escape(run['run_id'])}</td><td>{html.escape(run['segment'])}</td>"
                    f"<td>{'official' if run['official'] else 'not official'}</td>{cells}</tr>")
    return (f"<details><summary>Table view</summary><table><thead><tr><th>Run</th><th>Segment</th><th></th>{header}"
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></details>')


def trend_section(index):
    runs = plotted_runs(index)
    mock_count = sum(run["mock"] for run in index["runs"])
    if not runs:
        return (f'<section class="trends viz-root"><style>{palette_css()}</style><h2>Trends</h2>'
                "<p>No real runs to plot yet. Run <code>make eval</code>.</p></section>")
    slots = segment_slots(runs)
    radios = "".join(
        f'<label><input type="radio" name="metric" value="{attr(key)}"{" checked" if i == 0 else ""}> '
        f"{html.escape(label)}</label>" for i, (key, label) in enumerate(METRICS))
    filters = (f'<div class="filters">{radios}<label><input type="checkbox" id="show-unofficial"> '
               "Show non-official runs</label></div>")
    charts = "".join(
        f'<div class="chart" data-metric="{attr(key)}"{"" if i == 0 else " hidden"}>{chart_svg(runs, key, slots)}</div>'
        for i, (key, _) in enumerate(METRICS))
    notes = ['<p class="note">◆ marks a run where prompts, weights, parameters, detector or libraries changed since the '
             "previous run in its segment. Hover or focus a run for what changed; click it to open the run.</p>"]
    if not any(run["official"] for run in runs):
        notes.insert(0, '<p class="note">No official runs yet: none of the real runs is both committed and complete. '
                        "Tick Show non-official runs to see them.</p>")
    if mock_count:
        notes.append(f'<p class="note">{mock_count} mock run{"s are" if mock_count > 1 else " is"} not plotted.</p>')
    return (f'<section class="trends viz-root"><style>{palette_css()}</style><h2>Trends</h2>{filters}'
            f'{charts}<div class="tip" hidden></div>{legend(runs, slots)}{"".join(notes)}'
            f"{table_view(runs, slots)}<script>{SCRIPT}</script></section>")
