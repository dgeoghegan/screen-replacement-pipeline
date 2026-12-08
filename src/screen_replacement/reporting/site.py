"""Static HTML pages for the runs under a results root: a runs page, and a page per run with the images it kept.

Only relative links and no external resources, so the folder works when opened from disk, served with
python -m http.server, or copied to a bucket unchanged.

Usage: python -m screen_replacement.reporting.site [--root results]
"""
import argparse
import html
import json
import re
from pathlib import Path
from urllib.parse import quote

from screen_replacement.reporting.index import build_index, write_index
from screen_replacement.reporting.trends import trend_section
from screen_replacement.settings import results_root

STYLE = """
:root { --bg: #fafafa; --fg: #1c1c1e; --muted: #6b6b70; --line: #d8d8dc; --accent: #0a5fd8; --bad: #b3261e; --ok: #1d7a3a; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #161618; --fg: #ececef; --muted: #9a9aa2; --line: #333338; --accent: #6aa5ff; --bad: #ff8a80; --ok: #6fd48b; }
}
body { font: 15px/1.45 system-ui, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 16px 16px 48px;
       max-width: 1200px; margin-inline: auto; }
a { color: var(--accent); }
h1 { font-size: 1.4rem; margin: 0.4rem 0; } h2 { font-size: 1.05rem; margin: 0 0 0.2rem; }
.meta, figcaption, td.muted { color: var(--muted); font-size: 0.85rem; }
table { border-collapse: collapse; width: 100%; } th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); }
th { font-size: 0.8rem; color: var(--muted); font-weight: 600; }
.flag { font-size: 0.75rem; border: 1px solid var(--line); border-radius: 4px; padding: 0 5px; margin-right: 3px; }
.official { color: var(--ok); } .warn { color: var(--bad); }
dl.legend { display: grid; grid-template-columns: max-content 1fr; gap: 4px 16px; margin: 6px 0 20px; font-size: 0.9rem; }
dl.legend dt { font-weight: 600; } dl.legend dd { margin: 0; color: var(--muted); }
dl.summary { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px 16px; margin: 12px 0 20px; }
dl.summary div { border-left: 3px solid var(--line); padding-left: 8px; } dt { color: var(--muted); font-size: 0.8rem; } dd { margin: 0; font-size: 1.05rem; }
section.image { border-top: 1px solid var(--line); padding: 12px 0; }
.thumbs { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px; }
figure { margin: 0; } figure img { width: 200px; max-width: 100%; border: 1px solid var(--line); border-radius: 4px; display: block; cursor: zoom-in; }
dialog { max-width: 96vw; max-height: 96vh; padding: 8px; border: 1px solid var(--line); background: var(--bg); }
dialog img { max-width: 92vw; max-height: 88vh; display: block; }
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{style}</style>
</head>
<body>
{body}
</body>
</html>
"""

VIEWER = """
<dialog id="viewer"><div class="big"></div></dialog>
<script>
const viewer = document.getElementById("viewer");
document.addEventListener("click", (event) => {
  const thumb = event.target.closest("[data-full]");
  if (!thumb) return;
  event.preventDefault();
  const big = document.createElement("img");
  big.src = thumb.dataset.full;
  big.alt = thumb.alt;
  viewer.querySelector(".big").replaceChildren(big);
  viewer.showModal();
});
viewer.addEventListener("click", () => viewer.close());
</script>
"""

TRY_STAGES = (  # (pattern on the file name without the image stem, rank, label)
    (re.compile(r"p1_attempt(\d+)_edges"), 2, "edges, try {}"),
    (re.compile(r"p1_attempt(\d+)"), 1, "crop, try {}"),
    (re.compile(r"highlighted_(\d+)"), 3, "quad check, try {}"),
)


BADGE_HELP = {
    "official": "A run you can use in a trend: real (not mock), from committed code, with no image errors.",
    "mock": "Used canned Gemini responses. Checks that the pieces connect, not that TVs are found.",
    "uncommitted": "Ran with uncommitted changes to tracked files, so the commit hash does not fully describe the code.",
    "incomplete": "At least one image ended in an error and was left out of the scoring, "
                  "so the score covers fewer images than the dataset.",
}


def esc(value):
    return html.escape(str(value))


def legend():
    badges = "".join(f"<dt>{esc(name)}</dt><dd>{esc(meaning)}</dd>" for name, meaning in BADGE_HELP.items())
    return (
        '<h2>What the badges mean</h2><dl class="legend">' + badges + "</dl>"
        "<h2>Other columns</h2><dl class=\"legend\">"
        "<dt>Segment</dt><dd>Runs with the same segment id were measured with the same images, labels and scorer, "
        "so their scores can be compared. A different segment means the measuring changed.</dd>"
        "<dt>Changed since previous run</dt><dd>What differs from the previous run in the same segment: commit, "
        "detector, parameters, prompts, weights, or the environment (Python and library versions). It is why a score "
        "may have moved; it never splits a segment.</dd></dl>"
    )


def url(path):
    return quote(str(path))


def stage_of(filename, stem):
    """(sort key, label) for one kept image, so the stages of an image read in the order the detector ran them."""
    base = filename.rsplit(".", 1)[0]
    if base.startswith(f"{stem}_"):
        base = base[len(stem) + 1:]
    if base == "yolo_debug":
        return (-1, 0), "YOLO boxes"
    for pattern, rank, label in TRY_STAGES:
        match = pattern.fullmatch(base)
        if match:
            attempt = int(match.group(1))
            return (attempt, rank), label.format(attempt + 1)
    return (99, 0), filename


def stage_label(filename, stem):
    return stage_of(filename, stem)[1]


def route_label(route):
    if route is None:
        return "route unknown (mock run or no token log)"
    box = "Gemini box" if route["bbox_source"] == "gemini_fallback" else "YOLO box"
    quad = {"cv2": "OpenCV quad", "gemini": "Gemini quad", "unclear": "quad source unclear"}.get(route["quad_source"], "no quad")
    return f"{box} · {quad} · {route['tries']} {'try' if route['tries'] == 1 else 'tries'}"


def number(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def thumbnails(stem, files):
    if not files:
        return '<p class="meta">no images kept</p>'
    figures = []
    for file in sorted(files, key=lambda f: stage_of(Path(f).name, stem)[0]):
        label = stage_label(Path(file).name, stem)
        figures.append(
            f'<figure><a href="{url(file)}"><img src="{url(file)}" data-full="{url(file)}" alt="{esc(label)}" '
            f'loading="lazy"></a><figcaption>{esc(label)}</figcaption></figure>')
    return f'<div class="thumbs">{"".join(figures)}</div>'


def image_section(name, entry, artifacts):
    facts = []
    if entry["status"] == "error":
        facts.append(f'<span class="warn">error: {esc(entry.get("detail", ""))}</span>')
    else:
        facts.append(f"IoU {number(entry['iou'])}")
        if entry.get("missed"):
            facts.append(f'<span class="warn">missed {entry["missed"]}</span>')
        if entry.get("false_positives"):
            facts.append(f'<span class="warn">false positives {entry["false_positives"]}</span>')
    facts.append(esc(route_label(entry.get("route"))))
    facts.append(f"{entry.get('gemini_calls', 0)} Gemini calls, {entry.get('tokens', {}).get('total', 0)} tokens")
    return (f'<section class="image"><h2>{esc(name)}</h2><div class="meta">{" · ".join(facts)}</div>'
            f'{thumbnails(Path(name).stem, artifacts)}</section>')


def render_run_page(record, predictions):
    run, headline, cost = record["run"], record["headline"], record["cost"]
    flags = "".join(f'<span class="flag">{esc(flag)}</span>' for flag, on in
                    (("mock", run.get("mock")), ("uncommitted changes", run.get("git_dirty"))) if on)
    rates = " · ".join(f"IoU ≥ {esc(t)}: {esc(n)}/{esc(headline['tvs'])}" for t, n in headline["success"].items())
    summary = [
        ("Mean IoU", number(headline["mean_iou"])),
        ("TVs found / labeled", f"{headline['matched']} / {headline['tvs']}"),
        ("Missed", headline["missed"]),
        ("False positives", headline["false_positives"]),
        ("Images with errors", headline["errors"]),
        ("Runtime (s)", number(run.get("runtime_seconds"), 1)),
        ("Gemini calls", cost["gemini_calls"]),
        ("Tokens", cost["tokens"]["total"]),
    ]
    stats = "".join(f"<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>" for k, v in summary)
    images = (predictions or {}).get("images", {})
    sections = "".join(image_section(name, entry, images.get(name, {}).get("artifacts", []))
                       for name, entry in sorted(record.get("per_image", {}).items()))
    body = (f'<p><a href="../index.html">All runs</a></p><h1>Run {esc(run["run_id"])}</h1>'
            f'<div class="meta">{esc(run.get("started_at", ""))} · commit {esc(run.get("git_commit"))} · '
            f'{esc(run.get("detector"))} {flags}</div><dl class="summary">{stats}</dl>'
            f'<div class="meta">{rates}</div>{sections}{VIEWER}')
    return PAGE.format(title=f"Run {esc(run['run_id'])}", style=STYLE, body=body)


def render_index_page(index):
    if not index["runs"]:
        body = '<h1>Runs</h1><p>No runs yet. Run <code>make eval</code>.</p>'
    else:
        rows = []
        for run in reversed(index["runs"]):
            headline = run["headline"]
            flags = [("official", "official") if run["official"] else None,
                     ("mock", "mock") if run["mock"] else None,
                     ("uncommitted", "uncommitted") if run["git_dirty"] else None,
                     ("incomplete", "incomplete") if not run["complete"] else None]
            badges = "".join(f'<span class="flag {css}" title="{esc(BADGE_HELP[css])}">{esc(text)}</span>'
                             for css, text in filter(None, flags))
            changed = run["changed_since_previous"]
            changed_text = "first in its segment" if changed is None else (", ".join(changed) or "nothing")
            rows.append(
                f'<tr><td><a href="{url(run["folder"])}/index.html">{esc(run["run_id"])}</a>'
                f'<div class="meta">{esc(run["started_at"] or "")}</div></td>'
                f'<td>{esc(run["git_commit"])}</td><td>{badges}</td><td>{number(headline["mean_iou"])}</td>'
                f'<td>{esc(headline["success"].get("0.5", 0))}/{esc(headline["tvs"])}</td>'
                f'<td>{esc(headline["success"].get("0.9", 0))}/{esc(headline["tvs"])}</td>'
                f'<td>{esc(headline["errors"])}</td><td class="muted">{esc(changed_text)}</td>'
                f'<td class="muted">{esc(run["segment"])}</td></tr>')
        body = ('<h1>Runs</h1><p class="meta">Runs in the same segment were measured the same way (same images, labels '
                'and scorer), so their scores can be compared.</p>' + trend_section(index) +
                '<table><thead><tr><th>Run</th><th>Commit</th><th></th>'
                '<th>Mean IoU</th><th>IoU ≥ 0.5</th><th>IoU ≥ 0.9</th><th>Errors</th><th>Changed since previous run</th>'
                f'<th>Segment</th></tr></thead><tbody>{"".join(rows)}</tbody></table>' + legend())
    if index["skipped"]:
        items = "".join(f"<li>{esc(s['folder'])}: {esc(s['reason'])}</li>" for s in index["skipped"])
        body += f'<h2>Folders that are not runs</h2><ul class="meta">{items}</ul>'
    for warning in index["warnings"]:
        body += f'<p class="warn">{esc(warning)}</p>'
    return PAGE.format(title="Runs", style=STYLE, body=body)


def build_site(root):
    root = Path(root)
    index = build_index(root)
    write_index(root, index)
    for run in index["runs"]:
        folder = root / run["folder"]
        predictions_path = folder / "predictions.json"
        predictions = json.loads(predictions_path.read_text()) if predictions_path.exists() else None
        record = json.loads((folder / "record.json").read_text())
        (folder / "index.html").write_text(render_run_page(record, predictions))
    (root / "index.html").write_text(render_index_page(index))
    return root / "index.html"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="default: the results root setting")
    args = ap.parse_args(argv)
    page = build_site(args.root or results_root())
    print(f"wrote {page} (open it, or run: make serve)")


if __name__ == "__main__":
    main()
