"""Score a predictions.json against ground truth.

Knows nothing about how screens were detected; it only compares quads. Quads are TL, TR, BR, BL in original-image
pixels and may extend past the image, so overlap is measured on the visible part only.

Usage: python -m screen_replacement.scoring.score --predictions results/<run_id>/predictions.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from screen_replacement.geometry import truncated_sides, visible_iou

# Bump when what the numbers mean changes: thresholds, matching, or the geometry in geometry.py.
# Runs with different versions are not comparable.
SCORER_VERSION = 1
THRESHOLDS = (0.5, 0.75, 0.9, 0.95, 0.99)
MATCH_MIN_IOU = 0.1  # below this a prediction and a label are not considered the same TV
FLOAT_SLACK = 1e-9
ERRORS_SHOWN = 5
CATEGORIES = ("truncated", "occluded", "reflection", "multi_tv")


def ground_truth_sha(ground_truth):
    """Hash of the labels. Ignores when they were saved, so re-saving an unchanged label is not a new dataset."""
    labels = {name: {k: v for k, v in entry.items() if k != "labeled_at"} for name, entry in ground_truth.items()}
    return hashlib.sha256(json.dumps(labels, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def match_tvs(true_quads, predicted_quads, width, height):
    """One-to-one pairs (true index, predicted index, iou) with the best total overlap, gated by MATCH_MIN_IOU."""
    if not true_quads or not predicted_quads:
        return []
    ious = np.array([[visible_iou(t, p, width, height) for p in predicted_quads] for t in true_quads])
    ious[ious < MATCH_MIN_IOU] = 0.0
    rows, cols = linear_sum_assignment(ious, maximize=True)
    return [(int(r), int(c), float(ious[r, c])) for r, c in zip(rows, cols) if ious[r, c] > 0]


def new_tally():
    return {"tvs": 0, "success": {str(t): 0 for t in THRESHOLDS}}


def add_to_tally(tally, iou):
    tally["tvs"] += 1
    for threshold in THRESHOLDS:
        if iou >= threshold - FLOAT_SLACK:
            tally["success"][str(threshold)] += 1


def image_problem(true_entry, predicted_entry):
    if predicted_entry is None:
        return "missing from predictions"
    if predicted_entry.get("status") != "ok":
        return f"detector error: {predicted_entry.get('detail', predicted_entry.get('status'))}"
    if list(predicted_entry["image_size"]) != list(true_entry["image_size"]):
        return "image size differs from ground truth"
    return None


def score(ground_truth, predictions):
    selected = predictions["run"].get("selected_images") if "run" in predictions else None
    if selected is not None:  # a run on a subset is scored on that subset; older runs without the list on everything
        ground_truth = {name: entry for name, entry in ground_truth.items() if name in set(selected)}
    predicted_images = predictions.get("images", {})
    headline = new_tally()
    categories = {name: new_tally() for name in CATEGORIES}
    report = {
        "scorer_version": SCORER_VERSION,
        "gt_sha": ground_truth_sha(ground_truth),
        "match_min_iou": MATCH_MIN_IOU,
        "thresholds": list(THRESHOLDS),
        "matched": 0,
        "missed": 0,
        "false_positives": 0,
        "per_image": {},
        "no_tv": {"images": 0, "correct": 0},
        "truncation": {"tvs": 0, "agree": 0},
        "errors": [],
        "unlabeled_predictions": sorted(set(predicted_images) - set(ground_truth)),
        "matches": [],
    }
    iou_total = 0.0

    for name in sorted(ground_truth):
        true_entry = ground_truth[name]
        if true_entry.get("skipped"):
            continue
        predicted_entry = predicted_images.get(name)
        if image_problem(true_entry, predicted_entry):
            report["errors"].append(name)
            continue

        width, height = true_entry["image_size"]
        true_tvs = true_entry["tvs"]
        predicted_quads = [tv["quad"] for tv in predicted_entry["tvs"]]
        pairs = match_tvs([tv["quad"] for tv in true_tvs], predicted_quads, width, height)
        iou_by_true_index = {t: iou for t, _, iou in pairs}
        predicted_by_true_index = {t: p for t, p, _ in pairs}

        report["matched"] += len(pairs)
        report["false_positives"] += len(predicted_quads) - len(pairs)
        report["matches"] += [{"image": name, "gt": t, "pred": p, "iou": iou} for t, p, iou in pairs]
        if not true_tvs:
            report["no_tv"]["images"] += 1
            report["no_tv"]["correct"] += not predicted_quads

        real_tv_count = sum(not tv.get("reflection") for tv in true_tvs)
        image_ious, reflection_ious = [], []
        for index, tv in enumerate(true_tvs):
            iou = iou_by_true_index.get(index, 0.0)
            if tv.get("reflection"):
                add_to_tally(categories["reflection"], iou)
                reflection_ious.append(iou)
                continue
            image_ious.append(iou)
            add_to_tally(headline, iou)
            iou_total += iou
            if tv.get("truncated"):
                add_to_tally(categories["truncated"], iou)
                report["truncation"]["tvs"] += 1
                if index in predicted_by_true_index:
                    predicted_sides = truncated_sides(predicted_quads[predicted_by_true_index[index]], width, height)
                    report["truncation"]["agree"] += set(predicted_sides) == set(tv["truncated"])
            if tv.get("occluded"):
                add_to_tally(categories["occluded"], iou)
            if real_tv_count >= 2:
                add_to_tally(categories["multi_tv"], iou)
        report["missed"] += image_ious.count(0.0)
        report["per_image"][name] = {
            "ious": image_ious,
            "reflection_ious": reflection_ious,
            "missed": image_ious.count(0.0),
            "false_positives": len(predicted_quads) - len(pairs),
        }

    report.update(headline)
    report["mean_iou"] = iou_total / headline["tvs"] if headline["tvs"] else None
    report["categories"] = categories
    return report


def fraction(count, total):
    return f"{count}/{total} ({100 * count / total:.1f}%)" if total else f"{count}/{total} (n/a)"


def format_summary(report):
    lines = [
        f"TVs scored: {report['tvs']}   matched: {report['matched']}   "
        f"false positives: {report['false_positives']}   errors: {len(report['errors'])}",
    ]
    lines += [f"IoU >= {t}: {fraction(report['success'][str(t)], report['tvs'])}" for t in THRESHOLDS]
    lines.append("mean IoU: " + (f"{report['mean_iou']:.3f}" if report["mean_iou"] is not None else "n/a"))
    lines.append(f"no-TV images: {report['no_tv']['correct']}/{report['no_tv']['images']} correct")
    lines.append(f"truncated TVs whose cut-off sides were predicted: "
                 f"{report['truncation']['agree']}/{report['truncation']['tvs']}")
    lines.append("by category (reflections are not in the headline numbers):")
    for name, tally in report["categories"].items():
        lines.append(f"  {name}: {tally['tvs']} TVs; IoU >= 0.5 {fraction(tally['success']['0.5'], tally['tvs'])}; "
                     f"IoU >= 0.9 {fraction(tally['success']['0.9'], tally['tvs'])}")
    lines.append(f"ground truth {report['gt_sha'][:12]}, scorer version {report['scorer_version']}")
    if report["errors"]:
        shown, hidden = report["errors"][:ERRORS_SHOWN], len(report["errors"]) - ERRORS_SHOWN
        lines.append("images left out because of errors: " + ", ".join(shown) + (f" (+{hidden} more)" if hidden > 0 else ""))
    if report["unlabeled_predictions"]:
        lines.append("predictions for unlabeled images (ignored): " + ", ".join(report["unlabeled_predictions"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--ground-truth", type=Path, default=Path("dataset/ground_truth.json"))
    ap.add_argument("--out", type=Path, help="default: score.json beside the predictions")
    ap.add_argument("--only", help="only score images whose filename contains this text")
    args = ap.parse_args(argv)

    ground_truth = json.loads(args.ground_truth.read_text())
    if args.only:
        ground_truth = {name: entry for name, entry in ground_truth.items() if args.only in name}
    report = score(ground_truth, json.loads(args.predictions.read_text()))
    out = args.out or args.predictions.parent / "score.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(format_summary(report))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
