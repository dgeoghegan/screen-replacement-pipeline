"""One self-contained record per run, joined from the run's predictions.json, score.json and the Gemini token log.

Routes and costs come from the token log, which the detector already writes: each row's comment is
"<kind>:<image>", with kinds detect_tv_fallback (YOLO found nothing), classify_tv (one per try),
refine_tv (OpenCV found no quad) and confirm_tv (one per candidate quad).

Usage: python -m screen_replacement.reporting.record --run-dir results/<run_id>
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from screen_replacement.jsonio import write_json

SCHEMA_VERSION = 1


def read_token_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def split_comment(row):
    kind, _, image = row["comment"].partition(":")
    return kind, image


def token_totals(rows):
    return {
        "prompt": sum(r.get("prompt_tokens") or 0 for r in rows),
        "candidates": sum(r.get("candidates_tokens") or 0 for r in rows),
        "total": sum(r.get("total_tokens") or 0 for r in rows),
    }


def cost_of(rows):
    return {"gemini_calls": len(rows), "tokens": token_totals(rows)}


def route_of(rows, has_prediction):
    """How the detector got its answer for one image, as far as the token log can tell. None without any rows."""
    if not rows:
        return None
    counts = defaultdict(int)
    for row in rows:
        counts[split_comment(row)[0]] += 1
    tries = counts["classify_tv"]
    if not has_prediction:
        quad_source = None
    elif counts["refine_tv"] == 0:
        quad_source = "cv2"
    elif tries == 1:
        quad_source = "gemini"
    else:
        quad_source = "unclear"  # a refine call happened, but a later try may have produced the final quad
    return {
        "bbox_source": "gemini_fallback" if counts["detect_tv_fallback"] else "yolo",
        "quad_source": quad_source,
        "tries": tries,
        "retries": max(tries - 1, 0),
        "confirm_calls": counts["confirm_tv"],
    }


def build_record(predictions, report, token_rows):
    run = predictions["run"]
    rows = [r for r in token_rows if r.get("run_id") == run["run_id"]]
    rows_by_image = defaultdict(list)
    for row in rows:
        rows_by_image[split_comment(row)[1]].append(row)
    predicted_images = predictions.get("images", {})

    per_image = {}
    for name, scored in report["per_image"].items():
        image_rows = rows_by_image[name]
        ious = scored["ious"]
        per_image[name] = {
            "status": "ok",
            "iou": sum(ious) / len(ious) if ious else None,
            **scored,
            **cost_of(image_rows),
            "route": route_of(image_rows, bool(predicted_images[name]["tvs"])),
        }
    for name in report["errors"]:
        per_image[name] = {
            "status": "error",
            "detail": predicted_images.get(name, {}).get("detail", "missing from predictions"),
            "iou": None,
            **cost_of(rows_by_image[name]),
            "route": None,
        }

    by_kind = defaultdict(list)
    for row in rows:
        by_kind[split_comment(row)[0]].append(row)
    return {
        "schema_version": SCHEMA_VERSION,
        "run": run,
        "scoring": {key: report[key] for key in ("gt_sha", "scorer_version", "match_min_iou", "thresholds")},
        "headline": {
            "tvs": report["tvs"],
            "matched": report["tvs"] - report["missed"],
            "missed": report["missed"],
            "false_positives": report["false_positives"],
            "mean_iou": report["mean_iou"],
            "success": report["success"],
            "no_tv": report["no_tv"],
            "errors": len(report["errors"]),
            "truncation": report["truncation"],
        },
        "categories": report["categories"],
        "per_image": per_image,
        "cost": {
            **cost_of(rows),
            "by_kind": {kind: {"calls": len(group), "tokens": token_totals(group)["total"]}
                        for kind, group in sorted(by_kind.items())},
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path, help="folder with predictions.json and score.json")
    ap.add_argument("--logs", type=Path, default=Path("logs/token_usage.jsonl"))
    ap.add_argument("--out", type=Path, help="default: record.json in the run folder")
    args = ap.parse_args(argv)

    predictions = json.loads((args.run_dir / "predictions.json").read_text())
    report = json.loads((args.run_dir / "score.json").read_text())
    if "per_image" not in report:
        raise SystemExit("score.json has no per_image results; score the run again with the current scorer (make score)")
    record = build_record(predictions, report, read_token_rows(args.logs))
    out = args.out or args.run_dir / "record.json"
    write_json(out, record)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
