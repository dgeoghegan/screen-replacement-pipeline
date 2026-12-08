"""Run the detector over a folder of images and write predictions.json, the input to scoring.

Usage: python -m screen_replacement.detection.detect --images dataset/images [--only TEXT] [--mock]
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2

import screen_replacement.prompts as prompts_package
from screen_replacement.geometry import order_quad
from screen_replacement.ingestion import discover_images
from screen_replacement.llm.gemini import GeminiError
from screen_replacement.replacement.processor import CROP_DIR
from screen_replacement.settings import results_root

SCHEMA_VERSION = 1
DETECTOR_NAME = "yolo+gemini"
UNREADABLE = "cannot read image"
RETRY_PASSES = 2
RETRY_PAUSE_SECONDS = 30
PREVIEW_MAX_WIDTH = 1600
PREVIEW_JPEG_QUALITY = 85
PREVIEW_EXTENSIONS = {".jpg", ".jpeg", ".png"}
TRACKED_PACKAGES = ("torch", "ultralytics", "opencv-python", "numpy", "google-genai")


def predicted_quad(quad):
    """Float corners ordered TL, TR, BR, BL, whatever order or type the detector produced."""
    return [[round(float(x), 2), round(float(y), 2)] for x, y in order_quad(quad)]


def predict_image(image_path, detect, run_id, mock=False):
    """One image's prediction entry. Only GeminiError becomes an error status; other exceptions are bugs."""
    img = cv2.imread(image_path)
    if img is None:
        return {"image_size": None, "status": "error", "detail": UNREADABLE, "tvs": []}
    height, width = img.shape[:2]
    entry = {"image_size": [width, height], "status": "ok", "tvs": []}
    try:
        detections = detect(image_path, run_id=run_id, mock=mock)
    except GeminiError as error:
        return {**entry, "status": "error", "detail": str(error)}
    entry["tvs"] = [
        {
            "quad": predicted_quad(d["quad"]),
            "confidence": d.get("confirm_confidence", d.get("tv_confidence")),
            "bbox": d.get("bbox"),
            "detector_confidence": d.get("tv_confidence"),
            "reasoning": d.get("reasoning"),
        }
        for d in detections if d.get("quad")
    ]
    return entry


def write_preview(source, destination):
    """Copy an image, scaled down to PREVIEW_MAX_WIDTH when it is wider (debug images are as big as the photo)."""
    img = cv2.imread(str(source))
    if img is None or img.shape[1] <= PREVIEW_MAX_WIDTH:
        shutil.copy2(source, destination)
        return
    height, width = img.shape[:2]
    size = (PREVIEW_MAX_WIDTH, round(height * PREVIEW_MAX_WIDTH / width))
    cv2.imwrite(str(destination), cv2.resize(img, size, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY])


def save_previews(stem, since, artifacts_dir, source_root=CROP_DIR):
    """Keep this run's copy of the images the detector just wrote for `stem`.

    The detector writes them to a folder shared by every run, which the next run overwrites. Only files written
    since `since` are copied, so leftovers from earlier runs are not mistaken for this one's. Returns their paths
    relative to the run folder.
    """
    source = Path(source_root) / stem
    if not source.is_dir():
        return []
    artifacts_dir = Path(artifacts_dir)
    names = []
    for path in sorted(source.iterdir()):
        if path.suffix.lower() not in PREVIEW_EXTENSIONS or path.stat().st_mtime < since:
            continue
        (artifacts_dir / stem).mkdir(parents=True, exist_ok=True)
        write_preview(path, artifacts_dir / stem / path.name)
        names.append(f"{artifacts_dir.name}/{stem}/{path.name}")
    return names


def build_predictions(image_paths, detect, run, run_id, mock=False, retry_passes=0, retry_pause=0, sleep=time.sleep,
                      artifacts_dir=None, crops_root=CROP_DIR):
    """Predict every image, then give the images that failed (Gemini errors) further passes after a pause."""
    images = {}
    total = len(image_paths)
    paths = {Path(p).name: p for p in image_paths}

    def predict(name, label):
        since = time.time()
        images[name] = predict_image(paths[name], detect, run_id, mock)
        if artifacts_dir is not None:
            images[name]["artifacts"] = save_previews(Path(name).stem, since, artifacts_dir, crops_root)
        outcome = images[name].get("detail") or f"{len(images[name]['tvs'])} TV(s)"
        print(f"{label} {name}: {images[name]['status']}, {outcome}")

    for index, name in enumerate(paths, 1):
        predict(name, f"[{index}/{total}]")

    retried, passes_used = [], 0
    for number in range(1, retry_passes + 1):
        failed = [n for n, e in images.items() if e["status"] == "error" and e.get("detail") != UNREADABLE]
        if not failed:
            break
        passes_used = number
        print(f"retry pass {number}/{retry_passes}: {len(failed)} image(s) after {retry_pause}s")
        sleep(retry_pause)
        for name in failed:
            predict(name, f"[retry {number}]")
            if name not in retried:
                retried.append(name)
    run["retry_passes_used"], run["retried_images"] = passes_used, retried
    return {"schema_version": SCHEMA_VERSION, "run": run, "images": images}


def hash_files(paths):
    """One digest over the names and contents of the files, independent of argument order."""
    digest = hashlib.sha256()
    for path in sorted(map(Path, paths), key=lambda p: p.name):
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).hexdigest().encode() + b"\n")
    return digest.hexdigest()


def git_state():
    """(commit, dirty) of the working tree. Dirty ignores untracked files, which would always flag scratch files."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, False
    return commit, bool(status.strip())


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_info(requirements=Path("requirements.txt")):
    """What the run executed on: library versions can shift results without any change to our code."""
    return {
        "python": platform.python_version(),
        "requirements_sha": hash_files([requirements]) if Path(requirements).exists() else None,
        "packages": {name: package_version(name) for name in TRACKED_PACKAGES},
    }


def real_detector():
    """The production detector with its settings and weights path. Imported lazily: it loads torch."""
    from screen_replacement.detection import detector
    from screen_replacement.llm import gemini
    settings = {
        "confirm_threshold": detector.CONFIRM_THRESHOLD,
        "bbox_padding_pix": detector.BBOX_PADDING_PIX,
        "max_retries": detector.MAX_RETRIES,
        "yolo_confidence": detector.YOLO_CONFIDENCE,
        "yolo_model": detector.YOLO_MODEL_PATH,
        "gemini_model": gemini.GEMINI_MODEL,
    }
    return detector.detect_tvs, settings, Path(detector.YOLO_MODEL_PATH)


def main(argv=None, detector=None, crops_root=CROP_DIR):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", required=True, help="directory of images")
    ap.add_argument("--out", type=Path, help="default: results/<run_id>/predictions.json")
    ap.add_argument("--only", help="only images whose filename contains this text")
    ap.add_argument("--mock", action="store_true", help="canned Gemini responses; checks wiring, not accuracy")
    ap.add_argument("--retry-passes", type=int, default=RETRY_PASSES,
                    help="extra passes over images that failed with a Gemini error (default %(default)s)")
    ap.add_argument("--retry-pause", type=float, default=RETRY_PAUSE_SECONDS,
                    help="seconds to wait before each extra pass (default %(default)s)")
    args = ap.parse_args(argv)

    started = datetime.now(UTC)
    run_id = started.strftime("%Y%m%dT%H%M%S")
    paths = discover_images(args.images, only=args.only)
    detect, settings, weights = real_detector() if detector is None else (detector, {}, None)
    commit, dirty = git_state()
    prompt_files = sorted(Path(prompts_package.__file__).parent.glob("*.txt"))
    run = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "detector": DETECTOR_NAME,
        "detector_params": settings,
        "mock": args.mock,
        "prompts_sha": hash_files(prompt_files),
        "weights_sha": hash_files([weights]) if weights and weights.exists() else None,
        "selected_images": [Path(p).name for p in paths],
        "images_sha": hash_files(paths),
        "environment": environment_info(),
    }

    out = args.out or results_root() / run_id / "predictions.json"
    doc = build_predictions(paths, detect, run, run_id, args.mock, args.retry_passes, args.retry_pause,
                            artifacts_dir=out.parent / "crops", crops_root=crops_root)
    finished = datetime.now(UTC)
    run["finished_at"] = finished.isoformat()
    run["runtime_seconds"] = round((finished - started).total_seconds(), 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
