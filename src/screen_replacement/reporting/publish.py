"""Copy a finished run folder to a destination and rebuild the destination's index and pages.

Only local directories (plain paths or file:// URLs) for now. The destination is a string so other kinds, such as
s3://, can be added behind the same function: the index only ever lists the destination and reads record.json.

Usage: python -m screen_replacement.reporting.publish --run-dir results/<folder> --to /tmp/site
"""
import argparse
import shutil
from pathlib import Path

from screen_replacement.reporting.site import build_site


def local_path(destination):
    text = str(destination)
    if text.startswith("file://"):
        return Path(text[len("file://"):])
    if "://" in text:
        scheme = text.split("://", 1)[0]
        raise NotImplementedError(f"{scheme}:// destinations are not implemented yet; use a directory or file:// URL")
    return Path(text)


def publish(run_dir, destination):
    run_dir = Path(run_dir)
    if not (run_dir / "record.json").exists():
        raise ValueError(f"{run_dir} has no record.json; build it first (make record)")
    root = local_path(destination)
    published = root / run_dir.name
    shutil.copytree(run_dir, published, dirs_exist_ok=True)
    build_site(root)
    return published


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--to", required=True, help="destination directory or file:// URL")
    args = ap.parse_args(argv)
    print(f"published {publish(args.run_dir, args.to)}")


if __name__ == "__main__":
    main()
