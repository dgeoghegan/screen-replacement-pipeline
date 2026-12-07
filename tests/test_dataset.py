"""The committed dataset must be well formed; the checks themselves are specified in test_dataset_checks.py."""
import json
from pathlib import Path

from screen_replacement.dataset.checks import problems_in_attribution, problems_in_ground_truth
from PIL import Image

DATASET = Path(__file__).resolve().parent.parent / "dataset"
IMAGES = DATASET / "images"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXIF_ORIENTATION = 0x0112
TRANSPOSING_ORIENTATIONS = {5, 6, 7, 8}  # these swap width and height


def size_as_loaded_by_opencv(path):
    """[width, height] after EXIF rotation, which is what cv2.imread returns and what the labeler recorded."""
    with Image.open(path) as image:
        width, height = image.size
        if image.getexif().get(EXIF_ORIENTATION) in TRANSPOSING_ORIENTATIONS:
            width, height = height, width
    return [width, height]


def image_sizes():
    return {p.name: size_as_loaded_by_opencv(p) for p in sorted(IMAGES.iterdir())
            if p.suffix.lower() in IMAGE_EXTENSIONS}


def assert_no_problems(problems):
    assert not problems, "\n" + "\n".join(problems)


def test_ground_truth_is_well_formed():
    ground_truth = json.loads((DATASET / "ground_truth.json").read_text())
    assert_no_problems(problems_in_ground_truth(ground_truth, image_sizes()))


def test_attribution_is_well_formed():
    attribution = json.loads((DATASET / "attribution.json").read_text())
    assert_no_problems(problems_in_attribution(attribution, image_sizes()))
