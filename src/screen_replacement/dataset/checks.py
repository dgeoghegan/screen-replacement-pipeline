"""Validation of dataset/ground_truth.json and dataset/attribution.json.

Each function returns a list of human-readable problems, empty when the data is well formed.
Inputs are plain data, so the checks can be exercised with made-up examples as well as the real files.
"""
import math

import numpy as np
from screen_replacement.geometry import is_convex, order_quad, truncated_sides

REQUIRED_CREDIT_FIELDS = ("author", "source", "license")
URL_CREDIT_FIELDS = ("author_url", "source_url", "license_url")


# ---- ground truth ----------------------------------------------------------

def problems_in_ground_truth(ground_truth, image_sizes):
    """`image_sizes` maps each existing image's filename to its [width, height] as OpenCV loads it."""
    problems = [f"{name}: labeled but no image file" for name in sorted(set(ground_truth) - set(image_sizes))]
    problems += [f"{name}: image has no ground-truth entry" for name in sorted(set(image_sizes) - set(ground_truth))]
    for name in sorted(set(ground_truth) & set(image_sizes)):
        problems += problems_in_entry(name, ground_truth[name], list(image_sizes[name]))
    return problems


def problems_in_entry(name, entry, image_size):
    problems = []
    if entry.get("image_size") != image_size:
        problems.append(f"{name}: image_size {entry.get('image_size')} differs from the image's {image_size}")
    if entry.get("skipped") is True:
        return problems
    if not isinstance(entry.get("tvs"), list):
        return problems + [f"{name}: has neither tvs nor skipped"]
    for index, tv in enumerate(entry["tvs"]):
        problems += [f"{name} tv {index}: {problem}" for problem in problems_in_tv(tv, image_size)]
    return problems


def is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def problems_in_tv(tv, image_size):
    problems = []
    quad = tv.get("quad")
    if not (isinstance(quad, list) and len(quad) == 4
            and all(isinstance(corner, (list, tuple)) and len(corner) == 2 for corner in quad)):
        problems.append("quad must be 4 [x, y] corners")
    elif not all(is_finite_number(v) for corner in quad for v in corner):
        problems.append("quad corners must be finite numbers")
    else:
        problems += problems_in_quad_geometry(tv, np.array(quad, float), image_size)
    if not isinstance(tv.get("occluded"), bool):
        problems.append("occluded must be true or false")
    if "reflection" in tv and not isinstance(tv["reflection"], bool):
        problems.append("reflection must be true or false")
    return problems


def problems_in_quad_geometry(tv, quad, image_size):
    width, height = image_size
    problems = []
    if not is_convex(quad):
        problems.append("quad is not convex")
    elif order_quad(quad).tolist() != quad.tolist():
        problems.append("quad corners must be stored TL, TR, BR, BL (clockwise from top-left)")
    if not (quad[:, 0].max() > 0 and quad[:, 0].min() < width and quad[:, 1].max() > 0 and quad[:, 1].min() < height):
        problems.append("quad does not overlap the image")
    implied = set(truncated_sides(quad, width, height))
    if not isinstance(tv.get("truncated"), list) or set(tv["truncated"]) != implied:
        problems.append(f"truncated {tv.get('truncated')} disagrees with the corners, which imply {sorted(implied)}")
    return problems


# ---- attribution -----------------------------------------------------------

def problems_in_attribution(attribution, image_names):
    image_names = set(image_names)
    problems = [f"{name}: credited but no image file" for name in sorted(set(attribution) - image_names)]
    problems += [f"{name}: image has no attribution entry" for name in sorted(image_names - set(attribution))]
    for name in sorted(set(attribution) & image_names):
        credit = attribution[name]
        for field in REQUIRED_CREDIT_FIELDS:
            value = credit.get(field)
            if not (isinstance(value, str) and value.strip()):
                problems.append(f"{name}: {field} must be a non-empty string")
        for field in URL_CREDIT_FIELDS:
            if field in credit and not (isinstance(credit[field], str) and credit[field].startswith(("http://", "https://"))):
                problems.append(f"{name}: {field} must be an http(s) URL")
    return problems
