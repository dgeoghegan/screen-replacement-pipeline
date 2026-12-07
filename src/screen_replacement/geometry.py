"""Quad geometry shared by the labeler, the dataset checks and the scorer.

Quads are 4x2 arrays of (x, y) pixels in image coordinates (y down), ordered TL, TR, BR, BL.
"""
import numpy as np

TRUNCATION_TOLERANCE = 2.0  # px past the border before a side counts as truncated


def order_quad(pts):
    """TL, TR, BR, BL regardless of click order or in-plane rotation."""
    p = np.asarray(pts, float)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)


def is_convex(q):
    d = np.roll(q, -1, 0) - q
    d2 = np.roll(d, -1, 0)
    cross = d[:, 0] * d2[:, 1] - d[:, 1] * d2[:, 0]
    return bool(np.all(cross > 0) or np.all(cross < 0))


def truncated_sides(q, w, h):
    sides = []
    if q[:, 0].min() < -TRUNCATION_TOLERANCE:
        sides.append("left")
    if q[:, 0].max() > w + TRUNCATION_TOLERANCE:
        sides.append("right")
    if q[:, 1].min() < -TRUNCATION_TOLERANCE:
        sides.append("top")
    if q[:, 1].max() > h + TRUNCATION_TOLERANCE:
        sides.append("bottom")
    return sides
