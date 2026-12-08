"""Quad geometry shared by the labeler, the dataset checks and the scorer.

Quads are 4x2 arrays (or lists) of (x, y) pixels in image coordinates (y down), ordered TL, TR, BR, BL.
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
    q = np.asarray(q, float)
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


def signed_area(points):
    """Shoelace area; positive when the points run counterclockwise in standard (y up) axes."""
    xs, ys = zip(*points)
    return sum(x0 * y1 - x1 * y0 for x0, y0, x1, y1 in zip(xs, ys, xs[1:] + xs[:1], ys[1:] + ys[:1])) / 2


def polygon_area(points):
    return abs(signed_area(points)) if len(points) >= 3 else 0.0


def clip_polygon(subject, convex_clip):
    """Sutherland-Hodgman: the part of `subject` inside the convex polygon `convex_clip`."""
    clip = [tuple(p) for p in convex_clip]
    if signed_area(clip) < 0:
        clip.reverse()

    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def crossing(p, q, a, b):
        d1, d2 = (q[0] - p[0], q[1] - p[1]), (b[0] - a[0], b[1] - a[1])
        t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / (d1[0] * d2[1] - d1[1] * d2[0])
        return (p[0] + t * d1[0], p[1] + t * d1[1])

    output = [tuple(p) for p in subject]
    for a, b in zip(clip, clip[1:] + clip[:1]):
        if not output:
            break
        previous, output = output, []
        for p, q in zip(previous, previous[1:] + previous[:1]):
            if inside(q, a, b):
                if not inside(p, a, b):
                    output.append(crossing(p, q, a, b))
                output.append(q)
            elif inside(p, a, b):
                output.append(crossing(p, q, a, b))
    return output


def visible_iou(quad_a, quad_b, width, height):
    """IoU of the two quads after clipping both to the image rectangle; 0 when either is entirely outside."""
    frame = [(0, 0), (width, 0), (width, height), (0, height)]
    visible_a, visible_b = clip_polygon(quad_a, frame), clip_polygon(quad_b, frame)
    if len(visible_a) < 3 or len(visible_b) < 3:
        return 0.0
    overlap = polygon_area(clip_polygon(visible_a, visible_b))
    union = polygon_area(visible_a) + polygon_area(visible_b) - overlap
    return overlap / union if union > 0 else 0.0
