#!/usr/bin/env python3
"""Interactive ground-truth labeler: click the 4 screen corners of each TV.

Quads are stored in original-image pixel coordinates and may lie outside the
photo (TVs cut off by the frame). Label where the picture would appear if the
TV were showing an image: the inner edge of the bezel, extrapolating hidden
corners.
"""
import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

WIN = "label"
MAX_MARGIN = 3.0
DEFAULT_MARGIN = 0.25  # canvas margin per side, as a fraction of image size
MAG_RADIUS, MAG_ZOOM = 24, 4
HIT_PX = 12
TRUNC_TOL = 2.0  # px past the border before a side counts as truncated
MIN_AREA_FRAC = 1e-4
ASPECT_RANGE = (1.2, 2.6)
FALLBACK_FOCAL = 1.2
FLAGS = {"occluded": False, "reflection": False}  # per-TV booleans toggled with o and m
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
GRAY = 128
PT_COLOR, SEL_COLOR = (0, 165, 255), (0, 255, 255)  # BGR: orange placed point, yellow selected
NUDGE = {"j": (-1, 0), "l": (1, 0), "i": (0, -1), "k": (0, 1)}  # moves the last-touched point 1 px (Shift: 5 px)
MIN_FRAME = (860, 340)  # keeps the help text and magnifier visible for small or narrow images
HELP = (
    "click/drag: place/move corner   ijkl: nudge 1px (shift: 5px)   u: undo   r: reset points",
    "Enter: commit TV (no points pending: finish image)   n: no TV   s: skip   q: quit (drops this image)",
    "o: toggle occluded   m: toggle mirror reflection   (edit the pending TV, else the last committed one)",
)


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


def validate(q, w, h):
    if not is_convex(q):
        return "quad is not convex"
    if cv2.contourArea(q.astype(np.float32)) < MIN_AREA_FRAC * w * h:
        return "quad area too small"
    frame = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    if cv2.intersectConvexConvex(q.astype(np.float32), frame)[0] <= 0:
        return "quad is entirely outside the image"
    return None


def truncated_sides(q, w, h):
    sides = []
    if q[:, 0].min() < -TRUNC_TOL:
        sides.append("left")
    if q[:, 0].max() > w + TRUNC_TOL:
        sides.append("right")
    if q[:, 1].min() < -TRUNC_TOL:
        sides.append("top")
    if q[:, 1].max() > h + TRUNC_TOL:
        sides.append("bottom")
    return sides


def aspect_ratio(q, w, h):
    """Width/height of the rectangle that projects to q (Zhang & He, 2007).

    Assumes square pixels and the principal point at the image center. When the
    focal length is unobservable (a vanishing point at infinity) it assumes
    FALLBACK_FOCAL * max(w, h). Returns None when the geometry is inconsistent.
    """
    u0, v0 = w / 2, h / 2
    m1, m2, m4, m3 = (np.array([x, y, 1.0]) for x, y in q)  # TL, TR, BR, BL
    with np.errstate(all="ignore"):
        k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
        k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
        n2, n3 = k2 * m2 - m1, k3 * m3 - m1
        if not (np.all(np.isfinite(n2)) and np.all(np.isfinite(n3))):
            return None
        den = n2[2] * n3[2]
        if abs(den) > 1e-9:
            f2 = -(
                n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + den * u0**2
                + n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + den * v0**2
            ) / den
            if not np.isfinite(f2) or f2 <= 0:
                return None
            f = np.sqrt(f2)
        else:
            f = FALLBACK_FOCAL * max(w, h)
        a_inv = np.array([[1 / f, 0, -u0 / f], [0, 1 / f, -v0 / f], [0, 0, 1]])
        return float(np.linalg.norm(a_inv @ n2) / np.linalg.norm(a_inv @ n3))


def line_intersection(a1, a2, b1, b2):
    d1, d2 = a2 - a1, b2 - b1
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    r = b1 - a1
    return a1 + d1 * (r[0] * d2[1] - r[1] * d2[0]) / den


class View:
    """Maps between original-image coords and the scaled, margin-padded display."""

    def __init__(self, img, max_w, max_h, margin=DEFAULT_MARGIN):
        self.h, self.w = img.shape[:2]
        self.mx, self.my = round(margin * self.w), round(margin * self.h)
        self.full = np.full((self.h + 2 * self.my, self.w + 2 * self.mx, 3), GRAY, np.uint8)
        self.full[self.my:self.my + self.h, self.mx:self.mx + self.w] = img
        self.s = min(max_w / self.full.shape[1], max_h / self.full.shape[0], 1.0)
        base = cv2.resize(self.full, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)
        self.base = cv2.copyMakeBorder(base, 0, max(0, MIN_FRAME[1] - base.shape[0]),
                                       0, max(0, MIN_FRAME[0] - base.shape[1]),
                                       cv2.BORDER_CONSTANT, value=(40, 40, 40))

    def to_disp(self, p):
        return (int(round((p[0] + self.mx) * self.s)), int(round((p[1] + self.my) * self.s)))

    def to_img(self, x, y):
        return np.array([x / self.s - self.mx, y / self.s - self.my])

    def in_canvas(self, p):
        return -self.mx <= p[0] <= self.w + self.mx and -self.my <= p[1] <= self.h + self.my

    def magnifier(self, p, pts, sel, quads):
        """Zoomed inset around p with the placed points and quad edges drawn in."""
        r = MAG_RADIUS
        cx, cy = int(round(p[0] + self.mx)), int(round(p[1] + self.my))
        crop = np.full((2 * r, 2 * r, 3), GRAY, np.uint8)
        x0, y0 = max(cx - r, 0), max(cy - r, 0)
        x1, y1 = min(cx + r, self.full.shape[1]), min(cy + r, self.full.shape[0])
        if x1 > x0 and y1 > y0:
            crop[y0 - (cy - r):y1 - (cy - r), x0 - (cx - r):x1 - (cx - r)] = self.full[y0:y1, x0:x1]
        mag = cv2.resize(crop, None, fx=MAG_ZOOM, fy=MAG_ZOOM, interpolation=cv2.INTER_NEAREST)

        def at(q):
            return (int(round((q[0] + self.mx - (cx - r)) * MAG_ZOOM)),
                    int(round((q[1] + self.my - (cy - r)) * MAG_ZOOM)))

        for quad, color in quads:
            cv2.polylines(mag, [np.array([at(q) for q in quad])], True, color, 1, cv2.LINE_AA)
        # gapped crosshair at the cursor so the pixel under it stays visible
        px, py = at(p)
        gap, arm = 1, 18
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(mag, (px + dx * gap, py + dy * gap), (px + dx * (gap + arm), py + dy * (gap + arm)),
                     (255, 255, 255), 1, cv2.LINE_AA)
        for i, q in enumerate(pts):
            c = at(q)
            cv2.circle(mag, c, 2, SEL_COLOR if i == sel else PT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(mag, c, 3, (0, 0, 0), 1, cv2.LINE_AA)
            put_text(mag, str(i + 1), (c[0] + 5, c[1] - 5), SEL_COLOR if i == sel else PT_COLOR)
        cv2.rectangle(mag, (0, 0), (2 * r * MAG_ZOOM - 1, 2 * r * MAG_ZOOM - 1), (255, 255, 255), 1)
        return mag


def put_text(frame, text, org, color=(255, 255, 255)):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_quad(frame, view, q, color):
    cv2.polylines(frame, [np.array([view.to_disp(p) for p in q])], True, color, 2, cv2.LINE_AA)


def draw_extensions(frame, view, q):
    """Extend opposite edges to where they meet, when that point is on the canvas."""
    for (a1, a2), (b1, b2) in (((0, 1), (3, 2)), ((0, 3), (1, 2))):
        x = line_intersection(q[a1], q[a2], q[b1], q[b2])
        if x is None or not view.in_canvas(x):
            continue
        for i, j in ((a1, a2), (b1, b2)):
            near = q[i] if np.linalg.norm(q[i] - x) < np.linalg.norm(q[j] - x) else q[j]
            cv2.line(frame, view.to_disp(near), view.to_disp(x), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, view.to_disp(x), 4, (0, 255, 255), 1, cv2.LINE_AA)


def label_image(img, name, index, total, max_w, max_h, margin, tvs=None):
    """Returns (action, tvs); action is 'save', 'skip' or 'quit'. Only 'save' carries labels."""
    view = View(img, max_w, max_h, margin)
    st = {"pts": [], "tvs": [dict(tv) for tv in tvs or []], "flags": dict(FLAGS), "drag": None, "sel": None, "focus": None,
          "mouse": (0, 0), "msg": ""}

    def hit(x, y):
        for i, p in enumerate(st["pts"]):
            px, py = view.to_disp(p)
            if (px - x) ** 2 + (py - y) ** 2 <= HIT_PX**2:
                return i
        return None

    def on_mouse(ev, x, y, flags, _):
        st["mouse"], st["focus"] = (x, y), None
        if ev == cv2.EVENT_LBUTTONDOWN:
            i = hit(x, y)
            if i is not None:
                st["drag"] = st["sel"] = i
            elif len(st["pts"]) < 4:
                st["pts"].append(view.to_img(x, y))
                st["sel"] = len(st["pts"]) - 1
                st["msg"] = ""
        elif ev == cv2.EVENT_MOUSEMOVE and st["drag"] is not None:
            st["pts"][st["drag"]] = view.to_img(x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            st["drag"] = None

    def target():
        """The flags `o` and `m` edit: the pending TV's, else the last committed TV's."""
        return st["flags"] if st["pts"] or not st["tvs"] else st["tvs"][-1]

    def toggle(flag):
        t = target()
        t[flag] = not t.get(flag, False)

    def render():
        frame = view.base.copy()
        x0, y0 = view.to_disp((0, 0))
        x1, y1 = view.to_disp((view.w, view.h))
        cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 1)
        for i, tv in enumerate(st["tvs"], 1):
            draw_quad(frame, view, np.array(tv["quad"]), (0, 200, 0))
            tl = view.to_disp(tv["quad"][0])
            tags = "".join(f" {f}" for f in FLAGS if tv.get(f))
            put_text(frame, f"TV{i}{tags}", (tl[0] + 6, tl[1] + 16), (0, 200, 0))
        pts = st["pts"]
        info = ""
        if len(pts) == 4:
            q = order_quad(pts)
            draw_quad(frame, view, q, (0, 165, 255))
            draw_extensions(frame, view, q)
            ratio = aspect_ratio(q, view.w, view.h)
            if ratio is None:
                info = "aspect n/a"
            else:
                warn = not ASPECT_RANGE[0] <= ratio <= ASPECT_RANGE[1]
                info = f"aspect {ratio:.2f} (16:9 = 1.78){'  WARNING: implausible' if warn else ''}"
        for i, p in enumerate(pts, 1):
            c = view.to_disp(p)
            color = SEL_COLOR if i - 1 == st["sel"] else PT_COLOR
            cv2.circle(frame, c, 3, color, -1, cv2.LINE_AA)
            put_text(frame, str(i), (c[0] + 6, c[1] - 6), color)
        put_text(frame, f"[{index}/{total}] {name}  TV #{len(st['tvs']) + 1}  pts {len(pts)}/4"
                        f"  flags: {', '.join(f for f in FLAGS if target().get(f)) or 'none'}", (10, 20))
        put_text(frame, info, (10, 42), (0, 255, 255))
        put_text(frame, st["msg"], (10, 64), (80, 80, 255))
        for n, line in enumerate(reversed(HELP)):
            put_text(frame, line, (10, frame.shape[0] - 10 - 20 * n))
        quads = [(np.array(tv["quad"]), (0, 200, 0)) for tv in st["tvs"]]
        if len(pts) == 4:
            quads.append((order_quad(pts), PT_COLOR))
        mag = view.magnifier(view.to_img(*st["mouse"]) if st["focus"] is None else st["focus"],
                             pts, st["sel"], quads)
        mh, mw = mag.shape[:2]
        mag_x = 10 if st["mouse"][0] > frame.shape[1] // 2 else frame.shape[1] - mw - 10
        if frame.shape[0] > mh + 90 and frame.shape[1] > mw + 20:
            frame[80:80 + mh, mag_x:mag_x + mw] = mag
        return frame

    def commit():
        q = order_quad(st["pts"])
        problem = validate(q, view.w, view.h)
        if problem:
            st["msg"] = f"not saved: {problem}"
            return
        st["tvs"].append({
            "quad": [[round(float(x), 2), round(float(y), 2)] for x, y in q],
            "truncated": truncated_sides(q, view.w, view.h),
            **st["flags"],
        })
        st["pts"], st["flags"], st["msg"] = [], dict(FLAGS), ""

    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        cv2.imshow(WIN, render())
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10):
            if len(st["pts"]) == 4:
                commit()
            elif st["pts"]:
                st["msg"] = "need exactly 4 points (u undo, r reset)"
            elif st["tvs"]:
                return "save", st["tvs"]
            else:
                st["msg"] = "no TVs labeled: click corners, or press n for no TV"
        elif k == ord("u"):
            st["sel"] = None
            if st["pts"]:
                st["pts"].pop()
            elif st["tvs"]:
                tv = st["tvs"].pop()
                st["pts"], st["flags"] = [np.array(p) for p in tv["quad"]], {f: tv.get(f, False) for f in FLAGS}
        elif k == ord("r"):
            st["pts"], st["sel"], st["msg"] = [], None, ""
        elif chr(k).lower() in NUDGE and st["sel"] is not None and st["sel"] < len(st["pts"]):
            step = 1 if chr(k).islower() else 5
            st["pts"][st["sel"]] = st["pts"][st["sel"]] + np.array(NUDGE[chr(k).lower()]) * step
            st["focus"] = st["pts"][st["sel"]]
        elif k == ord("o"):
            toggle("occluded")
        elif k == ord("m"):
            toggle("reflection")
        elif k == ord("n"):
            if st["pts"] or st["tvs"]:
                st["msg"] = "n only on an image with no TVs (r to reset first)"
            else:
                return "save", []
        elif k == ord("s"):
            return "skip", []
        elif k == ord("q"):
            return "quit", None


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-width", type=int, default=1400)
    ap.add_argument("--max-height", type=int, default=800)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN,
                    help="gray margin per side as a fraction of image size; raise it for badly cut-off TVs")
    ap.add_argument("--review", action="store_true", help="revisit already-labeled images")
    ap.add_argument("--only", help="only images whose filename contains this text")
    args = ap.parse_args()
    if not 0 <= args.margin <= MAX_MARGIN:
        ap.error(f"--margin is a fraction of image size per side (0 to {MAX_MARGIN}), e.g. 1.0")

    labels = json.loads(args.out.read_text()) if args.out.exists() else {}
    todo = [p for p in sorted(args.images.iterdir())
            if p.suffix.lower() in IMAGE_EXTS and (p.name in labels) == args.review
            and (not args.only or args.only in p.name)]
    print(f"{len(labels)} labeled, {len(todo)} to {'review' if args.review else 'go'}")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    for i, path in enumerate(todo, 1):
        img = cv2.imread(str(path))  # applies EXIF orientation; the pipeline must load the same way
        if img is None:
            print(f"cannot read {path.name}, skipping")
            continue
        action, tvs = label_image(img, path.name, i, len(todo), args.max_width, args.max_height, args.margin,
                                  labels.get(path.name, {}).get("tvs"))
        if action == "quit":
            break
        if action == "skip" and args.review:
            continue
        labels[path.name] = {
            "image_size": [img.shape[1], img.shape[0]],
            "labeled_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **({"tvs": tvs} if action == "save" else {"skipped": True}),
        }
        write_atomic(args.out, labels)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
