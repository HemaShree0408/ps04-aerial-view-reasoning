"""Building centres, quadrant / half assignment and evidence boxes (Pipeline doc, Section 8.1).

Rules, verified on the practice answer key:
- A building's centre is its polygon AREA centroid (shoelace formula), not the box centre.
- Regions are half-open: x or y exactly on the centre line goes right / bottom.
- Evidence box = [floor(min x), floor(min y), floor(max x) + 1, floor(max y) + 1], clipped to the image.
"""
import math


def polygon_centroid(pts):
    """Area centroid via the shoelace formula; vertex mean for degenerate (zero-area) polygons."""
    a = cx = cy = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        c = x0 * y1 - x1 * y0
        a += c
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    if abs(a) < 1e-9:
        return sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    return cx / (3 * a), cy / (3 * a)


def quadrant_of(c, w, h):
    return ("top" if c[1] < h / 2 else "bottom") + "-" + ("left" if c[0] < w / 2 else "right")


def half_of(c, axis, w, h):
    """axis 'lr' -> left/right, 'tb' -> top/bottom."""
    if axis == "lr":
        return "left" if c[0] < w / 2 else "right"
    return "top" if c[1] < h / 2 else "bottom"


def quadrant_box(name, w, h):
    mx, my = w // 2, h // 2
    return {"top-left": [0, 0, mx, my], "top-right": [mx, 0, w, my],
            "bottom-left": [0, my, mx, h], "bottom-right": [mx, my, w, h]}[name]


def half_box(name, w, h):
    mx, my = w // 2, h // 2
    return {"left": [0, 0, mx, h], "right": [mx, 0, w, h],
            "top": [0, 0, w, my], "bottom": [0, my, w, h]}[name]


def union_box(boxes, w, h):
    """Union of [x1, y1, x2, y2] boxes (already floor / floor+1 convention), clipped to the image."""
    return [max(0, min(b[0] for b in boxes)), max(0, min(b[1] for b in boxes)),
            min(w, max(b[2] for b in boxes)), min(h, max(b[3] for b in boxes))]


def polygon_box(pts, w, h):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
            min(w, math.floor(max(xs)) + 1), min(h, math.floor(max(ys)) + 1)]


def box_iou(a, b):
    if a is None or b is None:
        return float(a is None and b is None)
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0
