"""Stage 4: building segmentation with Mask2Former (Firework2026/mask2former-satellite), then building instances.

Mask2Former is a land-cover model; only its building class is used. The repo disagrees about which
class ID is "building" (card: 9 classes, config: 8), so the ID is found once by `calibrate()` against
the practice labels and saved to models/m2f_building_class.json. Set M2F_BUILDING_CLASS to override.

Counting (v2, from the DisasterLens counting kit): Mask2Former building margin on the whole tile, blended
0.65/0.35 with four overlapping 576 px crops, then a distance transform plus watershed splits touching
buildings into separate footprints. Each footprint polygon is one building.
"""
import json
import os
import threading

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.ndimage import find_objects, label, maximum_filter

from . import config

_lock = threading.Lock()
_model = _proc = None
_building_class = None


def device():
    if config.DEVICE:
        return config.DEVICE
    return "cuda" if torch.cuda.is_available() else "cpu"


def load():
    """Load Mask2Former once (downloaded to the Hugging Face cache on first use)."""
    global _model, _proc
    with _lock:
        if _model is None:
            from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
            local = os.path.isdir(str(config.M2F_MODEL))
            _proc = AutoImageProcessor.from_pretrained(str(config.M2F_MODEL), local_files_only=local)
            _model = Mask2FormerForUniversalSegmentation.from_pretrained(
                str(config.M2F_MODEL), local_files_only=local).to(device()).eval()
    return _model, _proc


@torch.no_grad()
def class_map(img: Image.Image) -> np.ndarray:
    """Per-pixel land-cover class IDs at the image's own size."""
    model, proc = load()
    inputs = proc(images=img, return_tensors="pt").to(device())
    out = model(**inputs)
    return proc.post_process_semantic_segmentation(out, target_sizes=[img.size[::-1]])[0].cpu().numpy()


def _rasterize(polys, size):
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for p in polys:
        if len(p) >= 3:
            d.polygon([tuple(xy) for xy in p], fill=1)
    return np.array(m, bool)


def calibrate(n_images=4, split="practice"):
    """Pick the class ID whose pixels best match the true buildings on the most built-up labelled images."""
    from .labels import load_label_buildings
    lbl_dir = config.DATA / split / "labels"
    files = sorted(lbl_dir.glob("*.json"), key=lambda f: -len(json.loads(f.read_text())["features"]["xy"]))[:n_images]
    inter, union = {}, {}
    for f in files:
        img = Image.open(config.DATA / split / "images" / f"{f.stem}_pre.jpg").convert("RGB")
        gt = _rasterize([b["polygon"] for b in load_label_buildings(f)], img.size)
        seg = class_map(img)
        for c in np.unique(seg):
            p = seg == c
            inter[int(c)] = inter.get(int(c), 0) + int((p & gt).sum())
            union[int(c)] = union.get(int(c), 0) + int((p | gt).sum())
    ious = {c: inter[c] / max(union[c], 1) for c in inter}
    best = max(ious, key=ious.get)
    config.M2F_CLASS_FILE.write_text(json.dumps({"building_class": best, "iou_per_class": ious,
                                                 "calibrated_on": [f.stem for f in files]}, indent=1))
    return best, ious


def building_class():
    global _building_class
    if _building_class is None:
        if os.environ.get("M2F_BUILDING_CLASS"):
            _building_class = int(os.environ["M2F_BUILDING_CLASS"])
        elif config.M2F_CLASS_FILE.exists():
            _building_class = json.loads(config.M2F_CLASS_FILE.read_text())["building_class"]
        else:
            _building_class = calibrate()[0]
    return _building_class


def building_mask(img: Image.Image) -> np.ndarray:
    return class_map(img) == building_class()


def instances(mask: np.ndarray, min_area=None):
    """Building mask -> (label image with buildings numbered 1..n, n). Tiny specks are dropped."""
    min_area = config.MIN_BUILDING_AREA if min_area is None else min_area
    lab, n = ndimage.label(mask)
    if n == 0:
        return lab, 0
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= min_area
    keep[0] = False
    remap = np.zeros(n + 1, np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1)
    return remap[lab], int(keep.sum())


def instance_records(lab: np.ndarray, n: int):
    """Per building: outline polygon, box, area-centroid and pixel area, in original image pixels."""
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None or i > n:
            continue
        ys, xs = sl
        part = (lab[sl] == i).astype(np.uint8)
        yy, xx = np.nonzero(part)
        # Area centroid of the pixel region (= shoelace centroid of its exact pixel outline)
        cx, cy = float(xx.mean() + xs.start + 0.5), float(yy.mean() + ys.start + 0.5)
        contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 0.75, True).reshape(-1, 2)
            poly = [[float(x + xs.start), float(y + ys.start)] for x, y in c]
        else:
            poly = []
        if len(poly) < 3:
            poly = [[xs.start, ys.start], [xs.stop, ys.start], [xs.stop, ys.stop], [xs.start, ys.stop]]
        out.append({"label": i, "polygon": poly, "bbox": [xs.start, ys.start, xs.stop, ys.stop],
                    "centroid": [round(cx, 2), round(cy, 2)], "area_px": int(len(xx))})
    return out


# ---------------- v2 counting: tiled building margin + watershed (DisasterLens kit) ----------------

@torch.no_grad()
def _class_scores(rgb: np.ndarray) -> np.ndarray:
    """Per-class pixel scores (C, H, W) for an RGB array, same maths as the kit's building_map()."""
    model, proc = load()
    h, w = rgb.shape[:2]
    out = model(**proc(rgb, return_tensors="pt").to(device()))
    masks = torch.nn.functional.interpolate(out.masks_queries_logits, size=(384, 384),
                                            mode="bilinear", align_corners=False).sigmoid()
    sem = torch.einsum("bqc,bqhw->bchw", out.class_queries_logits.softmax(-1)[:, :, :-1], masks)
    return torch.nn.functional.interpolate(sem, size=(h, w), mode="bilinear",
                                           align_corners=False)[0].float().cpu().numpy()


def _margin(scores: np.ndarray) -> np.ndarray:
    """Building score minus the best other class (> 0 means building)."""
    c = building_class()
    others = np.delete(scores, c, axis=0).max(0)
    return (scores[c] - others).astype("float16").astype("float32")


def building_margin(img: Image.Image) -> np.ndarray:
    """Whole-tile margin blended with four overlapping half-tile crops (finer detail)."""
    rgb = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    h, w = rgb.shape[:2]
    raw = _margin(_class_scores(rgb))
    fine = np.zeros_like(raw)
    hh, hw = h // 2, w // 2
    pad = max(1, h // 16)            # 64 px on a 1024 tile
    for top in (0, hh):
        for left in (0, hw):
            y0, x0 = max(0, top - pad), max(0, left - pad)
            crop = rgb[y0:top + hh + pad, x0:left + hw + pad]
            m = _margin(_class_scores(np.ascontiguousarray(crop)))
            fine[top:top + hh, left:left + hw] = m[top - y0:top - y0 + hh, left - x0:left - x0 + hw]
    return 0.65 * raw + 0.35 * fine


def building_mask(img: Image.Image) -> np.ndarray:
    return building_margin(img) > 0


def footprints(mask: np.ndarray):
    """Watershed split of the building mask -> list of footprint polygons (Nx2 int arrays)."""
    from skimage.segmentation import watershed
    mask = mask.astype(np.uint8)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    smooth = cv2.GaussianBlur(distance, (7, 7), 1.6)
    peaks = label((smooth == maximum_filter(smooth, size=21)) & (smooth > 3))[0]
    inst = watershed(-smooth, peaks, mask=mask)
    polys = []
    for i, b in enumerate(find_objects(inst), 1):
        if b is None:
            continue
        seg = (inst[b] == i).astype(np.uint8)
        contours = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < config.MIN_BUILDING_AREA:
            continue
        poly = cv2.approxPolyDP(c, 1.6, True).reshape(-1, 2) + [b[1].start, b[0].start]
        if len(poly) >= 3:
            polys.append(poly.astype(np.int32))
    return polys


def detect(img: Image.Image):
    """Before image -> (label image numbered 1..n, n, records). Records line up with labels 1..n."""
    w, h = img.size
    polys = footprints(building_mask(img))
    lab = np.zeros((h, w), np.int32)
    recs = []
    from .geometry import polygon_centroid
    for i, p in enumerate(polys, 1):
        cv2.fillPoly(lab, [p], i)
        x0, y0 = p.min(0)
        x1, y1 = p.max(0) + 1
        poly = [[float(x), float(y)] for x, y in p]
        cx, cy = polygon_centroid(poly)
        recs.append({"label": i, "polygon": poly, "bbox": [int(x0), int(y0), int(x1), int(y1)],
                     "centroid": [round(cx, 2), round(cy, 2)], "area_px": int(cv2.contourArea(p))})
    return lab, len(polys), recs
