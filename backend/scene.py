"""Stage 6: run both vision models once per image pair and build the cached scene record."""
import hashlib
import json
import time
from collections import Counter

import numpy as np
from PIL import Image

from . import config, damage, geometry, segmentation


def scene_id_for(before_bytes: bytes, after_bytes: bytes) -> str:
    return "s" + hashlib.sha1(before_bytes + b"|" + after_bytes).hexdigest()[:12]


def scene_path(scene_id):
    return config.SCENES / f"{scene_id}.json"


def load_scene(scene_id):
    p = scene_path(scene_id)
    return json.loads(p.read_text()) if p.exists() else None


def save_scene(scene):
    scene_path(scene["scene_id"]).write_text(json.dumps(scene))
    return scene


def _open(img):
    return img.convert("RGB") if isinstance(img, Image.Image) else Image.open(img).convert("RGB")


def _tally(buildings):
    c = Counter(b["damage"] for b in buildings)
    out = {"total": len(buildings), **{lv: c.get(lv, 0) for lv in config.LEVELS}}
    out["damaged"] = sum(c.get(lv, 0) for lv in config.DAMAGED)
    if c.get(config.UNCLASSIFIED):
        out[config.UNCLASSIFIED] = c[config.UNCLASSIFIED]
    return out


def finalize(scene_id, buildings, w, h, source, timings=None, extra=None):
    """Add centroid-based region fields and counts. `buildings` need polygon, bbox, centroid, damage."""
    for i, b in enumerate(buildings, 1):
        c = b["centroid"]
        b["building_id"] = f"B{i:04d}"
        b["quadrant"] = geometry.quadrant_of(c, w, h)
        b["horizontal_half"] = geometry.half_of(c, "lr", w, h)
        b["vertical_half"] = geometry.half_of(c, "tb", w, h)
    keys = ["building_id", "polygon", "bbox", "centroid", "area_px", "quadrant", "horizontal_half",
            "vertical_half", "damage", "damage_confidence"]
    buildings = [{k: b.get(k) for k in keys} for b in buildings]
    scene = {
        "scene_id": scene_id,
        "coordinate_space": "original_image_pixels",
        "image_width": w, "image_height": h,
        "analysis_status": "complete",
        "source": source,
        "counts": _tally(buildings),
        "quadrant_counts": {q: _tally([b for b in buildings if b["quadrant"] == q]) for q in config.QUADRANT_NAMES},
        "buildings": buildings,
        "timings_s": timings or {},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra:
        scene.update(extra)
    return scene


def analyse(before, after, scene_id, use_cache=True):
    """Before/after image (path or PIL) -> scene record. Cached under outputs/scenes/<scene_id>.json."""
    if use_cache and (s := load_scene(scene_id)):
        return s
    pre, post = _open(before), _open(after)
    if post.size != pre.size:
        post = post.resize(pre.size, Image.BILINEAR)
    w, h = pre.size
    t = {}

    t0 = time.time()
    lab, n = segmentation.instances(segmentation.building_mask(pre))     # buildings from the BEFORE image
    recs = segmentation.instance_records(lab, n)
    t["segmentation"] = round(time.time() - t0, 2)

    t0 = time.time()
    z = damage.score_map(np.asarray(pre), np.asarray(post))
    for r, (level, conf) in zip(recs, damage.grade_instances(z, lab, n)):
        r["damage"], r["damage_confidence"] = level, conf
    t["damage"] = round(time.time() - t0, 2)

    _, meta = damage.load()
    scene = finalize(scene_id, recs, w, h, "models", t, {
        "models": {"segmentation": config.M2F_MODEL, "building_class": segmentation.building_class(),
                   "damage": config.UNET_PATH.name, "damage_levels": meta["levels"]}})
    return save_scene(scene)


def from_labels(label_path, scene_id, w=1024, h=1024):
    """Scene built from ground-truth labels: tests the reasoning engine without model errors."""
    from .labels import load_label_buildings
    recs = []
    for b in load_label_buildings(label_path):
        poly = b["polygon"]
        recs.append({"polygon": poly, "bbox": geometry.polygon_box(poly, w, h),
                     "centroid": [round(v, 2) for v in geometry.polygon_centroid(poly)],
                     "area_px": None, "damage": b["damage"], "damage_confidence": 1.0})
    return finalize(scene_id, recs, w, h, "labels")
