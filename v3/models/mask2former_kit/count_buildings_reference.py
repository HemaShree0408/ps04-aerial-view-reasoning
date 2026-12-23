"""Building-footprint counting code extracted from vision/predict.py.

Input images must be aligned 1024x1024 tiles. OpenCV BGR arrays are accepted.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import find_objects, label, maximum_filter
from skimage.segmentation import watershed
from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor

torch.set_num_threads(3)
cv2.setNumThreads(1)
MODEL_DIR = Path(__file__).resolve().parent / "model"


@lru_cache(maxsize=1)
def segmenter():
    model = Mask2FormerForUniversalSegmentation.from_pretrained(str(MODEL_DIR), local_files_only=True).eval()
    processor = Mask2FormerImageProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
    return model, processor


@torch.inference_mode()
def building_map(bgr_image):
    model, processor = segmenter()
    h, w = bgr_image.shape[:2]
    output = model(**processor(bgr_image[:, :, ::-1].copy(), return_tensors="pt"))
    masks = torch.nn.functional.interpolate(
        output.masks_queries_logits, size=(384, 384), mode="bilinear", align_corners=False
    ).sigmoid()
    semantic = torch.einsum(
        "bqc,bqhw->bchw", output.class_queries_logits.softmax(-1)[:, :, :-1], masks
    )
    return torch.nn.functional.interpolate(
        semantic, size=(h, w), mode="bilinear", align_corners=False
    )[0].cpu().numpy()


def _building_margin(semantic_map):
    # This is the exact class index and margin used by the source project.
    return (semantic_map[7] - semantic_map[:7].max(0)).astype("float16").astype("float32")


def _polygons(mask):
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    smooth = cv2.GaussianBlur(distance, (7, 7), 1.6)
    peaks = label((smooth == maximum_filter(smooth, size=21)) & (smooth > 3))[0]
    instances = watershed(-smooth, peaks, mask=mask)
    result = []
    for instance_id, bounds in enumerate(find_objects(instances), 1):
        if bounds is None:
            continue
        segment = (instances[bounds] == instance_id).astype(np.uint8)
        contours = cv2.findContours(segment, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 40:
            continue
        polygon = cv2.approxPolyDP(contour, 1.6, True).reshape(-1, 2)
        polygon += [bounds[1].start, bounds[0].start]
        if len(polygon) >= 3:
            result.append(polygon.astype(np.int32))
    return result


@torch.inference_mode()
def count_buildings(bgr_image):
    """Return (count, polygons), where each polygon is an Nx2 pixel array."""
    if bgr_image.shape[:2] != (1024, 1024):
        raise ValueError("Use a 1024 x 1024 image tile, matching the source project.")
    raw = _building_margin(building_map(bgr_image))
    fine = np.zeros_like(raw)
    for top in (0, 512):
        for left in (0, 512):
            y0, x0 = max(0, top - 64), max(0, left - 64)
            crop = bgr_image[y0:top + 576, x0:left + 576]
            margin = _building_margin(building_map(crop))
            fine[top:top + 512, left:left + 512] = margin[top - y0:top - y0 + 512, left - x0:left - x0 + 512]
    polygons = _polygons((0.65 * raw + 0.35 * fine > 0).astype(np.uint8))
    return len(polygons), polygons


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Count building footprints in a 1024x1024 satellite tile")
    parser.add_argument("image", help="Path to the satellite image")
    parser.add_argument("--json", dest="output", help="Optional path for polygon/count JSON")
    args = parser.parse_args()
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")
    count, polygons = count_buildings(image)
    data = {"count": count, "polygons": [p.tolist() for p in polygons]}
    print(f"Building count: {count}")
    if args.output:
        Path(args.output).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Saved polygons: {args.output}")
