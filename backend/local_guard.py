"""Local backup image check (used when the Nemotron image call fails).

CLIP (openai/clip-vit-base-patch32) scores each image against short text descriptions:
aerial / satellite views versus everything else (people, animals, documents, charts, indoor
and street photos, drawings). An image passes when the aerial descriptions win.
"""
import threading

import torch
from PIL import Image

MODEL_ID = "openai/clip-vit-base-patch32"
PASS_THRESHOLD = 0.5

AERIAL = [
    "a satellite image of buildings, roads and land",
    "an aerial photo of a town seen from above",
    "an overhead satellite view of houses and trees",
    "a satellite image of a disaster area with damaged buildings",
    "an aerial view of farmland, forest or a coastline",
]
OTHER = [
    "a photo of a person or people",
    "a photo of an animal",
    "a screenshot of text, a document or a web page",
    "a chart, graph, table or diagram",
    "a photo of a street or building taken from the ground",
    "an indoor photo of a room",
    "a drawing, cartoon, logo or illustration",
    "a photo of food or an everyday object",
    "a photo of the sky, clouds or space",
    "a map with labels and lines",
]

_lock = threading.Lock()
_model = _proc = None


def _load():
    global _model, _proc
    with _lock:
        if _model is None:
            from transformers import CLIPModel, CLIPProcessor
            _proc = CLIPProcessor.from_pretrained(MODEL_ID)
            _model = CLIPModel.from_pretrained(MODEL_ID).eval()
    return _model, _proc


def _open(x):
    return x.convert("RGB") if isinstance(x, Image.Image) else Image.open(x).convert("RGB")


@torch.no_grad()
def aerial_score(img) -> float:
    """Probability (0-1) that the image is an aerial / satellite view."""
    model, proc = _load()
    inputs = proc(text=AERIAL + OTHER, images=_open(img), return_tensors="pt", padding=True)
    p = model(**inputs).logits_per_image.softmax(-1)[0]
    return float(p[:len(AERIAL)].sum())


def check_images(before, after) -> dict:
    sb, sa = aerial_score(before), aerial_score(after)
    ok = sb >= PASS_THRESHOLD and sa >= PASS_THRESHOLD
    bad = [n for n, s in (("before", sb), ("after", sa)) if s < PASS_THRESHOLD]
    return {
        "usable_for_analysis": ok,
        "checked_by": "local CLIP (Nemotron unavailable)",
        "aerial_score_before": round(sb, 3),
        "aerial_score_after": round(sa, 3),
        "reason": "both images look like aerial/satellite views" if ok
                  else f"{' and '.join(bad)} image does not look like an aerial/satellite view",
    }
