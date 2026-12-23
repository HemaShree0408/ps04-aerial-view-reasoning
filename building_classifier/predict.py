"""Step 3: use a trained classifier.

As a library (e.g. from the backend, after segmentation has found building polygons):

    from building_classifier.predict import DamageClassifier
    clf = DamageClassifier("building_classifier/runs/r34/best.pt")
    results = clf.classify(pre_rgb, post_rgb, polygons)   # [{'label', 'probs'}] one per polygon

From the command line, on one labelled pair (compares with the true labels):

    python predict.py --ckpt runs/r34/best.pt --pre X_pre.jpg --post X_post.jpg --labels X.json
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, STORE, SiameseClassifier, load_buildings, make_crops, to_input  # noqa: E402


class DamageClassifier:
    def __init__(self, ckpt_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = SiameseClassifier(ck["encoder"], pretrained=False)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.classes = ck.get("classes", CLASSES)
        self.shift = torch.tensor(ck.get("shift", [0.0] * len(self.classes)))
        self.tta = ck.get("tta", True)
        self.input = ck.get("input", 112)

    @torch.no_grad()
    def classify(self, pre, post, polygons, batch=256, use_shift=True):
        """pre/post: HxWx3 uint8 RGB arrays. polygons: list of (N,2) xy arrays in image pixels.
        use_shift=False ignores the per-class shifts tuned on val (they favour finding damage over precision)."""
        if len(polygons) == 0:
            return []
        o = (STORE - self.input) // 2
        a, b = zip(*(to_input(*make_crops(pre, post, np.asarray(p, np.float32))) for p in polygons))
        a = torch.stack(a)[:, :, o:o + self.input, o:o + self.input]
        b = torch.stack(b)[:, :, o:o + self.input, o:o + self.input]
        out = []
        for i in range(0, len(a), batch):
            x, y = a[i:i + batch].to(self.device), b[i:i + batch].to(self.device)
            ks = range(4) if self.tta else [0]
            lp = sum(self.model(torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))).float().log_softmax(1)
                     for k in ks) / len(ks)
            out.append(lp.cpu())
        lp = torch.cat(out)
        pred = (lp + (self.shift if use_shift else 0)).argmax(1)
        probs = lp.exp()
        return [{"label": self.classes[int(k)], "probs": dict(zip(self.classes, map(float, p)))}
                for k, p in zip(pred, probs)]


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/r34/best.pt")
    ap.add_argument("--pre", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--labels", required=True, help="label json giving the building polygons")
    args = ap.parse_args()

    clf = DamageClassifier(args.ckpt)
    buildings, meta = load_buildings(args.labels)
    res = clf.classify(read_rgb(args.pre), read_rgb(args.post), [b["polygon"] for b in buildings])
    print(f"{meta.get('disaster', '?')}: {len(buildings)} buildings")
    print("predicted:", dict(Counter(r["label"] for r in res)))
    print("true:     ", dict(Counter(b["damage"] for b in buildings)))
    known = [(b["damage"], r["label"]) for b, r in zip(buildings, res) if b["damage"] in CLASSES]
    if known:
        print(f"accuracy on classified buildings: {np.mean([t == p for t, p in known]):.3f}")


if __name__ == "__main__":
    main()
