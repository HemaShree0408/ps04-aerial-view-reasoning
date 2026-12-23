"""Run the trained damage classifier on your own before/after images.

One pair:
    python building_classifier/inference.py --pre before.jpg --post after.jpg
A folder of pairs (files named <name>_pre.<ext> and <name>_post.<ext>):
    python building_classifier/inference.py --dir my_images/

Buildings are found with the backend's Mask2Former segmentation on the BEFORE image (destroyed buildings
are gone in the after image). If you have a label json with building outlines, pass --labels to use those
instead; the true labels are then shown next to the predictions.

For each pair it writes to --out (default building_classifier/outputs/):
  <name>_result.png   before | after, each building outlined in its predicted damage colour, counts on top
  <name>_result.json  counts and per-building label, probabilities, polygon, box
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))          # project root, for backend.segmentation
from common import CLASSES, load_buildings  # noqa: E402
from predict import DamageClassifier  # noqa: E402

COLOURS = {"no-damage": (46, 204, 64), "minor-damage": (255, 220, 0),          # RGB
           "major-damage": (255, 133, 27), "destroyed": (255, 40, 40)}
EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")


def read_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def find_pairs(folder):
    pairs = []
    for pre in sorted(Path(folder).iterdir()):
        if pre.suffix.lower() in EXTS and pre.stem.endswith("_pre"):
            name = pre.stem[:-4]
            post = next((p for p in pre.parent.glob(f"{name}_post.*") if p.suffix.lower() in EXTS), None)
            if post is None:
                print(f"skipping {pre.name}: no {name}_post.* next to it")
            else:
                pairs.append((name, pre, post))
    return pairs


def segment_buildings(pre):
    """Building outlines from the before image, using the backend's Mask2Former stage."""
    from backend import segmentation
    lab, n = segmentation.instances(segmentation.building_mask(Image.fromarray(pre)))
    return [np.array(r["polygon"], np.float32) for r in segmentation.instance_records(lab, n)]


def draw(pre, post, polygons, labels, title):
    a, b = pre.copy(), post.copy()
    t = max(1, round(max(post.shape[:2]) / 700))
    for poly, lab in zip(polygons, labels):
        pts = [np.round(poly).astype(np.int32)]
        cv2.polylines(a, pts, True, (255, 255, 255), t)
        cv2.polylines(b, pts, True, COLOURS[lab], t + 1)
    gap = np.full((pre.shape[0], 8, 3), 255, np.uint8)
    img = np.concatenate([a, gap, b], 1)
    bar = np.full((40, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    x = img.shape[1] // 2 + 10
    for c in CLASSES:
        n = labels.count(c)
        cv2.rectangle(bar, (x, 12), (x + 16, 28), COLOURS[c], -1)
        txt = f"{c} {n}"
        cv2.putText(bar, txt, (x + 22, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        x += 40 + 9 * len(txt)
    return np.concatenate([bar, img], 0)


def run_pair(clf, name, pre_path, post_path, label_path, out, use_shift):
    t0 = time.time()
    pre, post = read_rgb(pre_path), read_rgb(post_path)
    if post.shape != pre.shape:
        print(f"  note: after image {post.shape[1]}x{post.shape[0]} resized to before image {pre.shape[1]}x{pre.shape[0]}")
        post = cv2.resize(post, (pre.shape[1], pre.shape[0]), interpolation=cv2.INTER_AREA)

    truth = None
    if label_path:
        buildings, _ = load_buildings(label_path)
        polygons, truth, source = [b["polygon"] for b in buildings], [b["damage"] for b in buildings], "label file"
    else:
        polygons, source = segment_buildings(pre), "Mask2Former on the before image"

    res = clf.classify(pre, post, polygons, use_shift=use_shift)
    labels = [r["label"] for r in res]
    counts = {c: labels.count(c) for c in CLASSES}
    damaged = len(labels) - counts["no-damage"]

    print(f"{name}: {len(polygons)} buildings ({source}), {time.time() - t0:.1f}s")
    print("  predicted: " + ", ".join(f"{c} {n}" for c, n in counts.items()) + f"  (damaged {damaged})")
    if truth is not None:
        tc = Counter(truth)
        print("  true:      " + ", ".join(f"{c} {tc[c]}" for c in CLASSES) +
              (f", un-classified {tc['un-classified']}" if tc["un-classified"] else ""))
        known = [(t, p) for t, p in zip(truth, labels) if t in CLASSES]
        if known:
            print(f"  accuracy on classified buildings: {np.mean([t == p for t, p in known]):.3f}")

    out.mkdir(parents=True, exist_ok=True)
    title = f"{name}: {len(polygons)} buildings, {damaged} damaged"
    cv2.imwrite(str(out / f"{name}_result.png"), cv2.cvtColor(draw(pre, post, polygons, labels, title), cv2.COLOR_RGB2BGR))
    record = {"name": name, "pre": str(pre_path), "post": str(post_path), "buildings_from": source,
              "use_shift": use_shift, "n_buildings": len(polygons), "counts": counts, "damaged": damaged,
              "buildings": [{"id": i, "label": r["label"],
                             "probs": {k: round(v, 4) for k, v in r["probs"].items()},
                             "polygon": np.round(p, 1).tolist(),
                             "bbox": [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())],
                             **({"true_label": truth[i]} if truth is not None else {})}
                            for i, (r, p) in enumerate(zip(res, polygons))]}
    (out / f"{name}_result.json").write_text(json.dumps(record, indent=1))
    print(f"  saved {out / (name + '_result.png')} and .json")
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pre", help="before image")
    ap.add_argument("--post", help="after image")
    ap.add_argument("--labels", help="optional label json with building outlines (only with --pre/--post)")
    ap.add_argument("--dir", help="folder of <name>_pre.* / <name>_post.* pairs")
    ap.add_argument("--ckpt", default=str(HERE / "runs" / "r34" / "best.pt"))
    ap.add_argument("--out", default=str(HERE / "outputs"))
    ap.add_argument("--no-shift", action="store_true",
                    help="ignore the class shifts tuned on val (fewer damage false alarms, misses more damage)")
    args = ap.parse_args()

    if args.dir:
        pairs = [(n, a, b, None) for n, a, b in find_pairs(args.dir)]
        if not pairs:
            sys.exit(f"no <name>_pre.* / <name>_post.* pairs in {args.dir}")
    elif args.pre and args.post:
        name = Path(args.pre).stem
        name = name[:-4] if name.endswith("_pre") else name
        pairs = [(name, Path(args.pre), Path(args.post), args.labels)]
    else:
        ap.error("give --pre and --post, or --dir")

    clf = DamageClassifier(args.ckpt)
    print(f"model: {args.ckpt} on {clf.device}" + ("  (no shift)" if args.no_shift else ""))
    total = Counter()
    for name, pre, post, labels in pairs:
        rec = run_pair(clf, name, pre, post, labels, Path(args.out), not args.no_shift)
        total.update(rec["counts"])
    if len(pairs) > 1:
        print(f"\nall {len(pairs)} pairs: " + ", ".join(f"{c} {total[c]}" for c in CLASSES))


if __name__ == "__main__":
    main()
