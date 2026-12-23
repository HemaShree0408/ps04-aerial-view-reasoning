"""Explore building polygon shapes in the dataset (data exploration only)."""
import json, re, glob, sys, statistics as st
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "E:/Hackathon/CIT_Hackathon_PS04_aerial")
OUT = Path("E:/Hackathon/polygon_viz"); OUT.mkdir(exist_ok=True)
COL = {"no-damage": (0, 255, 0), "minor-damage": (255, 255, 0), "major-damage": (255, 140, 0),
       "destroyed": (255, 0, 0), "un-classified": (160, 160, 255)}


def pts_of(wkt):
    n = list(map(float, re.findall(r"-?\d+(?:\.\d+)?", wkt)))
    return list(zip(n[0::2], n[1::2]))


def area(p):
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(p, p[1:]))) / 2


def hull(p):
    p = sorted(set(p))
    if len(p) < 3: return p
    cross = lambda o, a, b: (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lo, up = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0: lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0: up.pop()
        up.append(q)
    h = lo[:-1] + up[:-1]
    return h + [h[0]]


verts, areas, solidity, edge, straddle, tiny = [], [], [], 0, 0, 0
by_cls = {}
files = glob.glob(str(ROOT / "train/labels/*.json")) + glob.glob(str(ROOT / "practice/labels/*.json"))
for f in files:
    for feat in json.load(open(f))["features"]["xy"]:
        p = pts_of(feat["wkt"]); a = area(p)
        verts.append(len(p) - 1); areas.append(a)
        ha = area(hull(p)); solidity.append(a / ha if ha else 1)
        xs, ys = [x for x, _ in p], [y for _, y in p]
        edge += min(xs) <= 0.5 or min(ys) <= 0.5 or max(xs) >= 1023.5 or max(ys) >= 1023.5
        straddle += (min(xs) < 512 < max(xs)) or (min(ys) < 512 < max(ys))
        tiny += a < 50
        by_cls.setdefault(feat["properties"]["subtype"], []).append(a)

N = len(verts)
q = lambda v, k: sorted(v)[int(k * (len(v) - 1))]
print(f"Polygons: {N}")
print("Vertices per polygon: min", min(verts), "median", st.median(verts), "p95", q(verts, .95), "max", max(verts))
vc = Counter(verts); print("  most common vertex counts:", vc.most_common(6))
print(f"Area px^2: min {min(areas):.1f}  p5 {q(areas,.05):.0f}  median {st.median(areas):.0f}  p95 {q(areas,.95):.0f}  max {max(areas):.0f}")
print(f"  tiny (<50 px^2, ~7x7): {tiny} ({100*tiny/N:.1f}%)")
conv = sum(s > 0.99 for s in solidity)
print(f"Convex (area/hull > 0.99): {conv} ({100*conv/N:.1f}%)   clearly irregular (< 0.85): {sum(s < .85 for s in solidity)} ({100*sum(s < .85 for s in solidity)/N:.1f}%)")
print(f"Touching image border (cut off): {edge} ({100*edge/N:.1f}%)")
print(f"Crossing a centre line (x=512 or y=512): {straddle} ({100*straddle/N:.1f}%)")
print("Median area by damage class:", {k: round(st.median(v)) for k, v in by_cls.items()})

# Overlays: a dense pair, a damaged pair, a sparse pair
pairs = [json.loads(l) for l in open(ROOT / "train/pairs.jsonl")]
def nb(p): return len(json.load(open(ROOT / "train" / p["labels"]))["features"]["xy"])
def ndmg(p): return sum(x["properties"]["subtype"] in ("major-damage", "destroyed")
                        for x in json.load(open(ROOT / "train" / p["labels"]))["features"]["xy"])
picks = {"dense": max(pairs, key=nb), "damaged": max(pairs, key=ndmg),
         "sparse": next(p for p in pairs if 3 <= nb(p) <= 8)}
for tag, p in picks.items():
    feats = json.load(open(ROOT / "train" / p["labels"]))["features"]["xy"]
    for side in ("pre", "post"):
        im = Image.open(ROOT / "train" / p[f"{side}_image"]).convert("RGB"); d = ImageDraw.Draw(im)
        for feat in feats:
            d.polygon(pts_of(feat["wkt"]), outline=COL.get(feat["properties"]["subtype"], (255, 255, 255)), width=2)
        d.line([(512, 0), (512, 1024)], fill=(0, 255, 255), width=1); d.line([(0, 512), (1024, 512)], fill=(0, 255, 255), width=1)
        name = f"{tag}_{p['disaster']}_{p['pair_id']}_{side}.jpg"; im.save(OUT / name); print("saved", OUT / name)
