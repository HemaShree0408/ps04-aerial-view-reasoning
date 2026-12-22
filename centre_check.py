"""Check which building-centre definition and region rules reproduce the practice answers."""
import json, re, sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "E:/Hackathon/CIT_Hackathon_PS04_aerial")
MID = 512
DAMAGED = {"minor-damage", "major-damage", "destroyed"}


def parse_wkt(wkt):
    nums = list(map(float, re.findall(r"-?\d+(?:\.\d+)?", wkt)))
    return list(zip(nums[0::2], nums[1::2]))


def area_centroid(pts):
    """True polygon centroid (shoelace formula)."""
    a = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        c = x0 * y1 - x1 * y0
        a += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c
    if abs(a) < 1e-9:
        return vertex_mean(pts)
    return cx / (3 * a), cy / (3 * a)


def vertex_mean(pts):
    p = pts[:-1] if pts[0] == pts[-1] else pts
    return sum(x for x, _ in p) / len(p), sum(y for _, y in p) / len(p)


def bbox_centre(pts):
    xs, ys = [x for x, _ in pts], [y for _, y in pts]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


CENTRES = {"area_centroid": area_centroid, "vertex_mean": vertex_mean, "bbox_centre": bbox_centre}


def load_buildings(pair_id, centre_fn):
    d = json.load(open(ROOT / "practice/labels" / f"{pair_id}.json"))
    out = []
    for f in d["features"]["xy"]:
        pts = parse_wkt(f["wkt"])
        out.append({"sub": f["properties"]["subtype"], "c": centre_fn(pts), "pts": pts})
    return out


def part_of(c, strict_left=True):
    """Return (quadrant, lr-half, tb-half). x==512 goes right/bottom when strict_left."""
    x, y = c
    left = x < MID if strict_left else x <= MID
    top = y < MID if strict_left else y <= MID
    return (("top" if top else "bottom") + "-" + ("left" if left else "right"),
            "left" if left else "right", "top" if top else "bottom")


LEVELS = {"undamaged buildings": {"no-damage"}, "buildings with minor damage": {"minor-damage"},
          "buildings with major damage": {"major-damage"}, "destroyed buildings": {"destroyed"},
          "damaged buildings (minor, major or destroyed)": DAMAGED}


def answer(q, blds):
    text = q["question"]
    # type 1
    for name, subs in sorted(LEVELS.items(), key=lambda kv: -len(kv[0])):
        if name in text and ("How many" in text or "Count" in text):
            m = re.search(r"(top-left|top-right|bottom-left|bottom-right) quadrant", text)
            sel = [b for b in blds if b["sub"] in subs and (not m or part_of(b["c"])[0] == m.group(1))]
            return len(sel)
    if "Which quadrant" in text:
        subs = {"destroyed"} if "destroyed" in text else DAMAGED
        if not blds:
            return "cannot be determined"
        cnt = {k: 0 for k in ["top-left", "top-right", "bottom-left", "bottom-right"]}
        for b in blds:
            if b["sub"] in subs:
                cnt[part_of(b["c"])[0]] += 1
        return max(cnt, key=cnt.get)
    m = re.search(r"the (left|right|top|bottom) half .* than the (left|right|top|bottom) half", text)
    if m:
        if not blds:
            return "cannot be determined"
        a, b_ = m.groups()
        idx = 1 if a in ("left", "right") else 2
        ca = sum(1 for b in blds if b["sub"] in DAMAGED and part_of(b["c"])[idx] == a)
        cb = sum(1 for b in blds if b["sub"] in DAMAGED and part_of(b["c"])[idx] == b_)
        return "yes" if ca > cb else "no"
    return "cannot be determined"


qs = [json.loads(l) for l in open(ROOT / "practice/answers.jsonl")]
for name, fn in CENTRES.items():
    wrong = []
    for q in qs:
        got = answer(q, load_buildings(q["pair_id"], fn))
        if str(got) != str(q["answer"]):
            wrong.append((q["id"], q["question"], got, q["answer"]))
    print(f"{name:14s} {len(qs) - len(wrong)}/{len(qs)} correct")
    for w in wrong:
        print("   WRONG", w)

# How often does the centre choice change which part a building falls in?
import glob
diff = edge = total = 0
for f in glob.glob(str(ROOT / "train/labels/*.json")) + glob.glob(str(ROOT / "practice/labels/*.json")):
    for feat in json.load(open(f))["features"]["xy"]:
        pts = parse_wkt(feat["wkt"]); total += 1
        parts = {part_of(fn(pts))[0] for fn in CENTRES.values()}
        diff += len(parts) > 1
        xs, ys = [x for x, _ in pts], [y for _, y in pts]
        edge += (min(xs) < MID < max(xs)) or (min(ys) < MID < max(ys))
print(f"\nbuildings: {total}, straddling a centre line: {edge}, part changes with centre method: {diff}")
