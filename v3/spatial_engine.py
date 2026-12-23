"""PS04 spatial engine: building centres, region assignment, counting/comparison,
evidence regions, region-overlap scoring and building-level damage maps.

Input is a list of buildings {"poly": [(x, y), ...], "cls": subtype}, from the
label JSON (training/practice) or from a model's predictions (test).

    python spatial_engine.py evaluate   # score against practice/answers.jsonl
    python spatial_engine.py map <pair_id> [practice|train]   # render a damage map
"""
import json, math, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent / "CIT_Hackathon_PS04_aerial"
W = H = 1024
MID = 512
CBD = "cannot be determined"

DAMAGED = {"minor-damage", "major-damage", "destroyed"}
UNCLASSIFIED = "un-classified"
QUADRANTS = {"top-left": (0, 0, 512, 512), "top-right": (512, 0, 1024, 512),
             "bottom-left": (0, 512, 512, 1024), "bottom-right": (512, 512, 1024, 1024)}
HALVES = {"left": (0, 0, 512, 1024), "right": (512, 0, 1024, 1024),
          "top": (0, 0, 1024, 512), "bottom": (0, 512, 1024, 1024)}
FULL = (0, 0, W, H)
# Longest phrase first: "damaged buildings (minor, major or destroyed)" contains
# "destroyed", and "undamaged" contains "damaged".
LEVELS = [("damaged buildings (minor, major or destroyed)", DAMAGED),
          ("buildings with minor damage", {"minor-damage"}),
          ("buildings with major damage", {"major-damage"}),
          ("undamaged buildings", {"no-damage"}),
          ("destroyed buildings", {"destroyed"})]


# ---------- geometry ----------
def parse_wkt(wkt):
    n = list(map(float, re.findall(r"-?\d+(?:\.\d+)?", wkt)))
    return list(zip(n[0::2], n[1::2]))


def centroid(pts):
    """Area centroid (shoelace). Falls back to the vertex mean for degenerate polygons."""
    a = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        c = x0 * y1 - x1 * y0
        a += c; cx += (x0 + x1) * c; cy += (y0 + y1) * c
    if abs(a) < 1e-9:
        return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    return cx / (3 * a), cy / (3 * a)


def quadrant_of(c):
    """x or y == 512 goes right / bottom (half-open intervals [0,512), [512,1024))."""
    return ("top" if c[1] < MID else "bottom") + "-" + ("left" if c[0] < MID else "right")


def half_of(c, axis):
    return ("left" if c[0] < MID else "right") if axis == "lr" else ("top" if c[1] < MID else "bottom")


def in_scope(c, scope):
    return scope is None or quadrant_of(c) == scope


def union_box(polys):
    """Evidence box: floor of the minimum, floor+1 of the maximum, clipped to the image."""
    xs = [x for p in polys for x, _ in p]; ys = [y for p in polys for _, y in p]
    return [max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
            min(W, math.floor(max(xs)) + 1), min(H, math.floor(max(ys)) + 1)]


def iou(a, b):
    if a is None or b is None:
        return float(a is None and b is None)
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


# ---------- loading ----------
def load_label_buildings(path):
    feats = json.load(open(path))["features"]["xy"]
    out = []
    for f in feats:
        pts = parse_wkt(f["wkt"])
        if pts[0] == pts[-1]:
            pts = pts[:-1]
        out.append({"uid": f["properties"].get("uid"), "cls": f["properties"]["subtype"],
                    "poly": pts, "c": centroid(pts)})
    return out


# ---------- question parsing ----------
def parse_question(text):
    t = text.strip()
    m = re.search(r"\b(left|right|top|bottom) half of the image (?:is )?(?:have )?.*?than the (left|right|top|bottom) half", t)
    if m and ("damaged" in t):
        return {"type": 3, "a": m.group(1), "b": m.group(2)}
    if re.search(r"which quadrant", t, re.I):
        # "(minor, major or destroyed)" also contains "destroyed": test for it first.
        subs = DAMAGED if ("damaged buildings" in t or "minor" in t) else {"destroyed"}
        return {"type": 2, "subs": subs}
    if re.match(r"(how many|count)\b", t, re.I):
        for phrase, subs in LEVELS:
            if phrase in t:
                q = re.search(r"(top-left|top-right|bottom-left|bottom-right) quadrant", t)
                rest = t.replace(phrase, "")
                if q:
                    rest = rest.replace(q.group(0), "")
                # Anything beyond "<count> <level> in the image/quadrant" is out of scope.
                if re.fullmatch(r"\s*(How many\s+are there|Count the)\s+in the (image|)\s*\??\.?\s*", rest, re.I):
                    return {"type": 1, "subs": subs, "scope": q.group(1) if q else None}
    return {"type": 4}


# ---------- answering ----------
def answer(question, blds):
    """Return (answer, region box or None, region_name or None, evidence uids)."""
    p = parse_question(question)
    unc = [b for b in blds if b["cls"] == UNCLASSIFIED]

    if p["type"] == 1:
        sel = [b for b in blds if b["cls"] in p["subs"] and in_scope(b["c"], p["scope"])]
        if sel:
            return len(sel), union_box([b["poly"] for b in sel]), None, [b["uid"] for b in sel]
        return 0, list(QUADRANTS[p["scope"]] if p["scope"] else FULL), None, []

    if p["type"] == 2:
        if not blds:
            return CBD, None, None, []
        cnt = Counter({k: 0 for k in QUADRANTS})
        for b in blds:
            if b["cls"] in p["subs"]:
                cnt[quadrant_of(b["c"])] += 1
        ranked = cnt.most_common()
        best, top = ranked[0]
        second = ranked[1][1]
        # Unclassified buildings could carry damage; if they could close the gap, abstain.
        if len(unc) >= top - second and unc:
            return CBD, None, None, []
        if top == 0 or top == second:  # no damage at all / tie: assumption, not seen in practice
            return CBD, None, None, []
        ev = [b["uid"] for b in blds if b["cls"] in p["subs"] and quadrant_of(b["c"]) == best]
        return best, list(QUADRANTS[best]), best, ev

    if p["type"] == 3:
        if not blds:
            return CBD, None, None, []
        a, b_ = p["a"], p["b"]
        axis = "lr" if a in ("left", "right") else "tb"
        ca = sum(b["cls"] in DAMAGED and half_of(b["c"], axis) == a for b in blds)
        cb = sum(b["cls"] in DAMAGED and half_of(b["c"], axis) == b_ for b in blds)
        if unc and len(unc) >= abs(ca - cb):
            return CBD, None, None, []
        ans = "yes" if ca > cb else "no"
        win = a if ca > cb else b_  # region is the half with more damage (on a tie: the other half; assumption)
        ev = [b["uid"] for b in blds if b["cls"] in DAMAGED and half_of(b["c"], axis) == win]
        return ans, list(HALVES[win]), f"{win} half", ev

    return CBD, None, None, []


# ---------- damage map ----------
COLOURS = {"no-damage": (46, 204, 113), "minor-damage": (241, 196, 15), "major-damage": (230, 126, 34),
           "destroyed": (231, 76, 60), UNCLASSIFIED: (149, 165, 166)}


def damage_map(post_img, blds, out_path, pre_img=None, evidence=None, region=None, title=None):
    """Building-level damage map: per-building fill + outline on the post image, centre lines,
    evidence buildings emphasised, evidence region boxed, legend with counts per class."""
    from PIL import Image, ImageDraw
    post = Image.open(post_img).convert("RGBA")
    layer = Image.new("RGBA", post.size, (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
    ev = set(evidence or [])
    for b in blds:
        col = COLOURS.get(b["cls"], (255, 255, 255))
        dim = ev and b["uid"] not in ev
        d.polygon(b["poly"], fill=col + ((35 if dim else 110),), outline=col + (255,), width=1 if dim else 2)
        cx, cy = b["c"]; d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(255, 255, 255, 230))
    d.line([(MID, 0), (MID, H)], fill=(0, 255, 255, 160), width=1)
    d.line([(0, MID), (W, MID)], fill=(0, 255, 255, 160), width=1)
    if region:
        d.rectangle(region, outline=(255, 255, 255, 255), width=3)
    m = Image.alpha_composite(post, layer).convert("RGB")

    counts = Counter(b["cls"] for b in blds)
    panels = [Image.open(pre_img).convert("RGB")] if pre_img else []
    panels.append(m)
    legend_h = 40
    canvas = Image.new("RGB", (W * len(panels), H + legend_h), (20, 20, 20))
    for i, im in enumerate(panels):
        canvas.paste(im.resize((W, H)), (i * W, legend_h))
    dc = ImageDraw.Draw(canvas); x = 10
    if title:
        dc.text((x, 4), title, fill=(255, 255, 255)); x = 10
    for k, col in COLOURS.items():
        dc.rectangle([x, 22, x + 12, 34], fill=col)
        label = f"{k}: {counts.get(k, 0)}"; dc.text((x + 16, 22), label, fill=(230, 230, 230))
        x += 30 + 7 * len(label)
    canvas.save(out_path)
    return out_path


# ---------- CLI ----------
def evaluate(split="practice"):
    qs = [json.loads(l) for l in open(ROOT / split / "answers.jsonl")]
    ok = 0; ious = []; rows = []
    for q in qs:
        blds = load_label_buildings(ROOT / split / "labels" / f"{q['pair_id']}.json")
        ans, reg, _, _ = answer(q["question"], blds)
        good = str(ans) == str(q["answer"])
        ok += good
        i = iou(reg, q["region"]); ious.append(i)
        if not good or i < 0.999:
            rows.append(f"  {q['id']} t{q['type']} {q['question'][:60]!r}: got {ans} {reg}  key {q['answer']} {q['region']}  IoU {i:.2f}")
    print(f"answers {ok}/{len(qs)}   mean region IoU {sum(ious)/len(ious):.3f}   "
          f"IoU>=0.5: {sum(i >= .5 for i in ious)}/{len(ious)}")
    print("\n".join(rows))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if cmd == "evaluate":
        evaluate()
    elif cmd == "map":
        pid = sys.argv[2]; split = sys.argv[3] if len(sys.argv) > 3 else "practice"
        blds = load_label_buildings(ROOT / split / "labels" / f"{pid}.json")
        out = Path(__file__).parent / "damage_maps"; out.mkdir(exist_ok=True)
        print(damage_map(ROOT / split / "images" / f"{pid}_post.jpg", blds, out / f"{pid}_map.png",
                         pre_img=ROOT / split / "images" / f"{pid}_pre.jpg", title=pid))
