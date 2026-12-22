"""Nemotron (OpenRouter) vs a local VLM (Qwen3.5-4B) on the two jobs the VLM does in our pipeline.

    python compare_vlms.py                                   # both backends, both tests
    python compare_vlms.py --backends nemotron --test parse  # one backend / one test
    python compare_vlms.py --nemotron-model nvidia/nemotron-3.5-super-vl   # paid endpoint

Same prompts (backend/vlm.py), same cases, same scoring for both models.

Test 1, question parsing (text only): the 50 practice questions + 28 new wordings (paraphrases and
  out-of-scope questions, like the hidden test). Correct = same type, damage levels, region and halves.
Test 2, image guardrail (images): real pairs (must pass), mismatched places (must fail) and
  non-satellite images (must fail).
A failed call (HTTP error, no JSON, wrong fields) counts as wrong and is listed separately.
"""
import argparse
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw

from backend import config, query_parser, vlm

PRACTICE = config.DATA / "practice"
WORK = config.OUTPUTS / "vlm_compare"
D = ["minor", "major", "destroyed"]
ALL = ["no_damage", "minor", "major", "destroyed"]

# (question, expected: type, levels, region, halves)
EXTRA_QUESTIONS = [
    ("How many buildings were completely destroyed?", ("count", ["destroyed"], None, [])),
    ("What's the number of houses with no damage in the upper-left quadrant?", ("count", ["no_damage"], "top-left", [])),
    ("Tell me how many structures have major damage in the bottom-right quadrant.", ("count", ["major"], "bottom-right", [])),
    ("How many buildings show minor damage?", ("count", ["minor"], None, [])),
    ("Number of damaged buildings in the lower-left quadrant?", ("count", D, "bottom-left", [])),
    ("How many intact buildings are in the top-right quadrant?", ("count", ["no_damage"], "top-right", [])),
    ("How many buildings are there in total?", ("count", ALL, None, [])),
    ("Count the buildings that were flattened in the top-left quadrant.", ("count", ["destroyed"], "top-left", [])),
    ("Which quadrant suffered the most damage?", ("most_damaged_quadrant", D, None, [])),
    ("In which quarter of the image are the most buildings destroyed?", ("most_damaged_quadrant", ["destroyed"], None, [])),
    ("Which quadrant has the highest number of damaged structures?", ("most_damaged_quadrant", D, None, [])),
    ("Is there more damage in the right half than in the left half?", ("compare_halves", D, None, ["right", "left"])),
    ("Does the top half have more damaged buildings than the bottom half?", ("compare_halves", D, None, ["top", "bottom"])),
    ("Is the bottom half worse hit than the top half?", ("compare_halves", D, None, ["bottom", "top"])),
    ("Are more buildings damaged on the left side of the image than on the right side?", ("compare_halves", D, None, ["left", "right"])),
    ("How many people were injured?", ("unsupported", [], None, [])),
    ("Which building is a school?", ("unsupported", [], None, [])),
    ("When did the disaster happen?", ("unsupported", [], None, [])),
    ("What was the wind speed during the storm?", ("unsupported", [], None, [])),
    ("How much will it cost to rebuild the destroyed houses?", ("unsupported", [], None, [])),
    ("Which street has the most traffic?", ("unsupported", [], None, [])),
    ("How many cars were washed away?", ("unsupported", [], None, [])),
    ("Who owns the largest building?", ("unsupported", [], None, [])),
    ("Will this area flood again next year?", ("unsupported", [], None, [])),
    ("What is the population of this town?", ("unsupported", [], None, [])),
    ("Is the hospital still operational?", ("unsupported", [], None, [])),
    ("How many trees fell down?", ("unsupported", [], None, [])),
    ("How many families lost their homes?", ("unsupported", [], None, [])),
]


def parse_cases():
    cases = []
    for line in (PRACTICE / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = json.loads(line)["question"]
            r = query_parser.rule_parse(q) or query_parser.unsupported("")
            cases.append(("practice", q, (r["question_type"], r["damage_levels"], r["region"], r["comparison_regions"])))
    cases += [("new wording", q, e) for q, e in EXTRA_QUESTIONS]
    return cases


def parse_ok(got, exp):
    t, lv, reg, halves = exp
    if got["question_type"] != t:
        return False
    if t == "unsupported":
        return True
    return set(got["damage_levels"]) == set(lv) and got["region"] == reg and got["comparison_regions"] == halves


# ------------------------------------------------------------------ guardrail cases
def _save(im, name):
    WORK.mkdir(parents=True, exist_ok=True)
    p = WORK / name
    im.save(p)
    return p


def _non_satellite_images():
    """Ground-level photos if scikit-image is installed, plus a drawn chart and a text page."""
    out = []
    try:
        from skimage import data
        for name in ("astronaut", "coffee", "chelsea"):
            out.append((name, _save(Image.fromarray(getattr(data, name)()), f"ns_{name}.jpg")))
    except Exception:
        pass
    chart = Image.new("RGB", (800, 600), "white")
    d = ImageDraw.Draw(chart)
    for i, h in enumerate([120, 300, 210, 420, 260]):
        d.rectangle([80 + i * 130, 520 - h, 170 + i * 130, 520], fill=(52, 120, 200))
    d.line([(60, 520), (760, 520)], fill="black", width=3); d.line([(60, 80), (60, 520)], fill="black", width=3)
    d.text((300, 30), "Quarterly sales report", fill="black")
    out.append(("bar chart", _save(chart, "ns_chart.png")))
    page = Image.new("RGB", (800, 1000), (250, 250, 245))
    d = ImageDraw.Draw(page)
    for y in range(60, 960, 28):
        d.line([(60, y), (60 + (y * 37) % 600 + 100, y)], fill=(40, 40, 40), width=8)
    out.append(("text document", _save(page, "ns_document.png")))
    return out


def guard_cases():
    img = lambda pid, w: PRACTICE / "images" / f"{pid}_{w}.jpg"
    pids = sorted({p.name.split("_")[0] for p in (PRACTICE / "images").glob("*_pre.jpg")})
    by_dis = {}
    for pid in pids:
        lf = PRACTICE / "labels" / f"{pid}.json"
        dis = json.loads(lf.read_text())["metadata"]["disaster"] if lf.exists() else "?"
        by_dis.setdefault(dis, []).append(pid)
    one_each = [v[0] for v in by_dis.values()]
    cases = []
    for pid in one_each[:6]:                       # real pairs: must pass
        cases.append((f"real pair {pid}", img(pid, "pre"), img(pid, "post"),
                      {"before_is_satellite": True, "after_is_satellite": True, "same_area_apparent": True, "usable_for_analysis": True}))
    for a, b in zip(one_each[:4], one_each[1:5]):  # two different places: must fail
        cases.append((f"different places {a}/{b}", img(a, "pre"), img(b, "post"),
                      {"same_area_apparent": False, "usable_for_analysis": False}))
    ref = one_each[0]
    for name, p in _non_satellite_images():        # not satellite: must fail
        cases.append((f"non-satellite before: {name}", p, img(ref, "post"),
                      {"before_is_satellite": False, "usable_for_analysis": False}))
    return cases


# ------------------------------------------------------------------ runner
def run(backend, test, limit):
    rows = []
    if test in ("parse", "both"):
        for group, q, exp in parse_cases()[: limit or None]:
            t0 = time.time()
            try:
                got = query_parser.validate(vlm.parse_question_raw(q, backend)); err = None
                ok = parse_ok(got, exp)
            except vlm.VLMError as e:
                got, err, ok = None, str(e)[:160], False
            rows.append({"test": "parse", "group": group, "case": q, "ok": ok, "error": err, "sec": round(time.time() - t0, 2),
                         "got": got and [got["question_type"], got["damage_levels"], got["region"], got["comparison_regions"]],
                         "expected": list(exp)})
            print(f"  [{backend}] parse {'OK  ' if ok else ('ERR ' if err else 'MISS')} {q[:70]}", flush=True)
            if backend == "nemotron":
                time.sleep(1.0)                      # free-tier rate limit
    if test in ("guard", "both"):
        for name, b, a, exp in guard_cases()[: limit or None]:
            t0 = time.time()
            try:
                got = vlm.check_images(b, a, backend); err = None
                ok = all(got.get(k) == v for k, v in exp.items())
            except vlm.VLMError as e:
                got, err, ok = None, str(e)[:160], False
            rows.append({"test": "guard", "group": name.split(" ")[0], "case": name, "ok": ok, "error": err,
                         "sec": round(time.time() - t0, 2), "got": got, "expected": exp})
            print(f"  [{backend}] guard {'OK  ' if ok else ('ERR ' if err else 'MISS')} {name}", flush=True)
    return rows


def summary(results):
    print("\n" + "=" * 78)
    print(f"{'test':34s}" + "".join(f"{b:>22s}" for b in results))
    groups = []
    for rows in results.values():
        for r in rows:
            g = (r["test"], r["group"])
            if g not in groups:
                groups.append(g)
    for t, g in groups + [("parse", "ALL"), ("guard", "ALL")]:
        line = f"{t + ' / ' + g:34s}"
        any_rows = False
        for rows in results.values():
            sel = [r for r in rows if r["test"] == t and (g == "ALL" or r["group"] == g)]
            if sel:
                any_rows = True
                ok, err = sum(r["ok"] for r in sel), sum(r["error"] is not None for r in sel)
                line += f"{f'{ok}/{len(sel)}' + (f' ({err} err)' if err else ''):>22s}"
            else:
                line += f"{'-':>22s}"
        if any_rows:
            print(line)
    for t in ("parse", "guard"):
        line = f"{'avg seconds / call, ' + t:34s}"
        for rows in results.values():
            s = [r["sec"] for r in rows if r["test"] == t and r["error"] is None]
            line += f"{(f'{sum(s) / len(s):.2f}' if s else '-'):>22s}"
        print(line)
    print("=" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["nemotron", "qwen_local"])
    ap.add_argument("--test", choices=["parse", "guard", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nemotron-model", default=None, help="e.g. nvidia/nemotron-3.5-super-vl (paid) if the free one fails on images")
    args = ap.parse_args()
    if args.nemotron_model:
        config.NEMOTRON_MODEL = args.nemotron_model
    results = {}
    for b in args.backends:
        label = b if b != "nemotron" else f"nemotron"
        print(f"\n### {label}  ({config.NEMOTRON_MODEL if b == 'nemotron' else config.LOCAL_VLM_MODEL})")
        results[label] = run(b, args.test, args.limit)
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / "results.json"
    out.write_text(json.dumps(results, indent=1, default=str))
    summary(results)
    print(f"details (every case, what each model answered): {out}")
    for b, rows in results.items():
        bad = [r for r in rows if not r["ok"]]
        if bad:
            print(f"\n--- {b}: wrong or failed ---")
            for r in bad:
                print(f"  {r['test']:5s} {r['case'][:60]!r}: " + (f"ERROR {r['error']}" if r["error"] else f"got {r['got']}  expected {r['expected']}"))


if __name__ == "__main__":
    main()
