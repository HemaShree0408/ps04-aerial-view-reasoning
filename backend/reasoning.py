"""Stage 8: deterministic answering from the scene record. No model is called here.

Rules (verified on the practice key, 49/50 answers with region IoU ~1.0 using true labels):
- count: number of buildings at the levels, whole image or one quadrant. Region = union box of the
  counted buildings; if the count is 0, the searched area (quadrant or full image).
- most_damaged_quadrant: region = the winning quadrant box. No buildings, no matching building,
  or a tie -> "cannot be determined".
- compare_halves: yes / no; region = the half with more matching buildings (tie -> "no", region = the
  second half). No buildings -> "cannot be determined".
- If un-classified buildings could close the winner's lead, -> "cannot be determined".
- unsupported -> "cannot be determined", region null.
"""
from collections import Counter

from . import config, geometry

CANON = {"no_damage": "no-damage", "minor": "minor-damage", "major": "major-damage", "destroyed": "destroyed"}


def _levels(query):
    return {CANON[x] for x in query.get("damage_levels") or []} or set(config.DAMAGED)


def _result(answer, region, region_name=None, evidence=(), note=None):
    return {"answer": answer, "region": region, "region_name": region_name,
            "evidence_building_ids": list(evidence), "note": note}


def answer(query, scene):
    t = query["question_type"]
    w, h = scene["image_width"], scene["image_height"]
    blds = scene["buildings"]
    unc = [b for b in blds if b["damage"] == config.UNCLASSIFIED]

    if t == "count":
        subs, scope = _levels(query), query.get("region")
        sel = [b for b in blds if b["damage"] in subs and (scope is None or b["quadrant"] == scope)]
        if sel:
            return _result(len(sel), geometry.union_box([b["bbox"] for b in sel], w, h), scope,
                           [b["building_id"] for b in sel])
        area = geometry.quadrant_box(scope, w, h) if scope else [0, 0, w, h]
        return _result(0, area, scope, note="no matching buildings: region is the searched area")

    if t == "most_damaged_quadrant":
        if not blds:
            return _result(config.CBD, None, note="no buildings in the image")
        subs = _levels(query)
        cnt = Counter({q: 0 for q in config.QUADRANT_NAMES})
        for b in blds:
            if b["damage"] in subs:
                cnt[b["quadrant"]] += 1
        (best, top), (_, second) = cnt.most_common(2)
        if unc and len(unc) >= top - second:
            return _result(config.CBD, None, note="un-classified buildings could change the result")
        if top == 0:
            return _result(config.CBD, None, note="no matching buildings in any quadrant")
        if top == second:
            return _result(config.CBD, None, note="tie between quadrants")
        ev = [b["building_id"] for b in blds if b["damage"] in subs and b["quadrant"] == best]
        return _result(best, geometry.quadrant_box(best, w, h), best, ev)

    if t == "compare_halves":
        if not blds:
            return _result(config.CBD, None, note="no buildings in the image")
        a, b_ = query["comparison_regions"]
        key = "horizontal_half" if a in ("left", "right") else "vertical_half"
        subs = _levels(query)
        ca = sum(b["damage"] in subs and b[key] == a for b in blds)
        cb = sum(b["damage"] in subs and b[key] == b_ for b in blds)
        if unc and len(unc) >= abs(ca - cb):
            return _result(config.CBD, None, note="un-classified buildings could change the result")
        win = a if ca > cb else b_
        ev = [b["building_id"] for b in blds if b["damage"] in subs and b[key] == win]
        return _result("yes" if ca > cb else "no", geometry.half_box(win, w, h), f"{win} half", ev,
                       note=f"{a}: {ca}, {b_}: {cb}")

    return _result(config.CBD, None, note=query.get("reason") or "not answerable from the images")
