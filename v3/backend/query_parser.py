"""Stage 7: question -> validated structured query.

Two parsers, one schema:
1. Template rules: exact match of the organisers' question templates (fast, no VLM call).
2. Qwen3.5-2B VLM (local): every other wording, including paraphrases and out-of-scope questions.
Whatever the VLM returns is checked against a strict schema; anything invalid becomes "unsupported".
If the VLM is unreachable, an unmatched question becomes "unsupported" (abstain, never guess).
"""
import re

from . import vlm

LEVEL_KEYS = ["no_damage", "minor", "major", "destroyed"]
DAMAGED = ["minor", "major", "destroyed"]
QUADS = {"top-left", "top-right", "bottom-left", "bottom-right"}
OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
TYPES = {"count", "most_damaged_quadrant", "compare_halves", "unsupported"}

# Longest phrase first: "damaged buildings (minor, major or destroyed)" contains "destroyed",
# and "undamaged" contains "damaged".
TEMPLATE_LEVELS = [("damaged buildings (minor, major or destroyed)", DAMAGED),
                   ("buildings with minor damage", ["minor"]),
                   ("buildings with major damage", ["major"]),
                   ("undamaged buildings", ["no_damage"]),
                   ("destroyed buildings", ["destroyed"]),
                   ("damaged buildings", DAMAGED)]


def unsupported(reason):
    return {"question_type": "unsupported", "damage_levels": [], "region": None,
            "comparison_regions": [], "reason": reason}


def validate(q):
    """Strict schema check of a parsed query."""
    if not isinstance(q, dict):
        return unsupported("invalid parse: not an object")
    t = q.get("question_type")
    if t not in TYPES:
        return unsupported(f"invalid parse: type {t!r}")
    if t == "unsupported":
        return unsupported(q.get("reason") or "not answerable from the images")
    lv = q.get("damage_levels") or []
    if not isinstance(lv, list) or not lv or any(x not in LEVEL_KEYS for x in lv):
        return unsupported(f"invalid parse: damage levels {lv!r}")
    region, comp = q.get("region"), q.get("comparison_regions") or []
    if t == "count":
        if region not in QUADS | {None}:
            return unsupported(f"invalid parse: region {region!r}")
        comp = []
    elif t == "most_damaged_quadrant":
        region, comp = None, []
    else:
        if (not isinstance(comp, list) or len(comp) != 2 or comp[0] not in OPPOSITE
                or OPPOSITE[comp[0]] != comp[1]):
            return unsupported(f"invalid parse: halves {comp!r}")
        region = None
    return {"question_type": t, "damage_levels": sorted(set(lv), key=LEVEL_KEYS.index),
            "region": region, "comparison_regions": list(comp), "reason": None}


def rule_parse(text):
    """Exact organiser templates -> query, else None."""
    t = " ".join(text.strip().split())
    m = re.fullmatch(r"(?:Is|Does) the (left|right|top|bottom) half of the image (?:more damaged|have more damaged buildings) "
                     r"than the (left|right|top|bottom) half\??", t, re.I)
    if m:
        return validate({"question_type": "compare_halves", "damage_levels": DAMAGED,
                         "comparison_regions": [m.group(1).lower(), m.group(2).lower()]})
    if re.fullmatch(r"Which quadrant (?:of the image )?(?:has|contains) the (?:most|largest number of) "
                    r"(damaged buildings(?: \(minor, major or destroyed\))?|destroyed buildings)\??", t, re.I):
        lv = ["destroyed"] if "destroyed buildings" in t.lower() and "minor" not in t.lower() else DAMAGED
        return validate({"question_type": "most_damaged_quadrant", "damage_levels": lv})
    for phrase, lv in TEMPLATE_LEVELS:
        p = re.escape(phrase)
        scope = r"(?:the image|the (top-left|top-right|bottom-left|bottom-right) quadrant)"
        m = (re.fullmatch(rf"How many {p} are there in {scope}\??", t, re.I)
             or re.fullmatch(rf"Count the {p} in {scope}\.?", t, re.I))
        if m:
            return validate({"question_type": "count", "damage_levels": lv,
                             "region": m.group(1).lower() if m.group(1) else None})
    return None


def parse(text, use_vlm=True):
    """-> (validated query, source) where source is 'template', 'vlm' or 'fallback'."""
    q = rule_parse(text)
    if q is not None:
        return q, "template"
    if not use_vlm:
        return unsupported("no template matched and the VLM is disabled"), "fallback"
    try:
        return validate(vlm.parse_question_raw(text)), "vlm"
    except vlm.VLMError as e:
        return unsupported(f"question parser unavailable: {e}"), "fallback"
