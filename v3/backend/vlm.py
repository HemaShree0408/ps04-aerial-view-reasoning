"""VLM calls with Qwen3.5-2B (runs locally, see local_vlm.py): image guardrail (Stage 2) and question parsing (Stage 7).

Any model / JSON problem raises VLMError: a processing failure, never an answer.
"""
import sys

from . import config


class VLMError(RuntimeError):
    pass


def model_name():
    return config.LOCAL_VLM_MODEL


def call(system, user_text, images=(), max_tokens=300):
    """One chat call -> parsed JSON dict."""
    from . import local_vlm
    try:
        return local_vlm.call(system, user_text, images, max_tokens)
    except Exception as e:
        raise VLMError(f"local VLM failed: {e}")


# ---------------------------------------------------------------- Stage 2: image guardrail
GUARD_SYSTEM = """You check inputs for a disaster damage-assessment system.
You receive two images: image 1 should be a BEFORE satellite/aerial image, image 2 an AFTER image of the same place.
Reply with ONLY this JSON object, no other text:
{"before_is_satellite": bool, "after_is_satellite": bool, "same_area_apparent": bool,
 "usable_for_analysis": bool, "reason": null or "short reason"}
Rules:
- *_is_satellite: true only for an overhead (top-down) satellite or aerial photo of the ground.
  Photos taken at ground level, selfies, screenshots, drawings, maps and charts are false.
- same_area_apparent: true if roads, building layout, rivers or coastline match, even when the
  after image shows damage, flooding, smoke, burn scars or different lighting.
- usable_for_analysis: true only if all three above are true and the images are not mostly cloud,
  black, blank or too blurry to see buildings.
- reason: null when usable, otherwise one short sentence."""

GUARD_KEYS = ("before_is_satellite", "after_is_satellite", "same_area_apparent", "usable_for_analysis")


def check_images(before, after):
    r = call(GUARD_SYSTEM, "Image 1 = before, image 2 = after. Check them.", [before, after], 200)
    for k in GUARD_KEYS:
        if not isinstance(r.get(k), bool):
            raise VLMError(f"guardrail field {k!r} missing or not a boolean: {r}")
    usable = all(r[k] for k in GUARD_KEYS)
    return {**{k: r[k] for k in GUARD_KEYS[:3]}, "usable_for_analysis": usable,
            "reason": None if usable else (r.get("reason") or "inputs failed the image check")}


# ---------------------------------------------------------------- Stage 7: question parsing
PARSE_SYSTEM = """You convert a question about a before/after disaster satellite image pair into JSON.
You NEVER answer the question and NEVER output counts, building IDs or coordinates.
Reply with ONLY this JSON object:
{"question_type": "count" | "most_damaged_quadrant" | "compare_halves" | "unsupported",
 "damage_levels": list of "no_damage" | "minor" | "major" | "destroyed",
 "region": null | "top-left" | "top-right" | "bottom-left" | "bottom-right",
 "comparison_regions": [] or two of "left" | "right" | "top" | "bottom",
 "reason": null or "short reason when unsupported"}
Rules:
- count: how many buildings at a damage level, in the whole image (region null) or one quadrant.
- most_damaged_quadrant: which quadrant has the most buildings at the given level(s). region null.
- compare_halves: is half A more damaged than half B. comparison_regions = [A, B] in the order asked.
- "damaged" (alone, or "minor, major or destroyed") = ["minor", "major", "destroyed"].
  "undamaged" / "no damage" / "intact" = ["no_damage"]. "destroyed" = ["destroyed"].
  "minor damage" = ["minor"]. "major damage" = ["major"]. "buildings" with no level = all four levels.
- unsupported: anything the images cannot answer from building outlines and damage levels, e.g.
  building use (hospital, school), people, casualties, population, cost, dates, time of day, cause,
  names, owners, future events, weather, or anything not about counting/comparing buildings.
  For unsupported: damage_levels [], region null, comparison_regions [].
- Quadrants and halves split the image at its centre."""


def parse_question_raw(text):
    return call(PARSE_SYSTEM, f"Question: {text}", (), 200)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ping":
        print(model_name(), call('Reply with ONLY {"ok": true}.', "ping", (), 20))
