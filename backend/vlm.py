"""Nemotron 3.5 Super VL via OpenRouter: image guardrail (Stage 2) and question parsing (Stage 7).

The key is read from OPENROUTER_API_KEY (.env). Only the standard library is used for HTTP.
Any network / API / JSON problem raises VLMError: a processing failure, never an answer.
"""
import base64
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request

from PIL import Image

from . import config

URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT, RETRIES = 90, 4
IMAGE_SIDE = 768        # images are downscaled before sending: enough to judge, fewer tokens


class VLMError(RuntimeError):
    pass


def _image_part(img):
    im = img.convert("RGB") if isinstance(img, Image.Image) else Image.open(img).convert("RGB")
    im.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


def call(system, user_text, images=(), max_tokens=300, backend=None):
    """One chat call -> parsed JSON dict. backend: 'nemotron' (OpenRouter API) or 'qwen_local'."""
    if (backend or config.VLM_BACKEND) == "qwen_local":
        from . import local_vlm
        try:
            return local_vlm.call(system, user_text, images, max_tokens)
        except Exception as e:
            raise VLMError(f"local VLM failed: {e}")
    if not config.OPENROUTER_API_KEY:
        raise VLMError("OPENROUTER_API_KEY is not set (put it in .env)")
    content = [{"type": "text", "text": user_text}] + [_image_part(p) for p in images]
    body = {"model": config.NEMOTRON_MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "temperature": 0, "max_tokens": max_tokens,
            "reasoning": {"enabled": False},
            "response_format": {"type": "json_object"}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), method="POST", headers={
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}", "Content-Type": "application/json",
        "X-Title": "PS04 aerial reasoning"})
    out = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                out = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < RETRIES - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise VLMError(f"HTTP {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < RETRIES - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise VLMError(f"network error: {e}")
    if "error" in out:
        raise VLMError(f"API error: {out['error']}")
    text = (out["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise VLMError(f"no JSON in reply: {text[:200]!r}")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        raise VLMError(f"invalid JSON ({e}): {text[:200]!r}")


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


def check_images(before, after, backend=None):
    r = call(GUARD_SYSTEM, "Image 1 = before, image 2 = after. Check them.", [before, after], 200, backend)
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


def parse_question_raw(text, backend=None):
    return call(PARSE_SYSTEM, f"Question: {text}", (), 200, backend)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ping":
        print(config.NEMOTRON_MODEL, call('Reply with ONLY {"ok": true}.', "ping", (), 20))
