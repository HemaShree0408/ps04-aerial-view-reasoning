"""Damage map and answer evidence drawn on the AFTER image (the source image is never modified)."""
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

from . import config

COLOURS = {"no-damage": (46, 204, 113), "minor-damage": (241, 196, 15), "major-damage": (230, 126, 34),
           "destroyed": (231, 76, 60), config.UNCLASSIFIED: (149, 165, 166)}


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def render(after_img, scene, result=None, out_path=None):
    """Damage map of every building. With `result`: evidence buildings highlighted, others dimmed,
    evidence region boxed, answer written in the header."""
    post = (after_img if isinstance(after_img, Image.Image) else Image.open(after_img)).convert("RGBA")
    w, h = scene["image_width"], scene["image_height"]
    if post.size != (w, h):
        post = post.resize((w, h))
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ev = set(result["evidence_building_ids"]) if result else set()
    cbd = result is not None and result["answer"] == config.CBD

    for b in scene["buildings"]:
        col = COLOURS.get(b["damage"], (255, 255, 255))
        dim = bool(result) and b["building_id"] not in ev
        poly = [tuple(p) for p in b["polygon"]]
        if len(poly) >= 3:
            d.polygon(poly, fill=col + ((30 if dim else 110),), outline=col + ((120 if dim else 255),), width=1 if dim else 2)
        if not dim:
            cx, cy = b["centroid"]
            d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(255, 255, 255, 230))

    d.line([(w / 2, 0), (w / 2, h)], fill=(0, 255, 255, 170), width=2)
    d.line([(0, h / 2), (w, h / 2)], fill=(0, 255, 255, 170), width=2)
    if result and result.get("region"):
        d.rectangle(result["region"], outline=(255, 255, 255, 255), width=4)
        d.rectangle([v + (2 if i < 2 else -2) for i, v in enumerate(result["region"])], outline=(0, 0, 0, 200), width=1)
    if cbd:
        d.rectangle([0, 0, w, h], fill=(0, 0, 0, 90))

    img = Image.alpha_composite(post, layer).convert("RGB")
    head = 64
    canvas = Image.new("RGB", (w, h + head), (17, 24, 39))
    canvas.paste(img, (0, head))
    dc = ImageDraw.Draw(canvas)
    f, fs = _font(22), _font(15)
    title = f"Answer: {result['answer']}" if result else f"Damage map: {scene['counts']['total']} buildings"
    if result and result.get("region_name"):
        title += f"   region: {result['region_name']}"
    dc.text((12, 6), title, fill=(255, 255, 255), font=f)
    counts = Counter(b["damage"] for b in scene["buildings"])
    x = 12
    for k in config.LEVELS + ([config.UNCLASSIFIED] if counts.get(config.UNCLASSIFIED) else []):
        dc.rectangle([x, 40, x + 14, 54], fill=COLOURS[k])
        label = f"{k}: {counts.get(k, 0)}"
        dc.text((x + 20, 38), label, fill=(229, 231, 235), font=fs)
        x += 40 + int(dc.textlength(label, font=fs))
    if out_path:
        canvas.save(out_path)
    return canvas
