"""Metadata check (Stage 2a): does the image file itself say it is a satellite / aerial image?

If BOTH the before and after files carry satellite metadata, the VLM image check is skipped and the
pair goes straight to segmentation. Otherwise the VLM (Qwen3.5-2B) does the image check.

Counted as satellite metadata:
  * GeoTIFF georeferencing tags (ModelPixelScale, ModelTiepoint, ModelTransformation, GeoKeyDirectory)
  * a satellite sensor / provider / "satellite" keyword in EXIF text fields (ImageDescription, Make,
    Model, Software, Artist, Copyright, XPComment, XPKeywords, UserComment), XMP or PNG text chunks
GPS coordinates alone do NOT count: every phone photo has them.

Based on the team's metadata.py (Pillow EXIF / GPS reader).
"""
import re

from PIL import ExifTags, Image

GEOTIFF_TAGS = {33550: "ModelPixelScale", 33922: "ModelTiepoint", 34264: "ModelTransformation",
                34735: "GeoKeyDirectory"}
TEXT_TAGS = {"ImageDescription", "Make", "Model", "Software", "Artist", "Copyright",
             "XPComment", "XPKeywords", "XPTitle", "XPSubject", "UserComment"}
SATELLITE_WORDS = re.compile(
    r"satellite|worldview|geoeye|quickbird|ikonos|maxar|digitalglobe|sentinel-?\d|landsat|"
    r"planetscope|skysat|pl[eé]iades|spot-?\d|gaofen|kompsat|cartosat|resourcesat|orthophoto|"
    r"orthoimage|xbd|xview", re.I)


def _text(v):
    if isinstance(v, bytes):
        for enc in ("utf-16-le", "utf-8", "latin-1"):
            try:
                return v.decode(enc).replace("\x00", "")
            except UnicodeDecodeError:
                continue
    return str(v)


def read_metadata(path) -> dict:
    """Same idea as metadata.py: EXIF (+GPS), plus GeoTIFF tags, XMP and PNG text."""
    out = {"exif": {}, "gps": {}, "geotiff": [], "text_chunks": {}}
    with Image.open(path) as img:
        exif = img.getexif()
        for tag_id, value in exif.items():
            out["exif"][ExifTags.TAGS.get(tag_id, tag_id)] = _text(value)[:300]
        try:
            for k, v in exif.get_ifd(ExifTags.IFD.Exif).items():      # UserComment lives here
                out["exif"][ExifTags.TAGS.get(k, k)] = _text(v)[:300]
            out["gps"] = {ExifTags.GPSTAGS.get(k, k): str(v) for k, v in exif.get_ifd(ExifTags.IFD.GPSInfo).items()}
        except Exception:
            pass
        tags = getattr(img, "tag_v2", None)                            # TIFF / GeoTIFF
        if tags is not None:
            out["geotiff"] = [name for tid, name in GEOTIFF_TAGS.items() if tid in tags]
        for k, v in img.info.items():                                  # XMP, PNG tEXt/iTXt, comments
            if k in ("xmp", "XML:com.adobe.xmp", "comment") or isinstance(v, str):
                out["text_chunks"][str(k)] = _text(v)[:2000]
    return out


def satellite_evidence(path):
    """-> short description of the metadata that marks the file as satellite imagery, or None."""
    try:
        md = read_metadata(path)
    except Exception:
        return None
    if md["geotiff"]:
        return "GeoTIFF tags: " + ", ".join(md["geotiff"])
    fields = {k: v for k, v in md["exif"].items() if k in TEXT_TAGS}
    fields.update(md["text_chunks"])
    for k, v in fields.items():
        m = SATELLITE_WORDS.search(v)
        if m:
            return f"{k} mentions '{m.group(0)}'"
    return None


def check_images(before, after):
    """-> guard-style result when both files carry satellite metadata, else None (use the VLM)."""
    eb, ea = satellite_evidence(before), satellite_evidence(after)
    if not (eb and ea):
        return None
    return {"usable_for_analysis": True, "checked_by": "image metadata (VLM skipped)",
            "metadata_before": eb, "metadata_after": ea,
            "reason": "both files carry satellite metadata"}


if __name__ == "__main__":
    import json
    import sys
    for p in sys.argv[1:]:
        print(p, "->", satellite_evidence(p))
        print(json.dumps(read_metadata(p), indent=1, default=str)[:1500])
