"""Write satellite EXIF tags into a copy of an image (to demo the metadata path of the guardrail).

    python tools/add_satellite_metadata.py in_pre.jpg in_post.jpg --out demo_metadata --sensor "WorldView-2"
"""
import argparse
from pathlib import Path

from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("images", nargs="+")
p.add_argument("--out", default="demo_metadata")
p.add_argument("--sensor", default="WorldView-2")
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for f in a.images:
    img = Image.open(f).convert("RGB")
    exif = Image.Exif()
    exif[0x010E] = f"{a.sensor} satellite image, pan-sharpened RGB"   # ImageDescription
    exif[0x010F] = "Maxar"                                             # Make
    exif[0x0110] = a.sensor                                            # Model
    exif[0x0131] = "satellite ortho pipeline"                          # Software
    dst = out / Path(f).name
    img.save(dst, "JPEG", quality=95, exif=exif)
    print("wrote", dst)
