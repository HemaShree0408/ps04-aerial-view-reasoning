"""Read xBD-style label files (training / practice). Used for calibration, testing and the
`--use-labels` benchmark mode, never at test time."""
import json
import re


def parse_wkt(wkt):
    n = list(map(float, re.findall(r"-?\d+(?:\.\d+)?", wkt)))
    pts = list(zip(n[0::2], n[1::2]))
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return [list(p) for p in pts]


def load_label_buildings(path):
    d = json.loads(open(path, encoding="utf-8").read())
    return [{"uid": f["properties"].get("uid"), "damage": f["properties"]["subtype"], "polygon": parse_wkt(f["wkt"])}
            for f in d["features"]["xy"]]
