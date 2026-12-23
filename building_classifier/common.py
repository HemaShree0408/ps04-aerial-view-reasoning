"""Shared pieces: classes, polygon parsing, building crops, and the Siamese classifier model."""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

STORE = 128        # side of the saved crops (pixels)
INPUT = 112        # side the model sees (random crop in training, centre crop otherwise)
CONTEXT = 1.6      # crop side = CONTEXT x the building's longest side ...
MIN_SIDE = 32      # ... but never smaller than this many image pixels

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def parse_wkt(wkt):
    """POLYGON ((x y, x y, ...)) -> (N, 2) float array of the outer ring."""
    ring = wkt.split("),")[0]
    n = list(map(float, re.findall(r"-?\d+(?:\.\d+)?", ring)))
    return np.array(n, np.float32).reshape(-1, 2)


def load_buildings(label_path):
    """All buildings of one label file: [{'uid', 'damage', 'polygon'}]."""
    d = json.loads(Path(label_path).read_text())
    return [{"uid": f["properties"].get("uid"), "damage": f["properties"].get("subtype"),
             "polygon": parse_wkt(f["wkt"])} for f in d["features"]["xy"]], d.get("metadata", {})


def crop_box(polygon, w, h):
    """Square box (x0, y0, side) centred on the building, with context around it."""
    x0, y0 = polygon.min(0)
    x1, y1 = polygon.max(0)
    side = max(CONTEXT * max(x1 - x0, y1 - y0), MIN_SIDE)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - side / 2, cy - side / 2, side


def crop(img, box, size=STORE, interp=cv2.INTER_LINEAR):
    """Cut a square box out of img (padding with zeros past the edge) and resize it to size x size."""
    x0, y0, side = box
    s = size / side
    m = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(img, m, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def make_crops(pre, post, polygon):
    """pre/post: HxWx3 uint8 RGB. Returns (pre_crop, post_crop, mask_crop) at STORE x STORE."""
    h, w = post.shape[:2]
    box = crop_box(polygon, w, h)
    # mask drawn directly in crop coordinates (exact even for tiny buildings)
    x0, y0, side = box
    p = (polygon - [x0, y0]) * (STORE / side)
    mask = np.zeros((STORE, STORE), np.uint8)
    cv2.fillPoly(mask, [np.round(p).astype(np.int32)], 255)
    return crop(pre, box), crop(post, box), mask


def to_input(pre, post, mask):
    """uint8 crops (S,S,3),(S,S,3),(S,S) -> two float tensors (4,S,S): normalised RGB + mask in [0,1]."""
    m = mask.astype(np.float32)[..., None] / 255
    a = np.concatenate([(pre.astype(np.float32) / 255 - MEAN) / STD, m], -1)
    b = np.concatenate([(post.astype(np.float32) / 255 - MEAN) / STD, m], -1)
    return torch.from_numpy(a.transpose(2, 0, 1).copy()), torch.from_numpy(b.transpose(2, 0, 1).copy())


class SiameseClassifier(nn.Module):
    """One shared CNN looks at the before and after crops (RGB + building mask each).
    Features are compared as [before, after, after - before] and a small head gives 4 damage scores."""

    def __init__(self, encoder="resnet34", pretrained=True, n_classes=len(CLASSES), dropout=0.3):
        super().__init__()
        import timm
        self.encoder = timm.create_model(encoder, pretrained=pretrained, num_classes=0)
        self._add_mask_channel()
        c = self.encoder.num_features
        self.head = nn.Sequential(nn.Linear(3 * c, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(256, n_classes))

    def _add_mask_channel(self):
        """Make the first conv take 4 channels: pretrained RGB weights kept, mask channel starts at zero."""
        name = self.encoder.pretrained_cfg.get("first_conv", "conv1")
        if isinstance(name, (list, tuple)):
            name = name[0]
        old = self.encoder.get_submodule(name)
        new = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding,
                        old.dilation, old.groups, old.bias is not None)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :3] = old.weight
            if old.bias is not None:
                new.bias.copy_(old.bias)
        parent_name, _, attr = name.rpartition(".")
        setattr(self.encoder.get_submodule(parent_name) if parent_name else self.encoder, attr, new)

    def forward(self, before, after):
        f = self.encoder(torch.cat([before, after]))
        a, b = f.chunk(2)
        return self.head(torch.cat([a, b, b - a], 1))
