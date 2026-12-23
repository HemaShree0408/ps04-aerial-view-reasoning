"""Stage 5: building damage with the team's Siamese U-Net (models/unet_best.pt).

Architecture copied from PS04_maskrcnn_unet_colab.ipynb, Part B (cell 25); the checkpoint loads with
all keys matching. Input: before and after as two separate RGB images, ImageNet-normalised.
Output: 4 scores per pixel, index order = checkpoint "levels" (no-damage, minor, major, destroyed).
Each building's level = argmax of (mean scores inside its pixels + tau * shift).
"""
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .segmentation import device

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Up(nn.Module):
    """One decoder step: enlarge, join the skip connection, mix."""

    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        layer = lambda i: nn.Sequential(nn.Conv2d(i, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))
        self.mix = nn.Sequential(layer(c_in + c_skip), layer(c_out))

    def forward(self, x, skip):
        return self.mix(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="nearest"), skip], 1))


class DamageUNet(nn.Module):
    def __init__(self, encoder="resnet34.a1_in1k"):
        super().__init__()
        import timm
        self.encoder = timm.create_model(encoder, pretrained=False, features_only=True)
        c = self.encoder.feature_info.channels()          # 64, 64, 128, 256, 512
        d = [32, 64, 128, 192, 256]
        self.join = nn.ModuleList(nn.Conv2d(3 * i, o, 1) for i, o in zip(c, d))
        self.up = nn.ModuleList(Up(d[i + 1], d[i], d[i]) for i in range(4))
        self.out = nn.Sequential(nn.Dropout2d(.2), nn.Conv2d(d[0], 4, 1))

    def forward(self, before, after):
        feats = self.encoder(torch.cat([before, after]))
        x = []
        for f, join in zip(feats, self.join):
            a, b = f.chunk(2)
            x.append(join(torch.cat([a, b, b - a], 1)))
        y = x[4]
        for i in (3, 2, 1, 0):
            y = self.up[i](y, x[i])
        return F.interpolate(self.out(y), size=before.shape[-2:], mode="bilinear", align_corners=False)


_lock = threading.Lock()
_model = None
_meta = {}


def load():
    global _model, _meta
    with _lock:
        if _model is None:
            ck = torch.load(config.UNET_PATH, map_location="cpu", weights_only=True)
            m = DamageUNet(ck.get("encoder", "resnet34.a1_in1k"))
            m.load_state_dict(ck["model"], strict=True)
            _model = m.to(device()).eval()
            _meta = {"levels": ck.get("levels", config.LEVELS), "tau": float(ck.get("tau", 0.0)),
                     "shift": np.array(ck.get("shift", [0, 0, 0, 0]), np.float32),
                     "macro_f1": ck.get("macro_f1"), "epoch": ck.get("epoch")}
    return _model, _meta


def _tensor(a):
    return torch.from_numpy(((a.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


@torch.no_grad()
def score_map(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """RGB uint8 HxWx3 arrays -> (4, H, W) scores, averaged with the mirrored image (as in training)."""
    model, _ = load()
    h, w = before.shape[:2]
    ph, pw = -h % 32, -w % 32
    a, b = (F.pad(_tensor(v)[None], (0, pw, 0, ph)).to(device()) for v in (before, after))
    z = model(a, b) + model(a.flip(3), b.flip(3)).flip(3)
    return (z[0, :, :h, :w].float() / 2).cpu().numpy()


def grade_instances(z: np.ndarray, lab: np.ndarray, n: int):
    """Mean scores inside each numbered building -> list of (level, confidence) for labels 1..n."""
    _, meta = load()
    if n == 0:
        return []
    flat = lab.ravel()
    size = np.bincount(flat, minlength=n + 1)[1:].astype(np.float32)
    sums = np.stack([np.bincount(flat, weights=z[c].ravel(), minlength=n + 1)[1:] for c in range(4)], 1)
    mean = sums / np.maximum(size, 1)[:, None] + meta["tau"] * meta["shift"]
    p = np.exp(mean - mean.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    idx = mean.argmax(1)
    return [(meta["levels"][k], round(float(p[i, k]), 3)) for i, k in enumerate(idx)]
