"""Paths, settings and the .env loader. Every setting can be overridden by an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env(path=ROOT / ".env"):
    """Minimal .env reader (KEY=VALUE lines). Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
SCENES = OUTPUTS / "scenes"            # cached scene JSON, one per image pair
UPLOADS = OUTPUTS / "uploads"          # images uploaded through the API
ANNOTATIONS = OUTPUTS / "annotations"  # rendered evidence images
DATA = ROOT / "CIT_Hackathon_PS04_aerial"
for _d in (MODELS, SCENES, UPLOADS, ANNOTATIONS):
    _d.mkdir(parents=True, exist_ok=True)

# Models
UNET_PATH = Path(os.environ.get("UNET_PATH", MODELS / "unet_best.pt"))
M2F_MODEL = os.environ.get("M2F_MODEL", str(MODELS / "mask2former_kit"))   # local kit weights (v2)
M2F_CLASS_FILE = MODELS / "m2f_building_class.json"   # written by segmentation.calibrate()
MIN_BUILDING_AREA = int(os.environ.get("MIN_BUILDING_AREA", 40))   # footprint contour area in px (kit value)
DEVICE = os.environ.get("DEVICE", "")   # "" = cuda if available, else cpu

# VLM: Qwen3.5-2B, local
GUARDRAIL_MODE = os.environ.get("GUARDRAIL_MODE", "warn").lower()   # strict | warn | off
LOCAL_VLM_MODEL = os.environ.get("LOCAL_VLM_MODEL", "Qwen/Qwen3.5-2B")

# Damage labels (dataset spelling) and answer vocabulary
LEVELS = ["no-damage", "minor-damage", "major-damage", "destroyed"]
DAMAGED = {"minor-damage", "major-damage", "destroyed"}
UNCLASSIFIED = "un-classified"
CBD = "cannot be determined"
QUADRANT_NAMES = ["top-left", "top-right", "bottom-left", "bottom-right"]
