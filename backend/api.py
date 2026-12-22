"""FastAPI server: the frontend at /, the JSON API under /api.

    uvicorn backend.api:app --host 0.0.0.0 --port 8000
"""
import json
import shutil
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, damage, pipeline, scene as scene_mod, segmentation, visualize

app = FastAPI(title="PS-04 Aerial View Image Reasoning")

from fastapi.middleware.cors import CORSMiddleware   # lets the frontend run from another address
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_vision_lock = threading.Lock()       # one image pair through the vision models at a time


def _upload_path(scene_id, when):
    hits = sorted(config.UPLOADS.glob(f"{scene_id}_{when}.*"))
    return hits[0] if hits else None


def _scene_or_404(scene_id):
    s = scene_mod.load_scene(scene_id)
    if s is None:
        raise HTTPException(404, f"unknown scene {scene_id}")
    return s


@app.get("/api/health")
def health():
    return {"status": "ok",
            "device": segmentation.device(),
            "segmentation_loaded": segmentation._model is not None,
            "damage_loaded": damage._model is not None,
            "unet_checkpoint": config.UNET_PATH.exists(),
            "vlm_key_configured": bool(config.OPENROUTER_API_KEY),
            "vlm_model": config.NEMOTRON_MODEL,
            "guardrail_mode": config.GUARDRAIL_MODE}


@app.post("/api/warmup")
def warmup():
    """Load both vision models now, so the first real request is not slow."""
    segmentation.load(); segmentation.building_class(); damage.load()
    return health()


@app.post("/api/scenes")
async def create_scene(before: UploadFile = File(...), after: UploadFile = File(...),
                       guardrail_mode: str = Form(None)):
    b_bytes, a_bytes = await before.read(), await after.read()
    if not b_bytes or not a_bytes:
        raise HTTPException(400, "both images are required")
    sid = scene_mod.scene_id_for(b_bytes, a_bytes)
    ext = lambda f: (Path(f.filename or "").suffix.lower() or ".jpg")
    pre, post = config.UPLOADS / f"{sid}_pre{ext(before)}", config.UPLOADS / f"{sid}_post{ext(after)}"
    pre.write_bytes(b_bytes); post.write_bytes(a_bytes)
    try:
        from PIL import Image
        Image.open(pre).verify(); Image.open(post).verify()
    except Exception:
        raise HTTPException(400, "could not read one of the images")
    return await run_in_threadpool(_process, sid, pre, post, guardrail_mode)


def _process(sid, pre, post, guardrail_mode=None):
    g = pipeline.guard(pre, post, guardrail_mode)
    if not g["allowed"]:
        return JSONResponse(status_code=422, content={"detail": "image check failed", "guardrail": g})
    try:
        with _vision_lock:
            s = pipeline.get_scene(pre, post, sid)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"processing error (not an answer): {e}")
    map_file = config.ANNOTATIONS / f"{sid}_map.png"
    if not map_file.exists():
        visualize.render(post, s, None, map_file)
    return {"scene_id": sid, "guardrail": g, "image_width": s["image_width"], "image_height": s["image_height"],
            "counts": s["counts"], "quadrant_counts": s["quadrant_counts"], "timings_s": s.get("timings_s"),
            "map_url": f"/files/annotations/{map_file.name}",
            "before_url": f"/files/uploads/{pre.name}", "after_url": f"/files/uploads/{post.name}"}


@app.get("/api/scenes/{scene_id}")
def get_scene(scene_id: str):
    return _scene_or_404(scene_id)


class Question(BaseModel):
    question: str
    id: str | None = None


@app.post("/api/scenes/{scene_id}/questions")
def ask(scene_id: str, q: Question):
    s = _scene_or_404(scene_id)
    if not q.question.strip():
        raise HTTPException(400, "empty question")
    qid = q.id or "q" + uuid.uuid4().hex[:8]
    res = pipeline.ask(s, q.question, qid)
    post = _upload_path(scene_id, "post")
    if post:
        f = config.ANNOTATIONS / f"{scene_id}_{qid}.png"
        visualize.render(post, s, res, f)
        res["annotation_url"] = f"/files/annotations/{f.name}"
    res["official"] = pipeline.official(res, qid)
    return res


# ---------------------------------------------------------------- practice samples (testing without uploads)
SAMPLES = config.DATA / "practice"
THUMBS = config.OUTPUTS / "thumbs"


def _sample_questions():
    f = SAMPLES / ("answers.jsonl" if (SAMPLES / "answers.jsonl").exists() else "questions.jsonl")
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = json.loads(line)
            out.setdefault(q["pair_id"], []).append(
                {k: q.get(k) for k in ("id", "question", "answer", "region", "type")})
    return out


@app.get("/api/samples")
def samples():
    """Every practice pair, with its disaster name and its practice questions (if any)."""
    if not (SAMPLES / "images").exists():
        return []
    qs = _sample_questions()
    out = []
    for pre in sorted((SAMPLES / "images").glob("*_pre.jpg")):
        pid = pre.name[:-len("_pre.jpg")]
        lbl = SAMPLES / "labels" / f"{pid}.json"
        disaster = json.loads(lbl.read_text())["metadata"].get("disaster") if lbl.exists() else None
        out.append({"pair_id": pid, "disaster": disaster, "questions": qs.get(pid, []),
                    "cached": scene_mod.scene_path(pid).exists(), "thumb_url": f"/api/samples/{pid}/thumb"})
    out.sort(key=lambda s: (-len(s["questions"]), s["disaster"] or "", s["pair_id"]))
    return out


@app.get("/api/samples/{pair_id}/thumb")
def sample_thumb(pair_id: str):
    from PIL import Image
    src = SAMPLES / "images" / f"{pair_id}_post.jpg"
    if not src.exists():
        raise HTTPException(404, "unknown sample")
    THUMBS.mkdir(parents=True, exist_ok=True)
    t = THUMBS / f"{pair_id}.jpg"
    if not t.exists():
        im = Image.open(src).convert("RGB"); im.thumbnail((200, 200)); im.save(t, "JPEG", quality=80)
    return FileResponse(t)


@app.post("/api/samples/{pair_id}/analyse")
def analyse_sample(pair_id: str, guardrail_mode: str | None = None):
    """Same as uploading the pair: copies the practice images into uploads and runs the pipeline."""
    pre_src, post_src = SAMPLES / "images" / f"{pair_id}_pre.jpg", SAMPLES / "images" / f"{pair_id}_post.jpg"
    if not pre_src.exists() or not post_src.exists():
        raise HTTPException(404, "unknown sample")
    pre, post = config.UPLOADS / f"{pair_id}_pre.jpg", config.UPLOADS / f"{pair_id}_post.jpg"
    if not pre.exists():
        shutil.copy(pre_src, pre)
    if not post.exists():
        shutil.copy(post_src, post)
    return _process(pair_id, pre, post, guardrail_mode)


app.mount("/files/annotations", StaticFiles(directory=config.ANNOTATIONS), name="annotations")
app.mount("/files/uploads", StaticFiles(directory=config.UPLOADS), name="uploads")


@app.get("/")
def index():
    return FileResponse(config.ROOT / "frontend" / "index.html")
