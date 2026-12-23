# How to run (v3)

**v3 changes**
- **Counting:** Mask2Former from the DisasterLens counting kit, with tiled building scores and watershed splitting of touching buildings. Weights are in `models/mask2former_kit/`.
- **VLM:** Qwen3.5-2B, running locally (`Qwen/Qwen3.5-2B`, Apache-2.0), does both the image check and question parsing. Nemotron and OpenRouter are removed, so no API key is needed.
- **Image check order:**
  1. **Metadata.** If both files carry satellite metadata (GeoTIFF tags, or a satellite/sensor name such as WorldView or Sentinel in EXIF, XMP or PNG text), the VLM is skipped and the pair goes straight to segmentation.
  2. **VLM.** Otherwise Qwen3.5-2B checks the pair.
  3. **CLIP backup.** If the VLM fails, a local CLIP check decides whether the images are aerial.
- **Demo pair with metadata:** `python tools/add_satellite_metadata.py <pre.jpg> <post.jpg> --out demo_metadata`. The dataset images themselves carry no metadata.

## 1. Install (once)

```
pip install -r requirements.txt
```

Needed files:
- `models/unet_best.pt`: the damage U-Net.
- `CIT_Hackathon_PS04_aerial/`: the dataset. It is used for the practice score and for calibrating the building class once.

- `models/mask2former_kit/model.safetensors` (431 MB, from the counting kit; not in git).

Downloaded on first use into the Hugging Face cache: Qwen3.5-2B (~4.5 GB) and CLIP ViT-B/32 (~600 MB).
On a CPU, Qwen3.5-2B takes several seconds to parse a free-form question and longer for the image check.

## 2. Web demo

```
uvicorn backend.api:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000. Upload the before and after images, click **Analyse**, then ask questions.

API endpoints:
- `GET /api/health`: server and model status.
- `POST /api/warmup`: load the models in advance.
- `POST /api/scenes`: multipart upload with fields `before` and `after`. Runs the guardrail, segmentation and damage grading, and caches the scene.
- `GET /api/scenes/{scene_id}`: the full scene record, with every building.
- `POST /api/scenes/{scene_id}/questions`: JSON body `{"question": "...", "id": "q001"}`. Returns `{"id", "answer", "region"}` plus details and an annotated image.

## 3. Benchmark → `answers.jsonl`

```
python run_benchmark.py                                  # practice set, scored against its key
python run_benchmark.py --data <test folder> --out outputs/answers.jsonl
python run_benchmark.py --use-labels                     # true labels: checks the reasoning alone
python run_benchmark.py --no-vlm                         # no VLM calls (template questions only)
```

The test folder must look like the practice folder: `questions.jsonl` plus the images it lists.
Each image pair goes through the vision models only once. Its scene is cached in `outputs/scenes/<pair_id>.json`, so a rerun is instant.

## 4. No GPU on the laptop?

Use `colab/run_backend_colab.ipynb`:
- **Part A** writes `answers.jsonl` on the Colab GPU. It also lets you download the cached scenes into `outputs/scenes/` here.
- **Part B** serves the web demo from Colab through a public Cloudflare link.

## Settings (environment variables, or an optional `.env`)

| Variable | Default | Meaning |
| - | - | - |
| `LOCAL_VLM_MODEL` | `Qwen/Qwen3.5-2B` | Any Qwen3.5 image-text model |
| `LOCAL_VLM_IMAGE_SIDE` | 512 | Image size given to the VLM (smaller is faster on CPU) |
| `GUARDRAIL_MODE` | `warn` | `strict`: block on rejection or check error. `warn`: block only when the check rejects the images. `off`: skip the check |
| `DEVICE` | auto | `cuda` or `cpu` |
| `M2F_BUILDING_CLASS` | calibrated | Force the Mask2Former building class ID |
| `MIN_BUILDING_AREA` | 40 | Smallest building footprint kept, in pixels |
