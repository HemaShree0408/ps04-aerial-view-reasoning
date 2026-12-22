# How to run

## 1. Install (once)

```
pip install -r requirements.txt
```

Needed files:
- `models/unet_best.pt`: the damage U-Net.
- `.env`: holds `OPENROUTER_API_KEY=...`. It is never committed; see `.gitignore`.
- `CIT_Hackathon_PS04_aerial/`: the dataset. It is used for the practice score and for calibrating the building class once.

Mask2Former downloads itself the first time it is used (~430 MB, into the Hugging Face cache).
Its building class ID is calibrated once and saved to `models/m2f_building_class.json`.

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
python run_benchmark.py --no-vlm                         # no API calls (template questions only)
```

The test folder must look like the practice folder: `questions.jsonl` plus the images it lists.
Each image pair goes through the vision models only once. Its scene is cached in `outputs/scenes/<pair_id>.json`, so a rerun is instant.

## 4. No GPU on the laptop?

Use `colab/run_backend_colab.ipynb`:
- **Part A** writes `answers.jsonl` on the Colab GPU. It also lets you download the cached scenes into `outputs/scenes/` here.
- **Part B** serves the web demo from Colab through a public Cloudflare link.

## Settings (`.env` or environment)

| Variable | Default | Meaning |
| - | - | - |
| `OPENROUTER_API_KEY` | — | Nemotron access |
| `NEMOTRON_MODEL` | `nvidia/nemotron-3.5-super-vl:free` | Use `nvidia/nemotron-3.5-super-vl` (paid, cents) if the free one is down |
| `GUARDRAIL_MODE` | `warn` | `strict`: block on rejection or VLM error. `warn`: block only when the VLM rejects the images. `off`: skip the check |
| `DEVICE` | auto | `cuda` or `cpu` |
| `M2F_BUILDING_CLASS` | calibrated | Force the Mask2Former building class ID |
| `MIN_BUILDING_AREA` | 20 | Smallest building kept, in pixels |
