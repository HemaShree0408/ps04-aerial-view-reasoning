# End-to-End Pipeline and Workflow

**Problem statement:** PS-04 — Aerial View Image Reasoning\
**Theme:** Computer Vision & Multimedia Intelligence\
**Category:** Model Training / Software

## 1. Objective

Build an image-grounded question-answering system that takes before-and-after satellite images of a disaster-affected area and a natural-language question. The system finds individual buildings, estimates their damage severity, reasons about where they are in the image, and returns an answer with a matching evidence region.

The VLM is used only to check the inputs and to interpret the question. Building detection, damage assessment, counting, spatial comparisons and evidence localisation are done by the vision models and deterministic backend logic, so the VLM never invents counts or coordinates.

## 2. End-to-end architecture

```mermaid
flowchart TD
    UI["User interface: before image + after image + question"] --> M{"Satellite metadata in both files?"}
    M -- Yes --> A0["Skip VLM check"]
    M -- No --> G["Qwen3.5-2B VLM guardrail (local)"]
    A0 --> A
    G --> V{"Valid satellite image pair?"}
    V -- No --> R["Reject inputs / request valid images"]
    V -- Yes --> A["Preprocess and spatially align images"]
    A --> S["Mask2Former: building segmentation"]
    S --> B["Extract building instances and polygons"]
    A --> U["Trained U-Net: damage inference"]
    B --> U
    U --> M["Associate damage predictions with building instances"]
    M --> C["Compute building centres and assign quadrant / halves"]
    C --> J["Building-level structured JSON"]
    V -- Yes --> Q["VLM: interpret user question"]
    Q --> F["Validated structured query JSON"]
    J --> E["Deterministic spatial reasoning engine"]
    F --> E
    E --> O["Format answer and evidence region"]
    O --> P["JSON response: id, answer, region"]
    O --> H["Annotate image: polygons / evidence box"]
    P --> D["Display response in UI"]
    H --> D
```

## 3. Model and component selection

| Component | Selected model / method | Responsibility |
| - | - | - |
| Input guardrail | Image metadata check, then Qwen3.5-2B (local), then CLIP backup | Check that both inputs look like satellite imagery and flag unusable pairs |
| Building segmentation | Firework2026/mask2former-satellite | Produce building masks for footprint extraction |
| Damage classification | Custom-trained Siamese U-Net (`unet_best.pt`, ResNet34 encoder) | Grade each building as no-damage, minor, major or destroyed from the before/after pair |
| Region assignment | Polygon area centroid (shoelace formula) | Place each building in exactly one quadrant and one half per axis |
| Query interpretation | Template rules, then Qwen3.5-2B (local) | Convert natural-language questions into structured query parameters |
| Spatial reasoning | Deterministic Python logic | Filter, count and compare building records |
| Evidence localisation | Polygon and bounding-box calculations | Compute the exact pixels supporting the answer |
| Interface | Frontend connected to a backend inference API | Upload images, enter questions and display annotated results |

Model references for this design:

- Hugging Face: [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)

- Hugging Face: [Firework2026/mask2former-satellite](https://huggingface.co/Firework2026/mask2former-satellite)

- U-Net: the team's trained checkpoint `unet_best.pt` (details in Stage 5).

**Integration note:** The model identifiers come from the proposed workflow. Verify current availability, image-input support, API limits, checkpoint compatibility, label mappings and inference preprocessing during implementation. The architecture below does not assume those integrations have already been tested.

**Off-the-shelf segmentation test (100 training "before" images, no fine-tuning):**

| Model | Pooled building IoU | Count ratio (predicted ÷ true) |
| - | - | - |
| Mask2Former Swin-B (selected) | **0.677** | 0.28 |
| RF-DETR-Seg | 0.244 | 0.10 |
| UNet++ EfficientNet-B4 | 0.066 | 0.95 (mostly false detections) |
| SegFormer-B0 | 0.042 | 0.01 |

Mask2Former scored best in all 8 disasters. Its low count ratio shows that touching buildings often merge into a single blob. Separating touching buildings is a known limitation, planned as a later improvement.

## 4. Detailed processing stages

### Stage 1 — User interface

Collect the following:

- Before-disaster satellite image.

- After-disaster satellite image.

- Natural-language question.

- Question ID from `questions.jsonl` when running the benchmark. For interactive queries, generate a separate unique ID.

Show both images side by side. The output panel shows the answer, the evidence highlighted on the after image, and the downloadable response JSON. When a user asks another question about the same area, reuse the already-processed image pair.

### Stage 2 — VLM image guardrail

First read the files' metadata (`backend/metadata_check.py`). If both files carry satellite metadata (GeoTIFF tags, or a satellite or sensor name such as WorldView or Sentinel in EXIF, XMP or PNG text), skip the VLM and go straight to segmentation. GPS coordinates alone do not count, because phone photos have them too. Otherwise send both images to Qwen3.5-2B, running locally. If the VLM fails, a local CLIP check decides whether both images are aerial views. Request a strict structured response such as:

```json
{
  "before_is_satellite": true,
  "after_is_satellite": true,
  "same_area_apparent": true,
  "usable_for_analysis": true,
  "reason": null
}
```

- If either image is not satellite imagery, block all downstream inference.

- If both pass, run technical checks for dimensions, readability, overlap and spatial alignment.

- If the images cannot be matched reliably or visibility is inadequate, abstain or request replacement images.

- Treat a VLM failure or invalid JSON as a processing failure, not as a successful validation.

The guardrail is a semantic check. It does not establish geospatial registration, and it does not certify that the inputs are genuine satellite imagery.

### Stage 3 — Image preprocessing and alignment

1. Decode and validate the files.

2. Normalise orientation, colour format and model-specific input size.

3. Check whether the images cover the same geographic area, and align them where necessary.

4. Keep the image dimensions, and the transformations between model-input pixels and original after-image pixels.

5. Mark black no-data borders (pure-black pixels) as not assessable, so no model predicts buildings there.

6. Use overlapping tiles if needed for high-resolution images, and merge duplicate predictions in the overlap areas.

Never silently compare pixels from different geographic areas.

### Stage 4 — Building segmentation

Run Mask2Former on the relevant imagery, using the before image as the main reference for existing structures and the after image as additional evidence. This way, completely destroyed buildings are not lost just because their roofs are no longer visible after the disaster.

Turn the building mask into building records:

- Mask2Former outputs a semantic building mask, so each connected region of the mask becomes one building record for now.

- Remove invalid, duplicate or very small masks.

- Extract each building's polygon, centroid, bounding box and unique ID.

- Transform all geometry into the shared after-image coordinate system.

**Known limitation:** a connected region may contain several touching buildings, which makes counts too low in dense areas. Separating touching buildings is planned as a later improvement.

### Stage 5 — Damage inference using trained U-Net

Checkpoint: `models/unet_best.pt`, trained in the team notebook `PS04_maskrcnn_unet_colab.ipynb` (Part B). It loads with all weights matching the notebook's `DamageUNet` class.

| Item | Value |
| - | - |
| Architecture | `DamageUNet`: Siamese U-Net. A shared ResNet34 encoder (`timm` `resnet34.a1_in1k`, loaded with `pretrained=False`) and a decoder with widths `[32, 64, 128, 192, 256]`; 23.7M parameters |
| Input | Two separate RGB images, called as `model(before, after)`. At every scale the features are joined as [before, after, after − before] |
| Preprocessing | Pixels ÷ 255, then ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`. The full 1024 × 1024 image goes in directly, padded to a multiple of 32 |
| Output | 4 scores per pixel. Index 0 = no-damage, 1 = minor-damage, 2 = major-damage, 3 = destroyed (stored in the checkpoint as `levels`) |
| Test-time averaging | Scores are averaged over the image and its left-right mirror |
| Per-building level | Average the 4 scores over the pixels inside each Mask2Former building outline, add `tau × shift`, and take the highest. The checkpoint stores `tau = 0.0`, so no correction is applied |
| Held-out score | Macro-F1 0.383 on two unseen disasters (Hurricane Matthew, SoCal fire) |
| Dependency | `pip install timm` |

The U-Net only grades damage; it has no background class. Which pixels are buildings comes from Mask2Former (Stage 4). Run it once per image pair and cache the result in the scene record.

Map model outputs to these damage categories, according to the checkpoint's actual label map:

| Canonical label | Meaning | Dataset label |
| - | - | - |
| `no_damage` | No visible damage | `no-damage` |
| `minor` | Minor damage | `minor-damage` |
| `major` | Major damage | `major-damage` |
| `destroyed` | Destroyed building | `destroyed` |
| `unknown` | Damage cannot be reliably classified | `un-classified` |

Store `unknown` rather than guessing when the imagery or prediction is insufficient. Choose aggregation and confidence thresholds using validation data, not arbitrary hard-coded values.

### Stage 6 — Building-level data store

Create a scene record containing all detected buildings and their damage assessments. Polygons are the primary visual evidence. Bounding boxes, centroids and the precomputed region fields (Section 4, Stage 8.1) support fast spatial filtering.

Example internal record (illustrative values only):

```json
{
  "scene_id": "scene_001",
  "coordinate_space": "original_after_image_pixels",
  "image_width": 1024,
  "image_height": 1024,
  "analysis_status": "complete",
  "buildings": [
    {
      "building_id": "B001",
      "polygon": [[120, 180], [168, 180], [168, 224], [120, 224]],
      "bbox": [120, 180, 169, 225],
      "centroid": [144.0, 202.0],
      "area_px2": 2112,
      "damage_severity": "major",
      "damage_confidence": 0.93,
      "segmentation_confidence": 0.96,
      "quadrant": "top-left",
      "horizontal_half": "left",
      "vertical_half": "top",
      "assessment_status": "classified"
    }
  ]
}
```

Where available, also keep: source image references or hashes, the image alignment transform, the overlap/visibility mask, model versions, raw class probabilities, processing timestamp, match status and validation warnings. Confidence values may be null if the model does not provide them reliably.

Store this JSON per image pair and reuse it across questions. Image filenames, question IDs and building IDs must never be used as shortcuts to infer answers.

### Stage 7 — Natural-language query interpretation

Send the user's question to the same local VLM (Qwen3.5-2B), independently of the vision branch. Provide a fixed schema, the supported question types, the canonical damage labels and the region vocabulary.

Example question: **How many severely damaged buildings are in the top-left quadrant?**

Example VLM response:

```json
{
  "question_type": "count",
  "damage_levels": ["major"],
  "region": "top-left",
  "comparison_regions": [],
  "aggregation": "count",
  "supported": true,
  "requires_visual_evidence": true,
  "reason": null
}
```

For a comparison question, such as **Is the left half more damaged than the right half?**:

```json
{
  "question_type": "compare_halves",
  "damage_levels": ["minor", "major", "destroyed"],
  "region": null,
  "comparison_regions": ["left", "right"],
  "aggregation": "greater_than",
  "supported": true,
  "requires_visual_evidence": true,
  "reason": null
}
```

The order of `comparison_regions` matters. The question asks whether the **first** region (A) has more damaged buildings than the **second** (B), and the answer is `yes` or `no`.

Supported question types:

- `count`

- `most_damaged_quadrant`

- `compare_halves`

- `free_form` (only if it can be expressed with the supported filters and aggregations)

- `unsupported` (for example population, building use, dates or future events)

Validate the VLM-generated JSON against a strict schema. Reject invalid fields, ambiguous requests and unsupported operations instead of executing generated code. The VLM must never produce the final count, building IDs or pixel coordinates.

Map damage synonyms using the organisers' terminology. "Damaged" means minor + major + destroyed, as the organisers' rules state. "Undamaged" means no-damage only. For phrases the templates never use, such as "severely damaged", confirm the intended meaning (major only, or major + destroyed) before relying on it.

### Stage 8 — Spatial reasoning and evidence selection

The backend combines the structured query with the stored building JSON.

All coordinates are in original after-image pixels, with the origin at the top-left, x increasing to the right and y increasing downwards. The image midpoint divides the scene into quadrants and halves.

#### 8.1 Building centre calculation and region assignment

Every building is assigned to exactly **one** quadrant and **one** half on each axis, using a single point: its **centre**. This follows the organisers' rule: *"Quadrants and halves split the image at its centre; a building belongs to the part that contains its centre."* Because each building has one centre, a building that crosses a dividing line is never counted twice.

**Step 1: compute the building centre (area centroid)**

The centre is the polygon's **area centroid** (centre of mass), computed from its corner points (xᵢ, yᵢ) with the shoelace formula:

```text
A  = ½ · Σ (xᵢ·yᵢ₊₁ − xᵢ₊₁·yᵢ)
Cx = (1 / 6A) · Σ (xᵢ + xᵢ₊₁)(xᵢ·yᵢ₊₁ − xᵢ₊₁·yᵢ)
Cy = (1 / 6A) · Σ (yᵢ + yᵢ₊₁)(xᵢ·yᵢ₊₁ − xᵢ₊₁·yᵢ)
```

- The area centroid is used rather than the average of the corner points, because building outlines often have many points crowded along one wall, which would pull a simple average off-centre.

- If a polygon has zero area (fewer than 3 distinct points, or all points on a line), use the average of its corner points.

- All centres are in original after-image pixels.

- For model-predicted buildings, the centre is the area centroid of the building's mask pixels. This is the same quantity as the shoelace centroid of the mask's exact pixel outline, without the error of a simplified polygon.

**Step 2: compare the centre with the dividing lines**

For a W × H image, the dividing lines are x = W/2 and y = H/2 (512 for 1024 × 1024 images). The intervals are half-open, so a centre lying exactly on a line goes **right** or **bottom**:

| Region | Condition on the centre (Cx, Cy) |
| - | - |
| Left half / right half | Cx < W/2 / Cx ≥ W/2 |
| Top half / bottom half | Cy < H/2 / Cy ≥ H/2 |
| Top-left | Cx < W/2 and Cy < H/2 |
| Top-right | Cx ≥ W/2 and Cy < H/2 |
| Bottom-left | Cx < W/2 and Cy ≥ H/2 |
| Bottom-right | Cx ≥ W/2 and Cy ≥ H/2 |
| Whole image | All assessable image pixels |

The fixed region boxes for 1024 × 1024 images, from `question_templates.json`:

| Region | Box `[x1, y1, x2, y2]` |
| - | - |
| top-left / top-right | `[0,0,512,512]` / `[512,0,1024,512]` |
| bottom-left / bottom-right | `[0,512,512,1024]` / `[512,512,1024,1024]` |
| left / right half | `[0,0,512,1024]` / `[512,0,1024,1024]` |
| top / bottom half | `[0,0,1024,512]` / `[0,512,1024,1024]` |

**Step 3: store the assignment in the building record**

Compute `quadrant`, `horizontal_half` and `vertical_half` once, when the scene record is created (Stage 6). The reasoning engine then filters on these fields and never recomputes geometry for each question.

**Worked example**

A building with corners (500, 300), (540, 300), (540, 340), (500, 340) crosses the vertical line x = 512.
Its centroid is (520, 320), so Cx = 520 ≥ 512 and Cy = 320 < 512.
→ **top-right** quadrant, **right** half, **top** half. It is counted only in top-right, even though part of its roof lies in top-left.

**Validation on the data**

| Check | Result |
| - | - |
| Buildings crossing a dividing line (train + practice) | 2,864 of 40,551 (7.1%) |
| Buildings whose quadrant changes depending on the centre method (centroid, corner average, box centre) | 215 of 40,551 (0.5%) |
| Practice answers reproduced with this rule, using ground-truth labels | 49 / 50 |

The single mismatch is a count where the answer key leaves out a building whose centroid (y = 509.7) is clearly inside the quadrant. This looks like an error in the key, so no rule was changed to match it.

**Predicted buildings:** the same rule applies to the buildings produced by Mask2Former. Each building's centroid is computed from its final polygon in after-image coordinates, after any tiling or alignment transforms have been undone.

#### 8.2 Reasoning logic

1. Validate the requested region and damage filters.

2. Check that the relevant region is visible and sufficiently assessable.

3. Filter unique building IDs by damage category and by the precomputed region fields.

4. Count the matches, or compare the requested regions using the same damage filters.

5. Handle empty scenes, unknown classifications, ambiguous filters and ties explicitly (Section 5).

6. Select the building records that contribute to the answer.

7. Generate the evidence region (Section 8.3).

#### 8.3 Evidence region

- **Count with at least one match:** the union box of all counted building polygons, with outward rounding, clipped to the image:

  ```text
  x1 = floor(min of all polygon x)      y1 = floor(min of all polygon y)
  x2 = floor(max of all polygon x) + 1  y2 = floor(max of all polygon y) + 1
  then clip to [0, W] × [0, H]
  ```

  The box is **not** clipped to the quadrant. A building whose centre is in top-left but whose roof extends past x = 512 widens the box (the practice key contains boxes such as `[0,0,518,531]`).

- **Count of zero:** the searched area's box (the quadrant box, or `[0,0,W,H]` for the whole image). A valid searched area with no matching buildings is answered 0. An area that cannot be observed is not.

- **Most damaged quadrant:** the winning quadrant's fixed box.

- **Half vs half:** the fixed box of the half with **more** damaged buildings. If the answer is `no`, that is the second (B) half.

- **Cannot be determined:** `null`.

## 5. Question types and evidence rules

| Question type | Answer computation | Answer format | Evidence region |
| - | - | - | - |
| Count | Count buildings at the requested damage level whose centre is in the requested area | Integer | Union box of counted buildings; searched-area box when the count is 0 |
| Most damaged quadrant | Quadrant with the most buildings matching the requested category (damaged, or destroyed) | Quadrant name | Fixed box of the winning quadrant |
| Half vs half | Is damaged(A) > damaged(B)? | `yes` / `no` | Fixed box of the half with more damage |
| Cannot be determined | Information not visible, question unsupported, or no buildings for a quadrant/half question | `cannot be determined` | `null` (the UI may show the whole image) |
| Free-form | Translate into supported filters, counts or comparisons; abstain if unsupported | Depends on the mapped type | The buildings actually used in the answer |

Comparisons use the **number** of matching damaged buildings, not average severity or the proportion of affected buildings.

**When to answer "cannot be determined" (checked against the practice key):**

- **Empty scene:** the image contains no buildings, and the question is about quadrants or halves. A count question still answers 0.

- **Unknown buildings could change the result:** for quadrant and half questions, if the number of `unknown` (un-classified) buildings is at least the gap between the winner and the runner-up, the answer is "cannot be determined". `unknown` buildings are never counted, and never treated as undamaged.

- **Unsupported question:** the question needs information the images cannot show, such as population, building use, dates or future events.

**Ties (not seen in the practice key):**

- **Half vs half:** if both halves have the same count, A is not more damaged than B, so answer `no`.

- **Most damaged quadrant:** a tie, or zero damaged buildings in every quadrant, has no unique winner. Answer "cannot be determined" until the organisers confirm a convention.

## 6. Final output format

The benchmark response must contain only these three fields:

| Field | Content |
| - | - |
| `id` | The exact question ID from `questions.jsonl` |
| `answer` | Integer for counts; `top-left` / `top-right` / `bottom-left` / `bottom-right` for quadrant questions; `yes` / `no` for half comparisons; `cannot be determined` otherwise |
| `region` | `[x1, y1, x2, y2]` integer pixel box (preferred, because it always matches the key), or a quadrant/half name; `null` when the answer is "cannot be determined" |

Examples (illustrative question IDs and values):

### Count

```json
{"id":"q001","answer":7,"region":[120,180,462,480]}
```

### Most damaged quadrant

```json
{"id":"q002","answer":"top-right","region":[512,0,1024,512]}
```

### Half-vs-half comparison

"Is the left half of the image more damaged than the right half?", where the left half has more damaged buildings:

```json
{"id":"q003","answer":"yes","region":[0,0,512,1024]}
```

The same question when the right half has more:

```json
{"id":"q003","answer":"no","region":[512,0,1024,1024]}
```

### Zero-count question

The searched top-left quadrant of a 1024 × 1024 image is valid but contains no matching buildings:

```json
{"id":"q004","answer":0,"region":[0,0,512,512]}
```

The UI highlights the searched quadrant instead of a non-existent building.

### Cannot be determined

```json
{"id":"q005","answer":"cannot be determined","region":null}
```

**Important distinction:** the UI may show the full image for unanswerable questions, but the exported JSON must keep `"region": null`.

### UI / API response (extended)

The interactive UI and API return the three official fields plus scene context:

```json
{
  "id": "q001",
  "answer": 7,
  "region": [120, 180, 462, 480],
  "question_type": "count",
  "damage_levels": ["destroyed"],
  "evidence_building_ids": ["B004", "B011", "B017"]
}
```

The benchmark `answers.jsonl` contains **only** `id`, `answer` and `region`. Extra fields such as `question_type` go in the UI/API response and the scene record, never in the official submission file, because extra fields could break automatic scoring.

Counts are exported as JSON integers (`7`, not `"7"`). All other answers are lowercase strings. Export one JSON object per line for JSONL batch results, and never add internal diagnostic fields to the official response.

## 7. Image visualisation

Draw an annotation layer on the original after image, without modifying the source image.

- Highlight the building polygons that contributed to the answer, with a dot at each building's centroid.

- Draw the dividing lines at x = W/2 and y = H/2, so viewers can see why each building belongs to its quadrant.

- Draw the evidence box, or shade the searched area if the valid count is zero.

- Show a damage legend: no damage (green), minor (yellow), major (orange), destroyed (red), unknown (grey).

- For comparison questions, mark the winning region and its contributing buildings.

- For unanswerable questions, show the whole image with a clear "cannot be determined" message, without inventing evidence.

- Preserve the aspect ratio and scale the overlays correctly when the image is resized in the UI.

The before image stays available for visual verification.

## 8. Backend module structure (implemented)

```text
Hackathon/
├── frontend/index.html        # Upload, analyse, ask, annotated result, official JSON download
├── backend/
│   ├── config.py              # Paths, settings, .env loader
│   ├── vlm.py                 # Qwen3.5-2B (local): image guardrail + question parsing calls
│   ├── segmentation.py        # Mask2Former inference, building-class calibration, building instances
│   ├── damage.py              # Siamese U-Net (unet_best.pt) inference, per-building damage level
│   ├── geometry.py            # Centroids, quadrant / half assignment, evidence boxes
│   ├── scene.py               # Runs both vision models once per pair, builds and caches the scene JSON
│   ├── query_parser.py        # Template rules + VLM parsing, strict schema validation
│   ├── reasoning.py           # Deterministic counting, comparisons, "cannot be determined" rules
│   ├── visualize.py           # Damage map and answer evidence drawn on the after image
│   ├── pipeline.py            # guard() -> get_scene() -> ask(), shared by the API and the benchmark
│   └── api.py                 # FastAPI server
├── run_benchmark.py           # questions.jsonl -> answers.jsonl (and score, when a key exists)
├── colab/run_backend_colab.ipynb   # Same code on a Colab GPU: benchmark or public demo link
├── models/                    # unet_best.pt, m2f_building_class.json
└── outputs/
    ├── scenes/                # Cached scene JSON per image pair
    ├── annotations/           # Rendered evidence images
    └── answers.jsonl
```

API:

| Endpoint | Purpose |
| - | - |
| `GET /api/health` | Server, model and key status |
| `POST /api/scenes` | Upload a before/after pair: guardrail, segmentation, damage grading, cached scene |
| `GET /api/scenes/{scene_id}` | The full scene record with every building |
| `POST /api/scenes/{scene_id}/questions` | Parse a question; return `{"id", "answer", "region"}` plus evidence and an annotated image |

**Question parsing in practice.** Questions that exactly match an organiser template are parsed by fixed rules, with no VLM call. Every other wording goes to Qwen3.5-2B. Both produce the same validated query JSON. If the VLM fails, an unmatched question becomes `unsupported` ("cannot be determined"); the system never guesses.

**Guardrail modes** (`GUARDRAIL_MODE`): `strict` blocks on rejection or VLM error; `warn` (default) blocks only when the VLM rejects the images and continues, flagged, when the VLM is unavailable; `off` skips the check. The benchmark runs with the guardrail off, because the test pairs are known satellite images.

All models run locally, so no API key is needed. Handle timeouts, invalid responses and checkpoint loading failures explicitly. A model or service failure is a processing error, not evidence that a question is unanswerable: retry or flag it separately instead of silently submitting a misleading answer.

## 9. Implementation order

1. Build the UI and the upload/question flow.

2. Integrate the metadata check and the Qwen3.5-2B image guardrail, and validate its response schema.

3. Implement preprocessing, no-data masking and image-pair alignment.

4. Integrate Mask2Former and extract building records.

5. Integrate the trained U-Net and map its predictions to building records.

6. Compute centroids and assign quadrants and halves (Section 8.1).

7. Implement cached scene JSON.

8. Integrate VLM structured query parsing.

9. Build the deterministic spatial filtering, counting and comparison functions.

10. Generate evidence boxes and the annotated output.

11. Export exact benchmark JSON/JSONL and test end to end on the 50 practice questions.

## 10. Validation checklist

- Valid image pairs proceed; non-satellite and mismatched pairs are rejected or flagged.

- Segmentation keeps one building ID per real building, including buildings that existed before the disaster and were destroyed.

- U-Net inference matches the trained checkpoint's input format and label map.

- Each building's centroid uses the area-centroid formula, and buildings on a dividing line go right/bottom.

- Polygons and output regions stay aligned with the original after image.

- Count answers come from unique building IDs.

- Quadrant and half comparisons apply consistent filters and the tie rules in Section 5.

- Zero counts are distinguished from missing or uncertain evidence.

- Unsupported questions return the required abstention format.

- Repeated questions reuse the scene JSON without rerunning vision inference.

- Every exported answer has the original question ID and exactly the required fields.

- The UI evidence matches the records the reasoning engine actually used.

- Evaluate separately: instance detection/segmentation quality, damage classification, query parsing accuracy, answer accuracy, and evidence-region overlap against the available annotations.

## 11. Open decisions before implementation

**Confirmed from the practice data:**

- Region assignment by polygon area centroid, with half-open intervals (Section 8.1).

- Answer formats and region conventions (Sections 5 and 6).

- "Cannot be determined" when unknown buildings could change a quadrant or half result.

- U-Net checkpoint: architecture, input format, preprocessing and label order (Stage 5). Loading was tested.

**Still open:**

- Confirm the Mask2Former checkpoint's building class ID: its card lists 9 classes, but its config lists 8.

- Verify that Qwen3.5-2B accepts two images and returns reliable structured JSON.

- Confirm with the organisers: the tie policy for the most-damaged-quadrant question, the meaning of phrases not in the templates (for example "severely damaged"), and the region-overlap scoring rule.

- Decide the image registration strategy and validate the thresholds for low visibility and uncertainty.

The selected workflow is preserved. These details are proposed integration contracts, not claims of completed model training or successful inference.
