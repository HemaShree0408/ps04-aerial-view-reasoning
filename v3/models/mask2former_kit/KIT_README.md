# DisasterLens building counting kit

This folder contains only the building footprint counting path and the local Mask2Former model files. It leaves out damage classification, U-Net, disaster type prediction, UI/server code, and datasets.

## Run

Use Python 3.10–3.12 if possible, install `requirements.txt`, then run:

```powershell
python count_buildings.py path\to\tile.jpg --json result.json
```

The image must be a 1024 x 1024 tile. Output `count` is the number of predicted building polygons. `polygons` contains their pixel coordinates, suitable for quadrant counting by assigning each polygon according to its centre.

In your code, call:

```python
from count_buildings import count_buildings
count, polygons = count_buildings(cv2.imread(image_path))
```

The implementation is extracted from this project's `vision/predict.py`: Mask2Former predicts building pixels, overlapping tile predictions are blended, then distance transform plus watershed splits contiguous building regions into footprints. Counting is `len(polygons)`.

## Model files and source

The included `model/` files are the exact model snapshot pinned by the source code: [`Firework2026/mask2former-satellite`](https://huggingface.co/Firework2026/mask2former-satellite), revision `05b2be46549b92bddf6e94081aed14e9be0244b8`. Model card lists MIT license and OpenEarthMap as its fine-tuning dataset. Retain the model card attribution and verify the model's fit for your imagery before deployment.

## Scope and caveat

This is the project's existing counting pipeline, not a newly trained model. The segmentation model predicts land-cover pixels; watershed estimates individual building instances from that map. Crowded or touching roofs can be merged or split incorrectly, so the resulting count can be wrong.
