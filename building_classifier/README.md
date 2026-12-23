# Building damage classifier

Classifies each building as **no-damage / minor-damage / major-damage / destroyed** from a before and after crop of it.
A separate alternative to the per-pixel Siamese U-Net in `backend/damage.py`, which scores val macro-F1 = 0.38.

## How it works
- **Crops** (`prepare_crops.py`): every labelled building is cut out of the pre and post image as a square
  1.6x its longest side (at least 32 px), resized to 128x128, plus a mask of the building's outline.
  `un-classified` buildings are skipped.
- **Splits**: train pairs are split **by image pair**, about 15% of every disaster's pairs going to `val`.
  The 40 practice pairs are the `test` set and are never trained on.

  | split | pairs | buildings | no-damage | minor | major | destroyed |
  |---|---|---|---|---|---|---|
  | train | 303 | 32,011 | 27,780 | 962 | 1,597 | 1,672 |
  | val | 48 | 4,072 | 3,458 | 98 | 110 | 406 |
  | test (practice) | 40 | 3,914 | 3,599 | 159 | 65 | 91 |

- **Model** (`common.py`): one shared ResNet-34 (ImageNet weights) reads both crops, each as RGB + mask (4 channels).
  The features are combined as `[before, after, after - before]` and passed to a small head that gives 4 class scores.
- **Training** (`train.py`): 112 px random crops, rotations and flips (the same for both images), a 2 px jitter
  of the after image, and brightness/contrast changes. Class imbalance is handled with a weighted sampler and a
  class-weighted loss, each ~1/sqrt(frequency). AdamW with a cosine schedule and mixed precision.
  The epoch with the best **val macro-F1** is kept. Then per-class score shifts are tuned on val, and val and test
  are reported with 4-rotation test-time averaging.

## Run it
Install: `pip install -r building_classifier/requirements.txt`

**Training needs a GPU, so use Colab:** open `train_colab.ipynb` with a T4 runtime, give it
`building_classifier.zip` (the 4 `.py` files), and run the cells. It downloads the dataset, prepares the crops,
trains, and saves `best.pt` to Drive and to your downloads. Put that file at `building_classifier/runs/r34/best.pt`.

Locally (CPU; fine for preparing crops and for prediction, too slow for real training):
```
python prepare_crops.py --data ../CIT_Hackathon_PS04_aerial --out data           # ~35 s, 4.6 GB
python train.py --data data --out runs/r34                                        # needs a GPU
python predict.py --ckpt runs/r34/best.pt --pre X_pre.jpg --post X_post.jpg --labels X.json
```
Outputs in `runs/<name>/`: `best.pt` (weights, class order, tuned shifts), `metrics.json`, `report.txt`
(per-class F1 and confusion matrices).

## Test on your own images
```
python building_classifier/inference.py --pre before.jpg --post after.jpg
python building_classifier/inference.py --dir my_images/          # pairs named <name>_pre.jpg / <name>_post.jpg
python building_classifier/inference.py --pre X_pre.jpg --post X_post.jpg --labels X.json   # use true outlines, compare
```
Buildings are found by the backend's Mask2Former on the **before** image (about 15-40 s per pair on CPU), then each
is classified. Writes `outputs/<name>_result.png` (before | after, buildings coloured by predicted damage, counts on top)
and `outputs/<name>_result.json` (counts, and per building: label, probabilities, polygon, box).
`--no-shift` turns off the class shifts tuned on val, giving fewer damage false alarms but more missed damage.

## Use from the backend
```python
from building_classifier.predict import DamageClassifier
clf = DamageClassifier("building_classifier/runs/r34/best.pt")
results = clf.classify(pre_rgb, post_rgb, polygons)   # one {'label', 'probs'} per polygon
```
`pre_rgb` and `post_rgb` are HxWx3 uint8 RGB arrays. `polygons` are (N, 2) xy arrays in image pixels, e.g. from the segmentation stage.

`data/`, `runs/`, `*.pt` and `*.zip` are git-ignored.
