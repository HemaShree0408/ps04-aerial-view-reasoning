"""Step 1: cut every labelled building out of the before/after images.

Writes to --out:
  crops.npy   uint8 (N, 7, 128, 128): pre RGB, post RGB, building mask
  index.csv   one row per crop: row, split, pair_id, disaster, uid, label, label_id, size_px

Splits: 'train' / 'val' come from the train folder, split BY IMAGE PAIR (about --val-frac of the pairs
of every disaster go to val). 'test' is the practice folder, never used for training.
'un-classified' buildings are skipped.

    python prepare_crops.py --data ../CIT_Hackathon_PS04_aerial --out data
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from common import CLASS_ID, STORE, load_buildings, make_crops


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def process_pair(job):
    """Crops for every classified building of one image pair."""
    split, label_path, image_dir = job
    pid = Path(label_path).stem
    buildings, meta = load_buildings(label_path)
    keep = [b for b in buildings if b["damage"] in CLASS_ID]
    if not keep:
        return []
    pre = read_rgb(Path(image_dir) / f"{pid}_pre.jpg")
    post = read_rgb(Path(image_dir) / f"{pid}_post.jpg")
    out = []
    for b in keep:
        a, p, m = make_crops(pre, post, b["polygon"])
        arr = np.concatenate([a, p, m[..., None]], -1).transpose(2, 0, 1)   # (7, S, S)
        size = float(max(np.ptp(b["polygon"][:, 0]), np.ptp(b["polygon"][:, 1])))
        out.append((arr, {"split": split, "pair_id": pid, "disaster": meta.get("disaster", "?"),
                          "uid": b["uid"], "label": b["damage"], "label_id": CLASS_ID[b["damage"]],
                          "size_px": round(size, 1)}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../CIT_Hackathon_PS04_aerial")
    ap.add_argument("--out", default="data")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-pairs", type=int, default=0, help="only this many pairs per folder (quick test)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # split train pairs by disaster, then by pair
    by_disaster = defaultdict(list)
    for lp in sorted((data / "train" / "labels").glob("*.json")):
        by_disaster[load_buildings(lp)[1].get("disaster", "?")].append(lp)
    rng = random.Random(args.seed)
    jobs = []
    for dis, paths in sorted(by_disaster.items()):
        rng.shuffle(paths)
        n_val = max(1, round(args.val_frac * len(paths)))
        jobs += [("val", str(p), str(data / "train" / "images")) for p in paths[:n_val]]
        jobs += [("train", str(p), str(data / "train" / "images")) for p in paths[n_val:]]
    test = sorted((data / "practice" / "labels").glob("*.json"))
    jobs += [("test", str(p), str(data / "practice" / "images")) for p in test]
    if args.limit_pairs:
        per = defaultdict(list)
        for j in jobs:
            per[j[0]].append(j)
        jobs = [j for s in per.values() for j in s[:args.limit_pairs]]

    # first pass: count buildings so the output array can be allocated once
    n = sum(sum(b["damage"] in CLASS_ID for b in load_buildings(j[1])[0]) for j in jobs)
    print(f"{len(jobs)} image pairs, {n} buildings -> {out / 'crops.npy'} ({n * 7 * STORE * STORE / 1e9:.1f} GB)")
    arr = np.lib.format.open_memmap(out / "crops.npy", mode="w+", dtype=np.uint8, shape=(n, 7, STORE, STORE))
    rows, i = [], 0
    with ProcessPoolExecutor(args.workers) as ex:
        for k, res in enumerate(ex.map(process_pair, jobs, chunksize=2)):
            for a, r in res:
                arr[i] = a
                r["row"] = i
                rows.append(r)
                i += 1
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(jobs)} pairs")
    arr.flush()
    assert i == n, (i, n)

    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["row", "split", "pair_id", "disaster", "uid", "label", "label_id", "size_px"])
        w.writeheader()
        w.writerows(rows)

    for s in ("train", "val", "test"):
        c = Counter(r["label"] for r in rows if r["split"] == s)
        pairs = len({r["pair_id"] for r in rows if r["split"] == s})
        print(f"{s:5} {pairs:3} pairs  {sum(c.values()):6} buildings  " +
              "  ".join(f"{k}={c[k]}" for k in CLASS_ID))


if __name__ == "__main__":
    main()
