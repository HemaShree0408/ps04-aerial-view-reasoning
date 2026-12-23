"""Step 2: train the Siamese building-damage classifier on the crops from prepare_crops.py.

    python train.py --data data --out runs/r34 --encoder resnet34 --epochs 15

Class imbalance: batches are drawn with a weighted sampler AND the loss is class-weighted
(each ~ 1/sqrt(class frequency), together ~ 1/frequency). The checkpoint with the best val macro-F1
is kept; then per-class score shifts are tuned on val to push macro-F1 further, and the final model
is scored on the held-out test split (the practice set).
"""
import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from common import CLASSES, CONTEXT, INPUT, MEAN, MIN_SIDE, STD, STORE, SiameseClassifier

MEAN_T = torch.tensor(MEAN).view(1, 3, 1, 1)
STD_T = torch.tensor(STD).view(1, 3, 1, 1)


class Crops(Dataset):
    def __init__(self, data_dir, rows, train):
        self.path = str(Path(data_dir) / "crops.npy")
        self.rows = [int(r["row"]) for r in rows]
        self.labels = [int(r["label_id"]) for r in rows]
        self.train = train
        self.arr = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.arr is None:                     # open lazily so each worker has its own handle
            self.arr = np.load(self.path, mmap_mode="r")
        x = np.asarray(self.arr[self.rows[i]])   # (7, S, S) uint8
        m = STORE - INPUT
        if self.train:
            ox, oy = np.random.randint(0, m + 1, 2)
            # small independent shift of the after image: real pairs are not perfectly aligned
            jx, jy = np.clip([ox, oy] + np.random.randint(-2, 3, 2), 0, m)
            pre = x[[0, 1, 2, 6], oy:oy + INPUT, ox:ox + INPUT]
            post = x[[3, 4, 5, 6], jy:jy + INPUT, jx:jx + INPUT]
            k = np.random.randint(4)
            pre, post = np.rot90(pre, k, (1, 2)), np.rot90(post, k, (1, 2))
            if np.random.rand() < 0.5:
                pre, post = pre[:, :, ::-1], post[:, :, ::-1]
        else:
            o = m // 2
            pre = x[[0, 1, 2, 6], o:o + INPUT, o:o + INPUT]
            post = x[[3, 4, 5, 6], o:o + INPUT, o:o + INPUT]
        return (torch.from_numpy(np.ascontiguousarray(pre)), torch.from_numpy(np.ascontiguousarray(post)),
                self.labels[i])


def normalise(x, train):
    """uint8 (B,4,H,W) on device -> float: RGB normalised (+ random brightness/contrast in training), mask 0..1."""
    x = x.float() / 255
    rgb, mask = x[:, :3], x[:, 3:]
    if train:
        b = x.shape[0]
        contrast = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
        bright = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-0.08, 0.08)
        mean = rgb.mean((1, 2, 3), keepdim=True)
        rgb = ((rgb - mean) * contrast + mean + bright).clamp(0, 1)
    rgb = (rgb - MEAN_T.to(x.device)) / STD_T.to(x.device)
    return torch.cat([rgb, mask], 1)


@torch.no_grad()
def predict_logits(model, loader, device, tta=False):
    model.eval()
    out, ys = [], []
    for pre, post, y in loader:
        pre, post = normalise(pre.to(device), False), normalise(post.to(device), False)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            if tta:   # average over the 4 rotations
                logit = sum(model(torch.rot90(pre, k, (2, 3)), torch.rot90(post, k, (2, 3))).float().log_softmax(1)
                            for k in range(4)) / 4
            else:
                logit = model(pre, post).float().log_softmax(1)
        out.append(logit.cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def macro_f1(logits, y, shift=None):
    p = (logits + (0 if shift is None else shift)).argmax(1)
    return f1_score(y, p, average="macro", labels=list(range(len(CLASSES))), zero_division=0)


def tune_shift(logits, y, rounds=3):
    """Per-class additive score shifts that maximise macro-F1 (coordinate search, class 0 fixed at 0)."""
    shift = np.zeros(len(CLASSES), np.float32)
    best = macro_f1(logits, y, shift)
    grid = np.arange(-3, 3.01, 0.1)
    for _ in range(rounds):
        for c in range(1, len(CLASSES)):
            for v in grid:
                s = shift.copy()
                s[c] = v
                f = macro_f1(logits, y, s)
                if f > best + 1e-6:
                    best, shift = f, s
    return shift, best


def report(name, logits, y, shift):
    p = (logits + shift).argmax(1)
    labels = list(range(len(CLASSES)))
    cm = confusion_matrix(y, p, labels=labels)
    text = classification_report(y, p, labels=labels, target_names=CLASSES, digits=3, zero_division=0)
    damaged = f1_score(y > 0, p > 0, zero_division=0)
    lines = [f"== {name} ==", text, "confusion matrix (rows = true, cols = predicted):",
             "              " + " ".join(f"{c[:9]:>9}" for c in CLASSES)]
    lines += [f"{CLASSES[i]:>13} " + " ".join(f"{v:9d}" for v in row) for i, row in enumerate(cm)]
    lines.append(f"damaged-vs-not F1: {damaged:.3f}")
    print("\n".join(lines))
    return {"macro_f1": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
            "per_class_f1": dict(zip(CLASSES, map(float, f1_score(y, p, average=None, labels=labels, zero_division=0)))),
            "damaged_f1": float(damaged), "confusion": cm.tolist(), "n": int(len(y))}, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/r34")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--balance", type=float, default=0.5, help="sampler and loss weight = freq^-balance each")
    ap.add_argument("--smoothing", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="use only this many crops per split (quick test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("device:", device, torch.cuda.get_device_name() if device.type == "cuda" else "")

    rows = list(csv.DictReader(open(Path(args.data) / "index.csv")))
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    if args.limit:
        rng = np.random.default_rng(args.seed)
        split = {s: [r[i] for i in sorted(rng.permutation(len(r))[:args.limit])] for s, r in split.items()}
    for s, r in split.items():
        print(f"{s:5} {len(r):6} crops  {dict(Counter(x['label'] for x in r))}")

    train_ds = Crops(args.data, split["train"], True)
    freq = np.bincount(train_ds.labels, minlength=len(CLASSES)).astype(np.float64)
    freq = np.maximum(freq, 1) / freq.sum()
    w_class = freq ** -args.balance
    sampler = WeightedRandomSampler(torch.tensor(w_class[train_ds.labels]), len(train_ds), replacement=True)
    loss_w = torch.tensor(w_class / w_class.mean(), dtype=torch.float32)
    print("class weights (sampler & loss):", dict(zip(CLASSES, np.round(w_class / w_class[0], 2))))

    kw = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, sampler=sampler, drop_last=True, **kw)
    val_dl = DataLoader(Crops(args.data, split["val"], False), shuffle=False, **kw)
    test_dl = DataLoader(Crops(args.data, split["test"], False), shuffle=False, **kw) if split["test"] else None

    model = SiameseClassifier(args.encoder, pretrained=not args.no_pretrained).to(device)
    crit = nn.CrossEntropyLoss(weight=loss_w.to(device), label_smoothing=args.smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * len(train_dl)
    warm = min(len(train_dl), steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    meta = {"encoder": args.encoder, "classes": CLASSES, "input": INPUT, "store": STORE,
            "context": CONTEXT, "min_side": MIN_SIDE}
    best, log = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for pre, post, y in train_dl:
            pre, post, y = normalise(pre.to(device), True), normalise(post.to(device), True), y.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = crit(model(pre, post).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
            n += len(y)
        vl, vy = predict_logits(model, val_dl, device)
        f1 = macro_f1(vl, vy)
        log.append({"epoch": ep, "train_loss": total / max(n, 1), "val_macro_f1": f1, "seconds": time.time() - t0})
        print(f"epoch {ep:2d}  loss {total / max(n, 1):.4f}  val macro-F1 {f1:.4f}  ({time.time() - t0:.0f}s)"
              + ("  * best" if f1 > best else ""))
        if f1 > best:
            best = f1
            torch.save({"model": model.state_dict(), **meta, "epoch": ep, "val_macro_f1": f1,
                        "shift": [0.0] * len(CLASSES)}, out / "best.pt")

    # final: best checkpoint, TTA, shifts tuned on val, scored on val and test
    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    vl, vy = predict_logits(model, val_dl, device, tta=True)
    shift, tuned = tune_shift(vl, vy)
    print(f"\nbest epoch {ck['epoch']}: val macro-F1 {ck['val_macro_f1']:.4f} -> with TTA {macro_f1(vl, vy):.4f}"
          f" -> with tuned shift {tuned:.4f}  shift={np.round(shift, 2).tolist()}")
    ck["shift"] = shift.tolist()
    ck["tta"] = True
    results, texts = {"train_log": log, "shift": shift.tolist()}, []
    results["val"], t = report("val (TTA + shift)", vl, vy, shift)
    texts.append(t)
    if test_dl is not None:
        tl, ty = predict_logits(model, test_dl, device, tta=True)
        results["test_no_shift"], t = report("test / practice set (TTA, no shift)", tl, ty, np.zeros_like(shift))
        texts.append(t)
        results["test"], t = report("test / practice set (TTA + shift)", tl, ty, shift)
        texts.append(t)
    ck["metrics"] = {k: v for k, v in results.items() if k != "train_log"}
    torch.save(ck, out / "best.pt")
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    (out / "report.txt").write_text("\n\n".join(texts))
    print(f"\nsaved {out / 'best.pt'}, metrics.json, report.txt")


if __name__ == "__main__":
    main()
