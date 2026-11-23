"""Steps 3-4: make the synthetic training set, train the model, export ONNX.

    .venv-train\\Scripts\\python -m care_icons.train            (all steps)
    .venv-train\\Scripts\\python -m care_icons.train --regen    (redraw the data)

Model: MobileNetV3-small pre-trained on ImageNet, fine-tuned on drawn icons.
Input: one 64x64 grey icon (engine.care.preprocess.normalise). Outputs: class
scores for every name in engine.care.names, and a 128-number fingerprint
(embedding) used to compare icons and add new ones later.

Only synthetic (drawn) icons are used for training and for choosing the
best epoch. The real icons from the samples are never trained on; they are
only scored at the end.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from engine.care.names import NAMES, OTHER
from engine.care.preprocess import SIZE, normalise
from care_icons.render import draw
from care_icons import real_gt

DATA = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "engine" / "care" / "model"
PER_CLASS = 700
PER_OTHER = 3000
SEED = 7


# ------------------------------------------------------------ augmentation

def augment(img: Image.Image, rng: random.Random) -> np.ndarray:
    """One drawn icon -> a 'realistic' grey image of it (white bg, dark ink)."""
    a = np.array(img, np.uint8)
    # thickness change
    if rng.random() < 0.5:
        k = np.ones((3, 3), np.uint8)
        if rng.random() < 0.6:
            a = cv2.erode(a, k, iterations=rng.randint(1, 3))   # thicker ink
        else:
            a = cv2.dilate(a, k, iterations=1)                  # thinner ink (keeps thin stripes)
    # small rotation / stretch / shear
    h, w = a.shape
    ang = rng.uniform(-3.5, 3.5)
    sx, sy = rng.uniform(0.86, 1.14), rng.uniform(0.86, 1.14)
    sh = rng.uniform(-0.08, 0.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    S = np.array([[sx, sh, 0], [0, sy, 0]], np.float32)
    M = np.vstack([M, [0, 0, 1]])[:2] @ np.vstack([np.hstack([S[:, :2], [[0], [0]]]), [0, 0, 1]])
    M[:, 2] += [(w - (M[0, 0] * w + M[0, 1] * h)) / 2, (h - (M[1, 0] * w + M[1, 1] * h)) / 2]
    a = cv2.warpAffine(a, M.astype(np.float32), (w, h), borderValue=255, flags=cv2.INTER_LINEAR)
    # occasional sliver of a neighbouring icon at the side (as on tight labels)
    if rng.random() < 0.05:
        x = rng.choice([rng.randint(0, 12), rng.randint(244, 255)])
        cv2.line(a, (x, rng.randint(40, 120)), (x, rng.randint(140, 220)), 0, rng.randint(4, 10))
    # low resolution: down to the size icons have on real pages, then back up
    tgt = rng.choice([30, 36, 44, 52, 64, 80, 100, 128])
    small = cv2.resize(a, (tgt, tgt), interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
    if rng.random() < 0.5:
        small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.3, 0.9))
    if tgt >= 44 and rng.random() < 0.25:
        small = np.where(small < rng.randint(110, 180), 0, 255).astype(np.uint8)
    # ink / paper tone, noise
    ink, paper = rng.randint(0, 70), rng.randint(225, 255)
    small = (paper - (255 - small.astype(np.float32)) / 255 * (paper - ink))
    if rng.random() < 0.3:
        small += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(2, 8), small.shape)
    small = np.clip(small, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 90)])
        small = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return small


def _make(args):
    name, n, seed = args
    rng = random.Random(seed)
    out = np.zeros((n, SIZE, SIZE), np.uint8)
    for i in range(n):
        out[i] = (normalise(augment(draw(name, rng), rng)) * 255).astype(np.uint8)
    return name, out


def build_dataset(regen: bool = False):
    cache = DATA / "synthetic.npz"
    if cache.exists() and not regen:
        z = np.load(cache)
        return z["x"], z["y"]
    jobs = []
    for ci, name in enumerate(NAMES):
        n = PER_OTHER if name == OTHER else PER_CLASS
        for part in range(4):
            jobs.append((name, n // 4, SEED * 1000 + ci * 10 + part))
    t = time.time()
    with Pool(10) as pool:
        res = pool.map(_make, jobs)
    xs, ys = [], []
    for name, arr in res:
        xs.append(arr)
        ys.append(np.full(len(arr), NAMES.index(name), np.int64))
    x, y = np.concatenate(xs), np.concatenate(ys)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, y=y)
    print(f"drew {len(x)} icons in {time.time() - t:.0f}s")
    return x, y


# ------------------------------------------------------------------- model

class IconNet(nn.Module):
    def __init__(self, n_classes: int, emb: int = 128, pretrained: bool = True):
        super().__init__()
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = m.features
        self.embed = nn.Sequential(nn.Linear(576, emb), nn.BatchNorm1d(emb))
        self.head = nn.Linear(emb, n_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x: (B,1,64,64), ink = 1
        x = F.interpolate(x, size=(96, 96), mode="bilinear", align_corners=False)
        x = (1 - x).repeat(1, 3, 1, 1)  # dark ink on white, like natural images
        x = (x - self.mean) / self.std
        f = self.features(x).mean(dim=(2, 3))
        e = self.embed(f)
        return self.head(e), F.normalize(e, dim=1)


def _shift(xb: torch.Tensor) -> torch.Tensor:
    """Random 0-3 px shift and slight zoom on the batch (cheap extra variety)."""
    theta = torch.zeros(xb.size(0), 2, 3)
    s = torch.empty(xb.size(0)).uniform_(0.92, 1.06)
    theta[:, 0, 0] = s
    theta[:, 1, 1] = s
    theta[:, :, 2] = torch.empty(xb.size(0), 2).uniform_(-0.06, 0.06)
    grid = F.affine_grid(theta, xb.shape, align_corners=False)
    return F.grid_sample(xb, grid, align_corners=False, padding_mode="zeros")


def load_real(kind: str):
    items = real_gt.items(kind)
    if not items:
        return None, None, []
    x = np.stack([normalise(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) for p, _ in items])
    y = np.array([NAMES.index(n) for _, n in items])
    return x, y, [p for p, _ in items]


@torch.no_grad()
def predict(model, x: np.ndarray, bs: int = 512):
    model.eval()
    logits, embs = [], []
    for i in range(0, len(x), bs):
        lo, em = model(torch.from_numpy(x[i:i + bs]).float().unsqueeze(1))
        logits.append(lo)
        embs.append(em)
    return torch.cat(logits).softmax(1).numpy(), torch.cat(embs).numpy()


def train(epochs: int = 14, regen: bool = False, init: str = "", lr: float = 2e-3):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(10)
    x, y = build_dataset(regen)
    x = x.astype(np.float32) / 255
    idx = np.random.permutation(len(x))
    nval = len(x) // 10
    va, tr = idx[:nval], idx[nval:]
    xtr, ytr = torch.from_numpy(x[tr]).unsqueeze(1), torch.from_numpy(y[tr])
    xva, yva = x[va], y[va]
    model = IconNet(len(NAMES))
    if init:  # fine-tune from an earlier model (v2 starts from v1)
        model.load_state_dict(torch.load(init))
        print("starting from", init)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bs = 256
    steps = epochs * math.ceil(len(xtr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    best, best_state, log = -1, None, []
    for ep in range(epochs):
        model.train()
        t = time.time()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(xtr), bs):
            b = perm[i:i + bs]
            xb = _shift(xtr[b])
            logits, _ = model(xb)
            loss = F.cross_entropy(logits, ytr[b], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        p, _ = predict(model, xva)
        acc = float((p.argmax(1) == yva).mean())
        log.append({"epoch": ep + 1, "loss": tot / len(xtr), "synthetic_val_acc": acc, "seconds": time.time() - t})
        print(f"epoch {ep + 1:2d}  loss {tot / len(xtr):.4f}  synthetic val acc {acc:.4f}  ({time.time() - t:.0f}s)", flush=True)
        if acc >= best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), DATA / "iconnet.pt")
    export(model)
    (DATA / "train_log.json").write_text(json.dumps(log, indent=1))
    return model


def export(model):
    """ONNX model + class names + one reference fingerprint per name."""
    model.eval()
    dummy = torch.zeros(1, 1, SIZE, SIZE)
    path = MODEL_DIR / "care_icons.onnx"
    torch.onnx.export(model, dummy, str(path), input_names=["image"], output_names=["logits", "embedding"],
                      dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}, "embedding": {0: "n"}},
                      opset_version=17, dynamo=False)
    # reference fingerprints: mean embedding of 40 drawn versions of each icon
    rng = random.Random(99)
    refs = []
    for name in NAMES:
        xs = np.stack([normalise(augment(draw(name, rng), rng)) for _ in range(40)])
        _, e = predict(model, xs)
        m = e.mean(0)
        refs.append(m / np.linalg.norm(m))
    np.save(MODEL_DIR / "references.npy", np.stack(refs).astype(np.float32))
    (MODEL_DIR / "classes.json").write_text(json.dumps(list(NAMES), indent=0))
    print("exported", path, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--init", default="", help="weights to start from (fine-tuning)")
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    train(a.epochs, a.regen, a.init, a.lr)
