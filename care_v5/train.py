"""Step 5: train the v5 model (new model, ImageNet start) and export it.

    .venv-train\\Scripts\\python -m care_v5.train [--epochs 15]

Network: MobileNetV3-Small with ImageNet weights (torchvision), new heads:
  * 128-number fingerprint (L2-normalised)  -> icon-to-icon comparison
  * class scores for the 42 v5 classes       -> the icon's name
It is NOT started from the v1-v4 models: one training run from ImageNet,
with both losses from the first step:

    loss = batch-hard triplet (fingerprints, icons only, margin 0.35)
         + cross-entropy (names, label smoothing 0.05)

Batches: 24 symbols x 10 drawings + 40 "not an icon" pictures, so every
batch has same pairs across drawing styles and look-alike different pairs.

Data: care_v5/data/synthetic.npz, split 80 / 10 / 10 per class.
  train       learning
  validation  choosing the best epoch and the decision thresholds
  test        reported only (evaluate.py), never used for any choice

Thresholds (validation only):
  same-icon threshold   the highest similarity that still accepts 99 % of
                        same-symbol validation pairs (TARGET_TAR). A missed
                        label error is dangerous and a false alarm is cheap,
                        so the line is drawn as high as genuine pairs allow.
                        (First rule tried: the similarity at which 0.5 % of
                        look-alike pairs pass. It gave 0.189 - far too low:
                        the mistake test showed old-style drawings of other
                        symbols passing. Kept in verify.json as
                        threshold_far_rule for the record.)
  unknown threshold     a shape whose fingerprint is further than this from
                        every symbol's reference fingerprint is "unknown"
                        (1st percentile of real-symbol validation pictures)

Exports care_v5/model/: care_icons.onnx, classes.json, references.npy, verify.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from care_v5.synth import build
from care_v5.vocab import CLASSES, ICONS, category

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "model"
DATA = ROOT / "data"
SEED = 5
P, K, N_OTHER = 24, 10, 40
MARGIN, CE_WEIGHT = 0.35, 1.0
TARGET_FAR, TARGET_TAR, BAND, UNKNOWN_PCT = 0.005, 0.99, 0.05, 1.0
OTHER = len(ICONS)


class CareNetV5(nn.Module):
    def __init__(self, n_classes: int = len(CLASSES), emb: int = 128, imagenet: bool = True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if imagenet else None)
        self.features = m.features
        self.embed = nn.Sequential(nn.Linear(576, 256), nn.Hardswish(), nn.Linear(256, emb))
        self.head = nn.Linear(emb, n_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # (B,1,64,64), ink = 1
        x = F.interpolate(x, size=(96, 96), mode="bilinear", align_corners=False)
        x = ((1 - x).repeat(1, 3, 1, 1) - self.mean) / self.std   # dark ink on white, like photos
        e = self.embed(self.features(x).mean(dim=(2, 3)))
        return self.head(e), F.normalize(e, dim=1)


def jitter(xb: torch.Tensor) -> torch.Tensor:
    theta = torch.zeros(xb.size(0), 2, 3)
    s = torch.empty(xb.size(0)).uniform_(0.92, 1.06)
    theta[:, 0, 0], theta[:, 1, 1] = s, s
    theta[:, :, 2] = torch.empty(xb.size(0), 2).uniform_(-0.06, 0.06)
    return F.grid_sample(xb, F.affine_grid(theta, xb.shape, align_corners=False), align_corners=False)


def batch_hard_triplet(emb, y, margin):
    dist = 1 - emb @ emb.T
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(y), dtype=torch.bool)
    pos = dist.masked_fill(~same | eye, -1).max(1).values
    neg = dist.masked_fill(same, 9).min(1).values
    return F.relu(pos - neg + margin).mean()


def batches(y, rng, n):
    by = {c: np.nonzero(y == c)[0] for c in np.unique(y)}
    icons = [c for c in by if c != OTHER]
    for _ in range(n):
        cs = rng.choice(icons, P, replace=False)
        idx = [rng.choice(by[c], K, replace=False) for c in cs] + [rng.choice(by[OTHER], N_OTHER, replace=False)]
        yield np.concatenate(idx)


@torch.no_grad()
def embed(model, x: np.ndarray, bs: int = 512):
    model.eval()
    ps, es = [], []
    for i in range(0, len(x), bs):
        lo, e = model(torch.from_numpy(x[i:i + bs]).float().unsqueeze(1) / 255)
        ps.append(lo.softmax(1))
        es.append(e)
    return torch.cat(ps).numpy(), torch.cat(es).numpy()


def pairs(y, rng, n=20000):
    """same / hard different (same category) / easy different, icons only."""
    icons = np.nonzero(y != OTHER)[0]
    cat = np.array([category(ICONS[c]) if c != OTHER else "other" for c in y])
    by_c, by_cat = {}, {}
    for i in icons:
        by_c.setdefault(y[i], []).append(i)
        by_cat.setdefault(cat[i], []).append(i)
    same, hard, easy = [], [], []
    while len(same) < n:
        i = rng.choice(icons); j = rng.choice(by_c[y[i]])
        if i != j:
            same.append((i, j))
    while len(hard) < n:
        i = rng.choice(icons); j = rng.choice(by_cat[cat[i]])
        if y[i] != y[j]:
            hard.append((i, j))
    while len(easy) < n:
        i, j = rng.choice(icons, 2)
        if y[i] != y[j]:
            easy.append((i, j))
    return np.array(same), np.array(hard), np.array(easy)


def sims(e, p):
    return (e[p[:, 0]] * e[p[:, 1]]).sum(1)


def auc(pos, neg):
    s = np.concatenate([pos, neg]); r = s.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def class_refs(e, y):
    refs = []
    for c in range(len(CLASSES)):
        m = e[y == c].mean(0)
        refs.append(m / np.linalg.norm(m))
    return np.stack(refs).astype(np.float32)


def scores(model, x, y, pr, refs=None):
    p, e = embed(model, x)
    s_same, s_hard, s_easy = sims(e, pr[0]), sims(e, pr[1]), sims(e, pr[2])
    t = float(np.quantile(s_hard, 1 - TARGET_FAR))
    out = {"auc_hard": auc(s_same, s_hard), "threshold": t, "tar_at_threshold": float((s_same >= t).mean()),
           "far_hard_at_threshold": float((s_hard >= t).mean()), "far_easy_at_threshold": float((s_easy >= t).mean()),
           "name_acc": float((p.argmax(1) == y).mean())}
    return out, p, e


def main(epochs: int, lr: float):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.set_num_threads(10)
    x, y, kind, split = build()
    xtr, ytr = x[split == 0], y[split == 0]
    xva, yva = x[split == 1], y[split == 1]
    pr_va = pairs(yva, np.random.default_rng(1))
    model = CareNetV5()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    per_epoch = math.ceil(len(xtr) / (P * K + N_OTHER))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * per_epoch, pct_start=0.15)
    xtr_t, ytr_t = torch.from_numpy(xtr).float().unsqueeze(1) / 255, torch.from_numpy(ytr)
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for b in batches(ytr, rng, per_epoch):
            bt = torch.from_numpy(b)
            logits, emb = model(jitter(xtr_t[bt]))
            yb = ytr_t[bt]
            icon = yb != OTHER
            loss = batch_hard_triplet(emb[icon], yb[icon], MARGIN) + CE_WEIGHT * F.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        m, _, _ = scores(model, xva, yva, pr_va)
        log.append({"epoch": ep + 1, "loss": tot / per_epoch, "seconds": round(time.time() - t0), **m})
        print(f"epoch {ep + 1:2d} loss {tot / per_epoch:.4f} " + " ".join(f"{k} {v:.4f}" for k, v in m.items())
              + f" ({time.time() - t0:.0f}s)", flush=True)
        score = m["tar_at_threshold"] + 0.5 * m["name_acc"]   # comparison first, naming as tie-break
        if score >= best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), DATA / "carenet_v5.pt")
    (DATA / "train_log.json").write_text(json.dumps(log, indent=1))
    best_epoch = int(max(log, key=lambda r: r["tar_at_threshold"] + 0.5 * r["name_acc"])["epoch"])
    finalize(model, best_epoch)


def finalize(model, best_epoch: int):
    """Thresholds from validation, reference fingerprints, ONNX + config export."""
    x, y, kind, split = build()
    xtr, ytr, xva, yva = x[split == 0], y[split == 0], x[split == 1], y[split == 1]
    pr_va = pairs(yva, np.random.default_rng(1))
    final, _, e_va = scores(model, xva, yva, pr_va)
    s_same, s_hard, s_easy = (sims(e_va, p) for p in pr_va)
    t = float(np.percentile(s_same, 100 * (1 - TARGET_TAR)))
    _, e_tr = embed(model, xtr)
    refs = class_refs(e_tr, ytr)
    near = (e_va[yva != OTHER] @ refs[:OTHER].T).max(1)
    unknown_t = float(np.percentile(near, UNKNOWN_PCT))
    export(model)
    np.save(MODEL_DIR / "references.npy", refs)
    (MODEL_DIR / "classes.json").write_text(json.dumps(list(CLASSES), indent=0))
    cfg = {"model": "v5: MobileNetV3-Small (ImageNet start), joint triplet + cross-entropy, trained only on "
                    "synthetic drawings made from GINETEX + ITL reference icons",
           "method": "cosine similarity of 128-d fingerprints",
           "threshold": round(t, 4), "threshold_rule": f"accept {TARGET_TAR:.0%} of same-symbol validation pairs",
           "band": BAND, "unknown_threshold": round(unknown_t, 4),
           "threshold_far_rule": round(final["threshold"], 4), "target_far_hard": TARGET_FAR,
           "best_epoch": best_epoch,
           "validation": {"auc_hard": round(final["auc_hard"], 4), "name_acc": round(final["name_acc"], 4),
                          "tar_at_threshold": round(float((s_same >= t).mean()), 4),
                          "far_hard_at_threshold": round(float((s_hard >= t).mean()), 4),
                          "far_easy_at_threshold": round(float((s_easy >= t).mean()), 4)}}
    (MODEL_DIR / "verify.json").write_text(json.dumps(cfg, indent=1))
    print("saved", json.dumps(cfg), flush=True)


def export(model):
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, 64, 64), str(MODEL_DIR / "care_icons.onnx"), input_names=["image"],
                      output_names=["logits", "embedding"],
                      dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}, "embedding": {0: "n"}},
                      opset_version=17, dynamo=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--thresholds-only", action="store_true", help="reload the trained weights, redo step 6 + export")
    a = ap.parse_args()
    if a.thresholds_only:
        torch.set_num_threads(10)
        m = CareNetV5(imagenet=False)
        m.load_state_dict(torch.load(DATA / "carenet_v5.pt"))
        log = json.loads((DATA / "train_log.json").read_text())
        finalize(m, int(max(log, key=lambda r: r["tar_at_threshold"] + 0.5 * r["name_acc"])["epoch"]))
    else:
        main(a.epochs, a.lr)
