"""Steps 5 and 8: score the model on the REAL icons from the samples and
compare it with simpler methods.

    .venv-train\\Scripts\\python -m care_icons.evaluate

Real test sets (never used in training):
    wo         icons from the work orders (pictures)
    art_font   label icons typed with the care fonts, rendered as pictures
               (the app reads these from the font letter; here the model must
               recognise the picture, a harder test)
    art_drawn  label icons that are drawings only (outlined artworks)

Methods compared:
    model         the trained model (top class)
    fingerprint   nearest reference fingerprint (embedding), no class head
    template      plain picture matching against one clean drawing per icon
                  (normalised cross-correlation) - the simple baseline

Writes data/results.json and data/confusion_<set>.png.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from engine.care.names import NAMES, OTHER
from engine.care.preprocess import normalise
from care_icons.render import clean
from care_icons.train import IconNet, load_real, predict, DATA

UNSURE_BELOW = 0.80


def per_class(y, p):
    """precision / recall / F1 per true class present."""
    out = {}
    for c in sorted(set(y) | set(p)):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        if tp + fn == 0 and fp == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[NAMES[c]] = {"support": tp + fn, "precision": prec, "recall": rec, "f1": f1}
    return out


def scores(y, pred, conf=None):
    acc = float((pred == y).mean())
    pc = per_class(y, pred)
    present = [v for v in pc.values() if v["support"] > 0]
    r = {"n": int(len(y)), "accuracy": acc,
         "macro_f1": float(np.mean([v["f1"] for v in present])) if present else 0.0,
         "per_class": pc,
         "confusions": [f"{NAMES[a]} -> {NAMES[b]}: {n}" for (a, b), n in
                        Counter((int(a), int(b)) for a, b in zip(y, pred) if a != b).most_common(10)]}
    if conf is not None:
        sure = conf >= UNSURE_BELOW
        r["unsure_rate"] = float(1 - sure.mean())
        r["accuracy_when_sure"] = float((pred[sure] == y[sure]).mean()) if sure.any() else 0.0
        r["wrong_and_sure"] = int(((pred != y) & sure).sum())   # the dangerous case
    return r


def template_baseline(x):
    refs = np.stack([normalise(np.array(clean(n))) for n in NAMES])
    refs = refs - refs.mean(axis=(1, 2), keepdims=True)
    refs /= np.linalg.norm(refs.reshape(len(refs), -1), axis=1)[:, None, None] + 1e-6
    preds = []
    for im in x:
        best, bi = -2, 0
        for dy in (-2, 0, 2):
            for dx in (-2, 0, 2):
                s = np.roll(np.roll(im, dy, 0), dx, 1)
                s = s - s.mean()
                s = s / (np.linalg.norm(s) + 1e-6)
                sims = (refs * s).sum(axis=(1, 2))
                k = int(sims.argmax())
                if sims[k] > best:
                    best, bi = sims[k], k
        preds.append(bi)
    return np.array(preds)


def confusion_png(y, pred, path: Path):
    labels = sorted(set(y) | set(pred))
    k = len(labels)
    cell = 22
    left = 170
    img = np.full((left + k * cell, left + k * cell, 3), 255, np.uint8)
    m = np.zeros((k, k), int)
    for a, b in zip(y, pred):
        m[labels.index(a), labels.index(b)] += 1
    for i in range(k):
        cv2.putText(img, NAMES[labels[i]][:22], (4, left + i * cell + 15), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 0, 0), 1)
        for j in range(k):
            v = m[i, j]
            if v:
                col = (60, 160, 60) if i == j else (60, 60, 220)
                cv2.rectangle(img, (left + j * cell, left + i * cell), (left + (j + 1) * cell - 2, left + (i + 1) * cell - 2), col, -1)
                cv2.putText(img, str(v), (left + j * cell + 2, left + i * cell + 15), cv2.FONT_HERSHEY_PLAIN, 0.75, (255, 255, 255), 1)
    for j in range(k):
        t = np.full((cell, left, 3), 255, np.uint8)
        cv2.putText(t, NAMES[labels[j]][:22], (4, 15), cv2.FONT_HERSHEY_PLAIN, 0.8, (0, 0, 0), 1)
        img[0:left, left + j * cell:left + (j + 1) * cell] = cv2.rotate(t, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(str(path), img)


def main():
    model = IconNet(len(NAMES), pretrained=False)
    model.load_state_dict(torch.load(DATA / "iconnet.pt"))
    refs = np.load(Path("engine/care/model/references.npy"))
    results = {}
    allx, ally = [], []
    for kind in ("wo", "art_font", "art_drawn"):
        x, y, paths = load_real(kind)
        if x is None:
            continue
        probs, emb = predict(model, x)
        pred, conf = probs.argmax(1), probs.max(1)
        fp = (emb @ refs.T).argmax(1)
        tp = template_baseline(x)
        results[kind] = {"model": scores(y, pred, conf), "fingerprint": scores(y, fp), "template": scores(y, tp)}
        results[kind]["model"]["errors"] = [f"{Path(p).name}: true {NAMES[a]}, said {NAMES[b]} ({c:.2f})"
                                            for p, a, b, c in zip(paths, y, pred, conf) if a != b]
        confusion_png(y, pred, DATA / f"confusion_{kind}.png")
        allx.append((y, pred, conf, fp, tp))
        print(f"{kind:10s} n={len(y):4d}  model {results[kind]['model']['accuracy']:.3f}  "
              f"fingerprint {results[kind]['fingerprint']['accuracy']:.3f}  template {results[kind]['template']['accuracy']:.3f}  "
              f"unsure {results[kind]['model']['unsure_rate']:.3f}  wrong&sure {results[kind]['model']['wrong_and_sure']}")
    if allx:
        y = np.concatenate([a[0] for a in allx]); pr = np.concatenate([a[1] for a in allx])
        cf = np.concatenate([a[2] for a in allx]); fp = np.concatenate([a[3] for a in allx])
        tp = np.concatenate([a[4] for a in allx])
        results["all_real"] = {"model": scores(y, pr, cf), "fingerprint": scores(y, fp), "template": scores(y, tp)}
        print(f"{'ALL':10s} n={len(y):4d}  model {results['all_real']['model']['accuracy']:.3f}  "
              f"fingerprint {results['all_real']['fingerprint']['accuracy']:.3f}  template {results['all_real']['template']['accuracy']:.3f}")
    (DATA / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
