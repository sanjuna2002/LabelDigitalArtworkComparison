"""Icon-to-icon comparison model (metric learning / Siamese).

    .venv-train\\Scripts\\python -m care_icons.train_siamese --init care_icons/data/iconnet_v4.pt

The app decides whether a work order icon and an artwork icon carry the same
care information by comparing their fingerprints (128-number embeddings),
not their names:

    similarity = cosine(fingerprint(WO icon), fingerprint(artwork icon))
    similarity >= threshold  ->  same icon (MATCHED)
    similarity <  threshold  ->  different (WRONG)

Training (fine-tuned from the naming model, same network):
  * batches of P symbols x K differently drawn copies (P=32, K=8), so every
    batch holds same pairs across drawing styles and different pairs,
    including look-alikes (30 vs 30 mild, 40 vs 50, 1 dot vs 2 dots);
  * batch-hard triplet loss on the fingerprints: the least similar copy of
    the same symbol must be more similar than the most similar other symbol,
    by a margin;
  * the cross-entropy head is kept (with lower weight) - the app still uses
    it to throw out letters and logos when it looks for drawn icons; it is
    not used to compare icons.

The threshold is chosen on synthetic validation pairs only (never on the real
samples): the similarity at which at most TARGET_FAR of the hard different
pairs (same category, e.g. two wash symbols) would be called "same". Pairs
within BAND of the threshold get "check by eye".
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from engine.care.names import NAMES, OTHER, BY_NAME
from care_icons.train import DATA, MODEL_DIR, SEED, IconNet, _shift, build_dataset, export, predict

P, K = 32, 8
MARGIN = 0.35          # in cosine distance (1 - similarity)
CE_WEIGHT = 0.3
TARGET_FAR = 0.005     # at most 0.5 % of hard different pairs called "same"
BAND = 0.05            # similarity within this of the threshold -> "check by eye"


def batch_hard_triplet(emb: torch.Tensor, y: torch.Tensor, margin: float) -> torch.Tensor:
    """emb: L2-normalised (B, D). For every anchor: hardest positive, hardest negative."""
    dist = 1 - emb @ emb.T                       # cosine distance
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(y), dtype=torch.bool)
    pos = dist.masked_fill(~same | eye, -1).max(1).values       # farthest same-symbol copy
    neg = dist.masked_fill(same, 9).min(1).values               # closest other symbol
    return F.relu(pos - neg + margin).mean()


def pk_batches(y: np.ndarray, rng: np.random.Generator, n_batches: int):
    by = {c: np.nonzero(y == c)[0] for c in np.unique(y)}
    classes = np.array(sorted(by))
    for _ in range(n_batches):
        cs = rng.choice(classes, P, replace=False)
        yield np.concatenate([rng.choice(by[c], K, replace=len(by[c]) < K) for c in cs])


def verification_pairs(y: np.ndarray, rng: np.random.Generator, n: int = 20000):
    """Index pairs from the validation set: same symbol, hard different (same
    category), easy different (any other symbol). Non-icons left out."""
    icons = np.nonzero(np.array([NAMES[c] != OTHER for c in y]))[0]
    cat = np.array([BY_NAME[NAMES[c]].category for c in y])
    by_cls, by_cat = {}, {}
    for i in icons:
        by_cls.setdefault(y[i], []).append(i)
        by_cat.setdefault(cat[i], []).append(i)
    same, hard, easy = [], [], []
    while len(same) < n:
        i = rng.choice(icons)
        j = rng.choice(by_cls[y[i]])
        if i != j:
            same.append((i, j))
    while len(hard) < n:
        i = rng.choice(icons)
        j = rng.choice(by_cat[cat[i]])
        if y[i] != y[j]:
            hard.append((i, j))
    while len(easy) < n:
        i, j = rng.choice(icons, 2)
        if y[i] != y[j]:
            easy.append((i, j))
    return np.array(same), np.array(hard), np.array(easy)


def sims(emb: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    return (emb[pairs[:, 0]] * emb[pairs[:, 1]]).sum(1)


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a same pair scores higher than a different pair."""
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pick_threshold(pos: np.ndarray, hard_neg: np.ndarray, target_far: float):
    t = float(np.quantile(hard_neg, 1 - target_far))
    return t, float((pos >= t).mean()), float((hard_neg >= t).mean())


def eer(pos: np.ndarray, neg: np.ndarray) -> float:
    ts = np.linspace(-1, 1, 801)
    frr = np.array([(pos < t).mean() for t in ts])
    far = np.array([(neg >= t).mean() for t in ts])
    k = int(np.argmin(np.abs(frr - far)))
    return float((frr[k] + far[k]) / 2)


def main(epochs: int, init: str, lr: float):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(10)
    x, y = build_dataset(False)
    x = x.astype(np.float32) / 255
    idx = np.random.permutation(len(x))
    nval = len(x) // 10
    va, tr = idx[:nval], idx[nval:]
    xtr, ytr = x[tr], y[tr]
    xva, yva = x[va], y[va]
    rng = np.random.default_rng(SEED)
    same_p, hard_p, easy_p = verification_pairs(yva, rng)

    model = IconNet(len(NAMES), pretrained=False)
    model.load_state_dict(torch.load(init))
    print("starting from", init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    per_epoch = math.ceil(len(xtr) / (P * K))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * per_epoch, pct_start=0.15)
    xtr_t, ytr_t = torch.from_numpy(xtr).unsqueeze(1), torch.from_numpy(ytr)

    def evaluate():
        p, e = predict(model, xva)
        s_same, s_hard, s_easy = sims(e, same_p), sims(e, hard_p), sims(e, easy_p)
        t, tpr, far = pick_threshold(s_same, s_hard, TARGET_FAR)
        return {"auc_hard": roc_auc(s_same, s_hard), "auc_all": roc_auc(s_same, np.concatenate([s_hard, s_easy])),
                "eer_hard": eer(s_same, s_hard), "threshold": t, "tpr_at_threshold": tpr, "far_hard_at_threshold": far,
                "far_easy_at_threshold": float((s_easy >= t).mean()), "name_acc": float((p.argmax(1) == yva).mean())}

    start = evaluate()
    print("before:", json.dumps({k: round(v, 4) for k, v in start.items()}), flush=True)
    best, best_state, log = -1, None, [{"epoch": 0, **start}]
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        tot = 0.0
        for b in pk_batches(ytr, rng, per_epoch):
            bt = torch.from_numpy(b)
            logits, emb = model(_shift(xtr_t[bt]))
            yb = ytr_t[bt]
            icon = yb != NAMES.index(OTHER)
            loss = batch_hard_triplet(emb[icon], yb[icon], MARGIN) + CE_WEIGHT * F.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        m = evaluate()
        log.append({"epoch": ep + 1, "loss": tot / per_epoch, "seconds": time.time() - t0, **m})
        print(f"epoch {ep + 1}  loss {tot / per_epoch:.4f}  " + "  ".join(f"{k} {v:.4f}" for k, v in m.items())
              + f"  ({time.time() - t0:.0f}s)", flush=True)
        score = m["tpr_at_threshold"]  # same pairs accepted at 0.5 % hard false accepts
        if score >= best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    final = evaluate()
    torch.save(model.state_dict(), DATA / "iconnet_siamese.pt")
    export(model)
    cfg = {"method": "cosine similarity of 128-d fingerprints (batch-hard triplet fine-tuning)",
           "threshold": round(final["threshold"], 4), "band": BAND, "target_far_hard": TARGET_FAR,
           "validation": {k: round(v, 4) for k, v in final.items()}}
    (MODEL_DIR / "verify.json").write_text(json.dumps(cfg, indent=1))
    (DATA / "train_siamese_log.json").write_text(json.dumps(log, indent=1))
    print("saved verify.json", json.dumps(cfg), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--init", default=str(DATA / "iconnet_v4.pt"))
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    main(a.epochs, a.init, a.lr)
