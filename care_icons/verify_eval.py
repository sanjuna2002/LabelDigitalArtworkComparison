"""Evaluate icon-to-icon comparison on the REAL icons (pair verification).

    .venv-train\\Scripts\\python -m care_icons.verify_eval

Pairs: every real work order icon x every real artwork icon (care-font and
drawn), letters/logos left out. True answer: same symbol or not (from the
ground truth in real_gt.py / drawn_labels.csv).
    same pairs           - same symbol (should be MATCHED)
    hard different pairs - different symbol, same category (wash 30 vs wash 40)
    easy different pairs - different category (wash vs bleach)

Methods:
    model     cosine similarity of the model's fingerprints, app threshold (verify.json)
    pixels    baseline: normalised cross-correlation of the two 64x64 icon
              pictures (best of small shifts), with its own best threshold

Metrics: ROC AUC, EER, and at the threshold: true accept rate (same pairs
called same), false accept rate (different pairs called same - the dangerous
error), precision / recall / F1 for "different" (= finding a wrong icon).
Writes data/verify_results.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from engine.care import classifier, verify
from engine.care.names import BY_NAME, OTHER
from engine.care.preprocess import normalise
from care_icons import real_gt
from care_icons.train_siamese import eer, roc_auc

DATA = Path(__file__).parent / "data"


def load(kinds):
    paths, names = [], []
    for k in kinds:
        for p, n in real_gt.items(k):
            if n != OTHER:
                paths.append(p)
                names.append(n)
    return paths, names


def pixel_sim(a: np.ndarray, b: np.ndarray) -> float:
    best = -1.0
    bb = b - b.mean()
    bb /= np.linalg.norm(bb) + 1e-6
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            s = np.roll(np.roll(a, dy, 0), dx, 1)
            s = s - s.mean()
            s /= np.linalg.norm(s) + 1e-6
            best = max(best, float((s * bb).sum()))
    return best


def rates(pos, neg, t):
    tar = float((pos >= t).mean())          # same pairs accepted
    far = float((neg >= t).mean())          # different pairs accepted (missed wrong icon)
    # "positive" class for error finding = different pair flagged (score < t)
    tp = float((neg < t).sum()); fn = float((neg >= t).sum()); fp = float((pos < t).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"threshold": round(float(t), 4), "true_accept_rate": tar, "false_accept_rate": far,
            "precision_wrong": prec, "recall_wrong": rec, "f1_wrong": f1}


def best_threshold(pos, neg):
    ts = np.unique(np.concatenate([pos, neg]))
    accs = [((pos >= t).sum() + (neg < t).sum()) for t in ts]
    return float(ts[int(np.argmax(accs))])


def main():
    wo_p, wo_n = load(["wo"])
    art_p, art_n = load(["art_font", "art_drawn"])
    wo_img = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in wo_p]
    art_img = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in art_p]
    _, e_wo, _ = classifier.predict(wo_img)
    _, e_art, _ = classifier.predict(art_img)
    model_s = e_wo @ e_art.T                                  # (n_wo, n_art)
    n_wo, n_art = np.array(wo_n), np.array(art_n)
    same = n_wo[:, None] == n_art[None, :]
    cat_wo = np.array([BY_NAME[n].category for n in wo_n])
    cat_art = np.array([BY_NAME[n].category for n in art_n])
    same_cat = cat_wo[:, None] == cat_art[None, :]
    hard = ~same & same_cat
    easy = ~same & ~same_cat

    t = verify.settings()["threshold"]
    out = {"pairs": {"same": int(same.sum()), "hard_different": int(hard.sum()), "easy_different": int(easy.sum()),
                     "work_order_icons": len(wo_n), "artwork_icons": len(art_n),
                     "distinct_symbols": sorted(set(wo_n) | set(art_n))}}
    pos, hneg, eneg = model_s[same], model_s[hard], model_s[easy]
    neg = np.concatenate([hneg, eneg])
    out["model"] = {"auc_all": roc_auc(pos, neg), "auc_hard": roc_auc(pos, hneg) if len(hneg) else None,
                    "eer_all": eer(pos, neg), "eer_hard": eer(pos, hneg) if len(hneg) else None,
                    "at_app_threshold_all": rates(pos, neg, t),
                    "at_app_threshold_hard": rates(pos, hneg, t) if len(hneg) else None,
                    "same_similarity_min_mean": [float(pos.min()), float(pos.mean())],
                    "hard_different_similarity_max_mean": [float(hneg.max()), float(hneg.mean())] if len(hneg) else None}

    # pixel baseline on normalised pictures (sampled to keep it quick)
    a_wo = [normalise(i) for i in wo_img]
    a_art = [normalise(i) for i in art_img]
    rng = np.random.default_rng(0)
    idx = [(i, j) for i in range(len(a_wo)) for j in rng.choice(len(a_art), min(60, len(a_art)), replace=False)]
    pix = np.array([pixel_sim(a_wo[i], a_art[j]) for i, j in idx])
    lab_same = np.array([same[i, j] for i, j in idx]); lab_hard = np.array([hard[i, j] for i, j in idx])
    ppos, pneg, phard = pix[lab_same], pix[~lab_same], pix[lab_hard]
    tp = best_threshold(ppos, pneg)
    out["pixels_baseline"] = {"pairs_sampled": len(idx), "auc_all": roc_auc(ppos, pneg),
                              "auc_hard": roc_auc(ppos, phard) if len(phard) else None, "eer_all": eer(ppos, pneg),
                              "at_best_threshold_all": rates(ppos, pneg, tp)}
    (DATA / "verify_results.json").write_text(json.dumps(out, indent=1))
    m = out["model"]
    print(f"pairs: same {out['pairs']['same']}, hard different {out['pairs']['hard_different']}, "
          f"easy different {out['pairs']['easy_different']} ({len(out['pairs']['distinct_symbols'])} symbols)")
    print(f"MODEL   AUC all {m['auc_all']:.4f}  AUC hard {m['auc_hard']:.4f}  EER all {m['eer_all']:.4f}  EER hard {m['eer_hard']:.4f}")
    print("        at app threshold (all):", {k: round(v, 4) for k, v in m['at_app_threshold_all'].items()})
    print("        at app threshold (hard):", {k: round(v, 4) for k, v in m['at_app_threshold_hard'].items()})
    print("        same pairs min/mean", [round(v, 3) for v in m['same_similarity_min_mean']],
          " hard different max/mean", [round(v, 3) for v in m['hard_different_similarity_max_mean']])
    b = out["pixels_baseline"]
    print(f"PIXELS  AUC all {b['auc_all']:.4f}  AUC hard {b['auc_hard']:.4f}  EER all {b['eer_all']:.4f}  "
          f"at best threshold {b['at_best_threshold_all']}")


if __name__ == "__main__":
    main()
