"""Evaluate icon-to-icon comparison (pair verification), for the paper.

    .venv-train\\Scripts\\python -m care_icons.verify_eval

Two pair sets
-------------
synthetic  the held-out 10 % of the drawn training images (all 72 symbols),
           same split as care_icons/train_siamese.py: 20,000 same pairs,
           20,000 hard different pairs (same category, e.g. wash 30 vs 40),
           20,000 easy different pairs. Realistic, many degraded on purpose.
real       every real work order icon x every real artwork icon (care font
           and drawn) from the ITL samples, letters/logos left out.
           Only 10 symbols and many repeated icons: an upper bound.

Methods
-------
model      cosine similarity of the model's fingerprints (the app)
ssim       structural similarity of the two 64x64 icon pictures (best of small shifts)
pixels     normalised cross-correlation of the two pictures (best of small shifts)

Metrics ("positive" = a different pair, i.e. a wrong icon to be caught)
-------
ROC AUC, PR AUC, EER, TAR @ FAR 1 % and 0.1 % (same pairs accepted when at
most 1 % / 0.1 % of different pairs are accepted), and at the threshold
(model: the app's threshold; baselines: their best threshold): true accept
rate, false accept rate, precision, recall, F1, MCC, confusion matrix.
95 % confidence intervals by bootstrap (real: resampling whole work order
icons, so repeated icons do not inflate certainty; synthetic: resampling pairs).

Writes data/verify_results.json and figures/verify_*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from engine.care import classifier, verify
from engine.care.names import BY_NAME, NAMES, OTHER
from engine.care.preprocess import normalise
from care_icons import real_gt
from care_icons.train import SEED, build_dataset
from care_icons.train_siamese import verification_pairs

DATA = Path(__file__).parent / "data"
FIG = Path(__file__).parent / "figures"
N_BOOT = 1000


# ------------------------------------------------------------------ metrics

def roc_auc(pos, neg):
    s = np.concatenate([pos, neg])
    r = s.argsort(kind="mergesort").argsort(kind="mergesort") + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pr_auc(pos, neg):
    """Average precision for finding different pairs (score = -similarity)."""
    s = np.concatenate([-neg, -pos])
    y = np.concatenate([np.ones(len(neg)), np.zeros(len(pos))])
    o = np.argsort(-s, kind="mergesort")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def eer(pos, neg):
    ts = np.unique(np.concatenate([pos, neg]))
    if len(ts) > 4000:
        ts = np.quantile(ts, np.linspace(0, 1, 4000))
    frr = np.searchsorted(np.sort(pos), ts, side="left") / len(pos)
    far = 1 - np.searchsorted(np.sort(neg), ts, side="left") / len(neg)
    k = int(np.argmin(np.abs(frr - far)))
    return float((frr[k] + far[k]) / 2)


def tar_at_far(pos, neg, far):
    t = float(np.quantile(neg, 1 - far)) if len(neg) else 1.0
    return float((pos > t).mean())


def at_threshold(pos, neg, t):
    tp = int((neg < t).sum()); fn = int((neg >= t).sum())          # wrong icon caught / missed
    fp = int((pos < t).sum()); tn = int((pos >= t).sum())          # correct icon flagged / accepted
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {"threshold": round(float(t), 4), "true_accept_rate": tn / max(tn + fp, 1),
            "false_accept_rate": fn / max(tp + fn, 1), "precision": prec, "recall": rec, "f1": f1, "mcc": float(mcc),
            "confusion": {"wrong_caught": tp, "wrong_missed": fn, "correct_flagged": fp, "correct_accepted": tn}}


def best_threshold(pos, neg):
    """Threshold with the best MCC (for baselines, which have no threshold of their own)."""
    ts = np.quantile(np.concatenate([pos, neg]), np.linspace(0.001, 0.999, 999))
    return float(max(ts, key=lambda t: at_threshold(pos, neg, t)["mcc"]))


def summary(pos, neg, t):
    return {"n_same": int(len(pos)), "n_different": int(len(neg)), "roc_auc": roc_auc(pos, neg),
            "pr_auc": pr_auc(pos, neg), "eer": eer(pos, neg), "tar_at_far_1pct": tar_at_far(pos, neg, 0.01),
            "tar_at_far_0.1pct": tar_at_far(pos, neg, 0.001), "at_threshold": at_threshold(pos, neg, t)}


def bootstrap(fn, groups_pos, groups_neg, rng):
    """95 % CI of fn(pos, neg). groups_*: list of arrays, one per resampling unit."""
    vals = []
    k = len(groups_pos)
    for _ in range(N_BOOT):
        pick = rng.integers(0, k, k)
        p = np.concatenate([groups_pos[i] for i in pick])
        n = np.concatenate([groups_neg[i] for i in pick])
        if len(p) and len(n):
            vals.append(fn(p, n))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def ci_block(pos_groups, neg_groups, t, rng):
    return {"roc_auc": bootstrap(roc_auc, pos_groups, neg_groups, rng),
            "eer": bootstrap(eer, pos_groups, neg_groups, rng),
            "tar_at_far_0.1pct": bootstrap(lambda p, n: tar_at_far(p, n, 0.001), pos_groups, neg_groups, rng),
            "f1_at_threshold": bootstrap(lambda p, n: at_threshold(p, n, t)["f1"], pos_groups, neg_groups, rng),
            "mcc_at_threshold": bootstrap(lambda p, n: at_threshold(p, n, t)["mcc"], pos_groups, neg_groups, rng)}


# ---------------------------------------------------------- picture measures

def _shifts(a):
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            yield np.roll(np.roll(a, dy, 0), dx, 1)


def pixel_sim(a, b):
    bb = b - b.mean(); bb /= np.linalg.norm(bb) + 1e-6
    best = -1.0
    for s in _shifts(a):
        s = s - s.mean(); s /= np.linalg.norm(s) + 1e-6
        best = max(best, float((s * bb).sum()))
    return best


def ssim(a, b):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    g = lambda x: cv2.GaussianBlur(x, (7, 7), 1.5)
    best = -1.0
    mb = g(b); sbb = g(b * b) - mb * mb
    for s in _shifts(a):
        ma = g(s); saa = g(s * s) - ma * ma; sab = g(s * b) - ma * mb
        m = ((2 * ma * mb + c1) * (2 * sab + c2)) / ((ma * ma + mb * mb + c1) * (saa + sbb + c2))
        best = max(best, float(m.mean()))
    return best


# ---------------------------------------------------------------- embeddings

def embed_normalised(x):
    """Fingerprints for images already prepared by preprocess.normalise (N, 64, 64)."""
    sess, _, _ = classifier._load()
    out = []
    for i in range(0, len(x), 256):
        _, e = sess.run(None, {"image": x[i:i + 256, None].astype(np.float32)})
        out.append(e)
    return np.concatenate(out)


# ---------------------------------------------------------------- pair sets

def synthetic_pairs(rng):
    x, y = build_dataset(False)
    x = x.astype(np.float32) / 255
    idx = np.random.RandomState(SEED).permutation(len(x))      # same split as train_siamese
    va = idx[:len(x) // 10]
    xva, yva = x[va], y[va]
    same_p, hard_p, easy_p = verification_pairs(yva, np.random.default_rng(SEED))
    return xva, yva, same_p, hard_p, easy_p


def main():
    rng = np.random.default_rng(1)
    t = verify.settings()["threshold"]
    FIG.mkdir(exist_ok=True)
    out = {"threshold": t, "band": verify.settings()["band"]}

    # ---- synthetic
    xva, yva, same_p, hard_p, easy_p = synthetic_pairs(rng)
    e = embed_normalised(xva)
    sim = lambda P: (e[P[:, 0]] * e[P[:, 1]]).sum(1)
    s_same, s_hard, s_easy = sim(same_p), sim(hard_p), sim(easy_p)
    sub = rng.choice(len(same_p), 3000, replace=False)          # picture baselines on a subsample
    pic = {}
    for name, f in (("ssim", ssim), ("pixels", pixel_sim)):
        pic[name] = {k: np.array([f(xva[i], xva[j]) for i, j in P[sub]]) for k, P in
                     (("same", same_p), ("hard", hard_p), ("easy", easy_p))}
    syn = {"model": {"hard": summary(s_same, s_hard, t), "all": summary(s_same, np.concatenate([s_hard, s_easy]), t)}}
    groups = lambda a: np.array_split(a, 400)
    syn["model"]["hard"]["ci95"] = ci_block(groups(s_same), groups(s_hard), t, rng)
    for name in pic:
        p, h, ea = pic[name]["same"], pic[name]["hard"], pic[name]["easy"]
        tb = best_threshold(p, np.concatenate([h, ea]))
        syn[name] = {"hard": summary(p, h, tb), "all": summary(p, np.concatenate([h, ea]), tb), "best_threshold": tb}
    out["synthetic"] = syn

    # ---- real
    wo, art = [], []
    for k in ("wo",):
        wo += [(p, n) for p, n in real_gt.items(k) if n != OTHER]
    for k in ("art_font", "art_drawn"):
        art += [(p, n) for p, n in real_gt.items(k) if n != OTHER]
    wo_img = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p, _ in wo]
    art_img = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p, _ in art]
    _, e_wo, _ = classifier.predict(wo_img)
    _, e_art, _ = classifier.predict(art_img)
    S = e_wo @ e_art.T
    nw, na = np.array([n for _, n in wo]), np.array([n for _, n in art])
    same = nw[:, None] == na[None, :]
    cw = np.array([BY_NAME[n].category for n in nw]); ca = np.array([BY_NAME[n].category for n in na])
    hard = ~same & (cw[:, None] == ca[None, :])
    easy = ~same & ~hard
    real = {"pairs": {"same": int(same.sum()), "hard_different": int(hard.sum()), "easy_different": int(easy.sum()),
                      "work_order_icons": len(nw), "artwork_icons": len(na), "distinct_symbols": sorted(set(nw) | set(na))},
            "model": {"hard": summary(S[same], S[hard], t), "all": summary(S[same], S[~same], t)}}
    real["model"]["closest_cases"] = {"lowest_same_similarity": float(S[same].min()),
                                      "highest_different_similarity": float(S[~same].max())}
    pos_g = [S[i][same[i]] for i in range(len(nw))]
    neg_g = [S[i][~same[i]] for i in range(len(nw))]
    real["model"]["all"]["ci95_by_work_order_icon"] = ci_block(pos_g, neg_g, t, rng)
    a_wo = [normalise(i) for i in wo_img]; a_art = [normalise(i) for i in art_img]
    pairs = [(i, j) for i in range(len(a_wo)) for j in rng.choice(len(a_art), min(60, len(a_art)), replace=False)]
    lab_same = np.array([same[i, j] for i, j in pairs]); lab_hard = np.array([hard[i, j] for i, j in pairs])
    for name, f in (("ssim", ssim), ("pixels", pixel_sim)):
        v = np.array([f(a_wo[i], a_art[j]) for i, j in pairs])
        tb = best_threshold(v[lab_same], v[~lab_same])
        real[name] = {"pairs_sampled": len(pairs), "hard": summary(v[lab_same], v[lab_hard], tb),
                      "all": summary(v[lab_same], v[~lab_same], tb), "best_threshold": tb}
        pic["real_" + name] = {"same": v[lab_same], "hard": v[lab_hard]}
    out["real"] = real
    (DATA / "verify_results.json").write_text(json.dumps(out, indent=1))

    figures(s_same, s_hard, s_easy, pic, S[same], S[hard], t)
    report(out)


# ---------------------------------------------------------------- figures

def _roc(pos, neg):
    ts = np.quantile(np.concatenate([pos, neg]), np.linspace(0, 1, 400))
    tar = [(pos >= t).mean() for t in ts]
    far = [(neg >= t).mean() for t in ts]
    return np.array(far), np.array(tar)


def figures(s_same, s_hard, s_easy, pic, r_same, r_hard, t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for lab, (p, n), st in [("Model (fingerprints)", (s_same, s_hard), "-"),
                            ("SSIM", (pic["ssim"]["same"], pic["ssim"]["hard"]), "--"),
                            ("Pixel correlation", (pic["pixels"]["same"], pic["pixels"]["hard"]), ":")]:
        far, tar = _roc(p, n)
        ax.plot(far, tar, st, lw=1.8, label=f"{lab}  AUC {roc_auc(p, n):.3f}")
    ax.plot([0, 1], [0, 1], color="0.8", lw=0.8)
    ax.set_xlabel("False accept rate (different icons called same)")
    ax.set_ylabel("True accept rate (same icons called same)")
    ax.set_title("ROC, synthetic look-alike pairs (all 72 symbols)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "verify_roc_synthetic.png", dpi=200); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, (title, groups) in zip(axs, [
            ("Synthetic pairs (all 72 symbols)", [("Same icon", s_same), ("Look-alike, different", s_hard),
                                                  ("Other category", s_easy)]),
            ("Real ITL pairs (10 symbols)", [("Same icon", r_same), ("Look-alike, different", r_hard)])]):
        for lab, v in groups:
            ax.hist(v, bins=60, range=(-1, 1), alpha=0.55, density=True, label=lab)
        ax.axvline(t, color="k", lw=1, ls="--")
        ax.text(t, ax.get_ylim()[1] * 0.95, f" threshold {t:.2f}", fontsize=8, va="top")
        ax.set_title(title); ax.set_xlabel("Similarity of the two icons' fingerprints")
    axs[0].set_ylabel("Density"); axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "verify_similarity_histograms.png", dpi=200); plt.close(fig)


def report(out):
    def line(tag, d):
        a = d["at_threshold"]
        return (f"{tag:34s} ROC-AUC {d['roc_auc']:.4f}  PR-AUC {d['pr_auc']:.4f}  EER {d['eer']*100:5.2f}%  "
                f"TAR@FAR1% {d['tar_at_far_1pct']*100:6.2f}%  TAR@FAR0.1% {d['tar_at_far_0.1pct']*100:6.2f}%  "
                f"| t={a['threshold']:.3f} TAR {a['true_accept_rate']*100:6.2f}% FAR {a['false_accept_rate']*100:5.2f}% "
                f"F1 {a['f1']:.4f} MCC {a['mcc']:.4f}")
    syn, real = out["synthetic"], out["real"]
    print("SYNTHETIC (look-alike pairs)")
    for m in ("model", "ssim", "pixels"):
        print(line("  " + m, syn[m]["hard"]))
    print("  model 95% CI:", {k: [round(v[0], 4), round(v[1], 4)] for k, v in syn["model"]["hard"]["ci95"].items()})
    print("SYNTHETIC (all different pairs)")
    for m in ("model", "ssim", "pixels"):
        print(line("  " + m, syn[m]["all"]))
    print("REAL", real["pairs"]["same"], "same /", real["pairs"]["hard_different"], "look-alike /",
          real["pairs"]["easy_different"], "other;", len(real["pairs"]["distinct_symbols"]), "symbols")
    for m in ("model", "ssim", "pixels"):
        print(line("  " + m + " (look-alike)", real[m]["hard"]))
        print(line("  " + m + " (all)", real[m]["all"]))
    print("  model closest cases:", real["model"]["closest_cases"])
    print("  model 95% CI (resampling work order icons):",
          {k: [round(v[0], 4), round(v[1], 4)] for k, v in real["model"]["all"]["ci95_by_work_order_icon"].items()})


if __name__ == "__main__":
    main()
