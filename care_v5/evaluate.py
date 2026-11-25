"""Step 7-8: evaluate v5 (and v4 for comparison) and write the metrics.

    .venv-train\\Scripts\\python -m care_v5.evaluate

Both models are run from their exported ONNX files, exactly as the app runs
them. Sections:

  1. synthetic test split   naming accuracy; pair verification (same vs
                            look-alike) for the model, SSIM and pixel correlation
  2. real ITL icons         naming accuracy on every real icon cut from the
                            sample work orders and artworks (never trained on);
                            also without the 49 ITL reference icons and on the
                            work orders not used for references only
  3. real ITL pairs         every work order icon x every artwork icon:
                            same / look-alike / other symbol
  4. "not a care icon"      synthetic test negatives by kind, and pictogram
                            kinds never used in training (unseen marks)

"Positive" in pair metrics = a DIFFERENT pair (a mistake the check must
catch), as in care_icons/RESULTS.md. TAR = same pairs accepted, FAR =
different pairs accepted (the dangerous error).
Writes care_v5/results/metrics.json and figures.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from care_icons import real_gt
from engine.care.names import BY_NAME, OTHER, canon
from engine.care.picture import pixel_correlation_norm, ssim_norm
from engine.care.preprocess import normalise
from care_v5.synth import build, unseen_marks
from care_v5.train import auc, pairs
from care_v5.vocab import CLASSES, ICONS

ROOT = Path(__file__).parent
OUT = ROOT / "results"
V4_DIR = ROOT.parent / "engine" / "care" / "model"
V5_DIR = ROOT / "model"
PAT = re.compile(r"(SW\d+W)_[sb]\d+_r\d+_c\d+_([A-Z]+)")
rng = np.random.default_rng(0)


class Onnx:
    def __init__(self, d: Path):
        self.sess = ort.InferenceSession(str(d / "care_icons.onnx"), providers=["CPUExecutionProvider"])
        self.classes = [canon(c) for c in json.loads((d / "classes.json").read_text())]
        self.refs = np.load(d / "references.npy")
        self.cfg = json.loads((d / "verify.json").read_text())

    def run(self, x01: np.ndarray):
        ps, es = [], []
        for i in range(0, len(x01), 256):
            lo, e = self.sess.run(None, {"image": x01[i:i + 256, None].astype(np.float32)})
            p = np.exp(lo - lo.max(1, keepdims=True))
            ps.append(p / p.sum(1, keepdims=True))
            es.append(e)
        return np.concatenate(ps), np.concatenate(es)


# --------------------------------------------------------------- metrics

def eer(pos, neg):
    ts = np.linspace(-1, 1, 2001)
    frr = np.array([(pos < t).mean() for t in ts]); far = np.array([(neg >= t).mean() for t in ts])
    k = int(np.argmin(np.abs(frr - far)))
    return float((frr[k] + far[k]) / 2)


def tar_at_far(pos, neg, far):
    return float((pos >= np.quantile(neg, 1 - far)).mean())


def pr_auc(pos, neg):
    """Average precision with positive = different pair (lower similarity = more likely different)."""
    s = np.concatenate([-neg, -pos]); lab = np.concatenate([np.ones(len(neg)), np.zeros(len(pos))])
    o = np.argsort(-s); lab = lab[o]
    tp = np.cumsum(lab); prec = tp / np.arange(1, len(lab) + 1)
    return float((prec * lab).sum() / lab.sum())


def at_threshold(pos, neg, t):
    tp = float((neg < t).sum()); fn = float((neg >= t).sum())   # different pairs caught / missed
    tn = float((pos >= t).sum()); fp = float((pos < t).sum())   # same pairs accepted / false alarms
    prec = tp / (tp + fp) if tp + fp else 0; rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = float((tp * tn - fp * fn) / den) if den else 0
    return {"threshold": round(float(t), 4), "TAR": tn / (tn + fp), "FAR": fn / (fn + tp), "precision": prec,
            "recall": rec, "F1": f1, "MCC": mcc}


def best_mcc_threshold(pos, neg):
    ts = np.quantile(np.concatenate([pos, neg]), np.linspace(0.001, 0.999, 400))
    return max(ts, key=lambda t: at_threshold(pos, neg, t)["MCC"])


def pair_metrics(pos, neg, t=None, boot=0):
    if t is None:
        t = best_mcc_threshold(pos, neg)
    m = {"pairs_same": int(len(pos)), "pairs_different": int(len(neg)), "ROC_AUC": auc(pos, neg),
         "PR_AUC": pr_auc(pos, neg), "EER": eer(pos, neg), "TAR_at_FAR_1pct": tar_at_far(pos, neg, 0.01),
         "TAR_at_FAR_0.1pct": tar_at_far(pos, neg, 0.001), **at_threshold(pos, neg, t),
         "lowest_same": float(pos.min()), "highest_different": float(neg.max())}
    if boot:
        bs = {"ROC_AUC": [], "EER": [], "F1": [], "MCC": []}
        for _ in range(boot):
            a = rng.choice(pos, len(pos)); b = rng.choice(neg, len(neg))
            bs["ROC_AUC"].append(auc(a, b)); bs["EER"].append(eer(a, b))
            r = at_threshold(a, b, t); bs["F1"].append(r["F1"]); bs["MCC"].append(r["MCC"])
        m["CI95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
    return m


def picture_sims(xa, xb, p):
    pc = np.array([pixel_correlation_norm(xa[i], xb[j]) for i, j in p])
    ss = np.array([ssim_norm(xa[i], xb[j]) for i, j in p])
    return pc, ss


def r4(d):
    if isinstance(d, dict):
        return {k: r4(v) for k, v in d.items()}
    if isinstance(d, list):
        return [r4(v) for v in d]
    return round(d, 4) if isinstance(d, float) else d


# --------------------------------------------------------------- sections

def synthetic(v5: Onnx):
    x, y, kind, split = build()
    xt, yt, kt = x[split == 2].astype(np.float32) / 255, y[split == 2], kind[split == 2]
    p, e = v5.run(xt)
    pred = p.argmax(1)
    pr = pairs(yt, np.random.default_rng(7))
    s_same, s_hard, s_easy = [(e[q[:, 0]] * e[q[:, 1]]).sum(1) for q in pr]
    t = v5.cfg["threshold"]
    out = {"images": int(len(yt)), "symbols": int((yt != len(ICONS)).sum()), "not_icons": int((yt == len(ICONS)).sum()),
           "naming_accuracy_all": float((pred == yt).mean()),
           "naming_accuracy_symbols": float((pred == yt)[yt != len(ICONS)].mean()),
           "not_icon_rejected_by_kind": {k: float((pred[kt == k] == len(ICONS)).mean()) for k in np.unique(kt) if k != "symbol"},
           "model_lookalike": pair_metrics(s_same, s_hard, t, boot=300),
           "model_all_different": pair_metrics(s_same, np.concatenate([s_hard, s_easy]), t)}
    sub = rng.choice(len(pr[0]), 4000, replace=False)
    pc_s, ss_s = picture_sims(xt, xt, pr[0][sub]); pc_h, ss_h = picture_sims(xt, xt, pr[1][sub])
    out["ssim_lookalike"] = pair_metrics(ss_s, ss_h)
    out["pixel_lookalike"] = pair_metrics(pc_s, pc_h)
    curves = {"model": (s_same, s_hard), "SSIM": (ss_s, ss_h), "Pixel correlation": (pc_s, pc_h)}
    return out, curves


def real_sets():
    refs = set()
    with open(ROOT / "data" / "references.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["source"].startswith("itl"):
                refs.add(r["origin"])
    ref_wos = sorted({PAT.match(o).group(1) for o in refs})
    sets = {}
    for kind in ("wo", "art_font", "art_drawn"):
        items = real_gt.items(kind)
        sets[kind] = [(p, n, PAT.match(p.stem).group(1), p.name in refs) for p, n in items]
    return sets, refs, ref_wos


def naming(model: Onnx, sets, label: str):
    out = {}
    for kind, items in sets.items():
        x = np.stack([normalise(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) for p, *_ in items])
        pr, e = model.run(x)
        names = [model.classes[k] for k in pr.argmax(1)]
        conf = pr.max(1)
        truth = [n for _, n, _, _ in items]
        ok = np.array([a == b for a, b in zip(names, truth)])
        is_ref = np.array([r for *_, r in items])
        wos = np.array([w for _, _, w, _ in items])
        res = {"n": len(items), "accuracy": float(ok.mean()),
               "confident_wrong": int(((~ok) & (conf >= 0.8)).sum()), "check_by_eye": float(((ok) & (conf < 0.8)).mean()),
               "errors": [(p.name, t, n, round(float(c), 2)) for (p, t, *_), n, c, k in zip(items, names, conf, ok) if not k][:20]}
        if label == "v5":
            res["accuracy_without_reference_icons"] = float(ok[~is_ref].mean())
            res["n_without_reference_icons"] = int((~is_ref).sum())
            icon = np.array([t != OTHER for t in truth])
            near = (e @ model.refs[:len(ICONS)].T).max(1)
            res["real_icons_flagged_unknown"] = float((near[icon] < model.cfg["unknown_threshold"]).mean()) if icon.any() else 0.0
        out[kind] = res
        out.setdefault("_emb", {})[kind] = (x, e, truth, is_ref, wos)
    allok = sum(out[k]["accuracy"] * out[k]["n"] for k in sets) / sum(out[k]["n"] for k in sets)
    out["all"] = {"n": sum(out[k]["n"] for k in sets), "accuracy": allok}
    return out


def real_pairs(model: Onnx, emb, label: str, picture: bool):
    xw, ew, tw, rw, ww = emb["wo"]
    xa_l, ea_l, ta_l, ra_l = [], [], [], []
    for kind in ("art_font", "art_drawn"):
        x, e, t, r, _ = emb[kind]
        keep = np.array([n != OTHER for n in t])
        xa_l.append(x[keep]); ea_l.append(e[keep]); ta_l += [n for n, k in zip(t, keep) if k]; ra_l.append(r[keep])
    xa, ea, ra = np.concatenate(xa_l), np.concatenate(ea_l), np.concatenate(ra_l)
    sim = ew @ ea.T
    cat = lambda n: BY_NAME[n].category
    same = np.array([[a == b for b in ta_l] for a in tw])
    look = np.array([[a != b and cat(a) == cat(b) for b in ta_l] for a in tw])
    other = ~same & ~look
    t = model.cfg["threshold"]
    out = {"wo_icons": len(tw), "artwork_icons": len(ta_l), "same_pairs": int(same.sum()),
           "lookalike_pairs": int(look.sum()), "other_pairs": int(other.sum()),
           "model_lookalike": pair_metrics(sim[same], sim[look], t),
           "model_all": pair_metrics(sim[same], sim[look | other], t)}
    if label == "v5":
        noref = ~rw[:, None] & ~ra[None, :]
        out["model_lookalike_without_reference_icons"] = pair_metrics(sim[same & noref], sim[look & noref], t)
    curves = {"model": (sim[same], sim[look])}
    if picture:
        idx = np.argwhere(same | look)
        pc = np.empty(len(idx)); ss = np.empty(len(idx))
        for k, (i, j) in enumerate(idx):
            pc[k] = pixel_correlation_norm(xw[i], xa[j]); ss[k] = ssim_norm(xw[i], xa[j])
        is_same = same[idx[:, 0], idx[:, 1]]
        out["ssim_lookalike"] = pair_metrics(ss[is_same], ss[~is_same])
        out["pixel_lookalike"] = pair_metrics(pc[is_same], pc[~is_same])
        curves["SSIM"] = (ss[is_same], ss[~is_same]); curves["Pixel correlation"] = (pc[is_same], pc[~is_same])
    return out, curves


def unseen(v5: Onnx, v4: Onnx):
    x = unseen_marks().astype(np.float32) / 255
    out = {"n": len(x)}
    for label, m in (("v5", v5), ("v4", v4)):
        p, e = m.run(x)
        other = np.array([m.classes[k] == OTHER for k in p.argmax(1)])
        out[f"{label}_named_not_an_icon"] = float(other.mean())
        if label == "v5":
            near = (e @ m.refs[:len(ICONS)].T).max(1)
            unk = near < m.cfg["unknown_threshold"]
            out["v5_flagged_unknown"] = float(unk.mean())
            out["v5_rejected_either_way"] = float((other | unk).mean())
    return out


def roc_plot(curves, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for name, (pos, neg) in curves.items():
        ts = np.unique(np.concatenate([pos, neg]))
        ts = ts[np.linspace(0, len(ts) - 1, min(len(ts), 600)).astype(int)]
        far = [(neg >= t).mean() for t in ts]; tar = [(pos >= t).mean() for t in ts]
        ax.plot(far, tar, label=f"{name} (AUC {auc(pos, neg):.3f})")
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set_xlabel("FAR (different pairs accepted)"); ax.set_ylabel("TAR (same pairs accepted)")
    ax.set_title(title, fontsize=10); ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def hist_plot(pos, neg, t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(pos, bins=80, alpha=0.6, density=True, label="same symbol")
    ax.hist(neg, bins=80, alpha=0.6, density=True, label="look-alike symbol")
    ax.axvline(t, color="k", ls="--", lw=1, label=f"threshold {t:.3f}")
    ax.set_xlabel("cosine similarity of fingerprints"); ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    v5, v4 = Onnx(V5_DIR), Onnx(V4_DIR)
    res = {"model_config": v5.cfg}
    print("synthetic ...", flush=True)
    res["synthetic_test"], syn_curves = synthetic(v5)
    sets, refs, ref_wos = real_sets()
    res["reference_icons_from_itl"] = len(refs)
    res["reference_work_orders"] = ref_wos
    print("real naming ...", flush=True)
    nm5, nm4 = naming(v5, sets, "v5"), naming(v4, sets, "v4")
    emb5, emb4 = nm5.pop("_emb"), nm4.pop("_emb")
    res["real_naming"] = {"v5": nm5, "v4": nm4}
    # on the work orders not used for any reference
    held = {k: [it for it in v if it[2] not in ref_wos] for k, v in sets.items()}
    hn = naming(v5, held, "v5"); hn.pop("_emb")
    res["real_naming"]["v5_other_work_orders_only"] = {k: {"n": v["n"], "accuracy": v["accuracy"]} for k, v in hn.items()}
    print("real pairs ...", flush=True)
    rp5, real_curves = real_pairs(v5, emb5, "v5", picture=True)
    rp4, _ = real_pairs(v4, emb4, "v4", picture=False)
    res["real_pairs"] = {"v5": rp5, "v4": rp4}
    print("unseen marks ...", flush=True)
    res["unseen_marks"] = unseen(v5, v4)
    (OUT / "metrics.json").write_text(json.dumps(r4(res), indent=1))
    roc_plot(syn_curves, "Synthetic test, look-alike pairs (v5)", OUT / "roc_synthetic.png")
    roc_plot(real_curves, "Real ITL pairs, same vs look-alike (v5)", OUT / "roc_real.png")
    hist_plot(*syn_curves["model"], v5.cfg["threshold"], OUT / "similarity_hist_synthetic.png")
    print(json.dumps(r4({k: res[k] for k in ("synthetic_test",)})["synthetic_test"]["model_lookalike"], indent=1))
    print("done ->", OUT / "metrics.json")


if __name__ == "__main__":
    main()
