"""Name care icons with the trained model (ONNX, run by onnxruntime).

    classify(icons)  fills icon.name / icon.confidence / icon.second

Every icon is named by the model from its picture, including icons typed
with a care font (artwork live text). FONT_MAP (care font letter -> icon)
is kept but switched off (USE_FONT_MAP), so every result comes from one method.

The model file is made by care_icons/train.py (separate environment with
PyTorch) and saved in engine/care/model/.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from .modelpath import model_dir
from .names import OTHER, canon
from .preprocess import normalise

MODEL_DIR = model_dir()   # care_v5/model by default; CARE_MODEL=v4 for engine/care/model
UNSURE_BELOW = 0.80     # confidence under this -> "check visually"

# Care font character -> icon name. Built from the sample artworks and checked
# by eye against the work order icons. Not used while USE_FONT_MAP is False:
# the model names every icon (one method for every result).
USE_FONT_MAP = False
FONT_MAP = {
    "VSASTM:C": "washing_normal_30C_1dot", "VSASTM:E": "bleaching_onlySome", "VSASTM:I": "drying_tumble_lower_60",
    "VSASTM:J": "ironing_plate_110", "VSASTM:N": "professional_dry_not",
    "VSISO:C": "washing_normal_30", "VSISO:E": "bleaching_onlySome", "VSISO:I": "drying_tumble_lower_60",
    "VSISO:J": "ironing_plate_110", "VSISO:N": "professional_dry_not",
    "VSCHINESE:C": "washing_normal_30", "VSCHINESE:E": "bleaching_onlySome", "VSCHINESE:I": "drying_tumble_lower_60",
    "VSCHINESE:J": "ironing_plate_110", "VSCHINESE:N": "professional_dry_not",
}

_lock = threading.Lock()
_model = None


class ModelMissing(RuntimeError):
    pass


def available() -> bool:
    return (MODEL_DIR / "care_icons.onnx").exists()


def _load():
    global _model
    with _lock:
        if _model is None:
            if not available():
                raise ModelMissing("Care icon model not found: run care_icons/train.py")
            import onnxruntime as ort
            sess = ort.InferenceSession(str(MODEL_DIR / "care_icons.onnx"), providers=["CPUExecutionProvider"])
            # model files saved before the GINETEX renaming list the old codes
            classes = [canon(c) for c in json.loads((MODEL_DIR / "classes.json").read_text())]
            refs = np.load(MODEL_DIR / "references.npy")
            _model = (sess, classes, refs)
    return _model


def predict(images: list[np.ndarray]):
    """Raw model output for images: (probabilities [n, classes], fingerprints [n, 128], class names)."""
    sess, classes, _ = _load()
    if not images:
        return np.zeros((0, len(classes))), np.zeros((0, 128)), classes
    x = np.stack([normalise(im) for im in images])[:, None].astype(np.float32)
    probs, embs = [], []
    for i in range(0, len(x), 256):
        logits, emb = sess.run(None, {"image": x[i:i + 256]})
        e = np.exp(logits - logits.max(1, keepdims=True))
        probs.append(e / e.sum(1, keepdims=True))
        embs.append(emb)
    return np.concatenate(probs), np.concatenate(embs), classes


def fingerprint_match(embs: np.ndarray):
    """Nearest reference fingerprint for each embedding: (names, similarity)."""
    _, classes, refs = _load()
    sim = embs @ refs.T
    j = sim.argmax(1)
    return [classes[k] for k in j], sim[np.arange(len(j)), j]


def classify(icons) -> None:
    """Name every icon in place with the model. Sets .name, .confidence, .second, .how.

    Every icon - work order picture, care-font character, drawing - is named
    from its picture by the model, so all results come from one method
    (user decision 2026-11-24). Care-font characters are still used to find
    the icons and their symbol system (extract.py); with USE_FONT_MAP = True
    their letters would name them instead (exact, but a second method).
    """
    todo = []
    for ic in icons:
        known = None  # icons are always run through the model (fingerprints are needed for comparison)
        if known:
            ic.name, ic.confidence, ic.second, ic.how = known, 1.0, "", "font"
        else:
            todo.append(ic)
    if not todo:
        return
    probs, embs, classes = predict([ic.image for ic in todo])
    order = np.argsort(-probs, axis=1)
    _, nearest = fingerprint_match(embs)
    limit = unknown_threshold()
    for ic, p, o, e, near in zip(todo, probs, order, embs, nearest):
        ic.embedding = e
        ic.name, ic.confidence = classes[o[0]], float(p[o[0]])
        ic.second = f"{classes[o[1]]} {p[o[1]]:.2f}"
        ic.how = "model"
        # fingerprint far from every known symbol: a shape the model has never learned
        ic.unknown = bool(limit is not None and ic.name != OTHER and float(near) < limit)


def unknown_threshold() -> float | None:
    """Open-set limit from verify.json (v5); None for models without one."""
    try:
        v = json.loads((MODEL_DIR / "verify.json").read_text()).get("unknown_threshold")
    except (OSError, ValueError):
        return None
    return float(v) if v is not None else None


def is_icon(ic) -> bool:
    """Named as a care icon (any confidence; low confidence -> "check visually")."""
    return bool(ic.name) and ic.name != OTHER
