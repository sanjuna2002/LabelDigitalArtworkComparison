"""Icon-to-icon comparison: do a work order icon and an artwork icon carry the
same care information?

Each icon's fingerprint (128-number embedding from the model, L2-normalised)
is compared by cosine similarity:

    similarity >= threshold          -> same icon      (MATCHED)
    similarity <  threshold          -> different icon (WRONG)
    |similarity - threshold| < band  -> also "check by eye"

The threshold and band come from engine/care/model/verify.json, written by
care_icons/train_siamese.py and chosen on synthetic validation pairs only.
Names are not used for the decision.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .modelpath import model_dir

MODEL_DIR = model_dir()   # care_v5/model by default; CARE_MODEL=v4 for engine/care/model
DEFAULT = {"threshold": 0.8, "band": 0.05}


@lru_cache(maxsize=1)
def settings() -> dict:
    f = MODEL_DIR / "verify.json"
    try:
        cfg = json.loads(f.read_text())
    except (OSError, ValueError):
        cfg = {}
    return {"threshold": float(cfg.get("threshold", DEFAULT["threshold"])),
            "band": float(cfg.get("band", DEFAULT["band"]))}


def similarity(a, b) -> float:
    """Cosine similarity of two icons' fingerprints (Icon objects with .embedding)."""
    ea, eb = getattr(a, "embedding", None), getattr(b, "embedding", None)
    if ea is None or eb is None:
        return 0.0
    return float(np.dot(ea, eb))


def same(a, b) -> bool:
    return similarity(a, b) >= settings()["threshold"]


def unsure(sim: float) -> bool:
    s = settings()
    return abs(sim - s["threshold"]) < s["band"]
