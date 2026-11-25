"""Which care icon model the app uses.

    CARE_MODEL=v5   (default) care_v5/model/  - new model, trained on synthetic
                    drawings made from GINETEX + ITL reference icons
    CARE_MODEL=v4   engine/care/model/        - previous model (kept for comparison)

Each folder holds care_icons.onnx, classes.json, references.npy and verify.json.
"""
from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent
MODELS = {"v4": _HERE / "model", "v5": _HERE.parents[1] / "care_v5" / "model"}
DEFAULT = "v5"


def name() -> str:
    n = os.environ.get("CARE_MODEL", DEFAULT).strip().lower()
    return n if n in MODELS else DEFAULT


def model_dir() -> Path:
    return MODELS[name()]
