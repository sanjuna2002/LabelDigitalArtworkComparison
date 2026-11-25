"""Run the care symbol check for one work order + artwork pair.

    run_care_check(wo_pdf, artwork_pdf, crops_dir) -> CareResult

1. work order: find the care sets, name every icon picture (model)
2. artwork: care-font icons (named from the font letter), drawn icons
   (icon-sized shapes -> model drops letters/logos -> grouped into rows)
3. compare position by position (compare.py)
4. save a small picture of every expected and found icon for the result page
"""

from __future__ import annotations

from pathlib import Path

import cv2

from . import classifier
from .classifier import UNSURE_BELOW, ModelMissing
from .compare import CareResult, compare
from .extract import artwork_icons, work_order_icons
from .names import OTHER


def _keep(crops):
    """Classifier filter used while finding drawn icons: drop shapes the model
    names `_other` (letters, logos). Every other shape is kept, however unsure:
    a low score shows as "check visually" instead of silently losing an icon
    (on the samples letters are rejected with >= 0.88 confidence)."""
    probs, _, classes = classifier.predict(crops)
    other = classes.index(OTHER)
    return [b != other for b in probs.argmax(1)]


def run_care_check(wo_pdf, artwork_pdf, crops_dir: Path | None = None) -> CareResult:
    if not classifier.available():
        raise ModelMissing(f"Care icon model file not found ({classifier.MODEL_DIR / 'care_icons.onnx'}).")
    wo_blocks = work_order_icons(wo_pdf)
    classifier.classify([i for b in wo_blocks for i in b.icons])
    found = artwork_icons(artwork_pdf, keep=_keep)
    classifier.classify([i for b in found for i in b.icons])
    res = compare(wo_blocks, found)
    for b in wo_blocks:
        for ic in b.icons:
            if ic.name == OTHER or ic.confidence < UNSURE_BELOW:
                res.warnings.append(f"Work order care icon {b.label}, {ic.system} row, position {ic.col + 1} "
                                    f"is unclear to the model ({ic.name}, {ic.confidence:.0%}); check it by eye.")
    if crops_dir is not None:
        _save_crops(res, Path(crops_dir))
    return res


def _save_crops(res: CareResult, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    saved: dict[int, str] = {}

    def save(ic, tag):
        if ic is None:
            return ""
        if id(ic) not in saved:
            p = out / f"{tag}_{len(saved) + 1:03d}.png"
            cv2.imwrite(str(p), ic.image)
            saved[id(ic)] = str(p)
        return saved[id(ic)]

    for r in res.rows:
        r.expected_crop = save(r.expected_icon, "wo")
        r.found_crop = save(r.found_icon, "label")
