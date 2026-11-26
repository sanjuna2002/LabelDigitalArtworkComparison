# Care icon model v5: reference-based synthetic training

The care icon model the app uses. It is trained **only on synthetic
drawings made from named reference icons** (GINETEX + ITL) and tested on the **real ITL icons**.
The earlier models (v1–v4) have been removed; their numbers are kept in `RESULTS.md` for comparison.

## Pipeline

| Step | File | What happens |
|---|---|---|
| 1. Collect references | `references.py` | 38 icons cut from the GINETEX symbol table (booklet p. 15, turned upright) + 52 ITL icons (work order pictures, care-font characters, drawn label icons) |
| 2. Name them | `vocab.py`, `references.py` | GINETEX icons by their table position (GINETEX wording, Kralicek et al. 2019 naming); ITL icons by care set code + symbol row + column (`real_gt.py`), drawn ones checked by eye. Contact sheet: `data/references_sheet.png` |
| 3. Draw copies | `synth.py` | per symbol 800 new drawings from its references: **A** edit the picture (stroke weight, turn, stretch, shear, warp) or **B** trace the outline and redraw it with moved corners; then printed badly on purpose (small size, blur, threshold, grey ink, noise, JPEG) |
| 4. Wrong drawings | `synth.py` | 4,800 "not a care icon": letters/words/Chinese characters, other label pictograms (arrows, recycling, star, CE, ...), broken icons (half an icon, two icons touching), scribbles. 8 pictogram kinds are kept out of training for the unseen-marks test |
| 5. Train | `train.py` | MobileNetV3-Small, ImageNet weights, new heads (128-d fingerprint + 42 class names); triplet loss + cross-entropy together from the start; split 80/10/10 (train / validation / test) |
| 6. Thresholds | `train.py` | same-icon threshold = similarity at which 0.5 % of look-alike validation pairs pass; unknown threshold = 1st percentile of real-symbol validation pictures' nearest-reference similarity |
| 7. Use in the app | `engine/care/classifier.py`, `verify.py` (load `model/`) | WO icon vs artwork icon: cosine similarity decides MATCHED / WRONG; names shown; SSIM and pixel correlation shown for reference; shapes unlike any known symbol get "check visually" |
| 8. Evaluate | `evaluate.py`, `inject.py` | synthetic test split, real ITL naming, real WO × artwork pairs, unseen marks, mistake injection; SSIM / pixel correlation as comparisons. `inject.py` draws replacement icons with `render.py` (the old v4 renderer) where no real crop exists |

## Vocabulary (41 symbols + "not a care icon")

* 38 GINETEX / ISO 3758 symbols (China's GB/T 8685 uses the same symbols → same names)
* 3 US (ASTM D5489) symbols found in ITL but not in GINETEX: wash 30 °C · 1 dot, wash 40 °C · 2 dots, US line dry

Symbols with no reference (other US-only styles, ISO 50/70 °C) are not in v5's vocabulary.

## Run

```powershell
.venv-train\Scripts\python -m care_v5.references
.venv-train\Scripts\python -m care_v5.synth --regen
.venv-train\Scripts\python -m care_v5.train
.venv-train\Scripts\python -m care_v5.evaluate
.venv-train\Scripts\python -m care_v5.inject
```

`data/` (GINETEX booklet, ITL crops in `data/real/`, generated images) is git-ignored. The model in `model/` is committed.
Results: `RESULTS.md`, raw numbers in `results/`.
