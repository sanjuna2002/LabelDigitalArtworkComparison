# Care icon verification: method

Checks that every care symbol in the **work order** appears on the **label artwork**, the same symbol in
the same place. App code: `engine/care/`. Training and evaluation: this folder (separate environment
with PyTorch; the app only needs `onnxruntime`).

## Pipeline

| Step | Work order | Label artwork |
|---|---|---|
| Find | each *Care Instruction Set* is a grid of small pictures: rows = symbol system (US ASTM / EU ISO / China GB), columns = wash, bleach, dry, iron, professional care. Sets can run over a page break. | **care-font text** (fonts `VSASTM`, `VSISO`, `VSCHINESE`): every letter is one icon, the font gives the system. **Drawn (outlined)**: page rendered at 600 dpi, ink split into shapes, shapes of icon size kept. |
| Name | model | model, for every icon (one method for every result). Care-font letters are used only to find the icons and their system; `FONT_MAP` (letter → icon) is kept but switched off (`USE_FONT_MAP = False`). For drawings the model also throws out letters and logos (`_other`) before shapes are grouped into rows. |
| Group | rows of the grid | rows stacked (double-side labels) or side by side (heat-seal labels), one block per label/size |
| Compare | position by position per system row, **icon to icon**: cosine similarity of the two icons' fingerprints ≥ threshold (verify.json, 0.653) = same icon. An edit-distance alignment (same icons cost 0) keeps the row lined up when an icon is missing or extra → **MATCHED / WRONG / MISSING / ADDITIONAL**; similarity within 0.05 of the threshold → "check visually". Names are display labels only. |

## Vocabulary (`engine/care/names.py`)

73 names: 31 wash, 3 bleach, 21 drying (tumble + natural), 6 iron, 11 professional care, plus
`_other` (not an icon). A new name exists only when the printed content differs (numbers, dots, bars,
letters, lines, cross-out); drawing style does not make a new symbol.

* **38 GINETEX symbols** (`ginetex=True`): the code is the GINETEX meaning written as in Kralicek et al.
  (ICDAR 2019), Table IV (`washing_mild_40`, `drying_tumble_lower_60`, `professional_dry_normal_P`), and
  the text is the GINETEX wording. The paper's symbol list cites the same GINETEX chart (its ref. [12]).
* **34 other symbols** (US / ASTM D5489 styles, ISO 50 and 70 °C, "any" variants): codes in the same
  style (`washing_normal_30C_1dot`, `drying_line_US`, `ironing_noSteam`), descriptive wording, not
  checked against an official chart.
* Codes used before 2026-11-24 (`wash_40_mild`, `tumble_dot1`, ...) are mapped by `names.LEGACY`;
  saved results were converted by migration `verification/0008`.

## Checked against GINETEX (2026-11-24)

The drawings of the 38 GINETEX symbols were compared side by side with the table on the last page of
GINETEX, *Textile Care Symbols* (https://www.ginetex.net/userfiles/files/Textile_care_symbols_en.pdf).
33 matched. Five were drawn wrong in model v1/v2 and corrected (v3, and v4 = the model in the app): hand wash (a hand reaching
into the tub from above) and the four "in the shade" symbols (one diagonal line, not two). Also
changed for v3: "do not bleach" drawn as an outline triangle only, the GINETEX iron shape (straight
sloped front, separate handle bar) added as a style, and 110 °C ironing worded "without steam".
GINETEX symbols are registered trademarks; the chart was used as a reference only.

v4 (in the app) also keeps both "do not bleach" styles - outline (ISO) and blacked-in (ASTM D5489-96c,
FTC 1997) - and adds a bold-print style for heat-seal labels. See RESULTS.md.

## Data

* **Training (step C, synthetic):** `render.py` draws every icon from parts (tub, triangle, square,
  iron, circle + numbers, dots, bars, crosses) with a random style each time (line weight, tub taper and
  waves, iron sole, cross overshoot, number font). `train.py` then varies each drawing (small rotation,
  stretch and shear, thicker/thinner ink, down-sampling to real icon sizes, blur, grey ink and paper,
  noise, JPEG) - 700 per icon, 3,000 for `_other`. 10 % is held back to pick the best epoch.
* **Test (step B, real):** every icon cut from the sample work orders and artworks
  (`dump_real.py`), never used for training. True names: `real_gt.py` (work order and care-font icons
  by care set code / system / position, checked on contact sheets) and `data/real/drawn_labels.csv`
  (drawn label icons, checked by eye).

## Model

MobileNetV3-small pre-trained on ImageNet, fine-tuned (AdamW, one-cycle LR, label smoothing 0.05).
Input: one 64×64 icon prepared by `engine/care/preprocess.py` (contrast-stretched, cropped to the
ink, centred), resized to 96×96 inside the model. Outputs: a score per name and a 128-number
fingerprint (embedding). Reference fingerprints (`references.npy`, mean of 40 drawings per name) allow
nearest-fingerprint naming, so a new symbol can be added from a few images without retraining the head.
Exported to ONNX (`engine/care/model/care_icons.onnx`).

Why this model: closed set of about 70 symbols on clean digital files - a small network is enough,
runs in milliseconds on a laptop CPU, gives the same answer every time, and pre-training plus
synthetic variation makes up for having only 14 sample pairs.

## Run

```powershell
.venv-train\Scripts\python -m care_icons.dump_real      # step B: cut real icons
.venv-train\Scripts\python -m care_icons.render         # contact sheet of all drawn icons
.venv-train\Scripts\python -m care_icons.train --regen  # steps 3-4: data + training + ONNX export
.venv-train\Scripts\python -m care_icons.evaluate       # step 5/8: accuracy on real icons, baselines
.venv-train\Scripts\python -m care_icons.inject         # step 7: mistake-injection test
```

## Results

See `RESULTS.md` (written after the last evaluation run).
