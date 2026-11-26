# Care icon model v5: results

Measured 2026-11-25. Raw numbers: `results/metrics.json` (evaluate.py), `results/inject_v5.json`,
`results/inject_v4.json` (inject test). Figures: `results/roc_synthetic.png`, `results/roc_real.png`,
`results/similarity_hist_synthetic.png`. Both models were run from their exported ONNX files, as in the app.
"v4" below is the model the app used before v5 (v4 naming model + Siamese fine-tuning). It has since been
removed from the project; its numbers are kept here for comparison only, and `evaluate.py` no longer runs it.

## Model and data

| | |
|---|---|
| Network | MobileNetV3-Small, ImageNet start (not built on v1–v4); 128-d fingerprint + 42-way name head |
| Training | 15 epochs, triplet loss (margin 0.35) + cross-entropy together; best epoch 11 (validation) |
| References | 90 named icons: 38 GINETEX + 52 ITL (from 4 work orders: SW02132230W, SW02182859W, SW02184898W, SW02191172W) |
| Synthetic data | 37,600 pictures: 41 symbols × 800 + 4,800 "not a care icon"; split 30,080 / 3,760 / 3,760 (train / validation / test) |
| Decision | cosine similarity ≥ **0.799** → MATCHED, else WRONG; ±0.05 → "check visually" |
| Threshold rule | the highest similarity that still accepts 99 % of same-symbol **validation** pairs |
| Unknown shape | nearest reference fingerprint < 0.927 → "unlike any known care symbol; check visually" |

## 1. Synthetic test split (3,760 pictures never used for training or for any choice)

Naming accuracy: **99.65 %** (symbols 99.60 %). "Not a care icon" rejected: letters 100 %, pictograms 100 %,
broken icons 100 %, scribbles 100 %.

Pair verification, 20,000 same vs 20,000 look-alike pairs (same category, different symbol):

| Method | ROC AUC | PR AUC | EER | TAR @ FAR 1 % | TAR @ FAR 0.1 % | TAR at thr. | FAR at thr. | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|
| **v5 model** | **0.9994** [0.9990, 0.9996] | **0.9988** | **0.31 %** [0.25, 0.37] | **99.8 %** | **99.5 %** | **98.97 %** | **0.03 %** | **0.995** [0.994, 0.995] | **0.990** [0.988, 0.991] |
| SSIM | 0.769 | 0.767 | 30.5 % | 11.1 % | 3.1 % | 72.5 % | 32.7 % | 0.691 | 0.399 |
| Pixel correlation | 0.816 | 0.809 | 27.1 % | 21.4 % | 7.4 % | 64.4 % | 18.4 % | 0.751 | 0.467 |

[ ] = 95 % bootstrap interval (300 resamples). SSIM / pixel correlation scored at their own best (MCC) threshold.
Including easy different pairs: ROC AUC 0.9994, FAR 0.01 %, F1 0.997, MCC 0.992.

## 2. Naming the real ITL icons (never training pictures)

| Test set | n | **v5** | v4 (current app model) |
|---|---|---|---|
| Work order icon pictures | 155 | **100 %** | 100 % |
| Care-font label icons | 155 | **100 %** | 100 % |
| Drawn label shapes, incl. 2,673 letters/logos | 3,081 | **99.64 %** | 99.38 % |
| **All real shapes** | **3,391** | **99.68 %** | 99.44 % |
| Confident wrong answers (≥ 80 %) | | **0** | 0 |
| Without the 52 ITL reference icons | 3,339 | 99.67 % | |
| Only the 7 work orders not used for references | 2,100 | 99.67 % | |
| Real care icons wrongly flagged "unknown" | | 0 % | |

v5's 11 errors: the same empty box (a plain square printed on the labels, truly "not an icon") named
*flat dry* at only 33–39 % confidence. v4's 19 errors: shapes named *any bleach* at 62 %.

## 3. Real ITL pairs: every work order icon × every artwork icon

155 WO icons × 563 artwork icons: 15,079 same pairs, 2,374 look-alike pairs, 69,812 other pairs.

| Method | ROC AUC | EER | TAR at thr. | FAR at thr. | F1 | MCC | Lowest same | Highest different |
|---|---|---|---|---|---|---|---|---|
| **v5 model** | **1.000** | **0 %** | **100 %** | **0 %** | **1.000** | **1.000** | 0.960 | 0.187 |
| v5, without reference icons | 1.000 | 0 % | 100 % | 0 % | 1.000 | 1.000 | 0.960 | −0.015 |
| v4 model | 1.000 | 0 % | 100 % | 0 % | 1.000 | 1.000 | 0.751 | 0.411 |
| SSIM (look-alikes) | 0.852 | 22.4 % | 99.7 % | 73.4 % | 0.415 | 0.469 | | |
| Pixel correlation (look-alikes) | 0.853 | 21.5 % | 81.5 % | 23.8 % | 0.519 | 0.449 | | |

v5 leaves a wider gap between same and different real pairs (0.960 vs 0.187) than v4 (0.751 vs 0.411).

## 4. Pictograms never seen in training (1,200: heart, t-shirt, lightning, hexagon, barcode, sun, drop, leaf)

| | v5 | v4 |
|---|---|---|
| Named "not a care icon" | **100 %** | 78.4 % |
| Flagged "unknown shape" | 100 % | (no such check) |

## 5. End to end in the app: mistake-injection test (same 88 planted mistakes for both models)

| Measure | **v5** | v4 |
|---|---|---|
| Mistakes caught | **83 / 88 (94.3 %)** | 88 / 88 (100 %) |
| Icon swapped for a look-alike | 25 / 30 | 30 / 30 |
| Icon deleted | 28 / 28 | 28 / 28 |
| Extra icon added | 8 / 8 | 8 / 8 |
| Two icons swapped | 22 / 22 | 22 / 22 |
| False alarms on the 11 clean sample artworks (28 blocks, 410 positions) | **0 %** | 0 % |
| "Check visually" notes on clean artworks | 0 % | 0 % |
| Precision / F1 | 1.000 / 0.971 | 1.000 / 1.000 |

**The 5 misses**: 4 × "tumble dry low" replaced by "tumble dry, any heat" (the US circle with no dot: not in
v5's vocabulary, as neither GINETEX nor the ITL samples have it) and 1 × "iron 110" replaced by "iron 150".
All 5 replacement icons were drawn by the **v4 training renderer** (now `care_v5/render.py`): the test plants
real ITL crops where one exists and otherwise v4-style drawings, so it favours v4, which was trained on exactly
those drawings.

## Threshold: what changed and why (state this in the paper)

The first threshold rule (the similarity at which 0.5 % of synthetic look-alike pairs pass, as for v4) gave
**0.189**. With it, the mistake test caught only 78 / 88: v4-style drawings of *other* symbols scored 0.2–0.9
against the real work order icons and passed. v5 separates its own synthetic look-alikes so well that this
rule put the line almost at the bottom of the scale. The rule was changed to "accept 99 % of same-symbol
validation pairs", which gives **0.799** (validation only; real same pairs all score ≥ 0.960). It lowered
look-alike false accepts on the synthetic test from 0.40 % to 0.03 % and raised the mistake test to 83 / 88.
The change was prompted by the mistake test, so that test is no longer fully independent for the threshold.
Old numbers are kept: `results/metrics_far_rule.json`, `results/inject_v5_far_rule.json`.

## Limitations

* **Leakage:** 52 ITL icons were references for drawing training pictures, and the real tests use ITL icons.
  Scores without the reference icons, and on the 7 work orders not used for references, are almost identical
  (99.67 %), but only 10 symbols occur in the ITL data.
* **Vocabulary:** 41 symbols, those with a GINETEX or ITL reference. Others (e.g. US "any heat", "no heat",
  ISO 50/70 °C) are unknown to v5; a missing dot in an unknown symbol can pass (the 4 tumble misses).
* **Style shift:** drawings in a style unlike any reference (the v4-renderer iron 150) can be judged too similar.
* Small real data: 14 sample pairs, 4 care codes, planted (not real) mistakes.
* GINETEX symbols are registered trademarks; the chart was used as a reference only.

## v5 vs v4 in one line

v5 names real icons slightly better (99.68 vs 99.44 %), separates real same and different icons with a wider
margin, rejects unseen pictograms far better (100 vs 78 %) and needs no hand-written drawing rules; v4 still
catches more planted swaps (100 vs 94 %), mainly because the test's replacement drawings come from v4's own
renderer and include symbols outside v5's vocabulary.
