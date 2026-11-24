# Care icon verification: results

Measured 2026-11-23/24 on the 14 sample pairs in `Single Side/` and `Double Side/`
(11 work orders carry a care set). Raw numbers: `care_icons/data/results_v*.json`,
`inject_results_v*.json`, `train_*output.txt`. Every icon (work order pictures, care-font
characters, drawings) is named by the model; care-font letters are used only to find icons and
their symbol system.

## Current method: icon-to-icon comparison (2026-11-24)

On the supervisor's advice the app no longer compares icon **names**. Each work order icon is
compared **directly with the artwork icon in the same position**: the model turns both into a
fingerprint (128 numbers) and their cosine similarity decides MATCHED (same icon) or WRONG. Names
are kept only as labels on the result page.

Model: the naming model v4 fine-tuned 6 epochs with a **batch-hard triplet loss** (metric learning,
Siamese set-up): batches of 32 symbols x 8 differently drawn copies; the least similar copy of a
symbol must be more similar than the most similar other symbol by a margin of 0.35. The classifier
head is kept (weight 0.3) only to throw out letters and logos when drawn icons are searched.
Files: `care_icons/train_siamese.py`, `engine/care/verify.py`, threshold in `engine/care/model/verify.json`.

**Threshold** (chosen on synthetic validation pairs only, never on the real samples): similarity
**0.653**, the value at which 0.5 % of hard different pairs (same category, e.g. wash 30 vs wash 40)
would be called "same". Similarities within 0.05 of it get "check by eye".

### Pair verification metrics (`verify_eval.py`, `data/verify_results.json`)

"Positive" = a different pair (a wrong icon the check must catch). TAR = same pairs accepted;
FAR = different pairs wrongly accepted (the dangerous error). The model is scored at the app's
threshold (0.653); the picture baselines at their own best threshold (best MCC). 95 % confidence
intervals by bootstrap (1,000 resamples).

**Synthetic look-alike pairs** (held-out drawings, all 72 symbols; 20,000 same vs 20,000 different
symbols of the same category) - the realistic, hardest test:

| Method | ROC AUC | PR AUC | EER | TAR @ FAR 1 % | TAR @ FAR 0.1 % | TAR at thr. | FAR at thr. | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|
| **Model (fingerprints)** | **0.998** [0.9975, 0.9984] | **0.998** | **0.84 %** [0.74, 0.92] | **99.5 %** | **49.9 %** [30.8, 74.8] | **97.1 %** | **0.50 %** | **0.983** [0.982, 0.985] | **0.966** [0.964, 0.969] |
| SSIM | 0.663 | 0.653 | 39.0 % | 5.3 % | 0.6 % | 55.2 % | 32.3 % | 0.637 | 0.231 |
| Pixel correlation | 0.695 | 0.678 | 35.9 % | 8.7 % | 2.2 % | 69.3 % | 41.5 % | 0.618 | 0.279 |

Including easy different pairs (other categories) the model reaches ROC AUC 0.998, EER 0.62 %,
TAR @ FAR 0.1 % 77.5 %, F1 0.991, MCC 0.974; SSIM / pixels 0.726 / 0.766 AUC.

**Real ITL pairs** (155 work order icons x 563 artwork icons; 15,079 same, 2,374 look-alike, 69,812
other; 10 symbols):

| Method | Pairs | ROC AUC | PR AUC | EER | TAR @ FAR 0.1 % | F1 | MCC |
|---|---|---|---|---|---|---|---|
| **Model**, look-alike | all | **1.000** | **1.000** | **0 %** | **100 %** | **1.000** | **1.000** |
| SSIM, look-alike | 9,300 sampled | 0.848 | 0.482 | 23.0 % | 36.9 % | 0.505 | 0.456 |
| Pixel correlation, look-alike | 9,300 sampled | 0.846 | 0.363 | 20.9 % | 52.8 % | 0.478 | 0.394 |
| **Model**, all | all | **1.000** | **1.000** | **0 %** | **100 %** | **1.000** | **1.000** |
| SSIM, all | 9,300 sampled | 0.964 | 0.991 | 11.2 % | 60.7 % | 0.974 | 0.841 |
| Pixel correlation, all | 9,300 sampled | 0.961 | 0.990 | 12.7 % | 59.3 % | 0.978 | 0.867 |

Closest real cases: lowest same-icon similarity 0.751, highest different-icon similarity 0.411
(threshold 0.653). Bootstrap over work order icons gives [1.000, 1.000] for AUC, F1 and MCC: the
real set is too small and repetitive (10 symbols) to show any error - an upper bound.

**How to read it:** on the realistic synthetic test the model separates look-alike symbols almost
perfectly (AUC 0.998, EER 0.84 %, MCC 0.966) and far better than classic picture measures (SSIM
0.663, pixel correlation 0.695). Its weak point is the very strict operating point: holding false
accepts to 0.1 % accepts only about half of the same pairs (49.9 %, wide CI 31-75 %), because some
synthetic images are deliberately degraded far beyond real print. At the app's threshold (FAR 0.5 %
on look-alikes) 97.1 % of same pairs are accepted.

Figures: `care_icons/figures/verify_roc_synthetic.png` (ROC curves, model vs SSIM vs pixels) and
`care_icons/figures/verify_similarity_histograms.png` (similarity of same vs different pairs).

### In the app (11 sample artworks, mistake test)

| Measure | Icon-to-icon comparison | Name comparison (v4, before) |
|---|---|---|
| Sample artworks passing | 11 / 11 | 11 / 11 |
| Mistakes caught (88) | **88 (100 %)**, all at the right position | 88 (100 %) |
| False alarms on correct labels (28 blocks) | **0 %** | 0 % |
| "Check by eye" notes | **0 %** | 1.2 % |
| Time per artwork | 1.5 s | 1.4 s |

The sections below describe the naming model the comparison model was built from.

## Naming model: version 4

| Version | What changed | Why | Adopted |
|---|---|---|---|
| v1 | 14 epochs from ImageNet MobileNetV3-small, synthetic data only | first model | replaced |
| v2 | 6 epochs fine-tuned from v1: round letters (O, Q, C, G, 0 in serif fonts) added to "not an icon"; wider ovals for the US "do not dry clean" | v1 named the letter O in brand names as an empty dry-clean circle, and missed 5 heavy US ovals | replaced |
| v3 | 6 epochs fine-tuned from v2: drawings corrected to the GINETEX chart (hand wash, one shade line, GINETEX iron, outline-only do-not-bleach) | GINETEX check (see README) | **no**: read the bold heat-seal "40C + 2 dots" as "50C + 3 dots" (false alarms) |
| **v4** | 6 epochs fine-tuned from v2: the GINETEX-corrected drawings of v3, plus both do-not-bleach styles (outline = ISO, blacked-in = ASTM D5489-96c per FTC 1997) and a bold-print style (thick strokes, large dots almost touching) | fix the 5 wrong ISO drawings without v3's failure | **yes** |

Honesty notes for the paper:
* v2 was improved after seeing v1's errors on the real drawn-label set, and v4's bold-print style
  was added after seeing v3's errors on the real heat-seal artwork. Their scores on the real sets are
  therefore optimistic; **v1's 98.1 % is the clean first result** on the drawn-label set.
* No new real test data was available for v4; a fresh set of ITL artworks would give an unbiased score.

## 1. Naming real icons (model never trained on them)

| Test set | n | v1 | v2 | v3 | **v4** | Template matching (baseline) |
|---|---|---|---|---|---|---|
| Work order icon pictures | 155 | 100 % | 100 % | 100 % | **100 %** | 33–40 % |
| Label icons typed in the care fonts (as pictures) | 155 | 100 % | 100 % | 100 % | **100 %** | 46–60 % |
| Drawn label shapes, incl. 2,673 letters/logos ("not an icon") | 3,081 | 98.1 % | 100 % | 99.8 % | **100 %** | 6–9 % |
| **All real shapes** | **3,391** | **98.3 %** | **100 %** | **99.8 %** | **100 %** | 9–13 % |
| Confident wrong answers (≥ 80 %) | | 50 | 0 | 0 | **0** | |
| "Check by eye" (correct but < 80 % sure), work order / font / drawn | | 6.5 / 8.4 / 2.2 % | 6.5 / 12.9 / 2.0 % | 0 / 0 / 0.3 % | **5.8 / 0 / 0.2 %** | |

* Fingerprint matching (nearest reference embedding, no class head) scored the same as the model (v4: 100 %).
* The real icons cover **10 distinct care symbols**; the other 62 names were tested on synthetic
  drawings only (held-out synthetic accuracy v4: 97.6 %, many heavily degraded on purpose).
* Ground truth: work order and font icons from the care set code, symbol row and column; drawn label
  shapes sorted by the model and every sheet checked by eye (57 corrections, `label_drawn.py`).

## 2. Finding mistakes on the label (mistake-injection test)

The sample artwork PDFs were edited and the full care check was run (88 mistakes, 8 per pair, plus
the clean artworks). Care-font rows are re-drawn as pictures when edited (removing one font letter
makes the PDF re-flow the line), so those cases test the model path too.

| Measure | **v4 (app)** | v2, model names all | v2, font letters name typed icons | v3 |
|---|---|---|---|---|
| Mistakes caught | **88 / 88 (100 %)** | 87 / 88 (98.9 %) | 86 / 88 (97.7 %) | 87 / 88 (98.9 %) |
| At the right position with the right status | **100 %** | 98.9 % | 97.7 % | 98.9 % |
| False alarms on correct labels (28 blocks, 410 positions) | **0 %** | 0 % | 0 % | 21 % |
| Precision | **100 %** | 100 % | 100 % | 93.5 % |
| F1 | **1.000** | 0.994 | 0.989 | 0.961 |
| "Check by eye" notes on correct labels | **1.2 %** | 14.9 % | 10 % | 2 % |

| Mistake type (v4) | n | Caught |
|---|---|---|
| Icon swapped for a look-alike (30 → 40, 1 dot → 2 dots, bar added, ...) | 30 | 100 % |
| Icon deleted | 28 | 100 % |
| Extra icon added | 8 | 100 % |
| Two icons swapped | 22 | 100 % |

The runs draw their random mistakes slightly differently (seeded, but the label blocks found can
differ), so differences of one mistake between versions are not significant.

## 3. On the 11 sample artworks (v4)

All 11 pass (no WRONG / MISSING / ADDITIONAL); 5 of 410 icon positions get a "check by eye" note.
Care check per artwork (work order + label, 600 dpi, CPU): **1.4 s on average** (0.4–2.6 s).

## Comparison with published work

Kralicek et al. (ICDAR 2019) report symbol recall of 0.42 on photographs of real sewn labels. Their
task (phone photos, faded fabric) is harder than ours (digital artwork files), so the numbers are not
directly comparable; the point is that clean digital artwork allows a much simpler and more accurate
method.

## Symbol sources and checks

| System | Checked against | Result |
|---|---|---|
| ISO 3758 / GINETEX (38) | GINETEX textile care symbol table (official chart, pictures) | names and wording taken from it; 33 drawings matched, 5 corrected (in v4) |
| ASTM D5489 (US) | FTC Care Labeling Rule notice, 1997 (official, text descriptions) | 9 conventions confirmed (dots, °C in tub, tumble any heat / no heat, blacked-in do-not-bleach, bars, do-not-steam, dry-clean circle); about 7 US-only symbols not verifiable |
| GB/T 8685-2008 (China) | SGS SafeGuards 075/09 (testing-lab summary) and China's official standards listing | aligned with ISO 3758; Chinese iron shape (closed handle, heavy) matches the samples |

## Limitations

* Only 10 of 72 symbols appear in real data; the rest are tested on drawings only.
* Small sample: 14 pairs, 5 care codes; the mistakes are planted, not real designer errors.
* v2 and v4 were tuned after seeing errors on the real sets (see honesty notes); no fresh test set.
* Unknown symbols (outside the 72) are not detected; the model names the closest known one.
* US (ASTM D5489) drawings were not checked against an official picture chart (the standard is paid);
  Chinese symbols were checked only through a testing-lab summary.
* Work-order rows are assigned to systems by position (3 rows = US, ISO, China; 1 row = ISO).
* Sizes on outlined artworks come from OCR; without OCR a care block is shown for every size.

## Sources

* GINETEX, *Textile Care Symbols* (2017 file; cited by Kralicek et al. as 2018).
  https://www.ginetex.net/userfiles/files/Textile_care_symbols_en.pdf — symbol table used to check the
  38 ISO drawings and for the official wording. GINETEX symbols are registered trademarks.
* J. Kralicek, J. Matas, M. Busta, "Care Label Recognition", ICDAR 2019, pp. 959–966,
  doi:10.1109/ICDAR.2019.00158 — Table IV naming of the 38 GINETEX/ISO 3758 symbols.
* Federal Trade Commission, "Textile Wearing Apparel and Piece Goods; Care Labeling; Interim Rule",
  Federal Register 62(25), 5723–5731, 6 Feb 1997 — ASTM D5489-96c symbol conventions.
* SGS, "China Revises the Textile Care Labelling System to Use Updated Symbols – GB/T 8685-2008",
  SafeGuards No. 075/09, May 2009.
* Wikipedia, "Laundry symbol" (accessed 2026-11-24) — public summary, US dot temperatures.
* ASTM D5489-25 and GB/T 8685-2008 themselves were not consulted (paid / not publicly available).
* A. Howard et al., "Searching for MobileNetV3", ICCV 2019 — the network; ImageNet weights from torchvision.
* The renderer and the symbol definitions were written with the help of an AI coding assistant.
