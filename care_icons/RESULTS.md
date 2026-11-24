# Care icon verification: results

Measured 2026-11-23/24 on the 14 sample pairs in `Single Side/` and `Double Side/`
(11 work orders carry a care set). Raw numbers: `care_icons/data/results_v*.json`,
`inject_results_v*.json`, `train_*output.txt`.

## Model in the app: version 2

| Version | What changed | Why |
|---|---|---|
| v1 | 14 epochs from ImageNet MobileNetV3-small, synthetic data only | first model |
| v2 | 6 epochs fine-tuned from v1: round letters (O, Q, C, G, 0 in serif fonts) added to "not an icon"; wider ovals for the US "do not dry clean" | v1 named the letter O in brand names as an empty dry-clean circle, and missed 5 heavy US ovals |
| v3 | 6 epochs fine-tuned from v2: drawings corrected to the GINETEX chart (hand wash, one shade line, outline do-not-bleach, GINETEX iron) | GINETEX check (see README) |

**v2 is the model in the app.** v3 was tested and not adopted: on the real heat-seal artwork
SW02132230W it read the very bold "40C + 2 dots" icon as "50C + 3 dots" (6 icons), which makes a
correct label fail (21 % false alarms in the mistake test, against 0 % for v2). v3 is kept in
`care_icons/data/model_v3/`.

Note: v2 was improved after seeing v1's errors on the real drawn-label set, so v2's score on that
set is optimistic; **v1's 98.1 % is the clean first result** on it.

## 1. Naming real icons (model never trained on them)

| Test set | n | v1 | v2 | v3 | Template matching (baseline) |
|---|---|---|---|---|---|
| Work order icon pictures | 155 | 100 % | 100 % | 100 % | 33–40 % |
| Label icons typed in the care fonts (as pictures) | 155 | 100 % | 100 % | 100 % | 46–60 % |
| Drawn label shapes, incl. 2,673 letters/logos ("not an icon") | 3,081 | 98.1 % | 100 % | 99.8 % | 6–9 % |
| **All real shapes** | **3,391** | **98.3 %** | **100 %** | **99.8 %** | 9–13 % |
| Confident wrong answers (≥ 80 %) | | 50 | 0 | 0 | |
| "Check by eye" rate (correct but < 80 % sure) | | 2.7 % | 2.7 % | 0.3 % | |

* Fingerprint matching (nearest reference embedding, no class head) scored the same as the model (v2: 100 %).
* The real icons cover **10 distinct care symbols**; the other 62 names were tested on synthetic
  drawings only (held-out synthetic accuracy v2: 97.7 %, many heavily degraded on purpose).
* Ground truth: work order and font icons from the care set code, symbol row and column; drawn label
  shapes sorted by the model and every sheet checked by eye (57 corrections, `label_drawn.py`).

## 2. Finding mistakes on the label (mistake-injection test, v2)

**Every icon is named by the model** (work order pictures, care-font characters and drawings alike;
user decision 2026-11-24, for one consistent method). The care-font letters are still used to find
the icons and their symbol system, not to name them.

The sample artwork PDFs were edited and the full care check was run (88 mistakes, 8 per pair, plus
the clean artworks):

| Measure | Model names every icon (final) | Font letters name typed icons (earlier) |
|---|---|---|
| Mistakes caught | **87 / 88 (98.9 %)** | 86 / 88 (97.7 %) |
| Caught at the right position with the right status | 98.9 % (all caught ones) | 97.7 % |
| False alarms on correct labels | **0 / 28 blocks (0 %)**, 410 icon positions | 0 % |
| Precision | 100 % | 100 % |
| F1 | **0.994** | 0.989 |
| "Check by eye" notes on correct labels | 14.9 % of positions | 10 % |

| Mistake type (final run) | n | Caught |
|---|---|---|
| Icon swapped for a look-alike (30 → 40, 1 dot → 2 dots, ...) | 30 | 96.7 % |
| Icon deleted | 30 | 100 % |
| Extra icon added | 6 | 100 % |
| Two icons swapped | 22 | 100 % |

The miss: "washing_normal_30" replaced by "washing_mild_30" (a thin bar under the tub), read as plain
30 °C. The two runs draw their random mistakes slightly differently, so small differences between
them are not significant. Naming typed icons with the model costs more "check by eye" notes (the
model is less sure of some care-font drawings than the font letter is) but no false alarms. Care-font rows are re-drawn as pictures when edited (removing one font letter makes the
PDF re-flow the line), so those cases test the model path.

## 3. Speed

Care check per artwork (work order + label, 600 dpi, CPU), model naming every icon:
**2.0 s on average** (0.6–3.8 s); all 11 sample artworks pass.

## Comparison with published work

Kralicek et al. (ICDAR 2019) report symbol recall of 0.42 on photographs of real sewn labels. Their
task (phone photos, faded fabric) is harder than ours (digital artwork files), so the numbers are not
directly comparable; the point is that clean digital artwork allows a much simpler and more accurate
method.

## Limitations

* Only 10 of 72 symbols appear in real data; the rest are tested on drawings only.
* Small sample: 14 pairs, 5 care codes; the mistakes are planted, not real designer errors.
* Unknown symbols (outside the 72) are not detected; the model names the closest known one.
* US (ASTM D5489) drawings were not checked against an official chart (the standard is paid).
* Sizes on outlined artworks come from OCR; without OCR a care block is shown for every size.
* The drawing code (`render.py`) now holds the GINETEX-corrected (v3) drawings; v2 in the app was
  trained on the earlier drawings.

## Sources

* GINETEX, *Textile Care Symbols* (2017 file; cited by Kralicek et al. as 2018).
  https://www.ginetex.net/userfiles/files/Textile_care_symbols_en.pdf — symbol table used to check the
  38 ISO drawings and for the official wording. GINETEX symbols are registered trademarks.
* J. Kralicek, J. Matas, M. Busta, "Care Label Recognition", ICDAR 2019, pp. 959–966,
  doi:10.1109/ICDAR.2019.00158 — Table IV naming of the 38 GINETEX/ISO 3758 symbols.
* Wikipedia, "Laundry symbol" (accessed 2026-11-24) — public summary used to confirm US dot
  temperatures, tumble, iron and professional-care meanings.
* US FTC, *Clothes Captioning: Complying with the Care Labeling Rule* — US labels use ASTM D5489-96c symbols.
* ASTM D5489-25, *Standard Guide for Care Symbols for Care Instructions on Textile Products* (not consulted; paid).
* A. Howard et al., "Searching for MobileNetV3", ICCV 2019 — the network; ImageNet weights from torchvision.
* The renderer and the symbol definitions were written with the help of an AI coding assistant.
