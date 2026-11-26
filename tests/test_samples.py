"""Run the engine on the real sample PDFs in 'Single Side' and 'Double Side'.

Label text is read only by OCR. Expected outcomes were checked by hand:
* with an OCR that reads perfectly (tests.samples.perfect_ocr, which returns
  the PDF text layer as OCR text), text-layer artworks verify fully, except
  SW02184898W whose CA number is printed "CA # 67359" on all 6 sizes;
* without an OCR.space key every artwork is reported as unread, never as a pass.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from engine.ocr_client import OcrError, OcrLine, OcrResult, OcrWord
from engine.pdf_text import read_artwork
from engine.pipeline import OutputDirs, PairMismatchError, run_verification
from engine.wo_parser import parse_work_order, parse_work_orders

from .samples import available, pair, perfect_ocr


def run(wo_number, ocr=None, perfect=False, **kw):
    wo, art = pair(wo_number)
    tmp = Path(tempfile.mkdtemp())
    dirs = OutputDirs(tmp / "p", tmp / "c", tmp / "o")
    if perfect:
        with perfect_ocr() as client:
            return run_verification(wo, art, dirs, ocr=client, dpi=150, **kw)
    return run_verification(wo, art, dirs, ocr=ocr, dpi=150, **kw)


@unittest.skipUnless(available(), "sample folders not present")
class WorkOrderParserTests(unittest.TestCase):
    def test_double_side_care_label_fields(self):
        wo = parse_work_order(pair("SW02184704W")[0])
        self.assertEqual(wo.wo_number, "SW02184704W")
        self.assertEqual(wo.fields["RN#"], "54867")
        self.assertEqual(wo.fields["Factory ID"], "36013779")
        self.assertEqual(wo.fields["Date of MFR#"], "06 26")
        self.assertEqual(wo.fields["Care Code"], "MWC003")
        self.assertEqual(len(wo.sizes), 6)
        fibres = [r.expected for r in wo.requirements if r.field == "fibre"]
        self.assertIn("77% recycled polyamide/polyamide recyclé/poliamida reciclada/poliammide riciclata/锦纶", fibres)
        self.assertNotIn("100% (Total)", fibres)

    def test_country_of_origin_without_colon(self):
        wo = parse_work_order(pair("SW02191273W")[0])
        coo = [r.expected for r in wo.requirements if r.field == "coo"]
        self.assertEqual(coo, ["made in Sri Lanka/fabriqué au Sri Lanka/hecho en Sri Lanka/fabbricato in Sri Lanka/斯里兰卡制造"])
        self.assertEqual([s.size for s in wo.sizes][0], "L | G | 170/104A")

    def test_size_table_extra_column(self):
        wo = parse_work_order(pair("SW02185207W")[0])
        self.assertEqual(wo.sizes[0].extras, {"Pant Length": "short/taille courte/chico"})

    def test_care_phrase(self):
        wo = parse_work_order(pair("SW02186811W")[0])
        phrases = [r.expected for r in wo.requirements if r.field == "care_phrase"]
        self.assertTrue(phrases[0].startswith("turn inside out/do not iron on decoration/"))
        self.assertIn("girare al rovescio", phrases[0])

    def test_pdf_with_three_work_orders(self):
        orders = parse_work_orders(pair("SW02191004W")[0])
        self.assertEqual([o.wo_number for o in orders], ["SW02191004W", "SW02191005W", "SW02191006W"])
        self.assertEqual([o.fields["VSD#"] for o in orders], ["425749-QC6", "425749-QFU", "425749-SPH"])

    def test_job_card_layout(self):
        wo = parse_work_order(pair("SW02132230W")[0])
        self.assertEqual(wo.fields["RN#"], "54867")
        self.assertEqual(len(wo.sizes), 6)


@unittest.skipUnless(available(), "sample folders not present")
class ArtworkReaderTests(unittest.TestCase):
    def test_double_side_sides_are_named(self):
        art = read_artwork(pair("SW02184704W")[1])
        self.assertEqual(art.wo_number, "SW02184704W")
        self.assertEqual(len(art.regions), 7)
        names = [p.name for p in art.regions[1].panels]
        self.assertEqual(names, ["Side 4", "Fold", "Fold", "Side 1"])

    def test_label_text_is_not_taken_from_the_pdf(self):
        art = read_artwork(pair("SW02184704W")[1])
        self.assertTrue(all(not p.lines for r in art.regions for p in r.panels))

    def test_care_symbol_font_is_ignored(self):
        o = run("SW02184704W", perfect=True)
        text = " ".join(l.text for r in o.artwork.regions for p in r.panels for l in p.lines)
        self.assertTrue(text)
        self.assertNotIn("CEIJN", text)

    def test_labels_without_outlines_are_found(self):
        art = read_artwork(pair("SW02185207W")[1])
        self.assertEqual(len(art.regions), 5)


@unittest.skipUnless(available(), "sample folders not present")
class PipelineSampleTests(unittest.TestCase):
    FULL_MATCH = ["SW02184704W", "SW02185459W", "SW02186811W", "SW02188294W", "SW02185207W"]

    def test_perfect_ocr_fully_matches(self):
        for wo in self.FULL_MATCH:
            with self.subTest(wo=wo):
                o = run(wo, perfect=True)
                self.assertTrue(all(r.text_source == "ocr" for r in o.artwork.regions))
                self.assertTrue(all(r.source == "ocr" for r in o.rows if r.found))
                self.assertEqual(o.summary["score"], 100.0, [(r.status, r.label, r.found) for r in o.rows if r.status != "MATCHED"])

    def test_single_and_double_side_detected(self):
        self.assertEqual(run("SW02184704W").label_type, "DOUBLE")
        self.assertEqual(run("SW02185207W").label_type, "SINGLE")

    def test_ca_spacing_needs_a_visual_check_when_read_by_ocr(self):
        # OCR cannot measure spaces, so "CA # 67359" (accepted: "CA# 67359") passes with a note
        o = run("SW02184898W", perfect=True)
        ca = [r for r in o.rows if r.field == "ca"]
        self.assertEqual(len(ca), 6)
        self.assertTrue(all(r.status == "MATCHED" and "spacing" in r.note for r in ca))

    def test_ca_number_format_flagged_on_every_size_with_strict_spacing(self):
        with mock.patch("engine.rules.OCR_IGNORE_SPACING", False):
            o = run("SW02184898W", perfect=True)
        wrong = [r for r in o.rows if r.status == "WRONG"]
        self.assertEqual(len(wrong), 6)
        self.assertTrue(all(r.field == "ca" and r.found == "CA # 67359" for r in wrong))
        self.assertEqual(o.summary["missing"], 0)
        self.assertEqual(o.summary["additional"], 0)

    def test_every_size_gets_its_own_label(self):
        o = run("SW02184704W", perfect=True)
        self.assertEqual(sorted(i.key for i in o.instances), sorted(s.size for s in o.wo.sizes))
        # the shared back (fibre content) belongs to every size
        self.assertTrue(all(len(i.regions) == 2 for i in o.instances))

    def test_without_ocr_every_artwork_is_unread(self):
        # outlined artwork and an artwork with a PDF text layer alike
        for wo in ("SW02191273W", "SW02186811W"):
            with self.subTest(wo=wo):
                o = run(wo)
                self.assertTrue(any("need OCR" in w for w in o.warnings))
                self.assertTrue(all(r.text_source == "none" for r in o.artwork.regions))
                self.assertTrue(all(not p.lines for r in o.artwork.regions for p in r.panels))
                self.assertEqual(o.summary["matched"], 0)

    def test_pair_mismatch_is_refused(self):
        wo, _ = pair("SW02184704W")
        _, art = pair("SW02186811W")
        tmp = Path(tempfile.mkdtemp())
        with self.assertRaises(PairMismatchError):
            run_verification(wo, art, OutputDirs(tmp / "p", tmp / "c", tmp / "o"), dpi=100)

    def test_crops_and_preview_written(self):
        o = run("SW02186811W")
        self.assertTrue(Path(o.preview_path).is_file())
        self.assertTrue(all(Path(r.crop_path).is_file() for r in o.artwork.regions))


class FakeOcr:
    """Stands in for OCR.space: returns the given lines for every panel."""

    def __init__(self, lines):
        self.lines = lines
        self.calls = 0

    def recognize(self, data, filename="x.png"):
        self.calls += 1
        out = [OcrLine(t, [OcrWord(t, 10, 10 + 20 * i, 200, 18)]) for i, t in enumerate(self.lines)]
        return OcrResult(text="\n".join(self.lines), lines=out, orientation="0", raw={"fake": True},
                         elapsed_ms=1, request={"OCREngine": "2"})


@unittest.skipUnless(available(), "sample folders not present")
class OcrPathTests(unittest.TestCase):
    def test_ocr_text_is_matched_and_misreads_are_flagged(self):
        coo = "made in Sri Lanka/fabriqué au Sri Lanka/hecho en Sri Lanka/fabbricato in Sri Lanka/斯里兰卡制造"
        fake = FakeOcr(["PINK", "VICTORIA'S SECRET", "M | 17O/96A", coo])  # O instead of 0
        o = run("SW02191273W", ocr=fake)
        self.assertGreater(fake.calls, 0)
        self.assertTrue(all(c.success for c in o.ocr_calls))
        size_rows = [r for r in o.rows if r.field == "size" and r.status == "WRONG"]
        self.assertTrue(size_rows)
        self.assertEqual(size_rows[0].source, "ocr")
        self.assertIn("OCR", size_rows[0].note)

    def test_text_layer_artwork_is_read_by_ocr_only(self):
        fake = FakeOcr(["NOT ON THE PDF"])
        o = run("SW02186811W", ocr=fake)
        self.assertGreaterEqual(fake.calls, len(o.artwork.regions))
        lines = [l for r in o.artwork.regions for p in r.panels for l in p.lines]
        self.assertTrue(lines)
        self.assertTrue(all(l.source == "ocr" and l.text == "NOT ON THE PDF" for l in lines))

    def test_failed_ocr_leaves_label_unread(self):
        class Refusing:
            def recognize(self, data, filename="x.png"):
                raise OcrError("rate limit")

        o = run("SW02186811W", ocr=Refusing())
        self.assertTrue(o.ocr_calls and not any(c.success for c in o.ocr_calls))
        self.assertTrue(all(r.text_source == "none" for r in o.artwork.regions))
        self.assertTrue(any("OCR call(s) failed" in w for w in o.warnings))
